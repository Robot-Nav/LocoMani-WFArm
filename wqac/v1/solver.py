"""Continuous, batched, quasi-static whole-body inverse kinematics."""

import xml.etree.ElementTree as ET

import torch

from wqac.sim import torch_geometry as geometry
from wqac.sim.workspace import mount_pose


def pose_error(target, actual):
    return torch.cat((target[:, :3] - actual[:, :3], geometry.rotation_error(target[:, 3:], actual[:, 3:])), dim=-1)


class WholeBodySolver:
    """Coordinates are roll, pitch, height and the six arm joints.

    The analytic leg IK eliminates the twelve dependent leg coordinates on
    flat ground. Sequential box QPs use the TCP Jacobian. A feasibility line
    search checks full nonlinear support before sending a candidate to PD.
    """

    def __init__(self, env, robot):
        self.env = env
        self.arm = env.kinematics
        self.support = env.support_workspace
        position, orientation = mount_pose(robot)
        self.mount_position = env.tensor(position)
        self.mount_orientation = env.tensor(orientation)
        self.fingers = env.defaults[22:24]
        lo, hi = env.limits[16:22].unbind(-1)
        cfg = env.cfg
        self.lower = torch.cat((env.tensor([-cfg.roll_limit, -cfg.pitch_limit, cfg.height_range[0]]), lo))
        self.upper = torch.cat((env.tensor([cfg.roll_limit, cfg.pitch_limit, cfg.height_range[1]]), hi))
        self.home = torch.cat((env.tensor([0.0, 0.0, cfg.nominal_height]), env.defaults[16:22]))
        # Unit-specific regularizers. Large height steps would otherwise be
        # much cheaper numerically than large angular steps.
        self.weight = env.tensor([1.0, 1.0, 1.0, 0.24, 0.24, 0.24])
        self.damping = env.tensor([0.009, 0.009, 0.16, 0.003, 0.003, 0.003, 0.003, 0.003, 0.003])
        self.trust = env.tensor([0.06, 0.06, 0.025, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15])
        self.rate = env.tensor([0.25, 0.25, 0.055, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
        profile = robot.TRAINING_PROFILE
        self.arm_keepout_radius = env.tensor(profile['arm_keepout_m'])
        self.tool_keepout = profile['tool_keepout_m']
        self.height_cap = profile['height_cap']
        base = ET.parse(robot.URDF_PATH).getroot().find(f"link[@name='{robot.BASE_BODY}']")
        boxes = [entry for entry in base.findall('collision') if entry.find('geometry/box') is not None]
        if not boxes:
            raise ValueError('Whole-body IK needs at least one chassis collision box')
        self.chassis_half = 0.5 * env.tensor(
            [list(map(float, box.find('geometry/box').get('size').split())) for box in boxes]
        )
        self.chassis_center = env.tensor(
            [list(map(float, box.find('origin').get('xyz', '0 0 0').split())) for box in boxes]
        )

    def pose(self, q, *, jacobian=False):
        roll, pitch, height = q[:, :3].unbind(-1)
        tilt = geometry.from_euler(roll, pitch, torch.zeros_like(roll))
        offset = torch.stack((torch.zeros_like(height), torch.zeros_like(height), height), dim=-1)
        if jacobian:
            arm, j_arm = self.arm.forward_and_jacobian(q[:, 3:])
        else:
            arm = self.arm.forward(q[:, 3:])
        mount = geometry.multiply(tilt, self.mount_orientation)
        lever = geometry.rotate(tilt, self.mount_position) + geometry.rotate(mount, arm[:, :3])
        pose = torch.cat((offset + lever, geometry.multiply(mount, arm[:, 3:])), dim=-1)
        if not jacobian:
            return pose

        zero = torch.zeros_like(roll)
        one = torch.ones_like(roll)
        roll_axis = torch.stack((pitch.cos(), zero, -pitch.sin()), dim=-1)
        pitch_axis = torch.stack((zero, one, zero), dim=-1)
        height_axis = torch.stack((zero, zero, one), dim=-1)
        base_position = torch.stack(
            (torch.linalg.cross(roll_axis, lever), torch.linalg.cross(pitch_axis, lever), height_axis), dim=-1
        )
        base_rotation = torch.stack((roll_axis, pitch_axis, torch.zeros_like(height_axis)), dim=-1)
        arm_position = geometry.rotate(mount[:, None], j_arm[:, :3].transpose(1, 2)).transpose(1, 2)
        arm_rotation = geometry.rotate(mount[:, None], j_arm[:, 3:].transpose(1, 2)).transpose(1, 2)
        base_jac = torch.cat((base_position, base_rotation), dim=1)
        arm_jac = torch.cat((arm_position, arm_rotation), dim=1)
        return pose, torch.cat((base_jac, arm_jac), dim=2)

    def feasible(self, q, *, hand=None, foot_xy=None):
        arm = torch.cat((q[:, 3:], self.fingers.expand(len(q), -1)), dim=-1)
        origins, axes, centers = self.support._upper_frames(arm)
        moment = self.support.upper_mass[0] * self.support.upper_com[0] + (
            centers * self.support.upper_mass[1:, None]
        ).sum(1)
        valid, _, leg_target, utilization, support_margin = self.support._evaluate(q[:, :3], moment, foot_xy)
        # Primitive arm/chassis and arm/floor clearance guards on GPU. Link
        # limits and measured contact remain separate. This is a geometric proxy.
        distal = origins[:, 2:6]
        midlinks = (distal[:, 1:] + distal[:, :-1]) * 0.5
        points = torch.cat((distal, midlinks), dim=1)
        radius = torch.cat(
            (self.arm_keepout_radius, 0.5 * (self.arm_keepout_radius[1:] + self.arm_keepout_radius[:-1]))
        )
        outside = (points[:, :, None] - self.chassis_center).abs() - self.chassis_half
        distance = outside.clamp_min(0).norm(dim=-1) + outside.amax(dim=-1).clamp_max(0)
        distance = distance.amin(dim=-1) - radius
        tilt = geometry.from_euler(q[:, 0], q[:, 1], torch.zeros_like(q[:, 0]))
        floor = geometry.rotate(tilt[:, None], points)[..., 2] + q[:, 2:3] - radius
        if hand is not None:
            floor = torch.cat((floor, hand[:, 2:3] - self.tool_keepout), dim=1)
        clearance = torch.minimum(floor.amin(dim=1), distance.amin(dim=1))
        valid &= clearance >= 0.002
        gravity = geometry.inverse_rotate(tilt, q.new_tensor([0.0, 0.0, -9.81]))
        offsets = centers[:, None] - origins[:, :6, None]
        forces = gravity[:, None] * self.support.upper_mass[1:, None]
        moments = torch.linalg.cross(offsets, forces[:, None].expand_as(offsets), dim=-1)
        torque = -((moments * self.support.arm_descendants[..., None]).sum(2) * axes[:, :6]).sum(-1)
        return valid, leg_target.flatten(1), support_margin, utilization, clearance, torque

    def preference(self, q, *, posture_weight=1.0):
        # Mild regularization allocates motion to the arm on nearby targets.
        # Increase the cost progressively in the last 0.14 rad of joint travel.
        w = (
            q.new_tensor([0.0016, 0.0016, 0.026, 0.000035, 0.000035, 0.000035, 0.000035, 0.000035, 0.000035])
            * posture_weight
        )
        weight = w.expand_as(q).clone()
        center = self.home.expand_as(q).clone()
        width = (self.upper - self.lower)[3:]
        reserve = (0.16 * width).clamp_max(0.14)
        arm = q[:, 3:]
        safe = arm.clamp(self.lower[3:] + reserve, self.upper[3:] - reserve)
        # Home positions already at a stop should remain available while folding.
        push = (safe - arm).abs() > 1.0e-5
        weight[:, 3:] += 0.0016 * push
        center[:, 3:] = (w[3:] * center[:, 3:] + 0.0016 * push * safe) / weight[:, 3:]
        return center, weight

    @staticmethod
    def box_qp(hessian, rhs, lo, hi):
        """Solve small strictly convex QPs with an active-set refinement."""
        hessian = hessian.contiguous()
        unconstrained, _ = torch.linalg.solve_ex(hessian, rhs.unsqueeze(-1))
        delta = unconstrained.squeeze(-1).clamp(lo, hi)
        gradient = (hessian @ delta.unsqueeze(-1)).squeeze(-1) - rhs
        free = ~(((delta <= lo + 1.0e-7) & (gradient >= 0)) | ((delta >= hi - 1.0e-7) & (gradient <= 0)))
        fixed = delta * ~free
        system = hessian * (free[:, :, None] & free[:, None, :]) + torch.diag_embed((~free).float())
        free_rhs = rhs - (hessian @ fixed.unsqueeze(-1)).squeeze(-1)
        refined, _ = torch.linalg.solve_ex(system.contiguous(), (free_rhs * free).unsqueeze(-1))
        refined = (refined.squeeze(-1) + fixed).clamp(lo, hi)

        def cost(x):
            return (0.5 * x * (hessian @ x.unsqueeze(-1)).squeeze(-1) - rhs * x).sum(-1)

        return torch.where((cost(refined) < cost(delta))[:, None], refined, delta)

    def direction(self, q, error, jacobian, center, weights, trust, task_weights=None):
        task_weights = self.weight if task_weights is None else task_weights
        jac = jacobian * task_weights[:, None]
        jt = jac.transpose(-1, -2)
        hessian = jt @ jac + torch.diag_embed(self.damping + weights)
        rhs = (jt @ (task_weights * error).unsqueeze(-1)).squeeze(-1) + weights * (center - q)
        lower = (self.lower - q).maximum(-trust)
        upper = (self.upper - q).minimum(trust)
        return self.box_qp(hessian, rhs, lower, upper)

    def plan(self, targets, seed, iterations=60, *, position_only=False, retry=True):
        """Retry failed local solves with a level trunk, retaining the execution start."""
        q, valid, err = self._plan_once(targets, seed, seed, iterations, position_only)
        if retry:
            failed = (~valid & torch.isfinite(q).all(-1)).nonzero().flatten()
            if len(failed):
                # A large tilt can leave a wheel beyond the leg's reach even
                # when the TCP error is small. Keep the arm branch and height.
                warm = q[failed].clone()
                warm[:, :2] = self.home[:2]
                other, ok, error = self._plan_once(
                    targets[failed], warm, seed[failed], min(iterations, 24), position_only
                )
                use = failed[ok]
                q[use], valid[use], err[use] = other[ok], True, error[ok]
        return q, valid, err

    def _plan_once(self, targets, seed, path_start, iterations, position_only):
        q = seed.clone()
        task_weights = self.weight * q.new_tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) if position_only else self.weight
        for _ in range(max(1, iterations - 12)):
            actual, jacobian = self.pose(q, jacobian=True)
            center, weights = self.preference(q)
            q += self.direction(q, pose_error(targets, actual), jacobian, center, weights, self.trust, task_weights)
            # Interior estimate keeps the local solve away from leg extensions
            # that cannot accommodate both a raised and a tilted chassis.
            h, kr, kp = self.height_cap
            cap = h - kr * q[:, 0].abs() - kp * q[:, 1].abs()
            q[:, 2] = torch.minimum(q[:, 2], cap.maximum(self.lower[2]))

        # Move vertically to the closest supported seed along the continuous
        # interval before refining all nine coordinates again. For targets
        # near a reach limit this matters more than limiting the tip correction.
        good = self.feasible(q, hand=self.pose(q)[:, :3])[0]
        trial = q.clone()
        trial[:, 2] = self.lower[2]
        lower_good = self.feasible(trial, hand=self.pose(trial)[:, :3])[0]
        search = ~good & lower_good
        if bool(search.any()):
            lo, hi = trial[:, 2].clone(), q[:, 2].clone()
            for _ in range(8):
                middle = (lo + hi) * 0.5
                trial[:, 2] = middle
                valid = self.feasible(trial, hand=self.pose(trial)[:, :3])[0]
                lo = torch.where(valid, middle, lo)
                hi = torch.where(valid, hi, middle)
            q[:, 2] = torch.where(search, (lo - 0.002).maximum(self.lower[2]), q[:, 2])
        for _ in range(min(12, iterations)):
            actual, jacobian = self.pose(q, jacobian=True)
            error = pose_error(targets, actual)
            center, weights = self.preference(q)
            direction = self.direction(q, error, jacobian, center, weights, self.trust, task_weights)
            merit = (error * task_weights).square().sum(-1) + (weights * (q - center).square()).sum(-1)
            accepted = torch.zeros(len(q), dtype=torch.bool, device=q.device)
            current = q
            for _ in range(5):
                trial = current + direction
                new_pose = self.pose(trial)
                new_error = pose_error(targets, new_pose) * task_weights
                new_merit = new_error.square().sum(-1) + (weights * (trial - center).square()).sum(-1)
                feasible = self.feasible(trial, hand=new_pose[:, :3])[0]
                use = ~accepted & feasible & (new_merit <= merit + 1.0e-8)
                q = torch.where(use[:, None], trial, q)
                accepted |= use
                if bool(accepted.all()):
                    break
                direction *= 0.5
        pose = self.pose(q)
        err = pose_error(targets, pose)
        if position_only:
            err[:, 3:] = 0.0
        valid = (
            (err[:, :3].norm(dim=-1) <= 0.020)
            & (err[:, 3:].norm(dim=-1) <= 0.12)
            & self.feasible(q, hand=pose[:, :3])[0]
        )
        # Check the transition along the command path on flat terrain. These
        # are trajectory checkpoints, not candidates for the final posture.
        for fraction in (0.25, 0.5, 0.75):
            intermediate = path_start.lerp(q, fraction)
            valid &= self.feasible(intermediate, hand=self.pose(intermediate)[:, :3])[0]
        return q, valid, err

    def step(self, q, nominal, target, sensor_q, residual, correction, dt, foot_xy=None):
        _, jac = self.pose(nominal, jacobian=True)
        measured_base = torch.cat((sensor_q[:, :3], nominal[:, 3:]), dim=-1)
        predicted = self.pose(measured_base)
        command_base_delta = jac[:, :, :3] @ (nominal[:, :3] - sensor_q[:, :3]).unsqueeze(-1)
        error = pose_error(target, predicted) - command_base_delta.squeeze(-1)
        error += correction
        # PPO offsets are desired posture corrections inside the QP. Pose
        # tracking stays referenced to the commanded (unmodified) TCP.
        center = nominal + residual
        weight = q.new_tensor([2.2, 2.2, 21.0, 0.035, 0.035, 0.035, 0.035, 0.035, 0.035])
        dt_rate = self.rate * dt
        trust = q.new_tensor([0.028, 0.028, 0.008, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14])
        refined = self.direction(nominal, error, jac, center, weight.expand_as(q), trust)
        trial = q + (nominal + refined - q).clamp(-dt_rate, dt_rate)
        pose = self.pose(trial)
        checked = self.feasible(trial, foot_xy=foot_xy, hand=pose[:, :3])
        ok = checked[0]
        if not bool(ok.all()):
            # Keep tracking with the arm when the trunk has reached the support
            # limit, and give the trunk a feasible direction toward its plan.
            body = q[:, :3] + (nominal[:, :3] - q[:, :3]).clamp(-dt_rate[:3], dt_rate[:3])
            alternative = torch.cat((body, trial[:, 3:]), dim=-1)
            trial = torch.where(ok[:, None], trial, alternative)
            check = self.feasible(trial, foot_xy=foot_xy, hand=self.pose(trial)[:, :3])
            if not bool(check[0].all()):
                posture_fixed = torch.cat((q[:, :3], trial[:, 3:]), dim=-1)
                trial = torch.where(check[0][:, None], trial, posture_fixed)
                check = self.feasible(trial, foot_xy=foot_xy, hand=self.pose(trial)[:, :3])
            if not bool(check[0].all()):
                trial = torch.where(check[0][:, None], trial, q)
                check = self.feasible(trial, foot_xy=foot_xy, hand=self.pose(trial)[:, :3])
            return trial, check, ~ok
        return trial, checked, ~ok
