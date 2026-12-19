"""W2 leg IK and gravity-supported reference poses; all batch work stays on torch."""

import xml.etree.ElementTree as ET

import numpy as np
import torch

from . import stance
from . import torch_geometry as g
from .workspace import robot_spec


def rx(a):
    c, s, z, o = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((o, z, z, z, c, -s, z, s, c), -1).reshape(*a.shape, 3, 3)


def ry(a):
    c, s, z, o = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((c, z, s, z, o, z, -s, z, c), -1).reshape(*a.shape, 3, 3)


def mv(rotation, point):
    return (rotation @ point.unsqueeze(-1)).squeeze(-1)


class SupportWorkspace:
    def __init__(self, device, leg_scale, stiffness, effort_limits, speed_limits, *, robot=None):
        self.device = device
        self.t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        if robot is None:
            robot = robot_spec()
        tree = ET.parse(robot.URDF_PATH).getroot()
        joints = {j.get('name'): j for j in tree.findall('joint')}
        links = {j.get('name'): j for j in tree.findall('link')}
        xyz = lambda node, kind='origin': [float(x) for x in node.find(kind).get('xyz', '0 0 0').split()]
        mass, com = {}, {}
        for name, link in links.items():
            inertial = link.find('inertial')
            mass[name] = float(inertial.find('mass').get('value')) if inertial is not None else 0.0
            com[name] = xyz(inertial) if inertial is not None else [0.0, 0.0, 0.0]
        self.total_mass = sum(mass.values())
        self.wheel_axes = self.t(
            [
                [float(x) for x in joints[f'{prefix}_foot_joint'].find('axis').get('xyz').split()]
                for prefix in ('fl', 'fr', 'rl', 'rr')
            ]
        )
        hp, tp, cp, fp, offset, sx, sy, lower, upper, effort, speed, leg_mass, leg_com = ([] for _ in range(13))
        leg_links = set()
        for prefix in ('fl', 'fr', 'rl', 'rr'):
            chain = [joints[f'{prefix}_{part}_joint'] for part in ('hip', 'thigh', 'calf', 'foot')]
            names = [j.find('child').get('link') for j in chain]
            leg_links.update(names)
            collision = links[names[-1]].find('collision')
            cylinder = collision.find('geometry/cylinder')
            hp.append(xyz(chain[0]))
            tp.append(xyz(chain[1]))
            cp.append(xyz(chain[2]))
            fp.append(xyz(chain[3]))
            offset.append(xyz(collision))
            sx.append(float(chain[0].find('axis').get('xyz').split()[0]))
            sy.append(float(chain[1].find('axis').get('xyz').split()[1]))
            lo, hi, torque, velocity = [], [], [], []
            for joint in chain[:3]:
                limit = joint.find('limit')
                a, b = float(limit.get('lower')), float(limit.get('upper'))
                home = robot.DEFAULT_JOINT_POS[joint.get('name')]
                lo.append(max(a + 0.05 * (b - a), home - leg_scale))
                hi.append(min(b - 0.05 * (b - a), home + leg_scale))
                torque.append(float(limit.get('effort')))
                velocity.append(float(limit.get('velocity')))
            lower.append(lo)
            upper.append(hi)
            effort.append(torque)
            speed.append(velocity)
            leg_mass.append([mass[name] for name in names])
            leg_com.append([com[name] for name in names])
        for name, value in dict(
            hp=hp,
            tp=tp,
            cp=cp,
            fp=fp,
            offset=offset,
            sx=sx,
            sy=sy,
            lower=lower,
            upper=upper,
            effort=effort,
            speed=speed,
            leg_mass=leg_mass,
            leg_com=leg_com,
        ).items():
            setattr(self, name, self.t(value))
        self.stiffness = self.t(stiffness).reshape(4, 3)
        self.effort = self.t(effort_limits).reshape(4, 3)
        self.speed = self.t(speed_limits).reshape(4, 3)
        self.radius = float(cylinder.get('radius'))
        self.halfwidth = float(cylinder.get('length')) / 2
        foot = self.fp + self.offset
        self.y_offset = self.tp[:, 1] + self.cp[:, 1] + foot[:, 1]
        self.l1 = -self.cp[:, 2]
        self.l2 = foot[:, [0, 2]].norm(dim=-1)
        self.beta = torch.atan2(foot[:, 0], -foot[:, 2])
        home = self.t([robot.DEFAULT_JOINT_POS[name] for name in robot.LEG_JOINTS]).reshape(1, 4, 3)
        self.foot_xy = self.leg_frames(home)[0][0, :, :2]
        # Aggregate upper-body inertias into the nearest arm/finger joint frame.
        children = {name: [] for name in links}
        for joint in joints.values():
            children[joint.find('parent').get('link')].append(joint)
        arm_names = robot.ARM_JOINTS + robot.GRIPPER_JOINTS
        arm_index = {name: i for i, name in enumerate(arm_names)}
        transforms = {robot.BASE_BODY: np.eye(4)}
        groups = {robot.BASE_BODY: -1}
        parent_groups = {}
        group_bodies = {}

        def origin_matrix(joint):
            node = joint.find('origin')
            v = [float(x) for x in node.get('xyz', '0 0 0').split()]
            r, p, y = [float(x) for x in node.get('rpy', '0 0 0').split()]
            cr, sr, cc, ss, cy, ssy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
            t = np.eye(4)
            t[:3, :3] = [
                [cy * cc, cy * ss * sr - ssy * cr, cy * ss * cr + ssy * sr],
                [ssy * cc, ssy * ss * sr + cy * cr, ssy * ss * cr - cy * sr],
                [-ss, cc * sr, cc * cr],
            ]
            t[:3, 3] = v
            return t

        def visit(parent):
            for joint in children[parent]:
                child = joint.find('child').get('link')
                index = arm_index.get(joint.get('name'))
                transforms[child] = transforms[parent] @ origin_matrix(joint)
                groups[child] = groups[parent] if index is None else index
                if index is not None:
                    parent_groups[index] = groups[parent]
                    group_bodies[index] = child
                visit(child)

        visit(robot.BASE_BODY)
        moments = np.zeros((9, 3))
        masses = np.zeros(9)
        for name in links:
            if name in leg_links:
                continue
            index = groups[name] + 1
            frame = np.eye(4) if index == 0 else transforms[group_bodies[index - 1]]
            point = np.linalg.inv(frame) @ transforms[name] @ np.array([*com[name], 1.0])
            moments[index] += mass[name] * point[:3]
            masses[index] += mass[name]
        self.upper_mass = self.t(masses)
        self.upper_com = self.t(moments / np.maximum(masses[:, None], 1e-12))
        self.arm = []
        for i, name in enumerate(arm_names):
            joint = joints[name]
            parent = parent_groups[i]
            frame = np.eye(4) if parent < 0 else transforms[group_bodies[parent]]
            relative = np.linalg.inv(frame) @ transforms[group_bodies[i]]
            self.arm.append(
                (
                    parent,
                    self.t(relative[:3, 3]),
                    self.t(relative[:3, :3]),
                    self.t(xyz(joint, 'axis')),
                    joint.get('type'),
                )
            )

        # Each arm joint supports the masses on its own branch, including both fingers.
        descendants = np.zeros((6, len(arm_names)), dtype=bool)
        for child in range(len(arm_names)):
            parent = child
            while parent >= 0:
                if parent < 6:
                    descendants[parent, child] = True
                parent = parent_groups[parent]
        self.arm_descendants = torch.as_tensor(descendants, device=device)

    def _upper_frames(self, arm):
        positions, rotations, axes, centers = [], [], [], []
        identity = torch.eye(3, device=arm.device).expand(len(arm), -1, -1)
        zero = torch.zeros(len(arm), 3, device=arm.device)
        for i, (parent, origin, orientation, axis, kind) in enumerate(self.arm):
            p, r = (zero, identity) if parent < 0 else (positions[parent], rotations[parent])
            position = p + mv(r, origin.expand_as(p))
            rotation = r @ orientation
            axes.append(mv(rotation, axis.expand_as(p)))
            if kind == 'prismatic':
                position += mv(rotation, arm[:, i, None] * axis)
            else:
                angle = arm[:, i]
                c, s = angle.cos()[:, None, None], angle.sin()[:, None, None]
                x, y, z = axis
                skew = torch.stack((x * 0, -z, y, z, x * 0, -x, -y, x, x * 0)).reshape(3, 3)
                local = c * identity + (1 - c) * axis[:, None] * axis[None, :] + s * skew
                rotation = rotation @ local
            positions.append(position)
            rotations.append(rotation)
            centers.append(position + mv(rotation, self.upper_com[i + 1].expand_as(position)))
        return torch.stack(positions, dim=1), torch.stack(axes, dim=1), torch.stack(centers, dim=1)

    def upper_moment(self, arm):
        _, _, centers = self._upper_frames(arm)
        return self.upper_mass[0] * self.upper_com[0] + (centers * self.upper_mass[1:, None]).sum(1)

    def arm_gravity_torque(self, arm, gravity_body):
        """Torque needed to hold six arm joints against gravity at rest."""
        origins, axes, centers = self._upper_frames(arm)
        offsets = centers[:, None] - origins[:, :6, None]
        forces = gravity_body[:, None] * self.upper_mass[1:, None]
        moments = torch.cross(offsets, forces[:, None].expand_as(offsets), dim=-1)
        moment = (moments * self.arm_descendants[..., None]).sum(2)
        return -(moment * axes[:, :6]).sum(-1)

    def leg_frames(self, q):
        h = rx(q[:, :, 0] * self.sx)
        t = h @ ry(q[:, :, 1] * self.sy)
        c = t @ ry(q[:, :, 2] * self.sy)
        hip = self.hp.expand(len(q), -1, -1)
        thigh = hip + mv(h, self.tp.expand_as(hip))
        calf = thigh + mv(t, self.cp.expand_as(hip))
        foot = calf + mv(c, self.fp.expand_as(hip))
        center = foot + mv(c, self.offset.expand_as(hip))
        com = torch.stack(
            (
                hip + mv(h, self.leg_com[:, 0].expand_as(hip)),
                thigh + mv(t, self.leg_com[:, 1].expand_as(hip)),
                calf + mv(c, self.leg_com[:, 2].expand_as(hip)),
                foot + mv(c, self.leg_com[:, 3].expand_as(hip)),
            ),
            -2,
        )
        axis0 = torch.zeros_like(hip)
        axis0[:, :, 0] = self.sx
        axis1 = torch.zeros_like(hip)
        axis1[:, :, 1] = self.sy
        axes = torch.stack((axis0, mv(h, axis1), mv(t, axis1)), -2)
        return center, com, torch.stack((hip, thigh, calf), -2), axes, h

    def turn_footprint(self, steer):
        # Wheel-centre approximation for a fixed-axis turn. The input is
        # scaled for the extra lateral travel of the cambered contact point.
        x, y = self.foot_xy.unbind(-1)
        return torch.stack((x.expand(len(steer), -1), y - x * steer[:, None]), dim=-1)

    def solve(self, pose, foot_xy=None):
        footprint = self.foot_xy.expand(len(pose), -1, -1) if foot_xy is None else foot_xy
        rotation = ry(pose[:, 1]) @ rx(pose[:, 0])
        rt = rotation.transpose(-1, -2)
        a = torch.zeros(len(pose), 4, device=pose.device)
        valid = torch.ones_like(a, dtype=torch.bool)
        for _ in range(4):
            axis_z = rotation[:, None, 2, 1] * a.cos() + rotation[:, None, 2, 2] * a.sin()
            extent = self.radius * (1 - axis_z.square()).clamp_min(0).sqrt() + self.halfwidth * axis_z.abs()
            world = torch.cat((footprint, extent[:, :, None]), -1)
            world[:, :, 2] -= pose[:, 2, None]
            body = mv(rt[:, None], world) - self.hp
            rho = body[:, :, [1, 2]].norm(dim=-1)
            valid &= rho >= self.y_offset.abs()
            a = torch.atan2(body[:, :, 2], body[:, :, 1]) + torch.acos((self.y_offset / rho).clamp(-1, 1))
        z = -a.sin() * body[:, :, 1] + a.cos() * body[:, :, 2]
        x = body[:, :, 0] - self.tp[:, 0]
        cosine = (x.square() + z.square() - self.l1.square() - self.l2.square()) / (2 * self.l1 * self.l2)
        valid &= cosine.abs() <= 1
        bend = torch.acos(cosine.clamp(-1, 1))
        thigh = -(torch.atan2(x, -z) - torch.atan2(self.l2 * bend.sin(), self.l1 + self.l2 * bend.cos())) / self.sy
        calf = (self.beta - bend) / self.sy
        q = torch.stack((a / self.sx, thigh, calf), -1)
        valid &= ((q >= self.lower) & (q <= self.upper)).all(-1)
        return q, rotation, valid.all(-1)

    def contact_motion(self, q, dq, quat, gyro):
        """Wheel contact geometry and velocity relative to base translation.

        Uses only encoder positions/velocities, IMU attitude/rate and URDF FK.
        Simulator root velocity and contact forces are not inputs.
        """
        center, _, joints, axes, hip = self.leg_frames(q[:, :12].reshape(-1, 4, 3))
        joint_velocity = dq[:, :12].reshape(-1, 4, 3)
        axle = mv(hip, self.wheel_axes.expand(len(q), -1, -1))
        world_axis = g.rotate(quat[:, None, :], axle)
        offset_world = g.cylinder_bottom_offset(world_axis, q.new_tensor(self.radius), q.new_tensor(self.halfwidth))
        offset = g.inverse_rotate(quat[:, None, :], offset_world)
        point = center + offset
        jacobian = torch.cross(axes, center[:, :, None, :] - joints, dim=-1)
        center_velocity = (jacobian * joint_velocity[..., None]).sum(-2)
        omega = (axes * joint_velocity[..., None]).sum(-2) + axle * dq[:, 12:16, None]
        velocity = (
            center_velocity
            + torch.cross(omega, offset, dim=-1)
            + torch.cross(gyro[:, None, :].expand_as(point), point, dim=-1)
        )
        return point, velocity

    def contact_body_velocity(self, q, dq, quat, gyro):
        point, relative_velocity = self.contact_motion(q, dq, quat, gyro)
        # On this flat-ground task, low wheel bottoms are the stance candidates.
        # Raised wheels fade over 1 cm; force/ground-truth contact is not used.
        height = g.rotate(quat[:, None, :], point)[..., 2]
        weight = torch.exp(-(height - height.amin(-1, keepdim=True)) / 0.01)
        return -(relative_velocity * weight[..., None]).sum(1) / weight.sum(-1, keepdim=True)

    def lateral_velocity(self, q, dq, quat, gyro):
        return self.contact_body_velocity(q, dq, quat, gyro)[:, 1]

    def evaluate(self, pose, upper):
        valid, joints, _, utilization, margin = self._evaluate(pose, upper)
        return valid, joints, utilization, margin

    def leg_position_targets(self, pose, upper):
        """Return the PD targets that support a pose against static gravity."""
        valid, _, targets, _, _ = self._evaluate(pose, upper)
        return targets, valid

    def _evaluate(self, pose, upper, foot_xy=None):
        q, rotation, valid = self.solve(pose, foot_xy)
        center, com, joints, axes, hip_rotation = self.leg_frames(q)
        world_center = mv(rotation[:, None], center)
        world_center[:, :, 2] += pose[:, 2, None]
        axis = mv(rotation[:, None], hip_rotation[:, :, :, 1])
        z = axis[:, :, 2]
        up = torch.zeros_like(axis)
        up[:, :, 2] = 1
        offset = self.radius * (-up + z[:, :, None] * axis) / (1 - z.square()).clamp_min(1e-9).sqrt()[:, :, None]
        offset -= self.halfwidth * z.sign()[:, :, None] * axis
        contact = world_center + offset
        valid &= contact[:, :, 2].abs().amax(-1) < 0.003
        moment = upper + (com * self.leg_mass[None, :, :, None]).sum((1, 2))
        com_world = mv(rotation, moment / self.total_mass)
        matrix = torch.stack((torch.ones_like(z), contact[:, :, 0], contact[:, :, 1]), 1)
        rhs = (
            torch.stack((torch.ones(len(pose), device=pose.device), com_world[:, 0], com_world[:, 1]), -1)
            * self.total_mass
            * 9.81
        )
        loads, solve_info = torch.linalg.solve_ex(matrix @ matrix.transpose(-1, -2), rhs.unsqueeze(-1))
        forces = (matrix.transpose(-1, -2) @ loads).squeeze(-1)
        valid &= solve_info == 0
        valid &= forces.amin(-1) > 0.02 * self.total_mass * 9.81
        margin = stance.support_margin(contact, com_world, torch.ones_like(forces, dtype=torch.bool))
        valid &= margin > 0.04
        gravity = mv(rotation.transpose(-1, -2), pose.new_tensor([0.0, 0.0, -9.81]).expand(len(pose), -1))
        force_body = -gravity[:, None, :] * forces[:, :, None] / 9.81
        contact_body = contact.clone()
        contact_body[:, :, 2] -= pose[:, 2, None]
        contact_body = mv(rotation[:, None].transpose(-1, -2), contact_body)
        torques = []
        for j in range(3):
            torque = torch.cross(contact_body - joints[:, :, j], force_body, dim=-1)
            for link in range(j, 4):
                torque += torch.cross(
                    com[:, :, link] - joints[:, :, j], self.leg_mass[:, link, None] * gravity[:, None, :], dim=-1
                )
            torques.append(-(torque * axes[:, :, j]).sum(-1))
        torques = torch.stack(torques, -1)
        utilization = (torques / self.effort).abs().amax((1, 2))
        valid &= utilization < 0.6
        position_target = q + torques / self.stiffness
        valid &= ((position_target >= self.lower) & (position_target <= self.upper)).all((1, 2))
        return valid, q, position_target, utilization, margin

    def project_target(self, target, upper, nominal_height, min_height):
        result = target.clone()
        valid = self.evaluate(result, upper)[0]
        ids = (~valid).nonzero(as_tuple=False).flatten()
        if len(ids):
            heights = torch.linspace(min_height, nominal_height, 6, device=target.device)
            candidates = target[ids, None, :].expand(-1, len(heights), -1).clone()
            candidates[:, :, 2] = heights
            moments = upper[ids, None, :].expand(-1, len(heights), -1)
            usable = self.evaluate(candidates.flatten(0, 1), moments.flatten(0, 1))[0].reshape(len(ids), -1)
            distance = (heights - target[ids, 2:3]).abs().masked_fill(~usable, float('inf'))
            selected = distance.argmin(-1)
            result[ids] = torch.where(
                usable.any(-1)[:, None], candidates[torch.arange(len(ids), device=target.device), selected], result[ids]
            )
        nominal = target.new_tensor([0.0, 0.0, nominal_height]).expand_as(target)
        return self.project(nominal, result, upper)

    def project(self, start, target, upper, dt=None):
        valid, q, _, _ = self.evaluate(target, upper)
        initial = self.solve(start)[0] if dt is not None else None
        if dt is not None:
            valid &= ((q - initial).abs() <= 0.5 * self.speed * dt).all((1, 2))
        result = target.clone()
        ids = (~valid).nonzero(as_tuple=False).flatten()
        if len(ids):
            low = torch.zeros(len(ids), device=target.device)
            high = torch.ones_like(low)
            for _ in range(8):
                mid = (low + high) / 2
                candidate = start[ids] + mid[:, None] * (target[ids] - start[ids])
                accepted, q, _, _ = self.evaluate(candidate, upper[ids])
                if dt is not None:
                    accepted &= ((q - initial[ids]).abs() <= 0.5 * self.speed * dt).all((1, 2))
                low = torch.where(accepted, mid, low)
                high = torch.where(accepted, high, mid)
            result[ids] = start[ids] + low[:, None] * (target[ids] - start[ids])
        return result
