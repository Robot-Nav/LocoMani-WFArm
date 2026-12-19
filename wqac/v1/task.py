"""Closed-loop W2 approach and world-frame TCP tracking in one controller."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from wqac.sim import torch_geometry as g
from wqac.sim.workspace import robot_spec
from wqac.v1.control import ResidualTask, Settings, drive_reference, pose_tracking_reward
from wqac.v1.sampling import TargetSampler

from .planner import COMBINED_DRIVE_SECONDS, FOOTPRINT_GAIN, TURN_SECONDS, arrival_targets, plan_approach


@dataclass(frozen=True)
class WQACSettings(Settings):
    # Longest approach (9.2 s) + settling + 0.4 s alignment + one full work cycle.
    episode_seconds: float = 18.6
    arm_home: str = 'asset'
    max_distance: float = 0.40
    max_yaw: float = 0.24
    mobile_speed: float = 0.025
    push_n: float = 55.0
    target_resamples: int = 2
    workspace_fraction: float = 0.35


def smooth_route(t, endpoint, duration):
    s = (t / duration).clamp(0.0, 1.0)
    return endpoint * g.smooth(s), endpoint * (6 * s * (1.0 - s) / duration)


def approach_reference(t, route):
    """Smooth translation followed by a leg-assisted turn, including signed backing up."""
    distance, turn = route.unbind(-1)
    both = distance.ne(0) & turn.ne(0)
    translate_for = torch.where(both, COMBINED_DRIVE_SECONDS, 5.0)
    turn_start = torch.where(both, translate_for, 0.0)
    x, vx = smooth_route(t, distance, translate_for)
    yaw, wz = smooth_route(t - turn_start, turn, TURN_SECONDS)
    return x, yaw, vx, wz


def work_pose(local, x, yaw):
    rot = g.from_euler(yaw * 0.0, yaw * 0.0, yaw)
    return torch.cat((g.rotate(rot, local[:, :3]) + F.pad(x[:, None], (0, 2)), g.multiply(rot, local[:, 3:])), dim=-1)


def create_environment(backend, count, cfg, directory):
    if backend == 'isaac':
        from wqac.sim.isaac_environment import IsaacBatchEnvironment as Physics

        device = 'cuda:0'
    elif backend == 'mujoco':
        from wqac.sim.environment import BatchEnvironment as Physics

        device = 'cpu'
    else:
        raise ValueError('Unsupported W2 simulation backend')

    class Environment(WQACTask, Physics):
        pass

    return Environment(count, cfg, directory, device, robot_spec=robot_spec())


class WQACTask(ResidualTask):
    """Tilt, six arm posture offsets and longitudinal/yaw wheel corrections."""

    framework = 'WQAC V1'
    action_size = 10

    @torch.no_grad()
    def configure(self, *, targets=None, mode='mobile', difficulty=0.0, iterations=60, preferred=None):
        self.randomize = targets is None
        if mode in ('tracking', 'mobile') and not self.cfg.mobile_speed:
            raise ValueError('Tracking requires nonzero wheel motion')
        self.mode = mode
        self.residual_difficulty = difficulty
        self.plan_iterations = iterations
        self.stroke_end = self.plan.clone()
        self.route = self.zeros(self.num_envs, 2)
        self.turn_command = self.zeros(self.num_envs)
        self.transition = self.zeros(self.num_envs)
        self.target_error = self.zeros(self.num_envs, 6)
        self.episode_difficulty = self.zeros(self.num_envs)
        self.proposals = torch.zeros(3, dtype=torch.long, device=self.device)
        self.history = None
        self.sampler = TargetSampler(self, self.cfg.workspace_fraction)
        if self.randomize:
            if self.base_body_id is not None:
                self.randomize_dynamics()
            self.targets = self.zeros(self.num_envs, 7)
        else:
            self.targets = self.tensor(targets).clone()
            if self.targets.shape != (self.num_envs, 7) or (self.targets[:, 2] <= 0).any():
                raise ValueError('Expected one fixed-frame TCP pose per environment above the floor')
        self.reset(self.ids, preferred=preferred)
        sample = self.features(self._read_state())
        self.history = sample[:, None].expand(-1, self.history_size, -1).clone()
        self.observation_size = sample.shape[1] * self.history_size

    def draw(self, count):
        """Start with small routes, then include turns and wider external requests."""
        d = self.residual_difficulty
        local = self.sampler(count, d)
        selector = torch.rand(count, device=self.device)
        # Route hints select which feasible motions are practised. The actor
        # never sees hidden joint labels or a ground-truth root displacement.
        # 30% approach and park, 30% approach then sweep, 25% sweep on a
        # prescribed path and 15% stationary manipulation.
        approach = selector < 0.60
        tracking = (selector >= 0.30) & (selector < 0.85)
        signs = torch.where(torch.rand(count, 3, device=self.device) < 0.5, -1.0, 1.0)
        x = self.cfg.max_distance * (0.2 + 0.8 * d) * self.uniform(count, (0.3, 1.0)) * signs[:, 0]
        yaw = self.cfg.max_yaw * d * self.uniform(count, (0.3, 1.0)) * signs[:, 1]
        yaw *= torch.rand(count, device=self.device) < 0.6 * d
        x = x.masked_fill(yaw.ne(0) & (torch.rand(count, device=self.device) < 1.0 / 3.0), 0.0)
        preferred = torch.stack((x, yaw), -1) * approach[:, None]
        # Some tasks must be solved without any preferred base pose.
        free = torch.rand(count, device=self.device) < 0.4 * d
        targets = work_pose(local, *preferred.unbind(-1))
        preferred[free] = 0.0
        speed = self.cfg.mobile_speed * (0.5 + 0.5 * d) * self.uniform(count, (0.6, 1.0)) * tracking * signs[:, 2]
        return targets, preferred, approach, speed

    def _plan(self, ids, preferred):
        if self.randomize:
            targets, preferred, allowed, speed = self.draw(len(ids))
            self.targets[ids] = targets
            self.wheel_request[ids] = speed
        else:
            allowed = torch.full_like(ids, self.mode in ('mobile', 'approach'), dtype=torch.bool)
            self.wheel_request[ids] = self.cfg.mobile_speed if self.mode in ('mobile', 'tracking') else 0.0
        q, end, valid, err, blocked, route = plan_approach(
            self,
            self.targets[ids],
            self.plan_iterations,
            preferred,
            allow_approach=allowed,
            fixed_route=not self.randomize and preferred is not None,
            stroke=self.wheel_request[ids] * (self.cfg.mobile_period / math.pi),
        )
        self.stroke_end[ids] = end
        self.plan[ids], self.plan_valid[ids], self.route[ids] = q, valid, route
        self.target_error[ids], self.collision_plan_blocked[ids] = err, blocked
        self.proposals[0] += len(ids)
        self.proposals[1] += (~valid & ~blocked).sum()
        self.proposals[2] += blocked.sum()
        self.transition[ids] = torch.where(
            route[:, 1].ne(0), TURN_SECONDS + COMBINED_DRIVE_SECONDS * route[:, 0].ne(0), self.cfg.transition_seconds
        )
        goal = arrival_targets(self.targets[ids], route)
        self.endpoint_rotation[ids] = g.multiply(goal[:, 3:], g.conjugate(self.solver.pose(q)[:, 3:]))

    @torch.no_grad()
    def reset(self, ids, *, preferred=None):
        if not len(ids):
            return
        self.episode_difficulty[ids] = self.residual_difficulty
        self.reset_physics(ids)
        self.turn_command[ids] = 0.0
        self.anchor(self._read_state(), ids)
        self._plan(ids, preferred)
        self.duration[ids] = self.cfg.episode_seconds
        if self.randomize:
            pending = ids
            for _ in range(self.cfg.target_resamples):
                pending = pending[~self.plan_valid[pending]]
                if not len(pending):
                    break
                self._plan(pending, None)
            # Keep resets batched to amortize launch cost of IK on the GPU.
            scale = 0.25 + 0.75 * self.residual_difficulty
            self.delay[ids] = scale * self.uniform(len(ids), (0.0, 0.7))
            self.arm_bias[ids] = scale * self.uniform(len(ids), (-0.024, 0.024), width=6)
            angle = self.uniform(len(ids), (-math.pi, math.pi))
            push = self.cfg.push_n * scale * self.uniform(len(ids), (0.0, 1.0))
            self.push[ids, :2] = push[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
            self.push_time[ids] = self.uniform(len(ids), (5.0, self.cfg.episode_seconds - 1.0))
        else:
            self.arm_bias[ids] = 0.0
            self.delay[ids] = 0.0
            self.push[ids] = 0.0
            self.push[ids, 1] = self.cfg.push_n
            self.push_time[ids] = 8.0
        if self.history is not None:
            self.history[ids] = self.features(self._read_state())[ids, None]

    def stroke_time(self):
        return self.time - self.transition * self.route.ne(0).any(-1)

    def reference(self):
        x, yaw, vx, wz = approach_reference(self.time - self.cfg.settle_seconds, self.route)
        # Start the work stroke only after completing a nonzero approach.
        offset, speed = drive_reference(self.stroke_time(), self.wheel_request, self.cfg)
        return x + offset * yaw.cos(), yaw, vx + speed, wz, offset * yaw.sin()

    def desired_longitudinal_position(self):
        return self.reference()[0]

    def motion_reference(self):
        elapsed = self.time - self.cfg.settle_seconds
        fraction = g.smooth(elapsed / self.transition)
        nominal = self.solver.home.lerp(self.plan, fraction[:, None])
        local = self.solver.pose(nominal)
        local[:, :3] += fraction[:, None] * self.target_error[:, :3] * self.plan_valid[:, None]
        correction = g.interpolate(
            local.new_tensor([1.0, 0.0, 0.0, 0.0]), self.endpoint_rotation, fraction * self.plan_valid
        )
        local[:, 3:] = g.multiply(correction, local[:, 3:])
        # Only planned approach motion carries the reference. When commanded
        # to drive back and forth, the tool stays at the fixed world target.
        x, yaw, _, _ = approach_reference(elapsed, self.route)
        target = work_pose(local, x, yaw)
        reached = (elapsed >= self.transition) & self.plan_valid
        # Feed forward the changing support/arm posture, keeping the desired
        # TCP in the original work frame. The QP still closes the pose error.
        phase = (self.stroke_time() - self.cfg.settle_seconds).clamp_min(0.0) * (2.0 * math.pi / self.cfg.mobile_period)
        weight = 0.5 * (1.0 - phase.cos()) * fraction
        nominal = nominal + weight[:, None] * (self.stroke_end - self.plan)
        return nominal, torch.where(reached[:, None], self.targets, target)

    def relative_yaw(self, state):
        return g.wrap(g.euler(state['root_quat'])[:, 2] - self.anchor_yaw)

    def estimated_work_position(self):
        return g.inverse_rotate(self.work_frame(), F.pad(self.estimated_xy, (0, 1)))

    def features(self, state, reference=None):
        core = super().features(state, reference)
        x, yaw, vx, wz, y_ref = self.reference()
        actual = self.estimated_work_position()
        heading = self.relative_yaw(state)
        remaining = self.targets[:, :3] - actual
        rotation = g.from_euler(heading * 0.0, heading * 0.0, -heading)
        goal = torch.cat((g.rotate(rotation, remaining), g.rotation6(g.multiply(rotation, self.targets[:, 3:]))), -1)
        signals = torch.stack(
            (
                5.0 * (x - actual[:, 0]),
                5.0 * (y_ref - actual[:, 1]),
                g.wrap(yaw - heading),
                5.0 * vx,
                3.0 * wz,
                self.turn_command,
                20.0 * self.wheel_request,
                ((self.time - self.cfg.settle_seconds) / self.transition).clamp(0.0, 1.0),
            ),
            -1,
        )
        return torch.cat((core, goal, self.route, signals), -1)

    def steering_footprint(self, state):
        _, yaw, _, _ = approach_reference(self.time - self.cfg.settle_seconds, self.route)
        error = g.wrap(yaw - self.relative_yaw(state))
        steer = (FOOTPRINT_GAIN * yaw + 0.65 * error) * yaw.ne(0)
        return self.support_workspace.turn_footprint(steer)

    def wheel_control(self, state, heading, moving):
        x, yaw, vx, wz, y_ref = self.reference()
        actual = self.estimated_work_position()
        turn_error = g.wrap(yaw - self.relative_yaw(state))
        along = (x - actual[:, 0]) * yaw.cos() + (y_ref - actual[:, 1]) * yaw.sin()
        v = vx + 2.2 * along + 0.04 * self.applied_residual[:, 8]
        # Hip motion provides lateral wheel travel. Differential wheel speeds
        # supply rolling motion with heading and gyro feedback.
        gyro = state['ang_vel_b'][:, 2]
        turn = torch.where(yaw.ne(0), 1.35 * wz + 3.0 * turn_error - 0.20 * gyro, 10.0 * turn_error - 0.35 * gyro)
        turn += 0.20 * self.applied_residual[:, 9]
        active = moving & ~self.collision_stop
        self.command_velocity = v.clamp(-0.24, 0.24) * active
        self.turn_command = turn.clamp(-0.90, 0.90) * active
        y = g.inverse_rotate(heading[:, None], state['wheel_center'] - state['root_pos'][:, None])[..., 1]
        return (self.command_velocity[:, None] - self.turn_command[:, None] * y) / (
            self.cfg.wheel_scale * self.wheel_radius
        )

    def score_transition(self, info, moving, terminated):
        self.turn_command.masked_fill_(self.collision_stop, 0.0)
        ended = terminated | info['collision_limited']
        info['hold'] = (self.time >= self.cfg.settle_seconds + self.transition + 0.4) & self.plan_valid
        _, yaw, _, _, y_ref = self.reference()
        info['yaw_error'] = g.wrap(info['base_yaw'] - yaw)
        info['lateral_error'] = info['base_y'] - y_ref
        # The two value functions learn separate returns, with the same
        # failure boundary. The actor receives both advantages.
        track = pose_tracking_reward(info['position'], info['orientation'], self.cfg.pose_reward)
        track -= 0.15 * (info['arm_contact'] > 1.0)
        drive = 1.0 - (0.5 * info['path_error'].abs() / 0.04).clamp_max(1.5)
        drive -= (0.4 * info['yaw_error'].abs() / 0.10).clamp_max(1.0)
        drive -= 0.3 * (info['lateral_error'].abs() / 0.04).clamp_max(1.0)
        drive -= 0.5 * (~info['support']) + 0.2 * (1.0 - info['stance']).clamp_min(0.0)
        drive -= 0.15 * (info['slip'].clamp_min(0.0).sqrt() / 0.10).clamp_max(1.0)
        effort = (
            0.035 * self.applied_residual.square() + 0.025 * (self.applied_residual - self.previous_action).square()
        )
        rewards = torch.stack((track - effort[:, :8].mean(1), drive - effort[:, 8:].mean(1)), -1)
        rewards = rewards * self.cfg.policy_dt - 2.0 * ended[:, None]
        return rewards, ended
