"""Shared Isaac and MuJoCo task for whole-body IK and PPO posture residuals."""

import json
import math
from dataclasses import dataclass

import torch

from wqac.sim import stance
from wqac.sim import torch_geometry as geometry
from wqac.sim.support_workspace import SupportWorkspace
from wqac.sim.workspace import arm_kinematics

from .solver import WholeBodySolver, pose_error


@dataclass(frozen=True)
class Settings:
    policy_dt: float = 0.02
    physics_dt: float = 0.00125
    episode_seconds: float = 12.0
    settle_seconds: float = 1.0
    transition_seconds: float = 5.0
    nominal_height: float = 0.50
    height_range: tuple = (0.40, 0.56)
    roll_limit: float = 0.40
    pitch_limit: float = 0.40
    leg_scale: float = 0.95
    wheel_scale: float = 12.0
    mobile_speed: float = 0.0
    mobile_period: float = 8.0
    push_n: float = 0.0
    assist: tuple = (True, True)
    self_collision_clearance_m: float = 0.010
    retry_plan: bool = True
    alternate_seed: bool = False
    w2_motion_limits: tuple | None = None
    arm_home: str = 'zero'
    target_resamples: int = 0
    mobile_fraction: float = 0.5
    randomize_drive: bool = False
    pose_reward: str = 'linear'

    def __post_init__(self):
        if self.arm_home not in ('asset', 'zero'):
            raise ValueError('Unknown arm home position')
        if self.pose_reward not in ('linear', 'priority'):
            raise ValueError('Unknown pose reward')
        if self.alternate_seed and not self.retry_plan:
            raise ValueError('An alternate arm seed requires planner retries')
        if self.target_resamples < 0 or not 0.0 <= self.mobile_fraction <= 1.0:
            raise ValueError('Invalid training target budget or mobile fraction')
        if not (abs(self.mobile_speed) <= 0.06 and math.isfinite(self.push_n)):
            raise ValueError('Require finite push force and |mobile_speed| <= 0.06 m/s (wheel control limit)')
        if not (math.isfinite(self.mobile_period) and self.mobile_period > 0.0):
            raise ValueError('The driving period must be finite and positive')
        if self.w2_motion_limits is not None:
            j2_max, j5_min, j5_max = self.w2_motion_limits
            if not (all(map(math.isfinite, self.w2_motion_limits)) and j2_max > 0 and j5_min < 0 < j5_max):
                raise ValueError('Invalid W2 motion limits for the folded arm')


def motion_limits():
    """Use the same W2 operating range for both simulators."""
    from wqac.sim.robot.robot_spec import load_w2_arm_spec

    robot = load_w2_arm_spec()
    path = robot.ASSET_DIR / 'config/operating_limits.json'
    values = json.loads(path.read_text())
    return (robot.TRAINING_PROFILE['arm_joint2_upper_rad'], float(values['arm_joint5_lower_rad']), float(values['arm_joint5_upper_rad']))


def drive_reference(time, speed, cfg):
    """Longitudinal position and velocity in the fixed work frame."""
    omega = 2.0 * math.pi / cfg.mobile_period
    phase = omega * (time - cfg.settle_seconds).clamp_min(0.0)
    return (speed / omega) * (1.0 - phase.cos()), speed * phase.sin()


def pose_tracking_reward(position, rotation, mode):
    """Isolate WQM reward prioritization (arXiv:2412.03012, eqs. 3–4).

    Match the baseline peak and first derivatives at zero error. Rotation
    uses the local SO(3) angle in radians. This is one component of RFM.
    """
    if mode == 'priority':
        position_score = torch.exp(-position / 0.15)
        return position_score * (1.0 + torch.exp(-rotation)) - 1.0
    return 1.0 - (position / 0.075).clamp_max(3.0) - 0.40 * (rotation / 0.4).clamp_max(3.0)


class ResidualTask:
    """Only the simulator adapter provides truth used for reward and replay."""

    history_size = 3

    def initialize_task(
        self, num_envs, config, device, limits, defaults, total_weight, wheel_signs, wheel_radius, default_tcp_quat
    ):
        self.num_envs, self.cfg = num_envs, config
        self.device = torch.device(device)
        if config.w2_motion_limits is not None:
            j2_max, j5_min, j5_max = config.w2_motion_limits
            limits = limits.clone()
            limits[17, 1].clamp_max_(j2_max)
            limits[20, 0].clamp_min_(j5_min)
            limits[20, 1].clamp_max_(j5_max)
        self.limits, self.defaults, self.total_weight = limits, defaults, total_weight
        if not ((defaults[16:22] >= limits[16:22, 0]) & (defaults[16:22] <= limits[16:22, 1])).all():
            raise ValueError('Arm reset position is outside the selected operating limits')
        self.signs, self.wheel_radius = self.tensor(wheel_signs), wheel_radius
        self.ids = torch.arange(num_envs, device=device)
        robot_spec = self.robot_spec
        self.kinematics = arm_kinematics(robot_spec)
        self.support_workspace = SupportWorkspace(
            device,
            config.leg_scale,
            self.leg_stiffness,
            self.leg_effort_limits,
            self.leg_speed_limits,
            robot=robot_spec,
        )
        self.arm_stiffness = torch.as_tensor(self.arm_stiffness, device=device, dtype=torch.float32)
        self.solver = WholeBodySolver(self, robot_spec)
        from .collision import CollisionGuard

        self.collision_guard = CollisionGuard(self, config.self_collision_clearance_m)
        enabled = self.tensor(config.assist)
        self.solver.lower[:2] *= enabled
        self.solver.upper[:2] *= enabled
        self.residual_scale = self.tensor([0.022, 0.022, 0.0, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10])
        self.commanded = self.solver.home.expand(num_envs, -1).clone()
        self.plan = self.commanded.clone()
        self.plan_valid = self.ids < 0
        self.collision_plan_blocked = self.plan_valid.clone()
        self.collision_stop = self.plan_valid.clone()
        self.safe_motor_history = self.zeros(num_envs, 10, 18)
        self.safe_motor_index = torch.zeros_like(self.ids)
        self.stop_motor_target = self.zeros(num_envs, 18)
        self.endpoint_rotation = self.tensor([1.0, 0.0, 0.0, 0.0]).expand(num_envs, -1).clone()
        self.anchor_true = self.zeros(num_envs, 3)
        self.anchor_yaw = self.zeros(num_envs)
        self.estimated_xy = self.zeros(num_envs, 2)
        self.arm_target = self.zeros(num_envs, 6)
        self.gripper_target = self.zeros(num_envs)
        self.time = self.zeros(num_envs)
        self.ticks = torch.zeros_like(self.ids)
        self.duration = self.zeros(num_envs)
        self.previous_action = self.zeros(num_envs, self.action_size)
        self.applied_residual = self.zeros(num_envs, self.action_size)
        self.integral = self.zeros(num_envs, 6)
        self.wheel_request = self.zeros(num_envs)
        self.command_velocity = self.zeros(num_envs)
        self.delay = self.zeros(num_envs)
        self.arm_bias = self.zeros(num_envs, 6)
        self.previous_pd = self.zeros(num_envs, 6)
        self.push = self.zeros(num_envs, 3)
        self.push_time = self.zeros(num_envs)
        self.last_leg_actions = self.zeros(num_envs, 12)
        self.base_body_id = self.robot.find_bodies(robot_spec.BASE_BODY)[0][0] if hasattr(self, 'robot') else None
        self.tool_body_id = (
            self.robot.find_bodies(robot_spec.END_EFFECTOR_BODY)[0][0] if hasattr(self, 'robot') else None
        )
        self.wrench_bodies = (
            torch.tensor([self.base_body_id], device=device, dtype=torch.int32)
            if self.base_body_id is not None
            else None
        )
        self.reset_physics(self.ids)
        state = self._read_state()
        self.anchor(state, self.ids)
        self.initial_stance = stance.spans(state['wheel_center']).mean(0)

    def reset_physics(self, ids):
        self._reset_physics(ids)
        self.commanded[ids] = self.solver.home
        self.arm_target[ids] = self.solver.home[3:]
        self.gripper_target[ids] = 0.04
        self.previous_pd[ids] = self.arm_target[ids]
        self.estimated_xy[ids] = 0.0
        self.previous_action[ids] = 0.0
        self.applied_residual[ids] = 0.0
        self.integral[ids] = 0.0
        self.time[ids] = 0.0
        self.ticks[ids] = 0
        self.wheel_request[ids] = 0.0
        self.command_velocity[ids] = 0.0
        self.last_leg_actions[ids] = 0.0
        self.collision_stop[ids] = False
        self.safe_motor_index[ids] = 0
        standby = torch.cat((self.defaults[:12], self.defaults[16:22]))
        self.safe_motor_history[ids] = standby
        self.stop_motor_target[ids] = standby

    def anchor(self, state, ids):
        self.anchor_true[ids, :2] = state['root_pos'][ids, :2]
        self.anchor_yaw[ids] = geometry.euler(state['root_quat'][ids])[:, 2]
        self.estimated_xy[ids] = 0.0

    def randomize_dynamics(self):
        """Set a fixed load and friction per PhysX environment at startup."""
        view = self.robot.root_physx_view
        ids = self.ids.cpu()
        masses = view.get_masses().clone()
        nominal_mass = masses[:, self.tool_body_id].clone()
        masses[:, self.tool_body_id] += 0.35 * torch.rand(len(ids))
        view.set_masses(masses, ids)
        inertias = view.get_inertias().clone()
        inertias[:, self.tool_body_id] *= (masses[:, self.tool_body_id] / nominal_mass.clamp_min(0.01))[:, None]
        view.set_inertias(inertias, ids)
        self.body_masses = masses.to(self.device)
        self.total_weight = self.body_masses.sum(-1) * 9.81
        materials = view.get_material_properties().clone()
        buckets = torch.linspace(0.75, 1.20, 16)
        scales = buckets[torch.randint(len(buckets), (len(ids),))]
        materials[:, :, :2] *= scales[:, None, None]
        view.set_material_properties(materials, ids)

    def geometry_state(self, state):
        rpy = geometry.euler(state['root_quat'])
        heading = geometry.from_euler(self.time * 0.0, self.time * 0.0, rpy[:, 2])
        q = torch.cat((rpy[:, :2], state['kinematic_height'][:, None], state['q'][:, 16:22]), dim=1)
        return heading, q, self.solver.pose(q)

    def work_frame(self):
        return geometry.from_euler(self.time * 0.0, self.time * 0.0, self.anchor_yaw)

    def features(self, state, reference=None):
        heading, q, tcp = self.geometry_state(state)
        nominal, target = self.motion_reference() if reference is None else reference
        task_rot = self.work_frame()
        goal_pos = geometry.rotate(task_rot, target[:, :3]) - torch.nn.functional.pad(self.estimated_xy, (0, 1))
        goal = torch.cat(
            (
                geometry.inverse_rotate(heading, goal_pos),
                geometry.multiply(geometry.conjugate(heading), geometry.multiply(task_rot, target[:, 3:])),
            ),
            dim=-1,
        )
        error = pose_error(goal, tcp)
        return torch.cat(
            (
                q,
                nominal - q,
                state['q'][:, :12] - self.defaults[:12],
                0.1 * state['dq'][:, :22],
                state['ang_vel_b'],
                5.0 * self.estimated_xy,
                5.0 * error[:, :3],
                error[:, 3:],
                10.0 * self.command_velocity[:, None],
                self.previous_action,
            ),
            dim=-1,
        )

    def guard_commands(self, state, posture, previous, legs, wheels, moving):
        """Latch the stop before the predicted swept volumes overlap."""
        motor_targets = torch.cat((self.defaults[:12] + self.cfg.leg_scale * legs, self.arm_target), dim=1)
        ids = (moving & ~self.collision_stop).nonzero().flatten()
        if len(ids):
            current = state['q'][ids]
            target = current.clone()
            target[:, :12] = motor_targets[ids, :12]
            target[:, 16:22] = motor_targets[ids, 12:]
            blocked = self.collision_guard.commands(
                posture[ids, :3], current, state['dq'][ids], self.commanded[ids, :3], target
            )
            affected = ids[blocked]
            self.stop_motor_target[affected] = self.safe_motor_history[affected, self.safe_motor_index[affected]]
            self.collision_stop[affected] = True

        # Hold gravity-compensated, previously checked motor targets. Holding
        # the encoder angles alone removes gravity preload on the folded arm.
        safe = ~self.collision_stop
        self.safe_motor_history[self.ids[safe], self.safe_motor_index[safe]] = motor_targets[safe]
        self.safe_motor_index = (self.safe_motor_index + safe.long()) % self.safe_motor_history.shape[1]
        brakes = (self.stop_motor_target[:, :12] - self.defaults[:12]) / self.cfg.leg_scale
        legs = torch.where(safe[:, None], legs, brakes)
        self.arm_target = torch.where(safe[:, None], self.arm_target, self.stop_motor_target[:, 12:])
        self.commanded = torch.where(safe[:, None], self.commanded, previous)
        self.integral *= safe[:, None]
        self.applied_residual *= safe[:, None]
        self.command_velocity *= safe
        return legs, wheels * safe[:, None], self.collision_stop.clone()

    @torch.no_grad()
    def step(self, action):
        state = self._read_state()
        moving = (self.time >= self.cfg.settle_seconds) & self.plan_valid
        heading, q, measured = self.geometry_state(state)
        task_rot = self.work_frame()
        nominal, target = self.motion_reference()
        target_world_q = geometry.multiply(task_rot, target[:, 3:])
        target_world_p = geometry.rotate(task_rot, target[:, :3])
        target_relative = torch.cat(
            (
                geometry.inverse_rotate(heading, target_world_p - torch.nn.functional.pad(self.estimated_xy, (0, 1))),
                geometry.multiply(geometry.conjugate(heading), target_world_q),
            ),
            dim=-1,
        )
        target_relative = torch.where(moving[:, None], target_relative, measured)
        self.applied_residual = action.clamp(-1.0, 1.0) * (moving & ~self.collision_stop)[:, None]
        residual = (
            torch.cat(
                (self.applied_residual[:, :2], self.zeros(self.num_envs, 1), self.applied_residual[:, 2:8]), dim=-1
            )
            * self.residual_scale
        )
        error_sensor = pose_error(target_relative, measured)
        integral_cap = self.tensor([0.018, 0.018, 0.018, 0.07, 0.07, 0.07])
        self.integral = (self.integral + self.cfg.policy_dt * 0.8 * error_sensor).clamp(-integral_cap, integral_cap)
        self.integral *= moving[:, None]
        feedback = (0.12 * error_sensor + self.integral).clamp(-integral_cap, integral_cap)
        previous_command = self.commanded
        self.commanded, metrics, limited = self.solver.step(
            previous_command,
            nominal,
            target_relative,
            q,
            residual,
            feedback,
            self.cfg.policy_dt,
            self.steering_footprint(state),
        )
        valid, legs, margin, effort, clearance, torque = metrics
        arm_request = self.commanded[:, 3:] + (torque / self.arm_stiffness.clamp_min(1.0)).clamp(-0.20, 0.20)
        arm_request += self.arm_bias * moving[:, None]
        arm_request = arm_request.clamp(self.limits[16:22, 0], self.limits[16:22, 1])
        self.arm_target = torch.lerp(arm_request, self.previous_pd, self.delay[:, None])
        wheels = self.wheel_control(state, heading, moving)
        leg_actions = (legs - self.defaults[:12]) / self.cfg.leg_scale
        leg_actions = torch.where(valid[:, None], leg_actions, self.last_leg_actions)
        leg_actions, wheels, collision_limited = self.guard_commands(
            state, q, previous_command, leg_actions, wheels, moving
        )
        self.previous_pd.copy_(self.arm_target)
        self.last_leg_actions = leg_actions
        self._disturb()
        self._advance(torch.cat((leg_actions, wheels.clamp(-1.0, 1.0)), dim=-1))
        self.ticks += 1
        self.time = self.ticks * self.cfg.policy_dt
        state = self._read_state()
        local_velocity = self.support_workspace.contact_body_velocity(
            state['q'], state['dq'], state['root_quat'], state['ang_vel_b']
        )
        velocity = geometry.rotate(state['root_quat'], local_velocity)
        self.estimated_xy += self.cfg.policy_dt * velocity[:, :2]
        settling = self.time <= self.cfg.settle_seconds
        self.anchor_true[settling, :2] = state['root_pos'][settling, :2]
        self.estimated_xy[settling] = 0.0
        # Score all objectives at the end of the same physical control step.
        next_reference = self.motion_reference()
        goal = next_reference[1]
        frame_pos = self.anchor_true + geometry.rotate(task_rot, goal[:, :3])
        target_world_q = geometry.multiply(task_rot, goal[:, 3:])
        measured_pose = torch.cat((state['tcp_pos'], state['tcp_quat']), dim=-1)
        error = pose_error(torch.cat((frame_pos, target_world_q), dim=-1), measured_pose)
        p, r = error[:, :3].norm(dim=-1), error[:, 3:].norm(dim=-1)
        contact = state['force'] > torch.maximum(self.total_weight[:, None] * 0.015, self.time.new_tensor(1.0))
        support = contact.all(dim=-1)
        rpy = geometry.euler(state['root_quat'])
        level = rpy[:, :2]
        heading = geometry.from_euler(self.time * 0.0, self.time * 0.0, rpy[:, 2])
        displacement = geometry.inverse_rotate(task_rot, state['root_pos'] - self.anchor_true)
        desired_x = self.desired_longitudinal_position()
        path_error = displacement[:, 0] - desired_x
        wheel_in_body_heading = geometry.inverse_rotate(
            heading[:, None], state['wheel_center'] - state['root_pos'][:, None]
        )
        span = stance.spans(wheel_in_body_heading)
        stance_ratio = (span / self.initial_stance.clamp_min(0.05)).amin(-1)
        fall = (state['root_pos'][:, 2] < 0.28) | (level.norm(dim=-1) > 0.62)
        finite = torch.isfinite(
            torch.cat(
                (
                    state['q'],
                    state['dq'],
                    state['root_pos'],
                    state['root_quat'],
                    state['ang_vel_b'],
                    state['force'],
                    state['arm_collision'][:, None],
                    error,
                    self.estimated_xy,
                ),
                dim=1,
            )
        ).all(dim=1)
        terminated = fall | (state['arm_collision'] > 20.0) | ~finite
        timeout = self.time >= self.duration
        info = dict(
            position=p,
            orientation=r,
            support=support,
            stance=stance_ratio,
            margin=margin,
            clearance=clearance,
            effort=effort,
            arm_contact=state['arm_collision'].clone(),
            limited=limited,
            collision_limited=collision_limited,
            valid=valid,
            base_x=displacement[:, 0],
            base_y=displacement[:, 1],
            desired_x=desired_x,
            base_yaw=geometry.wrap(rpy[:, 2] - self.anchor_yaw),
            path_error=path_error,
            slip=state['slip'],
            finite=finite,
            attitude=level,
            nominal_attitude=nominal[:, :2],
            command=self.commanded.clone(),
        )

        reward, terminated = self.score_transition(info, moving, terminated)
        self.previous_action.copy_(self.applied_residual)
        self.history = torch.cat((self.history[:, 1:], self.features(state, next_reference)[:, None]), dim=1)
        channels = reward.view(self.num_envs, -1)
        finite &= torch.isfinite(self.history[:, -1]).all(dim=-1) & torch.isfinite(channels).all(dim=-1)
        terminated |= ~finite
        channels.masked_fill_(~finite[:, None], -2.0)
        self.history.masked_fill_(~finite[:, None, None], 0.0)
        return self.observation(), reward, terminated, timeout, info

    def _disturb(self):
        if not self.cfg.push_n:
            return
        force = self.push * ((self.time >= self.push_time) & (self.time < self.push_time + 0.25))[:, None]
        if self.base_body_id is not None:
            self.robot.permanent_wrench_composer.set_forces_and_torques(
                forces=force[:, None], body_ids=self.wrench_bodies, is_global=True
            )
        else:
            for data, value in zip(self.datas, force.tolist(), strict=True):
                data.xfrc_applied[self.base, :3] = value

    def observation(self):
        return self.history.flatten(1)
