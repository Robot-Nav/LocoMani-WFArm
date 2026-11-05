"""Independent MuJoCo reference backend. Nothing here runs merely on import.

Uses the existing robot/physics builder read-only. No legacy policy, task
configuration, task registry, or deployment manifest is modified or loaded.
This backend is a new, unvalidated flat-ground task, not an Isaac reproduction.
"""
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np

from .config import (ROOT, BODY_LAYOUT, COORD_LAYOUT, BODY_FRAME, COORD_FRAME,
                     BODY_OBS, COORD_OBS, CRITIC_OBS, HISTORY)
from . import geometry as g


def load_robot_builder():
    path = ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot/build_model.py'
    spec = importlib.util.spec_from_file_location('_duet_readonly_robot_builder', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack(layout, values):
    arrays = []
    for name, width in layout:
        value = np.asarray(values[name], dtype=np.float32).reshape(-1)
        if len(value) != width:
            raise ValueError(f'{name}: expected {width} channels, got {len(value)}')
        arrays.append(value)
    result = np.concatenate(arrays)
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite observation')
    return result


class Environment:
    def __init__(self, model, robot, config, seed):
        self.model, self.robot, self.cfg = model, robot, config
        self.rng = np.random.default_rng(seed)
        self.data = mujoco.MjData(model)
        joints = np.array([model.joint(n).id for n in robot.ALL_JOINTS])
        self.qadr = model.jnt_qposadr[joints]
        self.vadr = model.jnt_dofadr[joints]
        self.actuators = np.array([model.actuator(n).id for n in robot.ALL_JOINTS])
        self.limits = model.jnt_range[joints].copy()
        self.defaults = np.array([robot.DEFAULT_JOINT_POS[n] for n in robot.ALL_JOINTS])
        self.defaults[16:22] = 0.
        self.base = model.body(robot.BASE_BODY).id
        self.reference = model.body(robot.ARM_BASE_BODY).id
        self.tcp = model.site('tcp').id
        self.wheels = [model.body(n).id for n in robot.WHEEL_BODIES]
        self.tires = [model.geom(f'{n}_collision_0').id for n in robot.WHEEL_BODIES]
        self.ground = model.geom('ground').id
        self.signs = np.asarray(robot.WHEEL_FORWARD_SIGNS)
        self.total_weight = model.body_mass.sum()*9.81
        self.substeps = round(config.policy_dt/config.physics_dt)
        self.body_history = np.zeros((HISTORY, BODY_FRAME), dtype=np.float32)
        self.coord_history = np.zeros((HISTORY, COORD_FRAME), dtype=np.float32)
        bank = json.loads(Path(config.workspace_file).read_text())
        self.near_poses = np.asarray(bank['goal_poses'], dtype=float)
        # Smaller-radius entries are only a near-target sampling prior. Actual
        # reachability and collision-free tracking must be qualified later.
        self.near_indices = np.flatnonzero(np.linalg.norm(self.near_poses[:, :2], axis=-1) < .5)
        if not len(self.near_indices):
            raise ValueError('Workspace bank contains no near-target proposals')
        self.reset()

    def tcp_pose(self):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.tcp])
        return self.data.site_xpos[self.tcp].copy(), quat

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.defaults
        self.data.qvel[:] = 0.
        self.arm_target = np.zeros(6)
        self.gripper_target = .04
        self.gripper_goal = .04
        self.last_body = np.zeros(16)
        self.last_coord = np.zeros(13)
        self.command = np.array([0., 0., 0., 0., 0., self.cfg.nominal_height])
        self.local_velocity_command = np.zeros(3)
        self.time = 0.
        self.active = False
        self.mobile = self.cfg.stage == 'cooperative' and self.rng.random() < self.cfg.mobile_probability
        self.active_started = 0.
        self.arrival_elapsed = 0.
        self.next_command = 0.
        self.next_goal = float('inf')
        self.goal_kind = 'transport'
        self.force = np.zeros(4)
        self.slip = 0.
        self.arm_collision = 0.
        self.success_elapsed = 0.
        self.previous_error = 0.
        self.last_info = {}
        self._apply(np.zeros(16))
        mujoco.mj_forward(self.model, self.data)
        self.estimated_xy = np.zeros(2)
        self.estimated_height = self._kinematic_height()
        self.estimated_velocity = np.zeros(3)
        self.anchor_true = self.data.qpos[:3].copy()
        self.anchor_est = np.r_[self.estimated_xy, self.estimated_height]
        self.anchor_yaw = 0.
        self.anchor_rotation = np.eye(3)
        self.work_xy = np.array([self.rng.uniform(*self.cfg.work_distance), 0.])
        self.mount_position = self.data.xpos[self.reference]-self.data.qpos[:3]
        self.mount_quat = self.data.xquat[self.reference].copy()
        pos, quat = self.tcp_pose()
        self.goal_local = pos-self.anchor_true
        self.goal_old = self.goal_local.copy()
        self.goal_quat = quat.copy()
        self.goal_old_quat = quat.copy()
        self.goal_started = 0.
        self._refresh_history(fill=True)
        return self.observations()

    def _kinematic_height(self):
        # On a plane, wheel-centre FK plus measured orientation estimates body
        # height. Subtracting the root translation cancels simulator position;
        # this is not a ground-truth-height actor input. Airborne wheels and
        # slip can make this estimate inaccurate, which needs later evaluation.
        heights = []
        for geom in self.tires:
            axis_z = self.data.geom_xmat[geom].reshape(3, 3)[2, 2]
            radius, half_width = self.model.geom_size[geom, :2]
            extent = radius*np.sqrt(max(0., 1-axis_z*axis_z))+half_width*abs(axis_z)
            relative_z = self.data.geom_xpos[geom, 2]-self.data.qpos[2]
            heights.append(extent-relative_z)
        return float(np.median(heights))

    def _odometry(self):
        wheel_speed = self.data.qvel[self.vadr[12:16]]
        vx = float(np.mean(wheel_speed*self.signs)*self.robot.WHEEL_RADIUS)
        rotation = g.matrix(self.data.qpos[3:7])
        self.estimated_xy += (rotation@np.array([vx, 0., 0.]))[:2]*self.cfg.policy_dt
        height = self._kinematic_height()
        vz = (height-self.estimated_height)/self.cfg.policy_dt
        self.estimated_height = height
        self.estimated_velocity[:] = [vx, 0., vz]

    def _sample_goal(self):
        r = self.rng.random()
        if r < self.cfg.near_probability:
            pose = self.near_poses[self.rng.choice(self.near_indices)]
            self.goal_local = self.mount_position+g.matrix(self.mount_quat)@pose[:3]
            self.goal_quat = g.multiply(self.mount_quat, pose[3:])
            self.goal_kind = 'near'
        else:
            kind = self.rng.choice(['high', 'low', 'side'])
            point = np.array([self.rng.uniform(*self.cfg.hard_x), self.rng.uniform(-.2, .2), .2])
            if kind == 'high':
                point[0] = self.rng.uniform(.25, .55)
                point[2] = self.rng.uniform(*self.cfg.high_z)
            elif kind == 'low':
                point[0] = self.rng.uniform(.25, .65)
                point[2] = self.rng.uniform(*self.cfg.low_z)
            else:
                point[0] = self.rng.uniform(.25, .50)
                point[1] = self.rng.choice([-1., 1.])*self.rng.uniform(*self.cfg.side_y)
                point[2] = self.rng.uniform(0., .5)
            self.goal_local = point
            self.goal_quat = g.multiply(self.mount_quat, g.multiply(
                g.from_euler(*self.rng.uniform(-.2, .2, 3)), np.asarray(self.robot.DEFAULT_TCP_QUAT)))
            self.goal_kind = kind
        self.goal_started = self.time
        self.next_goal = self.time+self.cfg.goal_period
        self.gripper_goal = float(self.rng.uniform(.015, .075))

    def _goal(self, estimated=False):
        if not self.active:
            return self.tcp_pose()
        weight = g.smooth((self.time-self.goal_started)/self.cfg.goal_transition)
        local = self.goal_old*(1-weight)+self.goal_local*weight
        quat = g.interpolate(self.goal_old_quat, self.goal_quat, weight)
        anchor = self.anchor_est if estimated else self.anchor_true
        return anchor+self._path_offset()+self.anchor_rotation@local, g.multiply(g.from_euler(0., 0., self.anchor_yaw), quat)

    def _path_offset(self):
        """Nominal task path, independent of measured or simulated base motion.

        In mobile mode the EE follows a commanded world trajectory while the
        base travels forward/back. The task does not move with actual body
        pitch, roll, tracking errors or micro-repositioning.
        """
        if not self.mobile or not self.active:
            return np.zeros(3)
        omega = 2*np.pi/self.cfg.mobile_period
        elapsed = max(0., self.time-self.active_started)
        distance = self.cfg.mobile_speed/omega*(1-np.cos(omega*elapsed))
        return self.anchor_rotation@np.array([distance, 0., 0.])

    def _drift(self, estimated=False):
        if not self.active:
            return np.zeros(3)
        position = np.r_[self.estimated_xy, self.estimated_height] if estimated else self.data.qpos[:3]
        anchor = self.anchor_est if estimated else self.anchor_true
        return position-anchor-self._path_offset()

    def _navigation_velocity(self):
        if not self.mobile:
            return np.zeros(3)
        elapsed = max(0., self.time-self.active_started)
        speed = self.cfg.mobile_speed*np.sin(2*np.pi*elapsed/self.cfg.mobile_period)
        world_velocity = self.anchor_rotation@np.array([speed, 0., 0.])
        heading = float(g.euler(self.data.qpos[3:7])[2])
        heading_error = g.wrap(self.anchor_yaw-heading)
        forward = np.dot(world_velocity, g.matrix(g.from_euler(0., 0., heading))[:, 0])
        return np.array([forward, 0., np.clip(1.5*heading_error, -.2, .2)])

    def _goal_velocity_world(self):
        if not self.active:
            return np.zeros(3)
        elapsed = max(0., self.time-self.active_started)
        speed = self.cfg.mobile_speed*np.sin(2*np.pi*elapsed/self.cfg.mobile_period) if self.mobile else 0.
        fraction = np.clip((self.time-self.goal_started)/self.cfg.goal_transition, 0., 1.)
        local_rate = (self.goal_local-self.goal_old)*6*fraction*(1-fraction)/self.cfg.goal_transition
        return self.anchor_rotation@(local_rate+np.array([speed, 0., 0.]))

    def _arrive(self):
        self.active = True
        self.active_started = self.time
        self.anchor_true = self.data.qpos[:3].copy()
        self.anchor_est = np.r_[self.estimated_xy, self.estimated_height]
        self.anchor_yaw = float(g.euler(self.data.qpos[3:7])[2])
        self.anchor_rotation = g.matrix(g.from_euler(0., 0., self.anchor_yaw))
        pos, quat = self.tcp_pose()
        self.goal_old = self.anchor_rotation.T@(pos-self.anchor_true)
        self.goal_old_quat = g.multiply(g.from_euler(0., 0., -self.anchor_yaw), quat)
        self._sample_goal()

    def _command_target(self, guidance):
        cfg = self.cfg
        if cfg.stage == 'locomotion':
            if self.time >= self.next_command:
                self.next_command = self.time+cfg.command_period
                self.stage_command = np.array([
                    self.rng.uniform(-cfg.locomotion_vx, cfg.locomotion_vx), 0.,
                    self.rng.uniform(-cfg.locomotion_yaw, cfg.locomotion_yaw),
                    self.rng.uniform(-cfg.roll_limit, cfg.roll_limit),
                    self.rng.uniform(-cfg.pitch_limit, cfg.pitch_limit),
                    self.rng.uniform(*cfg.height_range)])
                if self.rng.random() < .3:
                    self.stage_command[:3] = 0.
            return self.stage_command.copy()
        if not self.active:
            if self.mobile:
                if self.time >= cfg.mobile_settle_seconds:
                    self._arrive()
                return np.array([0., 0., 0., 0., 0., cfg.nominal_height])
            # An external navigation-command source for the arrival phase;
            # it never sets joint targets or chooses manipulation guidance.
            delta = self.work_xy-self.estimated_xy
            heading = float(g.euler(self.data.qpos[3:7])[2])
            angle = g.wrap(np.arctan2(delta[1], delta[0])-heading)
            vx = min(.35, 1.2*np.linalg.norm(delta))*max(0., np.cos(angle))
            if np.linalg.norm(delta) < cfg.arrival_distance:
                vx = 0.
                if abs(self.estimated_velocity[0]) < cfg.arrival_speed:
                    self.arrival_elapsed += cfg.policy_dt
                else:
                    self.arrival_elapsed = 0.
                if self.arrival_elapsed >= cfg.arrival_hold:
                    self._arrive()
                    return np.array([0., 0., 0., 0., 0., cfg.nominal_height])
            else:
                self.arrival_elapsed = 0.
            return np.array([vx, 0., np.clip(1.5*angle, -.3, .3), 0., 0., cfg.nominal_height])
        desired = np.r_[guidance[3:]*np.array(cfg.micro_velocity),
                        guidance[:2]*np.array([cfg.roll_limit, cfg.pitch_limit]),
                        cfg.nominal_height+guidance[2]*(cfg.height_range[1]-cfg.height_range[0])/2]
        drift = self._drift(estimated=True)[:2]
        heading = float(g.euler(self.data.qpos[3:7])[2])
        yaw_rotation = g.matrix(g.from_euler(0., 0., heading))[:2, :2]
        world_velocity = yaw_rotation@desired[:2]
        distance = np.linalg.norm(drift)
        if distance >= cfg.micro_position_radius and np.dot(drift, world_velocity) > 0:
            world_velocity -= drift*np.dot(drift, world_velocity)/max(distance**2, 1e-9)
            desired[:2] = yaw_rotation.T@world_velocity
        yaw_drift = g.wrap(heading-self.anchor_yaw)
        if abs(yaw_drift) >= cfg.micro_yaw_radius and yaw_drift*desired[2] > 0:
            desired[2] = 0.
        # Navigation and manipulation stay active together. The coordinator
        # adjusts posture/height and adds only bounded local velocity changes.
        self.local_velocity_command = desired[:3].copy()
        desired[:3] += self._navigation_velocity()
        return desired

    def prepare_body(self, coord_action):
        """Called exactly once per control step after coordinator inference."""
        self.prepared_active = self.active
        self.pending_coord = np.clip(np.asarray(coord_action, dtype=float), -1., 1.)
        if self.pending_coord.shape != (13,) or not np.isfinite(self.pending_coord).all():
            raise ValueError('Coordinator must output 13 finite normalized actions')
        target = self._command_target(self.pending_coord[7:])
        rates = np.r_[self.cfg.velocity_slew, self.cfg.roll_pitch_rate,
                      self.cfg.roll_pitch_rate, self.cfg.height_rate]
        self.command += np.clip(target-self.command, -rates*self.cfg.policy_dt, rates*self.cfg.policy_dt)
        self.command[5] = np.clip(self.command[5], *self.cfg.height_range)
        # Replace only this frame's command. Do not shift observation history
        # twice or reapply slew limiting when PPO reuses stored observations.
        self.body_history[-1, -6:] = self.command
        return self.body_history.reshape(-1).copy(), self.observations()['critic']

    def _apply(self, body_action):
        target = self.defaults.copy()
        target[:12] = np.clip(self.defaults[:12]+self.cfg.leg_scale*body_action[:12],
                              self.limits[:12, 0], self.limits[:12, 1])
        target[12:16] = self.cfg.wheel_scale*self.signs*body_action[12:]
        target[16:22] = self.arm_target
        target[22:] = np.array([1., -1.])*self.gripper_target/2
        self.data.ctrl[self.actuators] = target

    def _contacts(self):
        force = np.zeros(4)
        slips = []
        collision = 0.
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if self.ground in (geom1, geom2):
                other = geom2 if geom1 == self.ground else geom1
                body = int(self.model.geom_bodyid[other])
                if body in self.wheels:
                    wheel = self.wheels.index(body)
                    world_force = contact.frame.reshape(3, 3).T@wrench[:3]
                    force[wheel] += abs(world_force[2])
                    jp = np.zeros((3, self.model.nv)); jr = np.zeros_like(jp)
                    mujoco.mj_jac(self.model, self.data, jp, jr, contact.pos, body)
                    slips.append(float(np.linalg.norm((jp@self.data.qvel)[:2])**2))
            names = [self.model.body(int(self.model.geom_bodyid[n])).name for n in (geom1, geom2)]
            if any(n.startswith('piper_') for n in names):
                collision = max(collision, abs(wrench[0]))
        return force, float(np.mean(slips)) if slips else 0., collision

    def _refresh_history(self, fill=False):
        rotation = g.matrix(self.data.qpos[3:7])
        q = self.data.qpos[self.qadr]
        dq = self.data.qvel[self.vadr]
        common = dict(gyro=self.data.qvel[3:6]*.25, gravity=rotation.T@np.array([0., 0., -1.]),
                      leg_position=q[:12]-self.defaults[:12], body_joint_velocity=dq[:16]*.05,
                      last_body_action=self.last_body, odometry_velocity=self.estimated_velocity,
                      arm_position=q[16:22], arm_velocity=dq[16:22]*.05,
                      estimated_height=[self.estimated_height], command=self.command)
        body_frame = pack(BODY_LAYOUT, common)
        pos, quat = self.tcp_pose()
        body_quat = self.data.qpos[3:7]
        tcp_local = rotation.T@(pos-self.data.qpos[:3])
        tcp_q = g.multiply(g.conjugate(body_quat), quat)
        goal_pos, goal_q = self._goal(estimated=True)
        estimated_root = np.r_[self.estimated_xy, self.estimated_height]
        if self.active:
            goal_local = rotation.T@(goal_pos-estimated_root)
        else:
            goal_local = tcp_local.copy()
        goal_local_q = g.multiply(g.conjugate(body_quat), goal_q)
        ranges = np.maximum(self.limits[16:22, 1]-self.limits[16:22, 0], 1e-6)
        margin = np.minimum(q[16:22]-self.limits[16:22, 0], self.limits[16:22, 1]-q[16:22])/ranges
        drift = self._drift(estimated=True)
        coord = dict(common, arm_margin=margin, tcp_body=np.r_[tcp_local, g.rotation6(tcp_q)],
                     goal_body=np.r_[goal_local, g.rotation6(goal_local_q)],
                     position_error=goal_local-tcp_local,
                     rotation_error=g.rotation_error(goal_local_q, tcp_q), estimated_work_drift=drift,
                     navigation_command=self._navigation_velocity(),
                     goal_velocity_body=rotation.T@self._goal_velocity_world(),
                     manipulation_phase=[float(self.active)], last_coord_action=self.last_coord,
                     gripper_goal=[getattr(self, 'gripper_goal', .04)])
        coord_frame = pack(COORD_LAYOUT, coord)
        if fill:
            self.body_history[:] = body_frame
            self.coord_history[:] = coord_frame
        else:
            self.body_history[:-1] = self.body_history[1:].copy()
            self.coord_history[:-1] = self.coord_history[1:].copy()
            self.body_history[-1] = body_frame
            self.coord_history[-1] = coord_frame

    def observations(self):
        pos, quat = self.tcp_pose()
        goal, goal_quat = self._goal()
        true_velocity = g.matrix(self.data.qpos[3:7]).T@self.data.qvel[:3]
        drift = self._drift()
        privileged = np.r_[true_velocity, self.data.qpos[2], self.force/max(self.total_weight/4, 1.),
                           drift, goal-pos, g.rotation_error(goal_quat, quat),
                           self.data.qfrc_actuator[self.vadr]*.01]
        body, coord = self.body_history.reshape(-1), self.coord_history.reshape(-1)
        critic = np.r_[body, coord, privileged].astype(np.float32)
        if body.size != BODY_OBS or coord.size != COORD_OBS or critic.size != CRITIC_OBS:
            raise ValueError('New task observation contract mismatch')
        return dict(body=body.copy(), coordinator=coord.copy(), critic=critic)

    def step(self, body_action):
        body_action = np.clip(np.asarray(body_action, dtype=float), -1., 1.)
        if body_action.shape != (16,) or not np.isfinite(body_action).all():
            raise ValueError('Body policy must output 16 finite actions')
        old_body, old_coord = self.last_body.copy(), self.last_coord.copy()
        if self.cfg.stage == 'cooperative' and self.prepared_active:
            self.arm_target = np.clip(self.arm_target+self.pending_coord[:6]*self.cfg.arm_rate*self.cfg.policy_dt,
                                      self.limits[16:22, 0], self.limits[16:22, 1])
            self.gripper_target = float(np.clip(self.gripper_target+self.pending_coord[6]*self.cfg.gripper_rate*self.cfg.policy_dt,
                                                *self.cfg.gripper_range))
        self._apply(body_action)
        forces, slips, collisions = [], [], []
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            force, slip, collision = self._contacts()
            forces.append(force); slips.append(slip); collisions.append(collision)
        mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError('Non-finite simulation state; stop rather than silently discard it')
        self.force = np.mean(forces, axis=0)
        self.slip = float(np.mean(slips)); self.arm_collision = max(collisions)
        self.time += self.cfg.policy_dt
        self._odometry()
        reward, info = self._reward(body_action, old_body, self.pending_coord-old_coord)
        self.last_body = body_action.copy(); self.last_coord = self.pending_coord.copy()
        self._refresh_history()
        observation = self.observations()
        roll, pitch, _ = g.euler(self.data.qpos[3:7])
        tilt = np.arccos(np.clip(g.matrix(self.data.qpos[3:7])[2, 2], -1., 1.))
        numerical_warning = any(self.data.warning[i].number for i in (
            mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC))
        drift = np.linalg.norm(self._drift()[:2])
        terminated = bool(tilt > self.cfg.max_tilt or self.data.qpos[2] < self.cfg.min_base_height
                          or self.arm_collision > 20. or drift > self.cfg.micro_position_radius+.10
                          or numerical_warning)
        truncated = bool(self.time >= self.cfg.episode_seconds)
        info.update(roll_rad=float(roll), pitch_rad=float(pitch), height_m=float(self.data.qpos[2]),
                    drift_m=float(drift), phase='manipulation' if self.active else 'transport',
                    goal_kind=self.goal_kind, active_mask=float(self.prepared_active),
                    operation_mode='mobile' if self.mobile else 'stationary_after_arrival',
                    navigation_command=self._navigation_velocity().tolist(),
                    command=self.command.tolist(), termination=terminated, timeout=truncated,
                    numerical_warning=bool(numerical_warning))
        self.last_info = info
        # Resample after constructing the transition's reward and bootstrap
        # state, so an old action is never scored against a newly drawn goal.
        if self.active and self.time >= self.next_goal:
            self.goal_old = self.goal_local.copy(); self.goal_old_quat = self.goal_quat.copy()
            self._sample_goal()
            self.previous_error = 0.
            # weight is zero at the start of a new transition, hence the
            # physical target remains continuous and this observation is valid.
        return observation, reward, terminated, truncated, info

    def _reward(self, action, old_action, coord_delta):
        cfg = self.cfg
        rotation = g.matrix(self.data.qpos[3:7])
        velocity = rotation.T@self.data.qvel[:3]
        rpy = g.euler(self.data.qpos[3:7])
        linear_error = float(np.linalg.norm(velocity[:2]-self.command[:2]))
        yaw_error = float(abs(self.data.qvel[5]-self.command[2]))
        angle_error = float(np.linalg.norm(rpy[:2]-self.command[3:5]))
        height_error = float(abs(self.data.qpos[2]-self.command[5]))
        support = min(1., self.force.sum()/max(self.total_weight*cfg.min_support_fraction, 1.))
        smoothness = float(np.mean((action-old_action)**2))
        power = self.data.qfrc_actuator[self.vadr]*self.data.qvel[self.vadr]
        energy = float(np.mean(np.minimum(power**2, 1e6)))
        common = .5*support-2.*min(self.slip, 2.)-.00004*energy-.1*smoothness
        locomotion = (2.*np.exp(-(linear_error/.2)**2)+np.exp(-(yaw_error/.15)**2)
                      +2.*np.exp(-(angle_error/.12)**2)+np.exp(-(height_error/.04)**2)+common)
        coordinator = 0.
        info = dict(linear_error_m_s=linear_error, yaw_error_rad_s=yaw_error,
                    posture_error_rad=angle_error, height_error_m=height_error,
                    support_fraction=float(np.mean(self.force > 5.)), slip_squared_m2_s2=self.slip)
        if cfg.stage == 'cooperative' and self.active:
            position, quat = self.tcp_pose(); target, target_quat = self._goal()
            pe = float(np.linalg.norm(position-target))
            oe = float(np.linalg.norm(g.rotation_error(target_quat, quat)))
            tracking = 6.*np.exp(-pe/cfg.position_scale-oe/cfg.orientation_scale)-2.*pe-.2*oe
            drift = np.linalg.norm(self._drift()[:2])
            q = self.data.qpos[self.qadr[16:22]]
            ranges = np.maximum(self.limits[16:22, 1]-self.limits[16:22, 0], 1e-6)
            margins = np.minimum(q-self.limits[16:22, 0], self.limits[16:22, 1]-q)/ranges
            margin_cost = float(np.mean(np.maximum(0., cfg.arm_margin_fraction-margins)**2)/cfg.arm_margin_fraction**2)
            # Prefer minimal assistance while preserving the task reward as
            # the incentive to lean, crouch, or reposition when useful.
            body_effort = (.04*np.sum((rpy[:2]/.2)**2)+.04*((self.data.qpos[2]-cfg.nominal_height)/.1)**2
                           +.2*(drift/cfg.micro_position_radius)**2
                           +.1*np.sum(self.local_velocity_command[:2]**2)/max(cfg.micro_velocity[0]**2, 1e-6))
            gripper_error = abs((self.data.qpos[self.qadr[22]]-self.data.qpos[self.qadr[23]])-self.gripper_goal)
            coordinator = (tracking+common-body_effort-.1*margin_cost
                           -.05*float(np.mean(coord_delta**2))-.5*gripper_error)
            # Both policies see the same end-effector objective in stage two.
            locomotion = .5*locomotion+tracking-.5*body_effort
            info.update(tcp_error_m=pe, orientation_error_rad=oe, margin_cost=margin_cost,
                        body_effort_cost=float(body_effort), gripper_error_m=float(gripper_error))
        return np.array([locomotion, coordinator], dtype=np.float32), info


class BatchEnvironment:
    """CPU reference vector backend; no background workers or automatic runs."""
    def __init__(self, num_envs, config, directory):
        if num_envs < 1:
            raise ValueError('num_envs must be positive')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        builder = load_robot_builder()
        path = builder.build_model(directory/'scene.xml')
        model = mujoco.MjModel.from_xml_path(str(path))
        model.opt.timestep = config.physics_dt
        self.envs = [Environment(model, builder.robot, config, config.seed+i) for i in range(num_envs)]

    def observations(self):
        rows = [env.observations() for env in self.envs]
        return {key: np.stack([row[key] for row in rows]) for key in rows[0]}

    def prepare_body(self, coord_actions):
        coord_actions = np.asarray(coord_actions)
        if coord_actions.shape != (len(self.envs), 13):
            raise ValueError('One 13-dimensional coordinator action is required per environment')
        pairs = [env.prepare_body(action) for env, action in zip(self.envs, coord_actions)]
        return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])

    def step(self, body_actions):
        body_actions = np.asarray(body_actions)
        if body_actions.shape != (len(self.envs), 16):
            raise ValueError('One 16-dimensional body action is required per environment')
        rows, rewards, terminated, truncated, infos, bootstraps = [], [], [], [], [], []
        for env, action in zip(self.envs, body_actions):
            obs, reward, end, timeout, info = env.step(action)
            bootstraps.append(obs['critic'].copy())
            rows.append(env.reset() if end or timeout else obs)
            rewards.append(reward); terminated.append(end); truncated.append(timeout); infos.append(info)
        obs = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        return (obs, np.stack(rewards), np.asarray(terminated), np.asarray(truncated), infos,
                np.stack(bootstraps))
