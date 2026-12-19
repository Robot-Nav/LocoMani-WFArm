"""W2 full-body stochastic control in a work frame fixed at the end of settling."""

import torch

from wqac.sim import torch_geometry as g
from wqac.sim.robot.robot_spec import load_w2_arm_spec

from .actuation import Drives
from .commands import Commands
from .observations import FRAME, FrameEncoder, actor_frame, error, ground_truth, privileged


def create_environment(backend, count, cfg, directory, *, training=False):
    if backend == 'isaac':
        from wqac.sim.isaac_environment import IsaacBatchEnvironment as Physics

        device = 'cuda:0'
    elif backend == 'mujoco':
        from wqac.sim.environment import BatchEnvironment as Physics

        device = 'cpu'
    else:
        raise ValueError(backend)

    class Environment(WholeBodyTask, Physics):
        pass

    env = Environment(count, cfg, directory, device, robot_spec=load_w2_arm_spec())
    env.training = training
    if training and backend == 'isaac':
        env.randomize_scene()
    return env


def heading(quat):
    yaw = g.euler(quat)[:, 2]
    return g.from_euler(yaw * 0.0, yaw * 0.0, yaw)


def score(info, actions, previous, difficulty):
    """Task-space priorities stay inside the manipulation channel."""
    p, r = info['position'], info['orientation']
    speed, target = info['rate'], info['velocity']
    rate_error = (speed - target).abs()
    # A command of 0.025 m/s must still separate a motionless chassis from a moving one.
    sigma = target.abs() * 0.32 + target.new_tensor([0.008, 0.007, 0.015])
    follow = torch.exp(-(rate_error / sigma).square()).mean(-1)
    # At the first curriculum stage even an entire drive request may be < 2 cm.
    window = target.new_tensor([0.012, 0.010, 0.024]) * (1.0 + difficulty[:, None])
    progress = (info['travel'] - info['desired_travel']) / window
    path = 1.0 / (1.0 + progress.square().sum(-1))
    speed_reward = 0.55 * follow + 0.45 * path
    # Autonomous reaches have no prescribed chassis trajectory or direction.
    free = 1.0 / (1.0 + (speed / 0.50).square().sum(-1) * 0.2)
    lateral = info['lateral']
    support = (info['contacts'].float() / torch.where(lateral, 2.0, 4.0)).clamp_max(1.0)
    stable = torch.exp(-4.0 * info['tilt'].square()) * support
    smooth = (actions - previous).square().mean(-1)
    slip = info['slip']
    # WQM IV-A, IV-B: regularization gates tracking, position gates
    # orientation. Keep motion and manipulation returns separate for GAE.
    p_match = 1.0 / (1.0 + (p / (0.13 - 0.075 * difficulty)).square())
    r_match = 1.0 / (1.0 + (r / 0.22).square())
    enhanced_p = 0.5 * (p_match + p_match.pow(4))
    enhanced_r = 0.5 * (r_match + r_match.pow(4))
    xyz = info['position_only']
    pose = torch.where(xyz, enhanced_p, 0.5 * (enhanced_p + p_match * enhanced_r))
    linear = 1.0 / (1.0 + (info['linear_error'] / 0.095).square())
    angular = 1.0 / (1.0 + (info['angular_error'] / 0.32).square())
    twist = torch.where(xyz, linear, 0.6 * linear + 0.4 * angular)
    arm_reg = torch.exp(-0.10 * smooth - 0.5 * (info['arm_contact'] > 1.0).float())
    base_reg = stable * torch.exp(-0.10 * slip / 0.15 - 0.12 * smooth - 0.025 * info['power'] / 100.0)
    manipulation = arm_reg * (0.10 + 0.70 * pose + 0.20 * twist)
    base = base_reg * (0.20 + 0.80 * torch.where(info['commanded'], speed_reward, free))
    rewards = torch.stack((manipulation, base), dim=-1)
    return (rewards - 4.0 * info['failed'][:, None]) * info['active'][:, None]


class WholeBodyTask:
    framework = 'WQAC V2'
    action_size = 22

    def initialize_task(
        self, num_envs, config, device, limits, defaults, total_weight, wheel_signs, wheel_radius, default_tcp_quat
    ):
        self.cfg, self.device, self.num_envs = config, torch.device(device), num_envs
        self.ids = torch.arange(num_envs, device=device)
        self.defaults, self.limits, self.total_weight = defaults, limits.clone(), total_weight
        self.signs = self.tensor(wheel_signs)
        self.down = self.tensor([0.0, 0.0, -1.0])
        self.drives = Drives(self)
        self.commands = Commands(num_envs, self.device, config.seconds)
        self.settle_steps = round(config.settle_seconds / config.policy_dt)
        self.work_steps = round(config.seconds / config.policy_dt)
        self.ticks = torch.zeros_like(self.ids)
        self.observation_size = FRAME * config.history
        self.history = self.zeros(num_envs, config.history, FRAME)
        self.previous_action = self.zeros(num_envs, 22)
        self.difficulty = self.zeros(num_envs)
        self.anchor = self.zeros(num_envs, 3)
        self.anchor_q = self.zeros(num_envs, 4)
        self.encoder = FrameEncoder(config.seconds).to(self.device)
        self.start_joints = self.zeros(num_envs, 22)
        self.wheel_delta = self.zeros(num_envs, 4)
        self.gyro_delta = self.zeros(num_envs, 1)
        self.start_tcp = self.zeros(num_envs, 7)
        self.absolute = torch.zeros_like(self.ids, dtype=torch.bool)
        self.travel = self.zeros(num_envs, 3)
        self.twist = self.zeros(num_envs, 6)
        self.dynamic_params = self.zeros(num_envs, 2)
        self.dynamic_params[:, 1] = 1.0
        self.push = self.zeros(num_envs, 3)
        self.force = self.zeros(num_envs, 3)
        self.push_time = self.zeros(num_envs)
        self.encoder_gain = self.zeros(num_envs, 1)
        self.travel_scale = self.tensor([2.0, 4.0, 2.0])
        self.pose_scale = self.tensor([4.0, 4.0, 4.0, 1.0, 1.0, 1.0])
        self.twist_scale = self.tensor([5.0, 5.0, 5.0, 1.0, 1.0, 1.0])
        self.target_mode = 'pose'
        self.training = False
        self.external_disturbances = False
        self.next_difficulty = 0.0
        if hasattr(self, 'robot'):
            base_id = self.robot.find_bodies(self.robot_spec.BASE_BODY)[0][0]
            self.wrench_bodies = torch.tensor([base_id], device=device, dtype=torch.int32)

    def randomize_scene(self):
        view = self.robot.root_physx_view
        ids = self.ids.cpu()
        mass = view.get_masses().clone()
        inertia = view.get_inertias().clone()
        extra = torch.rand(self.num_envs) * 0.30
        initial = mass[:, self.tcp_body].clone()
        mass[:, self.tcp_body] += extra
        inertia[:, self.tcp_body] *= (mass[:, self.tcp_body] / initial)[:, None]
        view.set_masses(mass, ids)
        view.set_inertias(inertia, ids)
        self.body_masses = mass.to(self.device)
        self.total_weight = self.body_masses.sum(-1) * 9.81
        materials = view.get_material_properties().clone()
        scale = torch.linspace(0.78, 1.2, 16)[torch.randint(16, (self.num_envs,))]
        materials[:, :, :2] *= scale[:, None, None]
        view.set_material_properties(materials, ids)
        self.dynamic_params.copy_(torch.stack((extra, scale), -1))

    @property
    def time(self):
        return (self.ticks - self.settle_steps) * self.cfg.policy_dt

    @property
    def active(self):
        return self.ticks >= self.settle_steps

    def observation(self):
        actor = self.history.flatten(1)
        return actor, torch.cat((actor, self.privileged), dim=-1)

    @torch.no_grad()
    def reset(self, ids, *, cases=None):
        self._reset_physics(ids)
        self.ticks[ids] = 0
        self.previous_action[ids] = 0.0
        self.wheel_delta[ids] = 0.0
        self.gyro_delta[ids] = 0.0
        self.absolute[ids] = False
        self.travel[ids] = 0.0
        self.twist[ids] = 0.0
        self.force[ids] = 0.0
        self.state = self._read_state()
        self.anchor[ids, :2] = self.state['root_pos'][ids, :2]
        self.anchor_q[ids] = heading(self.state['root_quat'][ids])
        d = self.next_difficulty if self.training else 1.0
        self.difficulty[ids] = d
        self.drives.reset(ids, d)
        self.start_joints[ids] = self.state['q'][ids, :22]
        self.start_tcp[ids] = ground_truth(self.state, self.anchor, self.anchor_q)[ids]
        # Relative commands are generated independently of the physical scene.
        origin = self.zeros(len(ids), 7)
        origin[:, 3] = 1.0
        self.push[ids] = 0.0
        self.encoder_gain[ids] = 1.0
        if cases is not None:
            for row, case in enumerate(cases):
                if 'pose' in case:
                    # Absolute requests need a measured initial pose supplied by
                    # the task source. Never insert simulator TCP into the command.
                    if 'start_pose' not in case:
                        raise ValueError('Absolute pose requests require an externally measured start_pose')
                    origin[row] = self.tensor(case['start_pose'])
                    self.absolute[ids[row]] = True
            self.commands.assign(ids, origin, cases)
            for row, case in enumerate(cases):
                if 'disturbance' in case:
                    self.external_disturbances = True
                    i = ids[row]
                    params = case['disturbance']
                    self.drives.bias[i] = self.tensor(params['bias'])
                    self.drives.lag[i] = params['lag']
                    self.encoder_gain[i] = params['encoder_gain']
                    self.push[i] = self.tensor(params['force'])
                    self.push_time[i] = params['push_phase'] * self.cfg.seconds
        else:
            self.commands.reset(ids, origin, d, self.target_mode)
        if self.training:
            self.push_time[ids] = self.uniform(len(ids), (0.22, 0.78)) * self.cfg.seconds
            self.push[ids, :2] = self.uniform(len(ids), (-32.0, 32.0), width=2) * d
            self.encoder_gain[ids] += self.uniform(len(ids), (-0.045, 0.045), width=1) * d
        self.ref = self.commands.reference(self.time)
        self.privileged = privileged(self, self.state, self.target(self.ref))
        frame = self.sensor_frame(self.state) * self.encoder.scale
        self.history[ids] = frame[ids, None]
        self.critic_size = self.observation_size + self.privileged.shape[1]
        return self.observation()

    def target(self, ref):
        """Fixed world-frame reward target, anchored once after settling."""
        pose = ref['pose']
        relative = torch.cat(
            (self.start_tcp[:, :3] + pose[:, :3], g.multiply(pose[:, 3:], self.start_tcp[:, 3:])), dim=-1
        )
        return torch.where(self.absolute[:, None], pose, relative)

    def sensor_frame(self, state):
        # The simulator implements an IMU and joint encoders. Neither the
        # measured TCP nor root translation, velocity or wheel geometry enters.
        r = self.ref
        encoders = state['q'][:, :22]
        offsets = encoders - self.defaults[:22]
        q = encoders - self.start_joints
        q[:, 12:16] = self.wheel_delta
        dq = state['dq'][:, :22].clone()
        dq[:, 12:16] *= self.encoder_gain
        return actor_frame(
            r['velocity'],
            r['commanded'],
            r['position_only'],
            r['travel'],
            error(r['pose'], self.commands.origin),
            r['twist'],
            error(r['final_pose'], self.commands.origin),
            g.inverse_rotate(state['root_quat'], self.down),
            state['ang_vel_b'],
            self.gyro_delta,
            torch.cat((offsets[:, :12], offsets[:, 16:]), dim=-1),
            q,
            dq,
            self.previous_action,
            self.time.clamp_min(0.0),
        )

    def disturb(self):
        self.force = self.push * ((self.time >= self.push_time) & (self.time < self.push_time + 0.18))[:, None]
        if hasattr(self, 'robot'):
            self.robot.permanent_wrench_composer.set_forces_and_torques(
                forces=self.force[:, None], body_ids=self.wrench_bodies, is_global=True
            )
        else:
            for data, force in zip(self.datas, self.force.tolist(), strict=True):
                data.xfrc_applied[self.base, :3] = force

    @torch.no_grad()
    def step(self, actions):
        dt = self.cfg.policy_dt
        before = self.state
        active = self.active
        previous = ground_truth(before, self.anchor, self.anchor_q)
        root = before['root_pos'].clone()
        base_q = before['root_quat'].clone()
        applied = actions.clamp(-1.0, 1.0) * active[:, None]
        motor = self.drives.apply(applied)
        if self.training or self.external_disturbances:
            self.disturb()
        self._advance(motor)
        self.ticks += 1
        state = self.state = self._read_state()
        after_q = state['root_quat']
        # Establish horizontal origin as the wheels settle. Ground is z=0.
        self.anchor[:, :2] = torch.where(active[:, None], self.anchor[:, :2], state['root_pos'][:, :2])
        self.anchor_q = torch.where(active[:, None], self.anchor_q, heading(after_q))
        actual = ground_truth(state, self.anchor, self.anchor_q)
        self.twist = error(actual, previous) * active[:, None] / dt
        yaw_delta = g.wrap(g.euler(after_q)[:, 2] - g.euler(base_q)[:, 2])
        moved = g.inverse_rotate(heading(base_q), state['root_pos'] - root)
        delta = torch.cat((moved[:, :2], yaw_delta[:, None]), -1) * active[:, None]
        self.travel = self.travel + delta
        self.start_tcp = torch.where(active[:, None], self.start_tcp, actual)
        self.start_joints = torch.where(active[:, None], self.start_joints, state['q'][:, :22])
        self.wheel_delta += state['dq'][:, 12:16] * self.encoder_gain * dt * active[:, None]
        self.gyro_delta += state['ang_vel_b'][:, 2:3] * dt * active[:, None]
        ref = self.commands.reference(self.time)
        target = self.target(ref)
        rate = delta / dt
        deviation = error(target, actual)
        twist_error = self.twist - (self.ref['twist'] + ref['twist']) * 0.5
        tilt = g.euler(after_q)[:, :2].norm(dim=-1)
        contacts = (state['force'] > (0.015 * self.total_weight[:, None])).sum(-1)
        arm = state['q'][:, 16:22]
        joint_over = torch.maximum(arm - self.limits[16:22, 1], self.limits[16:22, 0] - arm).amax(-1).clamp_min(0.0)
        contact = state['arm_collision'].clone()
        failed = (state['root_pos'][:, 2] < 0.28) | (tilt > 0.68) | (contact > 20.0) | (joint_over > 0.05)
        info = dict(
            active=active,
            failed=failed,
            commanded=ref['commanded'],
            position_only=ref['position_only'],
            contacts=contacts,
            tilt=tilt,
            lateral=(ref['travel'][:, 1].abs() > 1.0e-5) | (ref['velocity'][:, 1].abs() > 1.0e-5),
            arm_contact=contact,
            joint_excess=joint_over,
            position=deviation[:, :3].norm(dim=-1),
            orientation=deviation[:, 3:].norm(dim=-1),
            linear_error=twist_error[:, :3].norm(dim=-1),
            angular_error=twist_error[:, 3:].norm(dim=-1),
            slip=state['slip'].sqrt(),
            power=(state['dq'][:, :22] * state['torque'][:, :22]).abs().sum(-1),
            travel=self.travel.clone(),
            desired_travel=ref['travel'],
            rate=rate,
            velocity=(self.ref['velocity'] + ref['velocity']) * 0.5,
            world_displacement=g.inverse_rotate(self.anchor_q, state['root_pos'] - self.anchor)[:, :2],
            tcp=actual,
            target=target,
        )
        reward = score(info, applied, self.previous_action, self.difficulty)
        self.previous_action = applied
        self.ref = ref
        self.privileged = privileged(self, state, target)
        self.history = self.encoder(self.history, self.sensor_frame(state))
        timeout = self.ticks >= self.settle_steps + self.work_steps
        return reward, failed, timeout, info
