"""New contracts; these settings do not modify the mature Flat/WBC/Rough tasks."""
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'wf_duet_wbc_v1_unvalidated'
BODY_LAYOUT = (
    ('gyro', 3), ('gravity', 3), ('leg_position', 12), ('body_joint_velocity', 16),
    ('last_body_action', 16), ('odometry_velocity', 3), ('arm_position', 6),
    ('arm_velocity', 6), ('estimated_height', 1), ('command', 6),
)
COORD_LAYOUT = (
    *BODY_LAYOUT[:-1], ('arm_margin', 6), ('tcp_body', 9), ('goal_body', 9),
    ('position_error', 3), ('rotation_error', 3), ('estimated_work_drift', 3),
    ('navigation_command', 3), ('goal_velocity_body', 3),
    ('manipulation_phase', 1), ('last_coord_action', 13), ('gripper_goal', 1),
)
BODY_FRAME = sum(size for _, size in BODY_LAYOUT)
COORD_FRAME = sum(size for _, size in COORD_LAYOUT)
HISTORY = 3
BODY_OBS = BODY_FRAME * HISTORY
COORD_OBS = COORD_FRAME * HISTORY
# True velocities, height, wheel support, work drift, TCP task error and torques
# are critic-only. Actor work-position feedback uses wheel/IMU dead reckoning.
PRIVILEGED_DIM = 3 + 1 + 4 + 3 + 6 + 24
CRITIC_OBS = BODY_OBS + COORD_OBS + PRIVILEGED_DIM


@dataclass
class TaskConfig:
    version: str = VERSION
    stage: str = 'locomotion'
    seed: int = 41003
    physics_dt: float = .00125
    policy_dt: float = .02
    episode_seconds: float = 40.
    # The first backend is intentionally flat ground; Rough transfer is a
    # separate future qualification, not inherited from the previous model.
    terrain: str = 'flat'
    leg_scale: float = .55
    wheel_scale: float = 12.
    arm_rate: float = .8
    gripper_rate: float = .04
    gripper_range: tuple = (0., .08)
    nominal_height: float = .50
    height_range: tuple = (.40, .60)
    roll_limit: float = .26
    pitch_limit: float = .30
    roll_pitch_rate: float = .25
    height_rate: float = .04
    locomotion_vx: float = .6
    locomotion_yaw: float = .3
    # The machine is not assumed to be omnidirectional. Reserve the lateral
    # interface, but require a separate qualification before enabling it.
    micro_velocity: tuple = (.06, 0., .10)
    micro_position_radius: float = .15
    micro_yaw_radius: float = .20
    velocity_slew: tuple = (.15, .10, .25)
    command_period: float = 5.
    arrival_distance: float = .08
    arrival_speed: float = .10
    arrival_hold: float = .5
    work_distance: tuple = (.5, 1.0)
    mobile_probability: float = .4
    mobile_settle_seconds: float = 1.
    mobile_speed: float = .35
    mobile_period: float = 16.
    goal_period: float = 10.
    goal_transition: float = 3.
    # Sampled in a gravity-aligned work frame fixed at arrival, relative to
    # base origin at arrival. These are task proposals, not verified reach sets.
    hard_x: tuple = (.35, .85)
    high_z: tuple = (.80, 1.00)
    low_z: tuple = (-.40, -.20)
    side_y: tuple = (.65, .85)
    near_probability: float = .4
    position_scale: float = .08
    orientation_scale: float = .30
    max_tilt: float = .65
    min_base_height: float = .20
    min_support_fraction: float = .65
    arm_margin_fraction: float = .08
    workspace_file: str = str(ROOT/'data/wf_arm_workspace_v1.json')

    def __post_init__(self):
        if self.stage not in ('locomotion', 'cooperative'):
            raise ValueError('stage must be locomotion or cooperative')
        if self.terrain != 'flat':
            raise ValueError('The new backend has not implemented Rough terrain')
        if not 0 <= self.mobile_probability <= 1 or self.mobile_period <= 0:
            raise ValueError('Invalid stationary/mobile manipulation mixture')
        if self.goal_transition <= 0 or self.goal_period <= self.goal_transition:
            raise ValueError('A goal period must include a positive transition and a hold interval')
        steps = round(self.policy_dt/self.physics_dt)
        if steps < 1 or abs(steps*self.physics_dt-self.policy_dt) > 1e-10:
            raise ValueError('Physics timestep must divide the policy period')
        if not 0 < self.height_range[0] <= self.nominal_height <= self.height_range[1]:
            raise ValueError('Nominal height must be inside the positive height range')

    def to_dict(self):
        return asdict(self)


@dataclass
class PPOConfig:
    rollout_steps: int = 32
    epochs: int = 5
    minibatches: int = 4
    learning_rate: float = 1e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    value_coef: float = .5
    entropy_coef: float = .001
    max_grad_norm: float = 1.
    target_kl: float = .02
    save_every: int = 100
    hidden: tuple = (512, 256, 128)

    def to_dict(self):
        return asdict(self)

