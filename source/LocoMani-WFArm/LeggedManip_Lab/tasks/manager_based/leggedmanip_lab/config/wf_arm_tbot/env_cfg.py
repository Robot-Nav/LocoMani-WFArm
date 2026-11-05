"""Flat-ground wheel-legged locomotion with TCP and gripper command tracking."""

import math

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg,RayCasterCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import (
    ALL_JOINTS,
    ARM_BASE_BODY,
    ARM_JOINTS,
    BASE_BODY,
    DEFAULT_TCP_QUAT,
    END_EFFECTOR_BODY,
    GRIPPER_JOINTS,
    LEG_JOINTS,
    POSITION_JOINTS,
    TCP_OFFSET,
    WHEEL_BODIES,
    WHEEL_FORWARD_SIGNS,
    WHEEL_JOINTS,
    WHEEL_RADIUS,
)
from LeggedManip_Lab.assets.wf_arm_tbot.terrain import LocalPlaneTerrainImporter
from LeggedManip_Lab.assets.wf_arm_tbot.wf_arm_tbot_articulation_cfg import WF_ARM_TBOT_CFG

from . import mdp


@configclass
class WFArmTbotSceneCfg(InteractiveSceneCfg):
    height_scanner: RayCasterCfg | None = None
    terrain = TerrainImporterCfg(
        class_type=LocalPlaneTerrainImporter,
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="average",
            restitution_combine_mode="min",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.2, 0.23)),
    )
    robot = WF_ARM_TBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=False,
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1500.0))


@configclass
class WFArmTbotActionsCfg:
    # The insertion order is the robot.json 23-action contract.
    legs = base_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=LEG_JOINTS, preserve_order=True,
        scale=0.25, use_default_offset=True,
    )
    wheels = base_mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=WHEEL_JOINTS, preserve_order=True,
        scale={joint: 12.0 * sign for joint, sign in zip(WHEEL_JOINTS, WHEEL_FORWARD_SIGNS)},
        use_default_offset=False,
    )
    arm = base_mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS, preserve_order=True,
        scale=0.5, use_default_offset=True,
    )
    gripper = mdp.SymmetricGripperActionCfg(
        asset_name="robot", joint_names=GRIPPER_JOINTS, max_opening=0.1,
    )


@configclass
class WFArmTbotCommandsCfg:
    base_velocity = mdp.BalancedVelocityCommandCfg(
        asset_name="robot", resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.15, heading_command=False, debug_vis=False,
        ranges=base_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.6, 0.6), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.6, 0.6), heading=(0.0, 0.0),
        ),
    )
    ee_pose = mdp.TcpPoseCommandCfg(
        asset_name="robot", body_name=END_EFFECTOR_BODY, reference_body_name=ARM_BASE_BODY,
        offset=TCP_OFFSET, orientation=DEFAULT_TCP_QUAT, world_height=False,
        resampling_time_range=(6.0, 10.0), debug_vis=False,
        ranges=mdp.TcpPoseCommandCfg.Ranges(
            pos_x=(0.36, 0.49), pos_y=(-0.15, 0.02), pos_z=(0.57, 0.73),
            roll=(-0.1, 0.1), pitch=(-0.1, 0.1), yaw=(-0.1, 0.1),
        ),
    )
    gripper_opening = mdp.UniformGripperCommandCfg(
        asset_name="robot", joint_names=GRIPPER_JOINTS,
        ranges=(0.0, 0.08), resampling_time_range=(6.0, 10.0), debug_vis=False,
    )


@configclass
class WFArmTbotObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.1, n_max=0.1))
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity, noise=Unoise(n_min=-0.02, n_max=0.02))
        # Wheel angles are unbounded and irrelevant to rolling; only their velocities are observed.
        joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=POSITION_JOINTS, preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=base_mdp.joint_vel_rel, scale=0.05,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS, preserve_order=True)},
            noise=Unoise(n_min=-0.5, n_max=0.5),
        )
        actions = ObsTerm(func=base_mdp.last_action)
        velocity_commands = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "base_velocity"})
        pose_commands = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "ee_pose"})
        gripper_commands = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "gripper_opening"})
        tcp_state = ObsTerm(
            func=mdp.tcp_pose,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=END_EFFECTOR_BODY),
                "reference_cfg": SceneEntityCfg("robot", body_names=ARM_BASE_BODY),
                "offset": TCP_OFFSET,
                "world_height": False,
            },
        )

        def __post_init__(self):
            self.history_length = 3
            self.flatten_history_dim = True
            self.concatenate_terms = True
            self.enable_corruption = True

    @configclass
    class CriticCfg(PolicyCfg):
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel, scale=2.0)
        joint_torques = ObsTerm(
            func=base_mdp.joint_effort, scale=0.01,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS, preserve_order=True)},
        )
        wheel_contacts = ObsTerm(
            func=mdp.wheel_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODIES, preserve_order=True)},
            clip=(0.0, 500.0), scale=0.01,
        )

        def __post_init__(self):
            super().__post_init__()
            self.history_length = 1
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class WFArmTbotEventsCfg:
    actuator_gains = EventTerm(
        func=base_mdp.randomize_actuator_gains, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot"), "stiffness_distribution_params": (0.85, 1.15),
                "damping_distribution_params": (0.8, 1.2), "operation": "scale", "distribution": "uniform"},
    )
    physics_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES),
            "static_friction_range": (0.7, 1.2), "dynamic_friction_range": (0.6, 1.0),
            "restitution_range": (0.0, 0.05), "num_buckets": 32, "make_consistent": True,
        },
    )
    payload = EventTerm(
        func=base_mdp.randomize_rigid_body_mass, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_BODY),
            "mass_distribution_params": (-0.5, 1.0), "operation": "add", "recompute_inertia": True,
        },
    )
    reset_base = EventTerm(
        func=base_mdp.reset_root_state_uniform, mode="reset",
        params={"pose_range": {"x": (-0.25, 0.25), "y": (-0.25, 0.25), "yaw": (-math.pi, math.pi)},
                "velocity_range": {}},
    )
    reset_joints = EventTerm(
        func=mdp.reset_wf_joints, mode="reset",
        params={
            "leg_arm_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS + ARM_JOINTS, preserve_order=True),
            "wheel_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True),
            "gripper_cfg": SceneEntityCfg("robot", joint_names=GRIPPER_JOINTS, preserve_order=True),
            "position_range": (-0.03, 0.03),
        },
    )


@configclass
class WFArmTbotRewardsCfg:
    arm_reference: RewTerm | None = None
    stationary_base_motion: RewTerm | None = None
    total_support: RewTerm | None = None
    leg_acceleration: RewTerm | None = None
    leg_action_rate: RewTerm | None = None
    track_lin_vel_xy_exp = RewTerm(
        func=base_mdp.track_lin_vel_xy_exp, weight=3.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=base_mdp.track_ang_vel_z_exp, weight=1.5,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    tcp_position = RewTerm(func=mdp.tcp_position_error_exp, weight=3.0, params={"command_name": "ee_pose", "std": 0.15})
    tcp_orientation = RewTerm(func=mdp.tcp_orientation_error, weight=-0.5, params={"command_name": "ee_pose"})
    gripper_opening = RewTerm(
        func=mdp.gripper_opening_error_exp, weight=0.5, params={"command_name": "gripper_opening", "std": 0.02},
    )
    base_height = RewTerm(func=base_mdp.base_height_l2, weight=-20.0, params={"target_height": 0.50})
    upright = RewTerm(func=base_mdp.flat_orientation_l2, weight=-2.0)
    vertical_motion = RewTerm(func=base_mdp.lin_vel_z_l2, weight=-1.0)
    roll_pitch_velocity = RewTerm(func=base_mdp.ang_vel_xy_l2, weight=-0.05)
    leg_posture = RewTerm(
        func=base_mdp.joint_deviation_l1, weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)},
    )
    wheel_slip = RewTerm(
        func=mdp.wheel_slip_l2, weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODIES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES, preserve_order=True),
            "radius": WHEEL_RADIUS,
        },
    )
    wheel_contact = RewTerm(
        func=mdp.wheel_contact_deficit, weight=-6.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODIES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES, preserve_order=True),
        },
    )
    wheel_rolling = RewTerm(
        func=mdp.wheel_rolling_error_l2, weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODIES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES, preserve_order=True),
            "joint_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True),
        },
    )
    wheel_clearance = RewTerm(
        func=mdp.wheel_clearance_l2, weight=-2000.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODIES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES, preserve_order=True),
        },
    )
    wheel_air_spin = RewTerm(
        func=mdp.wheel_air_spin_l2, weight=-0.02,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODIES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES, preserve_order=True),
            "joint_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True),
        },
    )
    wheel_load_margin = RewTerm(
        func=mdp.wheel_load_margin, weight=-4.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODIES, preserve_order=True),
                "minimum_force": 20.0},
    )
    wheel_camber = RewTerm(
        func=mdp.wheel_camber_l2, weight=-8.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES, preserve_order=True)},
    )
    wheel_standstill = RewTerm(
        func=mdp.wheel_standstill_l2, weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True)},
    )
    wheel_action_rate = RewTerm(func=mdp.wheel_action_rate_l2, weight=-0.04)
    wheel_acceleration = RewTerm(
        func=mdp.joint_acceleration_clipped_l2, weight=-2e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True), "limit": 500.0},
    )
    gripper_acceleration = RewTerm(
        func=mdp.joint_acceleration_clipped_l2, weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=GRIPPER_JOINTS, preserve_order=True), "limit": 50.0},
    )
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.02)
    joint_torques = RewTerm(func=base_mdp.joint_torques_l2, weight=-1e-5)
    joint_acceleration = RewTerm(
        func=mdp.joint_acceleration_clipped_l2, weight=-1e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS + ARM_JOINTS), "limit": 1000.0},
    )
    joint_limits = RewTerm(
        func=base_mdp.joint_pos_limits, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=POSITION_JOINTS)},
    )
    undesired_contact = RewTerm(
        func=base_mdp.undesired_contacts, weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=[BASE_BODY, ".*_(thigh|calf)", "piper_link[1-6]", END_EFFECTOR_BODY],
            ),
            "threshold": 10.0,
        },
    )


@configclass
class WFArmTbotTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=BASE_BODY), "threshold": 5.0},
    )
    bad_orientation = DoneTerm(func=base_mdp.bad_orientation, params={"limit_angle": 0.9})


@configclass
class WFArmTbotCurriculumCfg:
    terrain_levels: CurrTerm | None = None


@configclass
class WFArmTbotFlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: WFArmTbotSceneCfg = WFArmTbotSceneCfg(num_envs=1024, env_spacing=3.0)
    actions: WFArmTbotActionsCfg = WFArmTbotActionsCfg()
    commands: WFArmTbotCommandsCfg = WFArmTbotCommandsCfg()
    observations: WFArmTbotObservationsCfg = WFArmTbotObservationsCfg()
    events: WFArmTbotEventsCfg = WFArmTbotEventsCfg()
    rewards: WFArmTbotRewardsCfg = WFArmTbotRewardsCfg()
    terminations: WFArmTbotTerminationsCfg = WFArmTbotTerminationsCfg()
    curriculum: WFArmTbotCurriculumCfg = WFArmTbotCurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class WFArmTbotWBCEnvCfg(WFArmTbotFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # XY follows the arm base; Z is height above each environment origin.
        self.commands.ee_pose.world_height = True
        self.commands.ee_pose.ranges.pos_z = (1.10, 1.30)
        self.observations.policy.tcp_state.params["world_height"] = True
        self.observations.critic.tcp_state.params["world_height"] = True


def _configure_play(cfg):
    cfg.scene.num_envs = 16
    cfg.scene.env_spacing = 3.0
    cfg.observations.policy.enable_corruption = False
    cfg.events.physics_material = None
    cfg.events.payload = None
    cfg.events.actuator_gains = None
    cfg.events.reset_joints.params["position_range"] = (0.0, 0.0)
    cfg.scene.light.spawn.visible_in_primary_ray = False
    cfg.scene.light.spawn.intensity = 650.0
    cfg.commands.ee_pose.debug_vis = True
    # Local primitive markers avoid a cloud USD request when Play starts.
    cfg.commands.ee_pose.goal_pose_visualizer_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/goal_pose",
        markers={"target": sim_utils.SphereCfg(
            radius=0.018, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.05)),
        )},
    )
    cfg.commands.ee_pose.current_pose_visualizer_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/body_pose",
        markers={"tcp": sim_utils.SphereCfg(
            radius=0.010, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.9, 0.2)),
        )},
    )
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.eye = (3.0, 3.0, 2.2)
    cfg.viewer.lookat = (0.0, 0.0, 0.7)


@configclass
class WFArmTbotFlatEnvCfg_PLAY(WFArmTbotFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_play(self)


@configclass
class WFArmTbotWBCEnvCfg_PLAY(WFArmTbotWBCEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_play(self)
