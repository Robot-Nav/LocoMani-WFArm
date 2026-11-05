"""WF wheel-legged chassis, Piper-X arm and synchronized AGX gripper.

All URDF effort/velocity limits are retained. Gains are simulation starting
values; they are not identified hardware actuator parameters.
"""

import xml.etree.ElementTree as ET

from pxr import Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.utils import clone

from .robot_spec import (
    ARM_JOINTS,
    ASSET_DIR,
    DEFAULT_JOINT_POS,
    GRIPPER_JOINTS,
    INITIAL_BASE_HEIGHT,
    URDF_PATH,
    WHEEL_JOINTS,
)


@clone
def spawn_wf_arm_tbot(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Import the URDF and exclude connected body pairs before cloning.

    Non-adjacent self contacts remain enabled, including arm/chassis contacts.
    Fixed joints are retained so TCP and arm-base frames keep their names.
    """
    prim = sim_utils.spawn_from_urdf(prim_path, cfg, translation, orientation, **kwargs)
    joint_names = {joint.get("name") for joint in ET.parse(cfg.asset_path).getroot().findall("joint")}
    joints = {
        child.GetName(): UsdPhysics.Joint(child)
        for child in Usd.PrimRange(prim)
        if child.IsA(UsdPhysics.Joint) and child.GetName() in joint_names
    }
    missing = joint_names - joints.keys()
    if missing:
        raise RuntimeError(f"WF-arm-tbot import lost joints needed for collision filtering: {sorted(missing)}")
    for name, joint in joints.items():
        parents = joint.GetBody0Rel().GetTargets()
        children = joint.GetBody1Rel().GetTargets()
        if len(parents) != 1 or len(children) != 1:
            raise RuntimeError(f"WF-arm-tbot joint {name} must connect exactly two bodies")
        parent, child = parents[0], children[0]
        if parent == child or not parent.HasPrefix(prim.GetPath()) or not child.HasPrefix(prim.GetPath()):
            raise RuntimeError(f"WF-arm-tbot joint {name} has invalid body paths: {parent}, {child}")
        for path in (parent, child):
            body = prim.GetStage().GetPrimAtPath(path)
            if not body.IsValid() or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f"WF-arm-tbot joint {name} does not target a rigid body: {path}")
        joint.CreateCollisionEnabledAttr().Set(False)
        filtered_pairs = UsdPhysics.FilteredPairsAPI.Apply(prim.GetStage().GetPrimAtPath(parent))
        filtered_pairs.CreateFilteredPairsRel().AddTarget(child)
    return prim


WF_ARM_TBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        func=spawn_wf_arm_tbot,
        asset_path=str(URDF_PATH),
        # Cache is generated alongside the portable bundle, never over the URDF.
        usd_dir=str(ASSET_DIR / ".isaaclab_cache"),
        usd_file_name="wf_arm_tbot.usd",
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=True,
        replace_cylinders_with_capsules=False,
        activate_contact_sensors=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=1.0,
            linear_damping=0.0,
            angular_damping=0.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, INITIAL_BASE_HEIGHT),
        joint_pos=DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    # Implicit drives avoid an explicit PD stability boundary on the wheels
    # and small wrist/finger inertias at the 5 ms physics step.
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint"],
            stiffness=180.0,
            damping=8.0,
            effort_limit_sim=120.0,
            velocity_limit_sim=15.0,
        ),
        "calves": ImplicitActuatorCfg(
            joint_names_expr=[".*_calf_joint"],
            stiffness=220.0,
            damping=10.0,
            effort_limit_sim=175.38,
            velocity_limit_sim=10.26,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=WHEEL_JOINTS,
            stiffness=0.0,
            damping=2.0,
            effort_limit_sim=28.68,
            velocity_limit_sim=104.71976,
        ),
        "arm": ImplicitActuatorCfg(
            joint_names_expr=ARM_JOINTS,
            stiffness=80.0,
            damping=5.0,
            effort_limit_sim=100.0,
            velocity_limit_sim=5.0,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=GRIPPER_JOINTS,
            stiffness=200.0,
            damping=5.0,
            effort_limit_sim=10.0,
            velocity_limit_sim=3.0,
        ),
    },
)
