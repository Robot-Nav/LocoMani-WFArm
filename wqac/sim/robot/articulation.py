"""WF wheel-legged chassis, Piper-X arm and synchronized AGX gripper.

All URDF effort/velocity limits are retained. Gains are simulation starting
values; they are not identified hardware actuator parameters.
"""

import xml.etree.ElementTree as ET

from pxr import Sdf, Usd, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.utils import clone


def bind_urdf_visual_colors(prim, description):
    """Apply URDF colors over the STL converter's default USD materials."""
    stage = prim.GetStage()
    materials_path = prim.GetPath().AppendChild('BodyworkMaterials')
    materials = {}
    for link in description.findall('link'):
        visuals = prim.GetChild(link.get('name')).GetChild('visuals')
        if not visuals.IsValid():
            continue
        parts = []
        for visual in link.findall('visual'):
            part_name = visual.get('name')
            material = visual.find('material')
            color = material.find('color') if material is not None else None
            if part_name is None or color is None:
                continue
            path = visuals.GetPath().AppendChild(part_name)
            if not prim.GetStage().GetPrimAtPath(path).IsValid():
                continue
            rgb = tuple(map(float, color.get('rgba').split()[:3]))
            if rgb not in materials:
                material = UsdShade.Material.Define(stage, materials_path.AppendChild(f'paint_{len(materials)}'))
                shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('Surface'))
                shader.CreateIdAttr('UsdPreviewSurface')
                shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(rgb)
                shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.63)
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
                materials[rgb] = material
            parts.append((path, materials[rgb]))
        if len(parts) == 1:
            parts = [(visuals.GetPath(), parts[0][1])]
        elif parts:
            # The renderer respects direct bindings on these subparts. Allow
            # per-part authoring on the source robot before the scene is cloned.
            visuals.SetInstanceable(False)
        for path, material in parts:
            binding = UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path))
            binding.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)


@clone
def spawn_w2_arm(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Import the URDF and exclude connected body pairs before cloning.

    Non-adjacent self contacts remain enabled, including arm/chassis contacts.
    Fixed joints are retained so TCP and arm-base frames keep their names.
    """
    prim = sim_utils.spawn_from_urdf(prim_path, cfg, translation, orientation, **kwargs)
    description = ET.parse(cfg.asset_path).getroot()
    joint_names = {joint.get('name') for joint in description.findall('joint')}
    joints = {
        child.GetName(): UsdPhysics.Joint(child)
        for child in Usd.PrimRange(prim)
        if child.IsA(UsdPhysics.Joint) and child.GetName() in joint_names
    }
    missing = joint_names - joints.keys()
    if missing:
        raise RuntimeError(f'W2-arm import lost joints needed for collision filtering: {sorted(missing)}')
    for name, joint in joints.items():
        parents = joint.GetBody0Rel().GetTargets()
        children = joint.GetBody1Rel().GetTargets()
        if len(parents) != 1 or len(children) != 1:
            raise RuntimeError(f'W2-arm joint {name} must connect exactly two bodies')
        parent, child = parents[0], children[0]
        if parent == child or not parent.HasPrefix(prim.GetPath()) or not child.HasPrefix(prim.GetPath()):
            raise RuntimeError(f'W2-arm joint {name} has invalid body paths: {parent}, {child}')
        for path in (parent, child):
            body = prim.GetStage().GetPrimAtPath(path)
            if not body.IsValid() or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f'W2-arm joint {name} does not target a rigid body: {path}')
        joint.CreateCollisionEnabledAttr().Set(False)
        filtered_pairs = UsdPhysics.FilteredPairsAPI.Apply(prim.GetStage().GetPrimAtPath(parent))
        filtered_pairs.CreateFilteredPairsRel().AddTarget(child)
    bind_urdf_visual_colors(prim, description)
    return prim


def _articulation(asset):
    """Construct drive settings using only the selected asset bundle."""
    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            func=spawn_w2_arm,
            asset_path=str(asset.URDF_PATH),
            # Cache is generated alongside the portable bundle, never over the URDF.
            usd_dir=str(asset.ASSET_DIR / '.isaaclab_cache'),
            usd_file_name='w2_arm.usd',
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
            pos=(0.0, 0.0, asset.INITIAL_BASE_HEIGHT),
            joint_pos=asset.DEFAULT_JOINT_POS,
            joint_vel={'.*': 0.0},
        ),
        soft_joint_pos_limit_factor=0.95,
        # Implicit drives avoid an explicit PD stability boundary on the wheels
        # and small wrist/finger inertias at the 5 ms physics step.
        actuators={
            'legs': ImplicitActuatorCfg(
                joint_names_expr=['.*_hip_joint', '.*_thigh_joint'],
                stiffness=180.0,
                damping=8.0,
            ),
            'calves': ImplicitActuatorCfg(
                joint_names_expr=['.*_calf_joint'],
                stiffness=220.0,
                damping=10.0,
            ),
            'wheels': ImplicitActuatorCfg(
                joint_names_expr=asset.WHEEL_JOINTS,
                stiffness=0.0,
                damping=2.0,
            ),
            'arm': ImplicitActuatorCfg(
                joint_names_expr=asset.ARM_JOINTS,
                stiffness=80.0,
                damping=5.0,
                effort_limit_sim=100.0,
                velocity_limit_sim=5.0,
            ),
            'gripper': ImplicitActuatorCfg(
                joint_names_expr=asset.GRIPPER_JOINTS,
                stiffness=200.0,
                damping=5.0,
                effort_limit_sim=10.0,
                velocity_limit_sim=3.0,
            ),
        },
    )


def w2_arm_articulation(robot_spec):
    """Use the shared drive gains with the W2 URDF and W2 chassis motor limits."""
    cfg = _articulation(robot_spec)
    leg_motor = cfg.actuators.pop('legs')
    for group, actuator in (
        ('hip', leg_motor),
        ('thigh', leg_motor),
        ('calf', cfg.actuators.pop('calves')),
        ('foot', cfg.actuators.pop('wheels')),
    ):
        joints = [name for name in robot_spec.CHASSIS_MOTOR_LIMITS if name.endswith(f'_{group}_joint')]
        effort, velocity = zip(*(robot_spec.CHASSIS_MOTOR_LIMITS[name] for name in joints), strict=True)
        cfg.actuators[group] = actuator.replace(
            joint_names_expr=joints,
            effort_limit_sim=dict(zip(joints, effort, strict=True)),
            velocity_limit_sim=dict(zip(joints, velocity, strict=True)),
        )
    return cfg
