"""W2-arm asset paths and policy joint order (no simulator imports).

The bundle's ``config/robot.json`` is the action/default-pose source of truth.
Set ``WF_W2_ARM_ASSET_DIR`` when using a copy installed outside this checkout.
"""

import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace


def asset_geometry_defaults(urdf_path, arm_base, tip, joint_positions, tcp_offset, wheel_bodies):
    """Derive model geometry from private inputs instead of publishing FK constants."""
    tree = ET.parse(urdf_path).getroot()
    by_child = {joint.find('child').get('link'): joint for joint in tree.findall('joint')}
    chain = []
    while tip != arm_base:
        if tip not in by_child or len(chain) >= len(by_child):
            raise ValueError('Arm chain is disconnected or cyclic')
        joint = by_child[tip]
        chain.append(joint)
        tip = joint.find('parent').get('link')

    def multiply(a, b):
        w, x, y, z = a
        v, i, j, k = b
        return (
            w * v - x * i - y * j - z * k,
            w * i + x * v + y * k - z * j,
            w * j - x * k + y * v + z * i,
            w * k + x * j - y * i + z * v,
        )

    def rotate(quaternion, vector):
        conjugate = (quaternion[0], *(-v for v in quaternion[1:]))
        return multiply(multiply(quaternion, (0.0, *vector)), conjugate)[1:]

    position, quaternion = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    for joint in reversed(chain):
        origin = joint.find('origin')
        xyz = tuple(float(v) for v in origin.get('xyz', '0 0 0').split()) if origin is not None else (0.0,) * 3
        rpy = tuple(float(v) for v in origin.get('rpy', '0 0 0').split()) if origin is not None else (0.0,) * 3
        position = tuple(a + b for a, b in zip(position, rotate(quaternion, xyz)))
        r, p, y = (value / 2 for value in rpy)
        cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
        quaternion = multiply(
            quaternion,
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
        )
        if joint.get('type') != 'fixed':
            axis_node = joint.find('axis')
            axis = (
                tuple(float(v) for v in axis_node.get('xyz', '1 0 0').split())
                if axis_node is not None
                else (1.0, 0.0, 0.0)
            )
            norm = math.sqrt(sum(v * v for v in axis))
            if norm <= 0:
                raise ValueError('Joint axis must be nonzero')
            axis = tuple(v / norm for v in axis)
            value = joint_positions[joint.get('name')]
            if joint.get('type') == 'prismatic':
                position = tuple(a + b for a, b in zip(position, rotate(quaternion, tuple(value * v for v in axis))))
            elif joint.get('type') in ('revolute', 'continuous'):
                quaternion = multiply(quaternion, (math.cos(value / 2), *(math.sin(value / 2) * v for v in axis)))
            else:
                raise ValueError('Unsupported joint type in arm chain')
    position = tuple(a + b for a, b in zip(position, rotate(quaternion, tcp_offset)))
    norm = math.sqrt(sum(v * v for v in quaternion))
    quaternion = tuple(v / norm * (1 if quaternion[0] >= 0 else -1) for v in quaternion)
    links = {link.get('name'): link for link in tree.findall('link')}
    radii = []
    for body in wheel_bodies:
        cylinders = links[body].findall('collision/geometry/cylinder')
        if len(cylinders) != 1:
            raise ValueError('Each wheel must have exactly one cylindrical contact geometry')
        radii.append(float(cylinders[0].get('radius')))
    if not radii or radii[0] <= 0 or max(radii) - min(radii) > 1e-9:
        raise ValueError('Wheel contact radii must be positive and equal')
    return position, quaternion, radii[0]


_SIDES = ('fl', 'fr', 'rl', 'rr')
LEG_JOINTS = [f'{side}_{part}_joint' for side in _SIDES for part in ('hip', 'thigh', 'calf')]
WHEEL_JOINTS = [f'{side}_foot_joint' for side in _SIDES]
ARM_JOINTS = [f'piper_joint{i}' for i in range(1, 7)]
GRIPPER_JOINTS = ['piper_gripper_joint1', 'piper_gripper_joint2']
POLICY_JOINTS = LEG_JOINTS + WHEEL_JOINTS + ARM_JOINTS
POSITION_JOINTS = LEG_JOINTS + ARM_JOINTS + GRIPPER_JOINTS
ALL_JOINTS = POLICY_JOINTS + GRIPPER_JOINTS
BASE_BODY = 'base'
ARM_BASE_BODY = 'piper_base_link'
WHEEL_BODIES = [name.removesuffix('_joint') for name in WHEEL_JOINTS]


def _read_bundle(directory, filename, variant):
    profile = json.loads((directory / 'config/wqac_training.json').read_text())
    path = directory / 'urdf' / filename
    config = json.loads((directory / 'config/robot.json').read_text(encoding='utf-8'))
    calibration = json.loads((directory / 'config/robot_calibration.json').read_text(encoding='utf-8'))
    if config['leg_wheel_arm_joint_order'] != POLICY_JOINTS or config['gripper_joint_order'] != GRIPPER_JOINTS:
        raise ValueError(f'{variant} motor names or action order differ from the shared interface')
    joints = {node.get('name'): node for node in ET.parse(path).getroot().findall('joint')}
    wheel_signs = tuple(float(joints[name].find('axis').get('xyz').split()[1]) for name in WHEEL_JOINTS)
    if any(abs(sign) != 1.0 for sign in wheel_signs):
        raise ValueError('Expected wheels to rotate around their local Y axes')
    tcp = calibration['tcp']
    position, quaternion, radius = asset_geometry_defaults(
        path,
        ARM_BASE_BODY,
        tcp['parent_link'],
        config['default_joint_pos'],
        tcp['xyz_m'],
        WHEEL_BODIES,
    )
    asset = SimpleNamespace(
        VARIANT=variant,
        ASSET_DIR=directory,
        URDF_PATH=path,
        ROBOT_CONFIG=config,
        CALIBRATION=calibration,
        DEFAULT_JOINT_POS=config['default_joint_pos'],
        POLICY_JOINTS=POLICY_JOINTS,
        LEG_JOINTS=LEG_JOINTS,
        WHEEL_JOINTS=WHEEL_JOINTS,
        ARM_JOINTS=ARM_JOINTS,
        GRIPPER_JOINTS=GRIPPER_JOINTS,
        ALL_JOINTS=ALL_JOINTS,
        POSITION_JOINTS=POSITION_JOINTS,
        BASE_BODY=BASE_BODY,
        ARM_BASE_BODY=ARM_BASE_BODY,
        END_EFFECTOR_BODY=tcp['parent_link'],
        TCP_OFFSET=tuple(tcp['xyz_m']),
        WHEEL_BODIES=WHEEL_BODIES,
        WHEEL_FORWARD_SIGNS=wheel_signs,
        DEFAULT_TCP_POS_ARM_BASE=position,
        DEFAULT_TCP_QUAT=quaternion,
        WHEEL_RADIUS=radius,
        INITIAL_BASE_HEIGHT=profile['initial_base_height_m'],
        TRAINING_PROFILE=profile,
    )
    if variant == 'w2-arm':
        asset.MODEL_NAME = variant
        asset.CHASSIS_MOTOR_LIMITS = {
            name: (float(joints[name].find('limit').get('effort')), float(joints[name].find('limit').get('velocity')))
            for name in LEG_JOINTS + WHEEL_JOINTS
        }
    return asset


def load_w2_arm_spec():
    """Load the W2 chassis and directly mounted arm."""
    override = os.environ.get('WF_W2_ARM_ASSET_DIR')
    candidates = (
        [Path(override).expanduser()]
        if override
        else [parent / 'w2-arm' for parent in Path(__file__).resolve().parents]
    )
    for directory in candidates:
        if (directory / 'urdf/w2-arm.urdf').is_file():
            return _read_bundle(directory.resolve(), 'w2-arm.urdf', 'w2-arm')
    raise FileNotFoundError('Build w2-arm/ or set WF_W2_ARM_ASSET_DIR to its bundle directory')
