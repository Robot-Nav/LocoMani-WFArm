"""Portable WF-arm-tbot asset paths and policy joint order (no simulator imports).

The bundle's ``config/robot.json`` is the action/default-pose source of truth.
Set ``WF_ARM_TBOT_ASSET_DIR`` when using a copy installed outside this checkout.
"""

import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET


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
        return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v)

    def rotate(quaternion, vector):
        conjugate = (quaternion[0], *(-v for v in quaternion[1:]))
        return multiply(multiply(quaternion, (0., *vector)), conjugate)[1:]

    position, quaternion = (0., 0., 0.), (1., 0., 0., 0.)
    for joint in reversed(chain):
        origin = joint.find('origin')
        xyz = tuple(float(v) for v in origin.get('xyz', '0 0 0').split()) if origin is not None else (0.,)*3
        rpy = tuple(float(v) for v in origin.get('rpy', '0 0 0').split()) if origin is not None else (0.,)*3
        position = tuple(a+b for a, b in zip(position, rotate(quaternion, xyz)))
        r, p, y = (value/2 for value in rpy)
        cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
        quaternion = multiply(quaternion, (cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                                           cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy))
        if joint.get('type') != 'fixed':
            axis_node = joint.find('axis')
            axis = tuple(float(v) for v in axis_node.get('xyz', '1 0 0').split()) if axis_node is not None else (1., 0., 0.)
            norm = math.sqrt(sum(v*v for v in axis))
            if norm <= 0:
                raise ValueError('Joint axis must be nonzero')
            axis = tuple(v/norm for v in axis)
            value = joint_positions[joint.get('name')]
            if joint.get('type') == 'prismatic':
                position = tuple(a+b for a, b in zip(position, rotate(quaternion, tuple(value*v for v in axis))))
            elif joint.get('type') in ('revolute', 'continuous'):
                quaternion = multiply(quaternion, (math.cos(value/2), *(math.sin(value/2)*v for v in axis)))
            else:
                raise ValueError('Unsupported joint type in arm chain')
    position = tuple(a+b for a, b in zip(position, rotate(quaternion, tcp_offset)))
    norm = math.sqrt(sum(v*v for v in quaternion))
    quaternion = tuple(v/norm*(1 if quaternion[0] >= 0 else -1) for v in quaternion)
    links = {link.get('name'): link for link in tree.findall('link')}
    radii = []
    for body in wheel_bodies:
        cylinders = links[body].findall('collision/geometry/cylinder')
        if len(cylinders) != 1:
            raise ValueError('Each wheel must have exactly one cylindrical contact geometry')
        radii.append(float(cylinders[0].get('radius')))
    if not radii or radii[0] <= 0 or max(radii)-min(radii) > 1e-9:
        raise ValueError('Wheel contact radii must be positive and equal')
    return position, quaternion, radii[0]


def _find_asset_dir() -> Path:
    override = os.environ.get("WF_ARM_TBOT_ASSET_DIR")
    candidates = [Path(override).expanduser()] if override else [
        parent / "wf-arm-tbot" for parent in Path(__file__).resolve().parents
    ]
    for candidate in candidates:
        if (candidate / "urdf/wf-arm-tbot_isaaclab.urdf").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "WF-arm-tbot bundle not found. Keep wf-arm-tbot/ in the repository root "
        "or set WF_ARM_TBOT_ASSET_DIR to the bundle directory."
    )


ASSET_DIR = _find_asset_dir()
URDF_PATH = ASSET_DIR / "urdf/wf-arm-tbot_isaaclab.urdf"
ROBOT_CONFIG = json.loads((ASSET_DIR / "config/robot.json").read_text(encoding="utf-8"))
CALIBRATION = json.loads((ASSET_DIR / "config/robot_calibration.json").read_text(encoding="utf-8"))

POLICY_JOINTS = ROBOT_CONFIG["leg_wheel_arm_joint_order"]
LEG_JOINTS = POLICY_JOINTS[:12]
WHEEL_JOINTS = POLICY_JOINTS[12:16]
ARM_JOINTS = POLICY_JOINTS[16:22]
GRIPPER_JOINTS = ROBOT_CONFIG["gripper_joint_order"]
POSITION_JOINTS = LEG_JOINTS + ARM_JOINTS + GRIPPER_JOINTS
ALL_JOINTS = POLICY_JOINTS + GRIPPER_JOINTS
DEFAULT_JOINT_POS = dict(ROBOT_CONFIG["default_joint_pos"])

BASE_BODY = "base"
ARM_BASE_BODY = "piper_base_link"
END_EFFECTOR_BODY = CALIBRATION["tcp"]["parent_link"]
TCP_OFFSET = tuple(CALIBRATION["tcp"]["xyz_m"])
WHEEL_BODIES = [name.removesuffix("_joint") for name in WHEEL_JOINTS]
# The left wheels rotate about -Y; the right wheels rotate about +Y.
WHEEL_FORWARD_SIGNS = (-1.0, 1.0, -1.0, 1.0)

# The private model supplies wheel geometry and the default arm-base TCP pose.
# Quaternions use wxyz; no asset-derived FK coordinates are embedded in source.
DEFAULT_TCP_POS_ARM_BASE, DEFAULT_TCP_QUAT, WHEEL_RADIUS = asset_geometry_defaults(
    URDF_PATH, ARM_BASE_BODY, END_EFFECTOR_BODY, DEFAULT_JOINT_POS, TCP_OFFSET, WHEEL_BODIES,
)
INITIAL_BASE_HEIGHT = 0.53
