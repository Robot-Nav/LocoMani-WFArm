"""W2 model, arm kinematics and task frames."""

import xml.etree.ElementTree as ET

import torch

from . import torch_geometry as geometry
from .robot.arm_kinematics import ArmKinematics
from .robot.robot_spec import load_w2_arm_spec

robot_spec = load_w2_arm_spec


def arm_kinematics(robot):
    return ArmKinematics(
        robot.URDF_PATH, robot.ARM_BASE_BODY, robot.END_EFFECTOR_BODY, robot.ARM_JOINTS, robot.TCP_OFFSET
    )


def mount_pose(robot):
    """Read the fixed base-to-arm transform from the calibrated robot asset."""
    root = ET.parse(robot.URDF_PATH).getroot()
    parents = {joint.find('child').get('link'): joint for joint in root.findall('joint')}
    frames = []
    name = robot.ARM_BASE_BODY
    while name != robot.BASE_BODY:
        joint = parents[name]
        if joint.get('type') != 'fixed':
            raise ValueError('The arm mounting transform must be fixed')
        origin = joint.find('origin')
        xyz = [float(x) for x in origin.get('xyz', '0 0 0').split()]
        rpy = torch.tensor([float(x) for x in origin.get('rpy', '0 0 0').split()])
        frames.append((torch.tensor(xyz), geometry.from_euler(*rpy)))
        name = joint.find('parent').get('link')
    pos, quat = torch.zeros(3), torch.tensor([1.0, 0.0, 0.0, 0.0])
    for offset, rotation in reversed(frames):
        pos = pos + geometry.rotate(quat, offset)
        quat = geometry.multiply(quat, rotation)
    return pos, quat


def validate_goal(target):
    target = torch.as_tensor(target, dtype=torch.float32, device='cpu')
    if target.shape != (7,) or not target.isfinite().all() or target[2] <= 0:
        raise ValueError('A goal needs finite xyz in metres above the floor and a wxyz quaternion')
    norm = target[3:].norm()
    if abs(norm - 1.0) > 1e-3:
        raise ValueError('Goal orientation must be a unit quaternion in wxyz order')
    return torch.cat((target[:3], target[3:] / norm))
