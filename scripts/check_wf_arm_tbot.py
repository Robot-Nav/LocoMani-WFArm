#!/usr/bin/env python3
"""Validate the WF-arm-tbot training asset contract without Isaac Sim or NumPy."""

import importlib.util
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity():
    return [[float(row == column) for column in range(4)] for row in range(4)]


def matmul(left, right):
    return [[sum(left[row][k] * right[k][column] for k in range(4)) for column in range(4)] for row in range(4)]


def transform(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)):
    """URDF fixed-axis roll, pitch, yaw: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = rpy
    sr, sp, sy = math.sin(roll), math.sin(pitch), math.sin(yaw)
    cr, cp, cy = math.cos(roll), math.cos(pitch), math.cos(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, xyz[0]],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, xyz[1]],
        [-sp, cp * sr, cp * cr, xyz[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def origin_transform(element):
    if element is None:
        return identity()
    xyz = tuple(float(value) for value in element.get("xyz", "0 0 0").split())
    rpy = tuple(float(value) for value in element.get("rpy", "0 0 0").split())
    return transform(xyz, rpy)


def axis_rotation(axis, angle):
    length = math.sqrt(sum(value * value for value in axis))
    require(length > 0.0, "Zero joint rotation axis")
    x, y, z = (value / length for value in axis)
    c, s, d = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return [
        [c + x * x * d, x * y * d - z * s, x * z * d + y * s, 0.0],
        [y * x * d + z * s, c + y * y * d, y * z * d - x * s, 0.0],
        [z * x * d - y * s, z * y * d + x * s, c + z * z * d, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def forward_kinematics(robot, joint_pos, base_name):
    poses = {base_name: identity()}
    pending = list(robot.findall("joint"))
    while pending:
        progressed = False
        for joint in list(pending):
            parent = joint.find("parent").get("link")
            if parent not in poses:
                continue
            pose = matmul(poses[parent], origin_transform(joint.find("origin")))
            if joint.get("type") != "fixed":
                axis = tuple(float(value) for value in joint.find("axis").get("xyz").split())
                value = joint_pos[joint.get("name")]
                if joint.get("type") == "prismatic":
                    motion = transform(tuple(component * value for component in axis))
                else:
                    motion = axis_rotation(axis, value)
                pose = matmul(pose, motion)
            poses[joint.find("child").get("link")] = pose
            pending.remove(joint)
            progressed = True
        require(progressed, "URDF has an unreachable joint or cyclic hierarchy")
    return poses


def relative_pose(parent, child):
    inverse = identity()
    for row in range(3):
        for column in range(3):
            inverse[row][column] = parent[column][row]
        inverse[row][3] = -sum(parent[k][row] * parent[k][3] for k in range(3))
    return matmul(inverse, child)


def check_tcp(spec, poses):
    tcp = spec.CALIBRATION["tcp"]
    require(tuple(tcp["rpy_rad"]) == (0.0, 0.0, 0.0), "TCP rotation offset requires corresponding MDP support")
    actual = relative_pose(
        poses[spec.ARM_BASE_BODY],
        matmul(poses[spec.END_EFFECTOR_BODY], transform(spec.TCP_OFFSET, tcp["rpy_rad"])),
    )
    expected_pos = spec.DEFAULT_TCP_POS_ARM_BASE
    require(
        max(abs(actual[row][3] - expected_pos[row]) for row in range(3)) < 2.0e-7,
        f"DEFAULT_TCP_POS_ARM_BASE disagrees with URDF FK: {[actual[row][3] for row in range(3)]}",
    )
    w, x, y, z = spec.DEFAULT_TCP_QUAT
    require(abs(w * w + x * x + y * y + z * z - 1.0) < 1.0e-6, "DEFAULT_TCP_QUAT must be a unit quaternion")
    expected_rotation = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    require(
        max(abs(actual[row][col] - expected_rotation[row][col]) for row in range(3) for col in range(3)) < 2.0e-7,
        "DEFAULT_TCP_QUAT disagrees with URDF forward kinematics (expected w,x,y,z)",
    )


def check_wheels(spec, links, joints, poses):
    clearances = []
    for index, name in enumerate(spec.WHEEL_JOINTS):
        joint = joints[name]
        require(joint.get("type") == "continuous", f"Wheel {name} must be continuous")
        axis = [float(value) for value in joint.find("axis").get("xyz").split()]
        pose = poses[joint.find("child").get("link")]
        axis_base = [sum(pose[row][col] * axis[col] for col in range(3)) for row in range(3)]
        require(
            abs(axis_base[0]) < 1.0e-6 and abs(axis_base[2]) < 1.0e-6
            and abs(axis_base[1] * spec.WHEEL_FORWARD_SIGNS[index] - 1.0) < 1.0e-6,
            f"Wheel forward sign is wrong for {name}: base-frame axis={axis_base}",
        )
        link = links[joint.find("child").get("link")]
        cylinders = [
            collision for collision in link.findall("collision") if collision.find("geometry/cylinder") is not None
        ]
        require(len(cylinders) == 1, f"Expected one cylindrical contact geometry on {name}")
        collision = cylinders[0]
        cylinder = collision.find("geometry/cylinder")
        radius, length = float(cylinder.get("radius")), float(cylinder.get("length"))
        require(abs(radius - spec.WHEEL_RADIUS) < 1.0e-9, f"Wheel radius differs from WHEEL_RADIUS on {name}")
        collision_pose = matmul(pose, origin_transform(collision.find("origin")))
        normal_z = collision_pose[2][2]
        vertical_extent = radius * math.sqrt(max(0.0, 1.0 - normal_z * normal_z)) + 0.5 * length * abs(normal_z)
        clearance = spec.INITIAL_BASE_HEIGHT + collision_pose[2][3] - vertical_extent
        require(clearance > 0.0, f"Initial wheel {name} penetrates the ground: clearance={clearance:.6f} m")
        clearances.append(clearance)
    return clearances


def main():
    project_root = Path(__file__).resolve().parents[1]
    spec_path = project_root / "source/LocoMani-WFArm/LeggedManip_Lab/assets/wf_arm_tbot/robot_spec.py"
    module_spec = importlib.util.spec_from_file_location("wf_arm_tbot_spec", spec_path)
    spec = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(spec)

    bundle_check = subprocess.run(
        [sys.executable, str(spec.ASSET_DIR / "tools/check_assets.py")], capture_output=True, text=True, check=False,
    )
    require(
        bundle_check.returncode == 0,
        f"Robot bundle integrity check failed:\n{bundle_check.stderr or bundle_check.stdout}",
    )
    bundle_report = json.loads(bundle_check.stdout)
    require(bundle_report["status"] == "passed", "Robot bundle integrity check did not report success")

    robot = ET.parse(spec.URDF_PATH).getroot()
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = {joint.get("name"): joint for joint in robot.findall("joint") if joint.get("type") != "fixed"}
    expected_legs = [f"{leg}_{part}_joint" for leg in ("fl", "fr", "rl", "rr") for part in ("hip", "thigh", "calf")]
    expected_wheels = [f"{leg}_foot_joint" for leg in ("fl", "fr", "rl", "rr")]
    expected_arm = [f"piper_joint{index}" for index in range(1, 7)]
    expected_gripper = ["piper_gripper_joint1", "piper_gripper_joint2"]
    require(spec.LEG_JOINTS == expected_legs, "Leg policy order must be FL/FR/RL/RR, hip/thigh/calf")
    require(spec.WHEEL_JOINTS == expected_wheels, "Wheel policy order must be FL/FR/RL/RR")
    require(spec.ARM_JOINTS == expected_arm, "Arm policy order must be piper_joint1..6")
    require(spec.GRIPPER_JOINTS == expected_gripper, "Unexpected gripper joint order")
    require(
        len(joints) == 24 and set(spec.ALL_JOINTS) == set(joints),
        "Expected exactly the 24 configured movable joints",
    )
    require(
        spec.POSITION_JOINTS == expected_legs + expected_arm + expected_gripper,
        "Position observation order changed",
    )
    require(set(spec.DEFAULT_JOINT_POS) == set(joints), "Default pose must cover every movable joint exactly once")
    require(spec.ROBOT_CONFIG["policy_action_dim"] == 23, "Policy action dimension must be 23")
    expected_groups = [([0, 11], "leg_position"), ([12, 15], "wheel_velocity_rad_s"),
                       ([16, 21], "arm_position"), ([22, 22], "gripper_total_opening_m")]
    groups = [(group["indices"], group["control"]) for group in spec.ROBOT_CONFIG["action_groups"]]
    require(
        groups == expected_groups,
        "Action groups must be 12 leg positions + 4 wheel speeds + 6 arm positions + 1 opening",
    )
    for body in (spec.BASE_BODY, spec.ARM_BASE_BODY, spec.END_EFFECTOR_BODY, *spec.WHEEL_BODIES):
        require(body in links, f"Configured body does not exist in the physical URDF: {body}")
    for name, joint in joints.items():
        value = spec.DEFAULT_JOINT_POS[name]
        require(math.isfinite(value), f"Nonfinite default position: {name}")
        limit = joint.find("limit")
        require(
            float(limit.get("effort")) > 0.0 and float(limit.get("velocity")) > 0.0,
            f"Invalid effort/velocity limit: {name}",
        )
        if joint.get("type") != "continuous":
            require(
                float(limit.get("lower")) <= value <= float(limit.get("upper")),
                f"Default position outside URDF limits: {name}",
            )
    finger1, finger2 = (spec.DEFAULT_JOINT_POS[name] for name in spec.GRIPPER_JOINTS)
    require(
        abs(finger1 + finger2) < 1.0e-9 and 0.0 <= finger1 - finger2 <= 0.1,
        "Default gripper must use symmetric opening",
    )
    poses = forward_kinematics(robot, spec.DEFAULT_JOINT_POS, spec.BASE_BODY)
    check_tcp(spec, poses)
    clearances = check_wheels(spec, links, joints, poses)
    print(f"PASS: WF-arm-tbot bundle integrity ({bundle_report['verified_copied_files']} copied-file hashes).")
    print("PASS: 24 joint defaults/limits, 23-action order, wheel geometry/signs, body names and TCP FK.")
    print(f"Initial wheel ground clearances: {', '.join(f'{value:.5f}' for value in clearances)} m")
    print(f"Asset bundle: {spec.ASSET_DIR}")
    print("This check validates assets and conventions; run the Isaac Lab smoke test to validate simulation/training.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ET.ParseError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
