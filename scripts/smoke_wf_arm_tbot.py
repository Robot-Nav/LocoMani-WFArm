"""Check real WF-arm-tbot import, action wiring, resets, and finite simulation steps.

Run inside an Isaac Lab environment, for example:
python scripts/smoke_wf_arm_tbot.py --task WF-ARM-TBOT-Flat --num_envs 4 --steps 200 --headless
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="WF-ARM-TBOT-Flat", choices=("WF-ARM-TBOT-Flat", "WF-ARM-TBOT-WBC"))
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=200)
check_mode = parser.add_mutually_exclusive_group()
check_mode.add_argument(
    "--config_only", action="store_true", help="Validate all four task/PPO configs without creating physics",
)
check_mode.add_argument("--asset_only", action="store_true", help="Import URDF and check USD without stepping physics")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 1 or args.steps < 1:
    parser.error("--num_envs and --steps must be positive")
app = AppLauncher(args).app

import gymnasium as gym
import torch

from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

# Also support a checkout that has not yet been installed with pip -e.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/LocoMani-WFArm"))
import LeggedManip_Lab.tasks  # noqa: F401
from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import (
    ALL_JOINTS,
    ARM_JOINTS,
    GRIPPER_JOINTS,
    LEG_JOINTS,
    WHEEL_FORWARD_SIGNS,
    WHEEL_JOINTS,
)


def check_finite(observations):
    for name, value in observations.items():
        if not torch.isfinite(value).all():
            raise AssertionError(f"Non-finite observation group: {name}")


def check_action_wiring(env):
    robot = env.scene["robot"]
    assert robot.num_joints == len(ALL_JOINTS) == 24
    assert set(robot.joint_names) == set(ALL_JOINTS)
    assert env.action_manager.active_terms == ["legs", "wheels", "arm", "gripper"]
    assert env.action_manager.action_term_dim == [12, 4, 6, 1]
    position_ids, _ = robot.find_joints(LEG_JOINTS + ARM_JOINTS, preserve_order=True)
    wheel_ids, _ = robot.find_joints(WHEEL_JOINTS, preserve_order=True)
    finger_ids, _ = robot.find_joints(GRIPPER_JOINTS, preserve_order=True)
    actions = torch.zeros(env.num_envs, 23, device=env.device)
    for direction in (-1.0, 1.0):
        actions[:, 12:16] = direction
        actions[:, 22] = direction
        env.action_manager.process_action(actions)
        env.action_manager.apply_action()
        expected = torch.tensor(WHEEL_FORWARD_SIGNS, device=env.device) * (12.0 * direction)
        torch.testing.assert_close(robot.data.joint_vel_target[:, wheel_ids], expected.expand(env.num_envs, -1))
        torch.testing.assert_close(
            robot.data.joint_pos_target[:, position_ids], robot.data.default_joint_pos[:, position_ids],
        )
        half_opening = 0.025 * (direction + 1.0)
        expected_fingers = torch.tensor([half_opening, -half_opening], device=env.device)
        torch.testing.assert_close(
            robot.data.joint_pos_target[:, finger_ids], expected_fingers.expand(env.num_envs, -1),
        )
    env.reset()


def main():
    if args.config_only:
        for mode in ("Flat", "WBC"):
            for suffix in ("", "-Play"):
                task = f"WF-ARM-TBOT-{mode}{suffix}"
                cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
                agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
                cfg.validate()
                agent.validate()
                assert cfg.commands.ee_pose.world_height == (mode == "WBC")
                assert cfg.observations.policy.tcp_state.params["world_height"] == (mode == "WBC")
                assert cfg.observations.critic.tcp_state.params["world_height"] == (mode == "WBC")
                assert cfg.actions.wheels.joint_names == WHEEL_JOINTS
                print(f"[PASS] {task}: registered environment and PPO configuration validate", flush=True)
        return
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if args.asset_only:
        import omni.usd
        from pxr import Usd, UsdPhysics

        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
        stage.DefinePrim("/World", "Xform")
        robot = cfg.scene.robot.spawn.func("/World/Robot", cfg.scene.robot.spawn)
        joints = [UsdPhysics.Joint(prim) for prim in Usd.PrimRange(robot) if prim.IsA(UsdPhysics.Joint)]
        movable = [joint for joint in joints if not joint.GetPrim().IsA(UsdPhysics.FixedJoint)]
        bodies = [prim for prim in Usd.PrimRange(robot) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        assert len(movable) == 24 and len(bodies) == 29 and len(joints) == 28
        for joint in joints:
            parent = joint.GetBody0Rel().GetTargets()[0]
            child = joint.GetBody1Rel().GetTargets()[0]
            assert child in UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(parent)).GetFilteredPairsRel().GetTargets()
            assert joint.GetCollisionEnabledAttr().Get() is False
        print("[PASS] URDF import: 24 movable joints, 29 rigid bodies, 28 adjacent collision pairs", flush=True)
        return
    cfg.seed = 42
    cfg.observations.policy.enable_corruption = False
    cfg.events.reset_joints.params["position_range"] = (0.0, 0.0)
    env = gym.make(args.task, cfg=cfg)
    try:
        base = env.unwrapped
        observations, _ = env.reset()
        check_finite(observations)
        assert observations["policy"].shape == (args.num_envs, 273)
        assert observations["critic"].shape == (args.num_envs, 122)
        check_action_wiring(base)
        actions = torch.zeros(args.num_envs, 23, device=base.device)
        failures = 0
        with torch.inference_mode():
            for _ in range(args.steps):
                observations, rewards, terminated, truncated, _ = env.step(actions)
                check_finite(observations)
                assert torch.isfinite(rewards).all(), "Non-finite reward"
                robot = base.scene["robot"]
                assert torch.isfinite(robot.data.joint_pos).all(), "Non-finite joint position"
                assert torch.isfinite(robot.data.joint_vel).all(), "Non-finite joint velocity"
                failures += int(terminated.sum().item())
                for name in ("ee_pose", "gripper_opening"):
                    assert torch.isfinite(base.command_manager.get_command(name)).all()
        if failures:
            raise AssertionError(f"Nominal zero-action stance had {failures} early terminations in {args.steps} steps")
        print(f"[PASS] {args.task}: 24 joints, 23 actions, policy=273, critic=122, {args.steps} finite steps")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
