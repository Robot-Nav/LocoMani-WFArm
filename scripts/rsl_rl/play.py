# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many policy steps.")
parser.add_argument("--wf_arm_demo", action="store_true", help="WF only: stand still and alternate TCP targets every 2 s.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
if args_cli.max_steps is not None and args_cli.max_steps <= 0:
    parser.error("--max_steps must be positive")
if args_cli.wf_arm_demo and not (args_cli.task or "").startswith("WF-ARM-TBOT-"):
    parser.error("--wf_arm_demo requires a WF-ARM-TBOT task")
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for installed RSL-RL version."""

import importlib.metadata as metadata

installed_version = metadata.version("rsl-rl-lib")

"""Rest everything follows."""

import inspect
import json
import os
import time

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

import isaaclab_rl.rsl_rl as rsl_rl_utils
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

RslRlBaseRunnerCfg = getattr(rsl_rl_utils, "RslRlBaseRunnerCfg", rsl_rl_utils.RslRlOnPolicyRunnerCfg)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import LeggedManip_Lab.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # handle deprecated configurations
    agent_cfg = cli_args.prepare_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        mode = "wbc" if "-WBC" in train_task_name else "flat"
        approved_path = os.path.abspath(os.path.join("logs", "wf_training_sequence", f"approved_{mode}.json"))
        if train_task_name.startswith("WF-ARM-TBOT-") and os.path.isfile(approved_path):
            with open(approved_path) as file:
                approval = json.load(file)
            if approval.get("status") == "revoked":
                raise ValueError(f"Checkpoint approval revoked: {approval.get('revocation_reason', approved_path)}")
            if approval["mode"] != mode:
                raise ValueError(f"Approved checkpoint mode mismatch: {approved_path}")
            resume_path = retrieve_file_path(approval["checkpoint"])
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    if train_task_name.startswith("WF-ARM-TBOT-"):
        from wf_training import configure_play_ranges
        from wf_policy import configure_policy

        configure_play_ranges(env_cfg, resume_path)
        configure_policy(agent_cfg, checkpoint=resume_path)

    if args_cli.wf_arm_demo:
        from wf_play import configure_arm_demo

        configure_arm_demo(env_cfg)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    load_parameters = inspect.signature(runner.load).parameters
    load_options = {}
    if "load_optimizer" in load_parameters:
        load_options["load_optimizer"] = False
    if "map_location" in load_parameters:
        load_options["map_location"] = env.unwrapped.device
    runner.load(resume_path, **load_options)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    policy_nn = next(
        (getattr(runner.alg, name) for name in ("actor", "policy", "actor_critic") if hasattr(runner.alg, name)),
        None,
    )

    # export the trained policy to JIT and ONNX formats
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    if callable(getattr(runner, "export_policy_to_jit", None)) and callable(
        getattr(runner, "export_policy_to_onnx", None)
    ):
        # Modern RSL-RL exports the actor and its observation processing itself.
        runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
        runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
    else:
        if policy_nn is None:
            raise RuntimeError("The installed RSL-RL runner exposes no policy module or policy export methods.")

        # extract the normalizer
        if hasattr(policy_nn, "actor_obs_normalizer"):
            normalizer = policy_nn.actor_obs_normalizer
        elif hasattr(policy_nn, "student_obs_normalizer"):
            normalizer = policy_nn.student_obs_normalizer
        else:
            normalizer = None

        # export to JIT and ONNX
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
        if getattr(policy_nn,'workspace_split',False):
            from wf_actor import export_workspace_onnx
            export_workspace_onnx(policy_nn,normalizer,os.path.join(export_model_dir,'policy.onnx'))
        else:
            export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")
        if train_task_name.startswith('WF-ARM-TBOT-'):
            import yaml
            from wf_training import ConfigLoader
            with open(os.path.join(log_dir,'params/env.yaml')) as file:
                contract=yaml.load(file,Loader=ConfigLoader)
            with open(os.path.join(export_model_dir,'policy.pt.contract.json'),'w') as file:
                json.dump(contract,file,indent=2)

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    timestep = 0
    if args_cli.wf_arm_demo:
        arm = env.unwrapped.scene["robot"]
        arm_ids = env.unwrapped.action_manager.get_term("arm")._joint_ids
        arm_min = arm.data.joint_pos[0, arm_ids].clone()
        arm_max = arm_min.clone()
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # print(obs["policy"])
            # env stepping
            obs, _, dones, _ = env.step(actions)
            # reset recurrent states for episodes that have terminated
            if callable(getattr(policy, "reset", None)):
                policy.reset(dones)
            elif callable(getattr(policy_nn, "reset", None)):
                policy_nn.reset(dones)
        timestep += 1
        if args_cli.wf_arm_demo:
            position = arm.data.joint_pos[0, arm_ids]
            arm_min = torch.minimum(arm_min, position)
            arm_max = torch.maximum(arm_max, position)
            if timestep % 100 == 0:
                tcp = env.unwrapped.command_manager.get_term("ee_pose")
                print(f"[WF arm] t={timestep * dt:.1f}s target={tcp.command[0, :3].tolist()} "
                      f"actual={tcp.current_pose()[0, :3].tolist()} "
                      f"joint_span_deg={torch.rad2deg(arm_max - arm_min).tolist()}", flush=True)
        if args_cli.video:
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break
        if args_cli.max_steps is not None and timestep >= args_cli.max_steps:
            break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
