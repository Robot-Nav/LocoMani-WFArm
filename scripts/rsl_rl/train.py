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

"""Script to train RL agent with RSL-RL."""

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
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--wf_stage", choices=("stable", "speed", "wbc"), default=None)
parser.add_argument("--wf_speed_limit", type=float, default=0.2)
parser.add_argument("--wf_yaw_limit", type=float, default=None, help="WF: keep yaw range independent of the linear speed curriculum")
parser.add_argument("--wf_bounded_policy", action="store_true", help="WF: tanh bound actor means to avoid clipped-action dead zones")
parser.add_argument("--wf_yaw_assistance", type=float, default=0.,
                    help="WF: training-only turn assistance [0,1]; deterministic inference is always unassisted")
parser.add_argument("--wf_transfer_profile", action="store_true",
                    help="WBC: fine-tune an affine-converted base policy with low exploration and fresh optimizer on initial transfer")
parser.add_argument('--wf_arm_workspace',type=float,default=None,help='Folded-home workspace curriculum fraction (0,1]')
parser.add_argument('--wf_workspace_file',type=str,default=None,help='Versioned collision-checked workspace bank; legacy bank remains intact')
parser.add_argument('--wf_workspace_boundary_fraction',type=float,default=None,help='Optional fraction of non-home training goals sampled from geometric workspace boundaries')
parser.add_argument('--wf_workspace_base_checkpoint',type=str,default=None,help='Initialize base features only; new arm/action contract and fresh optimizer')
parser.add_argument('--wf_workspace_rehearsal',type=str,default=None,help='Training-only frozen reference to retain learned arm/base behavior during PPO')
parser.add_argument('--wf_static_base_replay',type=str,help='Measured successful zero-command states for bounded training-only retention')
parser.add_argument('--wf_static_base_reference',type=str,help='Exact frozen actor that generated the successful static replay')
parser.add_argument('--wf_standstill_refinement',action='store_true',help='Refine physical zero-command wheel and chassis motion with strict stationary audits')
parser.add_argument('--wf_leg_reset_range',type=float,default=None,help='Optional folded-workspace leg reset perturbation in radians; arm starts at zero')
parser.add_argument('--wf_sensor_noise_scale',type=float,default=None,help='Optional folded-workspace observation-noise scale [.05,1]; physical rewards and acceptance remain fixed')
parser.add_argument('--wf_lateral_limit',type=float,default=None,help='Train a unified locomotion policy with lateral commands; no programmed gait')
parser.add_argument('--wf_headwise_updates',action='store_true',help='Experimental per-head gradient clipping and learning rates for WF joint refinement')
parser.add_argument('--wf_adaptive_variance',action='store_true',help='Adapt exploration variance learning separately from mean heads, retaining total head KL guards')
parser.add_argument('--wf_task_advantage_normalization',action='store_true',help='Bounded rest/moving advantage normalization; shared whole-body rewards remain unchanged')
parser.add_argument('--wf_td3',action='store_true',help='Optional asymmetric TD3 comparison with the same deployable WF actor')
parser.add_argument('--wf_robust_arm_ik',action='store_true',help='Versioned bounded refinement of inaccurate joint-goal references; motor policy remains learned')
parser.add_argument('--wf_directional_arm_ik',action='store_true',help='Versioned direction-preserving trust-region refinement of arm references')
parser.add_argument('--wf_mujoco_envs',type=int,default=0,help='Optional additional MuJoCo environments sharing the same PPO policy; no actor engine identifier')
parser.add_argument('--wf_balance_physics_domains',action='store_true',help='Give Isaac and MuJoCo equal PPO objective weight regardless of batch count')
parser.add_argument('--wf_balance_observer_domains',action='store_true',help='Also give both physical domains equal velocity-estimation supervision weight; labels remain training-only')
parser.add_argument('--wf_parallel_physics',action='store_true',help='Overlap independent Isaac/MuJoCo stepping and join before each policy tick')
parser.add_argument('--wf_base_height_weight',type=float,default=None,help='Optional negative base-height reward weight; keep its existing target and physical gates')
parser.add_argument('--wf_tcp_position_std',type=float,default=None,help='Optional TCP reward precision scale in metres; keep the command trajectory and physical gates')
parser.add_argument('--wf_desynchronize_rollouts',action='store_true',help='Discard a physical warmup to stagger mixed training episodes while retaining actual home resets')
parser.add_argument('--wf_transactional_updates',action='store_true',help='Reject oversized actor optimizer steps and restore their Adam state')
parser.add_argument('--wf_backtracking_updates',action='store_true',help='Shrink oversized actor proposals within the same KL limit before rejecting them')
parser.add_argument('--wf_initial_wheel_std_scale',type=float,default=None,help='Scale wheel exploration once at initialization [.01,1]; do not repeat on continuation')
parser.add_argument('--wf_initial_leg_std_scale',type=float,default=None,help='Optional base-home precision pilot only: scale initial leg sampling spread [.01,1], without a floor or gait override')
parser.add_argument('--wf_lateral_initialize',action='store_true',help='Initialize previously unused vy inputs once when starting the lateral curriculum')
parser.add_argument('--wf_mild_terrain',action='store_true',help='70% flat, 20% gentle undulations, 10% slopes up to 3 degrees; no gait schedule or CTS replacement')
parser.add_argument('--wf_balanced_refinement',action='store_true',help='Bound auxiliary gradients per head and retain learned old commands while learning new tasks')
parser.add_argument('--wf_freeze_arm',action='store_true',help='Retain the learned arm network during initial whole-body base refinement; arm still follows task goals')
parser.add_argument('--wf_base_home_training',action='store_true',help='Qualify the free base first: command arm home, freeze its neural head and velocity observer; preserve arm mass and normal actuator control')
parser.add_argument('--wf_continuous_refinement',action='store_true',help='One continuous warm-start PPO run: retain the arm servo with moving goals, use repository PPO defaults, and disable short-pilot optimizer/replay branches')
parser.add_argument('--wf_braking_curriculum',action='store_true',help='Base qualification only: more frequent command changes and zero-command recovery tasks, without changing actions or reward caps')
parser.add_argument('--wf_isaac_physics_profile',choices=['pgs_1ms_v1','pgs_half_ms_v1'],help='Explicit numerical integration refinement; preserves 50Hz control, gains, action limits and legacy checkpoints')
parser.add_argument('--wf_temporal_exploration',action='store_true',help='Experimental replayed temporal exploration context; no leg variance floor or inference changes')
parser.add_argument('--wf_privileged_teacher',action='store_true',help='Training-only whole-body teacher observes policy and critic groups; requires later student distillation')
parser.add_argument("--wf_minimum_wheel_force", type=float, default=None, help="WF: desired support load reserve per tire in N")
parser.add_argument("--wf_init_checkpoint", type=str, default=None,
                    help="WF: continue learning from an absolute checkpoint, retaining optimizer and normalizers.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument(
    "--ray-proc-id", "-rid", type=int, default=None, help="Automatically configured by Ray integration, otherwise None."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.wf_continuous_refinement:
    forbidden=('wf_base_home_training','wf_braking_curriculum','wf_headwise_updates','wf_adaptive_variance',
        'wf_task_advantage_normalization','wf_transactional_updates','wf_backtracking_updates',
        'wf_td3','wf_privileged_teacher','wf_temporal_exploration','wf_workspace_rehearsal',
        'wf_static_base_replay','wf_static_base_reference','wf_mujoco_envs',
        'wf_initial_wheel_std_scale','wf_initial_leg_std_scale')
    if (any(getattr(args_cli,key) for key in forbidden) or not args_cli.wf_freeze_arm
            or not args_cli.wf_balanced_refinement or not args_cli.wf_init_checkpoint
            or args_cli.wf_arm_workspace is None):
        parser.error('Continuous refinement requires an initialized frozen arm with moving workspace goals; no short-pilot, replay or custom optimizer branches')
if (bool(args_cli.wf_static_base_replay)!=bool(args_cli.wf_static_base_reference)
        or args_cli.wf_static_base_replay and (not args_cli.wf_workspace_rehearsal or not args_cli.wf_balanced_refinement or args_cli.wf_td3)):
    parser.error('Static retention requires paired replay/reference, bounded PPO and a moving rehearsal reference')
if args_cli.wf_braking_curriculum and not args_cli.wf_base_home_training:
    parser.error('Braking task curriculum requires explicit base-home qualification')
if args_cli.wf_initial_leg_std_scale is not None and (not args_cli.wf_base_home_training or not .01<=args_cli.wf_initial_leg_std_scale<=1.):
    parser.error('Initial leg noise scaling is restricted to explicit base-home precision pilots in [.01,1]')
if args_cli.wf_base_home_training:
    if (args_cli.wf_arm_workspace is None or not args_cli.wf_init_checkpoint
            or not args_cli.wf_balanced_refinement or args_cli.wf_lateral_limit is None
            or args_cli.wf_td3 or args_cli.wf_privileged_teacher):
        parser.error('Base qualification requires initialized deployable folded-workspace PPO and balanced locomotion')
    args_cli.wf_freeze_arm=True

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import logging
import inspect
import json
import os
import time
from datetime import datetime
from pathlib import Path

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
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

import isaaclab_rl.rsl_rl as rsl_rl_utils
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

RslRlBaseRunnerCfg = getattr(rsl_rl_utils, "RslRlBaseRunnerCfg", rsl_rl_utils.RslRlOnPolicyRunnerCfg)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# import logger
logger = logging.getLogger(__name__)

import LeggedManip_Lab.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )
    if args_cli.wf_base_home_training:
        agent_cfg.save_interval=min(agent_cfg.save_interval,25)

    # handle deprecated configurations
    agent_cfg = cli_args.prepare_rsl_rl_cfg(agent_cfg, installed_version)
    if args_cli.wf_transfer_profile and (not args_cli.wf_bounded_policy or args_cli.wf_yaw_assistance):
        raise ValueError("The WF transfer profile requires bounded means and zero external yaw assistance")
    if args_cli.wf_bounded_policy:
        if not (args_cli.task or "").startswith("WF-ARM-TBOT-"):
            raise ValueError("--wf_bounded_policy requires a WF task")
        from wf_policy import configure_policy
        configure_policy(agent_cfg, bounded=True,
                         wheel_min_std=.1 if args_cli.wf_transfer_profile else (.3 if args_cli.wf_speed_limit <= .2 else .1),
                         yaw_assistance=args_cli.wf_yaw_assistance)
    elif args_cli.wf_yaw_assistance:
        raise ValueError("--wf_yaw_assistance requires --wf_bounded_policy")

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device
    if args_cli.wf_stage:
        from wf_training import configure_stage

        configure_stage(env_cfg, args_cli.task, args_cli.wf_stage, args_cli.wf_speed_limit, args_cli.wf_yaw_limit)
    elif args_cli.wf_yaw_limit is not None:
        raise ValueError("--wf_yaw_limit requires --wf_stage")
    if args_cli.wf_transfer_profile:
        from wf_training import configure_transfer_profile
        configure_transfer_profile(env_cfg, args_cli.task, args_cli.wf_stage)
    if args_cli.wf_minimum_wheel_force is not None:
        if not (args_cli.task or "").startswith("WF-ARM-TBOT-"):
            raise ValueError("--wf_minimum_wheel_force requires a WF task")
        from wf_training import configure_support_reserve
        configure_support_reserve(env_cfg, args_cli.wf_minimum_wheel_force)
    if args_cli.wf_workspace_boundary_fraction is not None and args_cli.wf_arm_workspace is None:
        raise ValueError('Workspace boundary sampling requires the folded workspace profile')
    if args_cli.wf_arm_workspace is not None:
        from wf_training import configure_folded_workspace
        configure_folded_workspace(env_cfg,args_cli.wf_arm_workspace,args_cli.wf_workspace_file)
        if args_cli.wf_base_home_training:
            from wf_training import configure_base_home_training
            configure_base_home_training(env_cfg)
        if args_cli.wf_workspace_boundary_fraction is not None:
            if not 0.<=args_cli.wf_workspace_boundary_fraction<=1.:raise ValueError('Workspace boundary fraction must be in [0,1]')
            env_cfg.commands.ee_pose.boundary_fraction=args_cli.wf_workspace_boundary_fraction
        # Refine an already trained pose map without destabilizing its base.
        agent_cfg.algorithm.learning_rate=3e-5
        agent_cfg.algorithm.schedule='fixed'
        agent_cfg.algorithm.entropy_coef=.001
        if args_cli.wf_standstill_refinement:
            from wf_training import configure_standstill_refinement
            configure_standstill_refinement(env_cfg)
    if args_cli.wf_workspace_base_checkpoint and (args_cli.wf_arm_workspace is None or args_cli.wf_init_checkpoint or agent_cfg.resume):
        raise ValueError('Workspace base initialization requires the folded profile and no resume checkpoint')
    if args_cli.wf_adaptive_variance and not args_cli.wf_headwise_updates:
        raise ValueError('Adaptive variance requires WF headwise refinement')
    if args_cli.wf_task_advantage_normalization and not args_cli.wf_headwise_updates:
        raise ValueError('Task advantage normalization requires WF headwise refinement')
    if args_cli.wf_initial_wheel_std_scale is not None and not args_cli.wf_headwise_updates:
        raise ValueError('Wheel exploration initialization requires WF headwise refinement')
    robustness_refinement=None
    if args_cli.wf_leg_reset_range is not None or args_cli.wf_sensor_noise_scale is not None:
        if args_cli.wf_arm_workspace is None:raise ValueError('Robustness refinement requires the folded workspace profile')
        from wf_training import configure_robustness_refinement
        robustness_refinement=configure_robustness_refinement(
            env_cfg,args_cli.wf_leg_reset_range,args_cli.wf_sensor_noise_scale)
    if args_cli.wf_lateral_limit is not None:
        if args_cli.wf_arm_workspace is None:raise ValueError('Lateral training requires the folded WBC workspace profile')
        from wf_training import configure_unified_locomotion
        configure_unified_locomotion(env_cfg,args_cli.wf_lateral_limit)
        agent_cfg.policy.leg_min_std=0.
        agent_cfg.algorithm.learning_rate=1e-4
        agent_cfg.algorithm.schedule='fixed'
        if args_cli.wf_balanced_refinement:
            agent_cfg.policy.wheel_min_std=0.
            # Refinement already has a learned side-step. A large leg entropy
            # bonus can outweigh the bounded precision reward near rest.
            # Keep learned variance and its zero floor; lower only the bonus.
            agent_cfg.algorithm.entropy_coef=.001 if args_cli.wf_headwise_updates else .02 if args_cli.wf_freeze_arm else .01
            agent_cfg.algorithm.learning_rate=1e-4
            env_cfg.commands.base_velocity.rel_standing_envs=.25
            # Pure lateral tracking is acquired; increase continuous combined
            # commands while preserving straight, turn and exact-rest coverage.
            env_cfg.commands.base_velocity.moving_proportions=(.25,.15,.2,.4)
            env_cfg.commands.base_velocity.mixed_plane_proportions=(1/3,1/3,1/3)
            from isaaclab.managers import RewardTermCfg
            from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp
            env_cfg.rewards.lateral_velocity_error=RewardTermCfg(func=mdp.lateral_velocity_error,weight=-.5,
                params={'command_name':'base_velocity','scale':args_cli.wf_lateral_limit})
            if args_cli.wf_headwise_updates:
                env_cfg.rewards.command_progress=RewardTermCfg(func=mdp.command_progress,weight=1.)
                # Align reward resolution with physical tracking tolerances.
                # The earlier broad widths still rewarded drifting arcs on
                # pure-turn commands. Support remains a soft total-force
                # objective, independent of contact count or leg sequence.
                env_cfg.rewards.track_lin_vel_xy_exp.params['std_x']=min(
                    env_cfg.rewards.track_lin_vel_xy_exp.params['std_x'],.25)
                env_cfg.rewards.track_ang_vel_z_exp.params['std']=min(
                    env_cfg.rewards.track_ang_vel_z_exp.params['std'],.2)
                env_cfg.rewards.total_support.weight=-6.
                env_cfg.rewards.wheel_slip.weight=-15.
                # The learned side-step now tracks, but diagnostic wheel spin
                # while unloaded still exceeds the physical gate. Penalize
                # only measured unsupported spin; no contact timing is chosen.
                env_cfg.rewards.wheel_air_spin.weight=-.2
            if not args_cli.wf_freeze_arm:
                # The actor receives end-effector commands, not the hidden IK
                # branch used to generate a training path.
                env_cfg.rewards.arm_reference=None
            # Increase resolution near the acceptance tolerance while keeping
            # the original total caps (.25 base + .1 wheels) and exact-zero mask.
            env_cfg.rewards.stationary_base_motion.params['precision_scale']=.005
            env_cfg.rewards.wheel_standstill.params['precision_scale']=.05
            if args_cli.wf_headwise_updates:
                env_cfg.rewards.stationary_base_motion.params['coarse_scale']=.05
                env_cfg.rewards.wheel_standstill.params['coarse_scale']=.5
    elif args_cli.wf_lateral_initialize:
        raise ValueError('--wf_lateral_initialize requires --wf_lateral_limit')
    if args_cli.wf_braking_curriculum:
        env_cfg.commands.base_velocity.rel_standing_envs=.4
        env_cfg.commands.base_velocity.resampling_time_range=(2.,4.)
        env_cfg.wf_braking_curriculum=True
    if args_cli.wf_mild_terrain:
        if args_cli.wf_lateral_limit is None:raise ValueError('Mild terrain requires the unified reward profile')
        from wf_training import configure_mild_terrain
        configure_mild_terrain(env_cfg)
        if args_cli.wf_balanced_refinement and not args_cli.wf_freeze_arm:
            from isaaclab.managers import EventTermCfg
            from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp
            env_cfg.events.small_push=EventTermCfg(func=mdp.small_velocity_push,mode='interval',
                interval_range_s=(8.,12.),params={'max_delta':.1})
    if args_cli.wf_base_height_weight is not None:
        import math
        if args_cli.wf_arm_workspace is None or not math.isfinite(args_cli.wf_base_height_weight) or args_cli.wf_base_height_weight>=0.:
            raise ValueError('Base-height refinement requires folded workspace training and a finite negative weight')
        env_cfg.rewards.base_height.weight=args_cli.wf_base_height_weight
    if args_cli.wf_tcp_position_std is not None:
        import math
        if args_cli.wf_arm_workspace is None or not math.isfinite(args_cli.wf_tcp_position_std) or args_cli.wf_tcp_position_std<=0.:
            raise ValueError('TCP reward precision requires folded workspace training and a finite positive scale')
        env_cfg.rewards.tcp_position.params['std']=args_cli.wf_tcp_position_std
    # check for invalid combination of CPU device with distributed training
    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError(
            "Distributed training is not supported when using CPU device. "
            "Please use GPU device (e.g., --device cuda) for distributed training."
        )

    if args_cli.wf_continuous_refinement:
        from wf_training import configure_continuous_refinement
        configure_continuous_refinement(env_cfg,agent_cfg)

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not
    # change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # set the IO descriptors export flag if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        logger.warning(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported."
        )
    # Resolve the source before gym.make: checkpoint versions can change the
    # observation semantics even when their tensor dimensions stay the same.
    if args_cli.wf_init_checkpoint:
        if not (args_cli.task or "").startswith("WF-ARM-TBOT-"):
            raise ValueError("--wf_init_checkpoint is only supported for WF tasks")
        resume_path = os.path.abspath(args_cli.wf_init_checkpoint)
    elif agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    physics_initialization_changed=False
    if (args_cli.task or '').startswith('WF-ARM-TBOT-'):
        wf_scripts=str(Path(__file__).resolve().parents[1])
        if wf_scripts not in sys.path:sys.path.insert(0,wf_scripts)
        from wf_physics import restore_saved_isaac_physics,apply_isaac_physics_profile
        source_physics_profile=None
        if args_cli.wf_init_checkpoint or agent_cfg.resume:
            import yaml
            from wf_training import ConfigLoader
            with open(Path(resume_path).parent/'params/env.yaml') as file:
                saved_physics=yaml.load(file,Loader=ConfigLoader)
            restore_saved_isaac_physics(env_cfg,saved_physics)
            source_physics_profile=saved_physics.get('wf_isaac_physics_profile')
        if args_cli.wf_isaac_physics_profile:
            apply_isaac_physics_profile(env_cfg,args_cli.wf_isaac_physics_profile)
            physics_initialization_changed=source_physics_profile!=args_cli.wf_isaac_physics_profile
    elif args_cli.wf_isaac_physics_profile:
        raise ValueError('WF numerical integration profiles require a WF task')
    if (args_cli.wf_init_checkpoint or agent_cfg.resume) and (args_cli.task or "").startswith("WF-ARM-TBOT-"):
        from wf_training import validate_checkpoint_frame,configure_observation_profile
        configure_observation_profile(env_cfg,resume_path)
        validate_checkpoint_frame(env_cfg, resume_path)
    if args_cli.wf_robust_arm_ik or args_cli.wf_directional_arm_ik:
        if not getattr(env_cfg,'wf_arm_joint_goal_observation',False):raise ValueError('Bounded IK refinement requires planned joint-goal observations')
        env_cfg.wf_arm_goal_solver=('bounded_dls_v3_directional' if args_cli.wf_directional_arm_ik or
            getattr(env_cfg,'wf_arm_goal_solver','')=='bounded_dls_v3_directional' else 'bounded_dls_v2')

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if (args_cli.task or "").startswith("WF-ARM-TBOT-") and not args_cli.wf_bounded_policy and (
        args_cli.wf_init_checkpoint or agent_cfg.resume
    ):
        from wf_policy import configure_policy
        configure_policy(agent_cfg, checkpoint=resume_path)
    elif (args_cli.task or '').startswith('WF-ARM-TBOT-') and (args_cli.wf_init_checkpoint or agent_cfg.resume):
        from wf_policy import restore_actor_architecture
        restore_actor_architecture(agent_cfg,resume_path)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    mixed_domains=None
    domain_weights=None
    if args_cli.wf_balance_physics_domains and not args_cli.wf_mujoco_envs:
        raise ValueError('Domain objective balancing requires mixed physics rollouts')
    if args_cli.wf_balance_observer_domains and (not args_cli.wf_balance_physics_domains or not args_cli.wf_workspace_rehearsal or args_cli.wf_td3):
        raise ValueError('Balanced observer supervision requires mixed balanced PPO with workspace rehearsal')
    if args_cli.wf_parallel_physics and not args_cli.wf_mujoco_envs:
        raise ValueError('Parallel independent physics requires mixed rollouts')
    if args_cli.wf_desynchronize_rollouts and (not args_cli.wf_mujoco_envs or args_cli.wf_arm_workspace is None or args_cli.wf_td3):
        raise ValueError('Physical episode warmup requires mixed folded-workspace PPO')
    if args_cli.wf_mujoco_envs:
        if not args_cli.wf_headwise_updates or not args_cli.wf_init_checkpoint or args_cli.wf_privileged_teacher or args_cli.wf_temporal_exploration:
            raise ValueError('Mixed physics requires deployable headwise WF refinement from a checkpoint')
        if args_cli.wf_sensor_noise_scale is None or args_cli.wf_leg_reset_range is None:
            raise ValueError('Mixed physics requires explicit matching sensor noise and leg reset settings')
        sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from wf_mixed_training import MixedWholeRobotEnv
        env=MixedWholeRobotEnv(env,resume_path,args_cli.wf_mujoco_envs,env_cfg.to_dict(),seed=agent_cfg.seed,
            sensor_noise_scale=args_cli.wf_sensor_noise_scale,parallel_physics=args_cli.wf_parallel_physics)
        mixed_domains=env.domain_contract
        env_cfg.wf_training_backend='isaac_mujoco_joint_ppo_v1'
        env_cfg.wf_mujoco_training_envs=args_cli.wf_mujoco_envs
        env_cfg.wf_parallel_physics=args_cli.wf_parallel_physics
        if args_cli.wf_balance_physics_domains:
            domain_weights=env.balanced_domain_weights()
            mixed_domains['isaac_objective_fraction']=.5;mixed_domains['mujoco_objective_fraction']=.5
            env_cfg.wf_balance_physics_domains=True
        env_cfg.wf_balance_observer_domains=args_cli.wf_balance_observer_domains
        mixed_domains['observer_supervision_balanced']=args_cli.wf_balance_observer_domains
        mixed_domains['observer_supervision_domain_fractions']=([.5,.5] if args_cli.wf_balance_observer_domains else [env.isaac_envs/env.num_envs,env.mujoco.num_envs/env.num_envs])
    if args_cli.wf_headwise_updates:
        agent_cfg.policy.maximum_body_std=.5
        agent_cfg.policy.wheel_state_noise=True;agent_cfg.policy.state_noise_actions=16
    if args_cli.wf_privileged_teacher:
        if not args_cli.wf_balanced_refinement:raise ValueError('Privileged teacher requires the WF balanced profile')
        agent_cfg.obs_groups['policy']=['policy','critic']
    temporal_exploration=None
    if args_cli.wf_temporal_exploration:
        if not args_cli.wf_balanced_refinement or args_cli.wf_lateral_limit is None:
            raise ValueError('Temporal exploration requires the WF balanced lateral profile')
        from wf_temporal_exploration import install_temporal_context
        temporal_exploration=install_temporal_context(env,rho=.95)
        temporal_exploration['conditional_mean_mixture_alpha']=.8
        agent_cfg.policy.temporal_exploration_alpha=.8
        agent_cfg.algorithm.learning_rate=5e-5

    # create runner from rsl-rl
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    if args_cli.wf_workspace_base_checkpoint:
        from wf_training import initialize_folded_base
        policy=getattr(runner.alg,'policy',getattr(runner.alg,'actor_critic',None))
        initialization=initialize_folded_base(policy,args_cli.wf_workspace_base_checkpoint)
        os.makedirs(log_dir,exist_ok=True)
        with open(os.path.join(log_dir,'workspace_initialization.json'),'w') as file:
            json.dump(initialization,file,indent=2)
    # load the checkpoint
    distribution_optimizer_reset=False
    if args_cli.wf_base_home_training:
        policy=runner.alg.policy
        if not hasattr(getattr(policy.actor,'base',None),'estimator') or not hasattr(policy.actor,'arm'):
            raise ValueError('Base qualification requires the split actor and existing velocity observer')
        for module in [policy.actor.arm,policy.actor.base.estimator]:
            for parameter in module.parameters():parameter.requires_grad_(False)
    if args_cli.wf_headwise_updates:
        if not args_cli.wf_balanced_refinement or args_cli.wf_freeze_arm and not args_cli.wf_base_home_training:
            raise ValueError('Headwise updates require unfrozen WF balanced joint refinement')
        from wf_grouped_ppo import install_headwise_optimizer
        install_headwise_optimizer(runner.alg,base_lr=1e-4,separate_critic=True,
            separate_variance=args_cli.wf_adaptive_variance)
    if args_cli.wf_init_checkpoint or agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        options = {}
        if physics_initialization_changed:options['load_optimizer']=False
        if args_cli.wf_td3:options['load_optimizer']=False
        if args_cli.wf_transfer_profile and os.path.isfile(os.path.join(os.path.dirname(resume_path), "transfer.json")):
            options["load_optimizer"] = False
        if args_cli.wf_arm_workspace is not None and os.path.isfile(os.path.join(os.path.dirname(resume_path),'workspace_supervised.json')):
            options['load_optimizer']=False
        if args_cli.wf_lateral_initialize:options['load_optimizer']=False
        if args_cli.wf_initial_wheel_std_scale is not None or args_cli.wf_initial_leg_std_scale is not None:
            options['load_optimizer']=False;distribution_optimizer_reset=True
        if args_cli.wf_headwise_updates:
            source_state=torch.load(resume_path,map_location='cpu',weights_only=True)
            import yaml
            with open(os.path.join(os.path.dirname(resume_path),'params/agent.yaml')) as file:
                source_policy=yaml.safe_load(file)['policy']
            if source_policy.get('maximum_body_std')!=agent_cfg.policy.maximum_body_std:
                options['load_optimizer']=False;distribution_optimizer_reset=True
            saved_optimizer=source_state.get('optimizer_state_dict',{})
            old_groups=saved_optimizer.get('param_groups',[]);new_groups=runner.alg.optimizer.param_groups
            layout_change=any(key.startswith('wheel_noise.') and (key not in source_state['model_state_dict'] or value.shape!=source_state['model_state_dict'][key].shape) for key,value in runner.alg.policy.state_dict().items())
            if layout_change or len(old_groups)!=len(new_groups) or any(len(a['params'])!=len(b['params']) for a,b in zip(old_groups,new_groups)):
                options['load_optimizer']=False;distribution_optimizer_reset=True
                print('[INFO]: New distribution parameters require a fresh optimizer; inherited mean actor is retained.')
        if "map_location" in inspect.signature(runner.load).parameters:
            options["map_location"] = agent_cfg.device
        runner.load(resume_path, **options)

    if args_cli.wf_balanced_refinement:
        runner.alg.learning_rate=agent_cfg.algorithm.learning_rate
        for group in runner.alg.optimizer.param_groups:
            if args_cli.wf_headwise_updates:
                ceiling=3e-5 if group['wf_group'] in ('arm','distribution') else 1e-4
                group['lr']=min(group['lr'],ceiling)
                group['wf_initial_lr']=ceiling
            else:group['lr']=agent_cfg.algorithm.learning_rate
    if args_cli.wf_transactional_updates:
        if not args_cli.wf_headwise_updates:raise ValueError('Transactional updates require WF headwise refinement')
        for group in runner.alg.optimizer.param_groups:
            if group.get('wf_group') in ('body','arm'):group['lr']=min(group['lr'],1e-6)
    if args_cli.wf_backtracking_updates and (not args_cli.wf_transactional_updates or args_cli.wf_td3):
        raise ValueError('Backtracking is an optional transactional PPO refinement')
    if args_cli.wf_headwise_updates:
        from wf_grouped_ppo import project_body_exploration
        project_body_exploration(runner.alg.policy)
    initial_wheel_exploration=None
    if args_cli.wf_initial_wheel_std_scale is not None:
        from wf_policy import scale_initial_wheel_exploration
        initial_wheel_exploration=scale_initial_wheel_exploration(runner.alg.policy,args_cli.wf_initial_wheel_std_scale)
    initial_leg_exploration=None
    if args_cli.wf_initial_leg_std_scale is not None:
        from wf_policy import scale_initial_leg_exploration
        initial_leg_exploration=scale_initial_leg_exploration(runner.alg.policy,args_cli.wf_initial_leg_std_scale)

    lateral_initialization=None
    if args_cli.wf_lateral_initialize:
        from wf_training import initialize_lateral_inputs
        lateral_initialization=initialize_lateral_inputs(runner.alg.policy,args_cli.wf_lateral_limit)

    if args_cli.wf_freeze_arm:
        policy=runner.alg.policy
        if not hasattr(policy.actor,'arm'):raise ValueError('Arm retention requires the split neural actor')
        for parameter in policy.actor.arm.parameters():parameter.requires_grad_(False)
        # Keep its sampling variance, without changing any task commands or means.
        std_parameter=policy.log_std if hasattr(policy,'log_std') else policy.std
        std_parameter.register_hook(lambda gradient:torch.cat((gradient[:16],torch.zeros_like(gradient[16:]))))

    if args_cli.wf_arm_workspace is not None:
        # Keep the actor's input scale stationary as the arm curriculum changes.
        # Inference/export already use these same frozen mean/std buffers.
        policy=getattr(runner.alg,'policy',getattr(runner.alg,'actor_critic',None))
        policy.actor_obs_normalizer.until=0
    td3=None
    if args_cli.wf_td3:
        if (args_cli.wf_arm_workspace is None or not args_cli.wf_init_checkpoint
                or not args_cli.wf_balanced_refinement or args_cli.wf_privileged_teacher
                or args_cli.wf_freeze_arm or args_cli.wf_temporal_exploration):
            raise ValueError('TD3 requires an initialized, unfrozen, nonprivileged whole-robot actor without temporal PPO exploration')
        from wf_td3 import WfTD3
        td3=WfTD3(runner,Path(args_cli.wf_init_checkpoint),
            Path(args_cli.wf_workspace_rehearsal or args_cli.wf_init_checkpoint),Path(log_dir),
            agent_cfg.max_iterations,seed=agent_cfg.seed)
        if args_cli.wf_mild_terrain:
            td3.reference.body_weight=0.;td3.reference.fixed=None
            td3.reference.record.update(fixed_body_replay=None,flat_body_reference_released_for_terrain=True)
        env_cfg.wf_training_algorithm='wf_asymmetric_td3_v1'
    grouped_ppo=None
    if args_cli.wf_balanced_refinement and (not args_cli.wf_freeze_arm or args_cli.wf_base_home_training) and not args_cli.wf_td3:
        from wf_grouped_ppo import install_grouped_ppo
        # The matched 500-update joint-surrogate comparison did not improve
        # full physical acceptance. Retain the better measured grouped variant.
        grouped_ppo=install_grouped_ppo(runner.alg,headwise=args_cli.wf_headwise_updates,
            joint_surrogate=False,variance_adaptive=args_cli.wf_adaptive_variance,
            task_advantage_normalization=args_cli.wf_task_advantage_normalization,
            transactional_updates=args_cli.wf_transactional_updates,domain_weights=domain_weights,
            backtracking_updates=args_cli.wf_backtracking_updates)
    rehearsal=td3.reference.record if td3 is not None else None
    if args_cli.wf_workspace_rehearsal and not args_cli.wf_td3:
        if args_cli.wf_arm_workspace is None:raise ValueError('Workspace rehearsal requires the folded workspace profile')
        from wf_rehearsal import install_rehearsal
        retain_lateral=not args_cli.wf_balanced_refinement
        reference_metadata={}
        reference_marker=os.path.join(os.path.dirname(args_cli.wf_workspace_rehearsal),'workspace_supervised.json')
        if os.path.isfile(reference_marker):
            with open(reference_marker) as file:
                reference_metadata=json.load(file)
                retain_lateral|=bool(reference_metadata.get('preserve_lateral_training_reference',False))
        rehearsal=install_rehearsal(runner.alg,args_cli.wf_workspace_rehearsal,
            weight=0. if args_cli.wf_freeze_arm else 200.,
            base_weight=0. if args_cli.wf_mild_terrain else float(reference_metadata.get('base_retention_weight',2.)) if args_cli.wf_balanced_refinement else 0. if args_cli.wf_lateral_limit is not None else 50.,
            stationary_weight=0. if args_cli.wf_mild_terrain or args_cli.wf_balanced_refinement else 1000. if args_cli.wf_standstill_refinement or args_cli.wf_lateral_limit is not None else 0.,
            bounded=args_cli.wf_balanced_refinement,retain_lateral=retain_lateral,
            # The former self-referential wheel correction could keep
            # increasing feedback gain and excite a 25 Hz sim2sim oscillation.
            # Use physical rewards for rest; keep bounded behavior retention.
            retain_rest=not args_cli.wf_balanced_refinement,
            observer_domain_weights=domain_weights if args_cli.wf_balance_observer_domains else None,
            static_base_replay=args_cli.wf_static_base_replay,static_base_checkpoint=args_cli.wf_static_base_reference)

    # dump the configuration into log-directory
    if (args_cli.task or "").startswith("WF-ARM-TBOT-"):
        from wf_training import save_source_snapshot

        save_source_snapshot(log_dir)
        policy = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))
        runtime = {
            "pid": os.getpid(), "action_count": env.unwrapped.action_manager.total_action_dim,
            "isaac_physics_profile":getattr(env_cfg,'wf_isaac_physics_profile',None),
            "numerical_physics":dict(physics_dt_s=env_cfg.sim.dt,policy_dt_s=env_cfg.sim.dt*env_cfg.decimation,
                decimation=env_cfg.decimation,solver_type=env_cfg.sim.physx.solver_type,
                position_iterations=env_cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count,
                velocity_iterations=env_cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count,
                contact_window_s=env_cfg.scene.contact_forces.history_length*env_cfg.sim.dt),
            "physics_initialization_changed":physics_initialization_changed,
            "tcp_world_height": env_cfg.commands.ee_pose.world_height,
            "actor_mean_layers": [type(layer).__name__ for layer in policy.actor.children()] if policy is not None else None,
            "actor_architecture": 'planned_joint_goal_residual_v1' if getattr(policy.actor,'arm_reference_indices',None) is not None else ('split_base_arm_full_tcp_v2' if len(policy.actor.feature_indices)>114 else 'split_base_arm_v1') if getattr(policy,'workspace_split',False) else 'shared_mlp',
            "kinematic_joint_goal_planning":bool(getattr(env_cfg,'wf_arm_joint_goal_observation',False)),
            "arm_goal_solver":getattr(env_cfg,'wf_arm_goal_solver','legacy_dls_v1'),
            "sampled_wheel_std_minimum": getattr(policy, "wheel_min_std", None),
            "sampled_leg_std_minimum": getattr(policy,'leg_min_std',0.),
            "maximum_body_exploration_std":getattr(policy,'maximum_body_std',None),
            "mixed_physics_training":mixed_domains,
            "balanced_velocity_observer_supervision":args_cli.wf_balance_observer_domains,
            "training_yaw_assistance": getattr(policy, "yaw_assistance", 0.),
            "deterministic_inference_yaw_assistance": 0.,
            "transfer_profile": args_cli.wf_transfer_profile,
            "folded_workspace_fraction": args_cli.wf_arm_workspace,
            "workspace_boundary_fraction":getattr(env_cfg.commands.ee_pose,'boundary_fraction',0.),
            "lateral_limit_m_s": args_cli.wf_lateral_limit,
            "mild_terrain":args_cli.wf_mild_terrain,
            "balanced_refinement":args_cli.wf_balanced_refinement,
            "base_height_reward_weight":float(env_cfg.rewards.base_height.weight),
            "tcp_position_reward_std_m":float(env_cfg.rewards.tcp_position.params['std']),
            "tracking_support_reward_refinement":{
                "version":"tracking_support_precision_v2",
                "linear_x_std_m_s":env_cfg.rewards.track_lin_vel_xy_exp.params['std_x'],
                "yaw_std_rad_s":env_cfg.rewards.track_ang_vel_z_exp.params['std'],
                "total_support_weight":env_cfg.rewards.total_support.weight,
                "wheel_air_spin_weight":env_cfg.rewards.wheel_air_spin.weight,
                "wheel_slip_weight":env_cfg.rewards.wheel_slip.weight,
                "moving_command_proportions":env_cfg.commands.base_velocity.moving_proportions,
                "static_reward_caps_increased":False,
                "prescribed_gait_or_contact_order":False,
            } if args_cli.wf_headwise_updates and args_cli.wf_lateral_limit is not None else None,
            "grouped_ppo":grouped_ppo,
            "td3":td3.record if td3 is not None else None,
            "learned_training_wheel_noise":getattr(policy,'wheel_state_noise',False),
            "learned_training_noise_action_count":getattr(policy,'state_noise_actions',0) if getattr(policy,'wheel_state_noise',False) else 0,
            "distribution_optimizer_reset":distribution_optimizer_reset,
            "initial_wheel_exploration":initial_wheel_exploration,
            "initial_leg_exploration":initial_leg_exploration,
            "temporal_exploration":temporal_exploration,
            "privileged_teacher":args_cli.wf_privileged_teacher,
            "actor_observation_dim":int(policy.actor_obs_normalizer._mean.shape[-1]),
            "body_velocity_estimator":bool(getattr(policy,'workspace_body_velocity',False)),
            "wheel_precision_head":bool(getattr(policy,'workspace_wheel_precision',False)),
            "training_robustness_refinement":robustness_refinement,
            "velocity_feature_scale":float(getattr(policy,'workspace_velocity_feature_scale',1.)),
            "actor_uses_simulator_velocity":False if getattr(policy,'workspace_body_velocity',False) else args_cli.wf_privileged_teacher,
            "arm_network_frozen":args_cli.wf_freeze_arm,
            "continuous_refinement":args_cli.wf_continuous_refinement,
            "continuous_refinement_sample_budget":agent_cfg.max_iterations*agent_cfg.num_steps_per_env*env.num_envs if args_cli.wf_continuous_refinement else None,
            "base_home_training":args_cli.wf_base_home_training,
            "braking_command_curriculum":args_cli.wf_braking_curriculum,
            "velocity_command_resampling_time_range_s":env_cfg.commands.base_velocity.resampling_time_range,
            "velocity_observer_frozen":args_cli.wf_base_home_training,
            "training_arm_home_fraction":env_cfg.commands.ee_pose.home_fraction if args_cli.wf_arm_workspace is not None else None,
            "lateral_initialization": lateral_initialization,
            "workspace_base_initialization": args_cli.wf_workspace_base_checkpoint,
            "actor_normalizer_frozen": args_cli.wf_arm_workspace is not None,
            "workspace_rehearsal": rehearsal,
            "arm_action_mapping": getattr(env_cfg.actions.arm,'mapping','legacy_residual'),
            "supervised_workspace_initialization": bool(args_cli.wf_init_checkpoint and os.path.isfile(
                os.path.join(os.path.dirname(args_cli.wf_init_checkpoint),'workspace_supervised.json'))),
            "initial_transfer_optimizer_reset": bool(args_cli.wf_transfer_profile and args_cli.wf_init_checkpoint
                and os.path.isfile(os.path.join(os.path.dirname(args_cli.wf_init_checkpoint), "transfer.json"))),
            "active_reward_terms": env.unwrapped.reward_manager.active_terms,
        }
        with open(os.path.join(log_dir, "code", "runtime_contract.json"), "w") as file:
            json.dump(runtime, file, indent=2)
        if args_cli.wf_privileged_teacher:
            with open(os.path.join(log_dir,'teacher_training.json'),'w') as file:
                json.dump({'status':'training_only_privileged_teacher_not_deployable','actor_observation_dim':395,
                    'student_observation_dim':273,'action_dim':23,'requires_student_distillation':True},file,indent=2)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # run training
    if args_cli.wf_desynchronize_rollouts:
        from wf_episode_warmup import desynchronize_physical_episodes
        record_path=Path(log_dir)/'physical_episode_warmup.json'
        def record_warmup(record):
            temporary=record_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(record_path)
            print(json.dumps({'physical_episode_warmup':record}),flush=True)
        warmup=desynchronize_physical_episodes(env,runner.alg.policy,agent_cfg.device,record_warmup)
        runtime['physical_episode_warmup']=warmup
        with open(os.path.join(log_dir,'code/runtime_contract.json'),'w') as file:json.dump(runtime,file,indent=2)
    if td3 is not None:td3.learn_rollouts()
    else:runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=mixed_domains is None)
    if rehearsal:
        with open(os.path.join(log_dir,'workspace_rehearsal.json'),'w') as file:
            json.dump(rehearsal,file,indent=2)
    if grouped_ppo:
        with open(os.path.join(log_dir,'grouped_ppo.json'),'w') as file:json.dump(grouped_ppo,file,indent=2)

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    # Finish TensorBoard's background writer before Kit tears Python down.
    if getattr(runner,'writer',None) is not None:
        runner.writer.flush()
        runner.writer.close()

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
