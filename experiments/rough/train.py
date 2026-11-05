"""Train the independent Rough task for one explicit budget; preserve Flat files."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/rsl_rl'), str(ROOT/'scripts'),
               str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'), str(ROOT/'source/LocoMani-WFArm')]


def fingerprint():
    result = {}
    for folder in ('scripts/rsl_rl', 'source/LocoMani-WFArm/LeggedManip_Lab',
                   'mujoco/deploy/deploy_mujoco/wf_arm_tbot'):
        for path in (ROOT/folder).rglob('*.py'):
            result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def main():
    import faulthandler
    faulthandler.enable()
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-envs', type=int, default=512)
    parser.add_argument('--iterations', type=int, default=6000)
    parser.add_argument('--seed', type=int, default=91441)
    parser.add_argument('--run-directory', type=Path)
    parser.add_argument('--runtime-check', action='store_true')
    parser.add_argument('--workspace90', action='store_true',
                        help='New Rough-v2 rewards and the full-arm 90%% target-space bank')
    parser.add_argument('--checkpoint', type=Path, help='Warm-start weights; never modify the source run')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.runtime_check:
        faulthandler.dump_traceback_later(90, repeat=True)
    args.headless = True
    if args.iterations < 1:
        parser.error('A positive fixed training budget is required')
    guard = fingerprint()
    app = AppLauncher(args).app
    try:
        import gymnasium as gym
        import torch
        import yaml
        from isaaclab.utils.io import dump_yaml
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        import LeggedManip_Lab.tasks
        import experiments.rough.tasks
        from experiments.rough.config import make_cfg, BASELINE
        from experiments.rough.algorithm import warm_start, install
        from experiments.rough.mdp import accumulate
        from wf_policy import register_bounded_actor
        from verify_wf_baseline import main as verify_baseline
        from wf_arm_tbot import CheckpointActor
        verify_baseline()
        directory = args.run_directory or ROOT/'logs/rough'/datetime.now().strftime('%Y-%m-%d_%H-%M-%S_asymmetric_ppo')
        directory = directory.resolve()
        directory.mkdir(parents=True, exist_ok=False)
        (directory/'params').mkdir()
        cfg = make_cfg()
        profile_path = ROOT/'configs/wf_arm_tbot/workspace90/rough/profile.json'
        profile = json.loads(profile_path.read_text()) if args.workspace90 else None
        checkpoint = (args.checkpoint or (Path(profile['source_checkpoint']) if profile else BASELINE)).resolve()
        if args.workspace90:
            from experiments.workspace90.profile import apply_profile
            from experiments.rough.rewards import configure
            apply_profile(cfg, profile_path)
            configure(cfg)
        cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
        cfg.log_dir = str(directory)
        agent = yaml.safe_load((BASELINE.parent/'params/agent.yaml').read_text())
        agent.update(seed=args.seed, device=args.device, max_iterations=args.iterations,
                     save_interval=500, experiment_name='wf_arm_tbot_rough_asymmetric',
                     run_name='rough_independent', resume=False,
                     obs_groups={'policy': ['policy'], 'critic': ['critic', 'rough_critic']})
        agent['algorithm'].update(schedule='fixed', entropy_coef=.001,
                                   num_learning_epochs=5, num_mini_batches=4)
        register_bounded_actor()
        dump_yaml(str(directory/'params/env.yaml'), cfg)
        dump_yaml(str(directory/'params/agent.yaml'), agent)
        env = RslRlVecEnvWrapper(gym.make('WF-ARM-TBOT-Rough', cfg=cfg), clip_actions=1.)
        step = env.step

        def step_with_statistics(actions):
            accumulate(env.unwrapped)
            return step(actions)

        env.step = step_with_statistics
        runner = OnPolicyRunner(env, agent, log_dir=str(directory), device=args.device)
        policy = runner.alg.policy
        warm_start(policy, checkpoint)
        print('[ROUGH] Weights restored; reading initial observations', flush=True)
        observations = env.get_observations()
        print('[ROUGH] Building initial actor comparison', flush=True)
        reference = CheckpointActor(checkpoint).to(args.device)
        with torch.inference_mode():
            delta = float((policy.act_inference(observations)-reference(observations['policy'])).abs().max())
        if delta > 1e-6:
            raise RuntimeError(f'Warm start changed the original actor means: {delta}')
        from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import ARM_JOINTS
        robot = env.unwrapped.scene['robot']
        ids, _ = robot.find_joints(ARM_JOINTS, preserve_order=True)
        initial_arm = float(robot.data.joint_pos[:, ids].abs().max())
        if initial_arm > 1e-6:
            raise RuntimeError('The arm must start from six exact zero joint positions')
        reward_check = {}
        print('[ROUGH] Initial actor and zero-arm checks passed; checking rewards', flush=True)
        if args.workspace90:
            for name in ('wheel_axis_alignment_l2', 'standing_joint_vel_l2'):
                term = env.unwrapped.reward_manager.get_term_cfg(name)
                values = term.func(env.unwrapped, **term.params)
                if values.shape != (args.num_envs,) or not torch.isfinite(values).all() or (values < 0).any():
                    raise RuntimeError(f'Invalid new wheel reward: {name}')
                reward_check[name] = dict(weight=term.weight, initial_max=float(values.max()),
                                         initial_mean=float(values.mean()))
        # A one-time initial sampling spread, learned thereafter; no leg floor.
        if not args.workspace90:
            with torch.no_grad():
                policy.log_std[12:16].fill_(torch.log(torch.tensor(.03)).item())
        grouped, retention = install(runner.alg, checkpoint, retain_arm=not args.workspace90)
        print('[ROUGH] Optimizer and reference installed', flush=True)
        bank_path = Path(cfg.commands.ee_pose.workspace_file)
        bank = json.loads(bank_path.read_text())
        contract = dict(task='WF-ARM-TBOT-Rough', algorithm=cfg.wf_rough_version,
            fixed_budget=args.iterations, num_envs=args.num_envs, rollout_steps=24,
            sample_budget=args.iterations*args.num_envs*24, seed=args.seed,
            baseline_checkpoint=str(BASELINE), warm_start_checkpoint=str(checkpoint),
            warm_start_actor_max_difference=delta,
            arm_initial_max_abs_rad=initial_arm, actor_privileged_inputs=False,
            critic_terrain_observations=True, observations={key: list(value.shape) for key, value in observations.items()},
            initial_learning_rates={g['wf_group']: g['lr'] for g in runner.alg.optimizer.param_groups},
            original_physics_preserved=True, control_frequency_hz=50, terrain_rows=6,
            terrain_mix={'flat': .5, 'rough': .25, 'bounded_slopes': .15, 'low_platforms': .1},
            max_rough_amplitude_m=.025, max_slope_deg=6., max_platform_height_m=.04,
            no_prescribed_gait=True, no_all_wheels_contact_requirement=True,
            arm_workspace_fraction=cfg.commands.ee_pose.workspace_fraction,
            arm_workspace_file=str(bank_path), arm_workspace_sha256=hashlib.sha256(bank_path.read_bytes()).hexdigest(),
            arm_workspace_goal_count=len(bank['joint_goals']),
            target_space_coverage=bank.get('spatial_voxel_coverage'),
            global_orientation_bin_coverage=bank.get('orientation_bin_coverage'),
            workspace_coverage_is_sampling_estimate=True,
            workspace_profile=str(profile_path) if profile else None,
            arm_rehearsal_enabled=not args.workspace90,
            wheel_axis_alignment_weight=-.6 if args.workspace90 else None,
            standing_joint_vel_weight=-.02 if args.workspace90 else None,
            old_camber_replaced=bool(args.workspace90),
            new_reward_runtime_check=reward_check,
            tcp_command_frame='original_relative_XY_world_height_Z',
            independent_flat_and_rough_tasks=True, flat_default_deployment_changed=False,
            automatic_extra_training=False, runtime_check_only=args.runtime_check)
        write(directory/'contract.json', contract)
        write(directory/'flat_source_sha256.json', guard)
        shutil.copytree(ROOT/'experiments/rough', directory/'source/experiments/rough',
                        ignore=shutil.ignore_patterns('__pycache__'))
        if args.workspace90:
            shutil.copytree(ROOT/'experiments/workspace90', directory/'source/experiments/workspace90',
                            ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copy2(profile_path, directory/'params/workspace_profile.json')
            shutil.copy2(bank_path, directory/'params/workspace_bank.json')
        print('[ROUGH] FIXED TRAINING CONTRACT '+json.dumps(contract), flush=True)
        original_log = runner.log
        started = time.time()

        def progress(values, *positional, **keywords):
            original_log(values, *positional, **keywords)
            update = values['it']+1
            if update % 25 == 0 or update == args.iterations:
                state = dict(status='training', task='WF-ARM-TBOT-Rough', pid=os.getpid(),
                    run_directory=str(directory), fresh_updates=update, budget=args.iterations,
                    fresh_samples=update*args.num_envs*24, elapsed_s=time.time()-started,
                    updated_unix=time.time(), mean_terrain_level=float(env.unwrapped.scene.terrain.terrain_levels.float().mean()))
                write(directory/'status.json', state)
                if not args.runtime_check:
                    (ROOT/'logs/rough').mkdir(exist_ok=True)
                    write(ROOT/'logs/rough/latest_status.json', state)
        runner.log = progress
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        final = directory/f'model_{args.iterations-1}.pt'
        write(directory/'grouped_ppo.json', grouped)
        write(directory/'flat_retention.json', retention)
        if fingerprint() != guard:
            raise RuntimeError('A stable Flat source file changed during the Rough run')
        write(directory/'completed.json', dict(**contract, fresh_updates_completed=args.iterations,
            final_checkpoint=str(final), source_files_unchanged=True, elapsed_s=time.time()-started))
        write(directory/'status.json', dict(status='training_complete', fresh_updates=args.iterations,
            budget=args.iterations, final_checkpoint=str(final), updated_unix=time.time()))
        if runner.writer is not None:
            runner.writer.flush()
            runner.writer.close()
        env.close()
        if args.runtime_check:
            faulthandler.cancel_dump_traceback_later()
    except BaseException:
        # Isaac shutdown can block after a Python exception. Log the cause
        # before teardown so a finite supervisor can diagnose the real failure.
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
