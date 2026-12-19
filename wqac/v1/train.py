"""Train WQAC on mobile and autonomous approach tasks."""

import argparse
import json
import math
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import FORMAT
from .evaluate import load_state, parameters, robot_signature, write_json

DEFAULTS = dict(
    steps=64,
    epochs=4,
    minibatches=4,
    seed=72901,
    curriculum=1800,
    learning_rate=8.0e-5,
    target_kl=0.03,
    plan_iterations=75,
    validation_count=12,
    test_count=36,
)
DEFAULT_RUNS = Path('logs/wqac/v1')


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('isaac', 'mujoco'), default='isaac')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--output', type=Path, help='New run directory')
    group.add_argument('--resume', type=Path, help='Existing run directory, resumes latest.pt')
    parser.add_argument('--iterations', type=int, default=3000, help='Total rollout count, including resumed rollouts')
    parser.add_argument('--num-envs', type=int, help='Default 32 on Isaac, 8 on MuJoCo')
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--eval-every', type=int, default=250, help='Paired validation frequency, 0 for smoke tests')
    parser.add_argument('--skip-final-test', action='store_true')
    parser.add_argument('--tensorboard', action='store_true', help='Log training and validation curves')
    for key, default in DEFAULTS.items():
        parser.add_argument('--' + key.replace('_', '-'), type=type(default), help=f'Default {default} or checkpoint')
    args = parser.parse_args()
    if min(args.iterations, args.save_every) < 1 or args.eval_every < 0:
        parser.error('Invalid rollout, save or validation interval')
    return args


def resolve_config(args, saved):
    prior = saved['training'] if saved else {}
    config = {}
    for k, default in dict(DEFAULTS, backend=args.backend, num_envs=32 if args.backend == 'isaac' else 8).items():
        value = getattr(args, k)
        if value is None:
            value = prior.get(k, default)
        if saved and prior[k] != value:
            raise ValueError(f'Resume requires the original {k}={prior[k]}')
        config[k] = value
    if min(config[k] for k in ('steps', 'epochs', 'minibatches', 'num_envs', 'plan_iterations')) < 1:
        raise ValueError('Training dimensions must be positive')
    if config['curriculum'] < 0 or not 0 < config['learning_rate'] < math.inf or not 0 < config['target_kl'] < math.inf:
        raise ValueError('Invalid curriculum, learning rate or KL budget')
    if any(config[k] < 3 or config[k] % 3 for k in ('validation_count', 'test_count')):
        raise ValueError('Evaluation counts must be positive multiples of three')
    return config


def save(run, iteration, policy, optimizer, config, cfg, assets, updates):
    import torch

    path = run / f'checkpoint_{iteration:06}.pt'
    pending = path.with_suffix('.tmp')
    torch.save(
        dict(
            format=FORMAT,
            robot='w2-arm',
            iteration=iteration,
            optimizer_steps=updates,
            action_size=policy.action_size,
            observation_size=policy.obs_size,
            policy=policy.state_dict(),
            optimizer=optimizer.state_dict(),
            training=config,
            task=asdict(cfg),
            assets=assets,
        ),
        pending,
    )
    pending.replace(path)
    link = run / 'latest.tmp'
    link.unlink(missing_ok=True)
    link.symlink_to(path.name)
    link.replace(run / 'latest.pt')
    return path


def collect(env, policy, steps):
    import torch

    rows = []
    counters = []
    with torch.no_grad():
        for tick in range(steps):
            raw = env.observation()
            active = env.plan_valid & (env.time >= env.cfg.settle_seconds) & ~env.collision_stop
            sampled = policy.sample(raw)
            # Consecutive samples share the next-state value. At resets we
            # evaluate the terminal observation before the simulator overwrites it.
            if tick and 'bootstrap' not in rows[-1]:
                rows[-1]['bootstrap'] = sampled['value']
            obs, reward, end, timeout, info = env.step(sampled['action'])
            rows.append(dict(**sampled, active=active, terminated=end, truncated=timeout, reward=reward))
            hold = info['hold'] & ~end
            reached = hold & (info['position'] < 0.035) & (info['orientation'] < 0.21)
            mobile = env.wheel_request.ne(0)
            approach = env.route.ne(0).any(-1) & active
            counters.append(
                torch.stack(
                    (
                        end.sum(),
                        timeout.sum(),
                        info['collision_limited'].sum(),
                        (~info['finite']).sum(),
                        (info['arm_contact'] > 1.0).sum(),
                        hold.sum(),
                        reached.sum(),
                        (hold & mobile).sum(),
                        (reached & mobile).sum(),
                        (hold & info['support']).sum(),
                        (active & mobile).sum(),
                        (env.route[:, 1].ne(0) & active).sum(),
                        info['position'].masked_fill(~hold, 0.0).square().sum(),
                        info['orientation'].masked_fill(~hold, 0.0).square().sum(),
                        info['path_error'].masked_fill(~active | end, 0.0).square().sum(),
                        info['yaw_error'].masked_fill(~active | end, 0.0).square().sum(),
                        (active & ~end).sum(),
                        env.plan_valid.sum(),
                        (mobile & approach).sum(),
                        approach.sum(),
                        env.episode_difficulty.sum(),
                        *reward.masked_fill(~active[:, None], 0.0).sum(0).unbind(),
                    )
                )
            )
            ids = (end | timeout).nonzero().flatten()
            if len(ids) or tick == steps - 1:
                rows[-1]['bootstrap'] = policy.values(obs)
            if len(ids):
                env.reset(ids)
    batch = {k: torch.stack([row[k] for row in rows]) for k in rows[0]}
    (
        failures,
        timeouts,
        stops,
        invalid,
        contacts,
        hold,
        ok,
        driving,
        drive_ok,
        support,
        mobile,
        turn,
        pos,
        angle,
        path,
        yaw,
        driven,
        plans,
        combined,
        approach,
        difficulty,
        track_reward,
        drive_reward,
    ) = torch.stack(counters).sum(0).tolist()
    requested, rejected, blocked = env.proposals.tolist()
    active_count = int(batch['active'].sum())
    metrics = dict(
        failures=int(failures),
        timeouts=int(timeouts),
        collision_stops=int(stops),
        nonfinite_steps=int(invalid),
        arm_contact_steps=int(contacts),
        hold_frames=int(hold),
        mobile_hold_frames=int(driving),
        mobile_active=int(mobile),
        turn_active=int(turn),
        approach_active=int(approach),
        combined_active=int(combined),
        difficulty=difficulty / (steps * env.num_envs),
        hold_success=ok / hold if hold else None,
        mobile_hold_success=drive_ok / driving if driving else None,
        hold_support=support / hold if hold else None,
        hold_position_rmse_m=(pos / hold) ** 0.5 if hold else None,
        hold_angle_rmse_rad=(angle / hold) ** 0.5 if hold else None,
        longitudinal_rmse_m=(path / driven) ** 0.5 if driven else None,
        yaw_rmse_rad=(yaw / driven) ** 0.5 if driven else None,
        plan_valid_fraction=plans / (steps * env.num_envs),
        proposed_since_start=requested,
        rejected_ik_since_start=rejected,
        rejected_path_since_start=blocked,
        tracking_reward=track_reward / max(1, active_count),
        locomotion_reward=drive_reward / max(1, active_count),
    )
    return batch, metrics


def export_actor(run, checkpoint):
    """Save deterministic inference and its input/output contract together."""
    import torch

    from .policy import WQACPolicy

    saved = load_state(checkpoint)
    with torch.random.fork_rng(devices=[]):
        policy = WQACPolicy(saved['observation_size'])
        policy.load_state_dict(saved['policy'])
        actor = torch.nn.Sequential(policy.normalizer, policy.actor, torch.nn.Tanh()).eval()
        script = torch.jit.script(actor)
        test = torch.randn(7, saved['observation_size'])
        torch.testing.assert_close(script(test), policy.act(test))
        script.save(str(run / 'wqac_actor.tmp'))
        (run / 'wqac_actor.tmp').replace(run / 'wqac_actor.ts.pt')
    write_json(
        run / 'wqac_actor.json',
        dict(
            format=FORMAT,
            iteration=saved['iteration'],
            assets=saved['assets'],
            observation_size=policy.obs_size,
            history=3,
            history_order='oldest_to_newest',
            actions=['roll', 'pitch', *[f'arm{i + 1}' for i in range(6)], 'forward', 'yaw'],
            residual_scale=[0.022, 0.022, *[0.10] * 6, 0.04, 0.20],
            requires='WQACTask.features, planner, QP, braking guard and wheel controller',
        ),
    )


def log_validation(writer, summary):
    from .validation import MODES

    for mode in MODES:
        score = summary[mode]
        prefix = f'validation/{mode}'
        writer.add_scalar(f'{prefix}/success', score['passed'] / score['requested'], summary['iteration'])
        for key in ('stops', 'contacts', 'passed_mean_position_mm', 'passed_mean_angle_rad'):
            if score[key] is not None:
                writer.add_scalar(f'{prefix}/{key}', score[key], summary['iteration'])
    writer.add_scalar('selection/best_iteration', summary['best_iteration'], summary['iteration'])
    writer.flush()


def run_training(args, run):
    import torch

    from .policy import WQACPolicy, optimize
    from .task import create_environment

    if args.eval_every:
        from .validation import validate

    torch.set_num_threads(1)
    saved = load_state(run / 'latest.pt') if args.resume else None
    config = resolve_config(args, saved)
    cfg = parameters()
    previous = saved['iteration'] if saved else 0
    if args.iterations < previous:
        raise ValueError('Target iteration precedes the checkpoint')
    assets = robot_signature()
    if not saved:
        write_json(run / 'config.json', dict(format=FORMAT, assets=assets, task=asdict(cfg), training=config))
    torch.manual_seed(config['seed'] + previous)
    log_path = run / 'progress.jsonl'
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(run / 'tensorboard'), purge_step=previous + 1 if previous else None)

    def validate_checkpoint(path):
        summary = validate(run, path, config['validation_count'])
        if writer:
            log_validation(writer, summary)

    env = create_environment(config['backend'], config['num_envs'], cfg, run / 'scene')
    try:

        def difficulty(i):
            return min(1.0, i / config['curriculum']) if config['curriculum'] else 1.0

        env.configure(difficulty=difficulty(previous), iterations=config['plan_iterations'])
        policy = WQACPolicy(env.observation_size, policy_dt=cfg.policy_dt).to(env.device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=config['learning_rate'])
        updates = 0
        if saved:
            policy.load_state_dict(saved['policy'])
            optimizer.load_state_dict(saved['optimizer'])
            updates = saved['optimizer_steps']
        else:
            save(run, 0, policy, optimizer, config, cfg, assets, updates)
        (run / 'completed.json').unlink(missing_ok=True)
        if previous and log_path.exists():
            history = log_path.read_text().splitlines(keepends=True)[:previous]
            log_path.write_text(''.join(history))
            last = json.loads(history[-1])
            env.proposals += env.proposals.new_tensor(
                [last[k] for k in ('proposed_since_start', 'rejected_ik_since_start', 'rejected_path_since_start')]
            )
        print(
            f'[WQAC V1] {run} | {env.num_envs} x {config["steps"]} | {env.observation_size} observations, '
            f'{env.action_size} actions, 2 critics | starting at {previous}',
            flush=True,
        )
        if args.eval_every:
            if not previous or not (run / 'best.json').exists():
                validate_checkpoint(run / 'checkpoint_000000.pt')
            if previous:
                validate_checkpoint((run / 'latest.pt').resolve())
        with log_path.open('a', buffering=1) as log:
            for i in range(previous + 1, args.iterations + 1):
                start = time.perf_counter()
                env.residual_difficulty = difficulty(i)
                batch, metrics = collect(env, policy, config['steps'])
                stats = optimize(policy, optimizer, batch, config['epochs'], config['minibatches'], config['target_kl'])
                updates += stats['optimizer_steps']
                seconds = time.perf_counter() - start
                entry = dict(
                    iteration=i,
                    next_reset_difficulty=env.residual_difficulty,
                    seconds=seconds,
                    samples=i * config['num_envs'] * config['steps'],
                    total_optimizer_steps=updates,
                    active_per_second=stats['active_samples'] / seconds,
                    **metrics,
                    **stats,
                )
                print(json.dumps(entry, allow_nan=False), file=log)
                if writer:
                    for key, value in entry.items():
                        if value is not None:
                            group = 'ppo' if key in stats else 'train'
                            writer.add_scalar(f'{group}/{key}', value, i)
                print(
                    f'[WQAC V1 {i}/{args.iterations}] {seconds:.2f}s active={stats["active_samples"]} '
                    f'updates={updates} KL={stats["analytic_kl"]:.5f} hold={metrics["hold_success"]} '
                    f'stops={metrics["collision_stops"]}',
                    flush=True,
                )
                due = args.eval_every and (i % args.eval_every == 0 or i == args.iterations)
                if due or i == 1 or i % args.save_every == 0 or i == args.iterations:
                    checkpoint = save(run, i, policy, optimizer, config, cfg, assets, updates)
                    if due:
                        validate_checkpoint(checkpoint)
    finally:
        if writer:
            writer.close()
        env.close()
    selected = run / ('best.pt' if args.eval_every else 'latest.pt')
    export_actor(run, selected)
    if args.eval_every and not args.skip_final_test:
        validate(run, selected.resolve(), config['test_count'], final=True)
    print(f'[WQAC V1] selected {selected.resolve().name} | actor {run / "wqac_actor.ts.pt"}', flush=True)
    write_json(
        run / 'completed.json',
        dict(
            iteration=args.iterations,
            optimizer_steps=updates,
            selected=selected.resolve().name,
            validation=bool(args.eval_every),
            final_test=bool(args.eval_every and not args.skip_final_test),
        ),
    )


def main():
    from wqac.sim import launch_isaac

    args = options()
    path = args.resume or args.output or DEFAULT_RUNS / datetime.now().strftime('%Y%m%d_%H%M%S')
    run = path.expanduser().resolve()
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    print(f'[WQAC V1] training directory {run}', flush=True)
    app = launch_isaac(args.backend)
    try:
        run_training(args, run)
    finally:
        if app is not None:
            app.close()


if __name__ == '__main__':
    main()
