"""Train a single W2 actor with separate tracking and locomotion critics."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

from .artifacts import export, load, point_to, save, write_json
from .evaluate import evaluate, rank

DEFAULTS = dict(
    steps=64,
    teacher_iterations=3000,
    epochs=4,
    minibatches=4,
    seed=72901,
    curriculum=3000,
    learning_rate=1.0e-4,
    critic_learning_rate=3.0e-4,
    target_kl=0.03,
    validation_count=12,
    test_count=36,
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('isaac', 'mujoco'), default='isaac')
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument('--output', type=Path, help='New run directory')
    runs.add_argument('--resume', type=Path, help='Resume latest.pt from a run directory')
    parser.add_argument(
        '--target-mode', choices=('pose', 'xyz', 'mixed'), help='Default pose (6D), xyz (position), or mixed'
    )
    parser.add_argument('--num-envs', type=int, help='Default 256 on Isaac, 8 on MuJoCo')
    parser.add_argument('--iterations', type=int, default=5000, help='Total PPO rollouts including resumed work')
    parser.add_argument('--save-every', type=int, default=100)
    parser.add_argument('--eval-every', type=int, default=250, help='MuJoCo validation period, 0 for training only')
    parser.add_argument('--skip-final-test', action='store_true')
    parser.add_argument('--tensorboard', action='store_true')
    for key, value in DEFAULTS.items():
        parser.add_argument('--' + key.replace('_', '-'), type=type(value), help=f'Default {value} or checkpoint')
    args = parser.parse_args()
    if min(args.iterations, args.save_every) < 1 or args.eval_every < 0:
        parser.error('Invalid iteration or save/validation period')
    return args


def configuration(args, saved):
    defaults = dict(DEFAULTS, target_mode='pose', num_envs=256 if args.backend == 'isaac' else 8, backend=args.backend)
    previous = saved['training'] if saved else defaults
    config = {k: previous[k] if getattr(args, k) is None else getattr(args, k) for k in defaults}
    if saved and config != previous:
        raise ValueError('Resume uses the original training parameters and backend')
    if (
        min(
            config[k]
            for k in (
                'steps',
                'teacher_iterations',
                'epochs',
                'minibatches',
                'num_envs',
                'learning_rate',
                'critic_learning_rate',
            )
        )
        <= 0
    ):
        raise ValueError('Training dimensions and learning rates must be positive')
    if args.eval_every and any(config[k] < 12 or config[k] % 12 for k in ('validation_count', 'test_count')):
        raise ValueError('Use complete 12-case suites for checkpoint selection and testing')
    return config


def make_optimizer(policy, config):
    import torch

    lr = config['learning_rate']
    return torch.optim.Adam(
        [
            dict(params=[policy.log_std, *policy.actor.parameters(), *policy.privilege_encoder.parameters()], lr=lr),
            dict(params=policy.critics.parameters(), lr=config['critic_learning_rate']),
        ]
    )


def collect(env, policy, steps):
    import torch

    rows = []
    metrics = []
    for _ in range(steps):
        sample = policy.sample(*env.observation())
        reward, failed, timeout, info = env.step(sample['action'])
        # Time limits need V(s_next) from the old episode, before any row resets.
        sample.update(
            reward=reward,
            terminated=failed,
            truncated=timeout,
            active=info['active'],
            bootstrap=policy.values(env.observation()[1]),
        )
        rows.append(sample)
        metrics.append(
            torch.stack(
                (
                    info['position'],
                    info['orientation'] * (~info['position_only']),
                    info['linear_error'],
                    info['angular_error'] * (~info['position_only']),
                    info['slip'],
                    info['power'],
                    (info['position'] < 0.035) & (info['position_only'] | (info['orientation'] < 0.21)),
                    info['contacts'] == 4,
                    (info['velocity'] - info['rate']).abs()[:, 0] * info['commanded'],
                    (info['velocity'] - info['rate']).abs()[:, 1] * info['commanded'],
                    (info['velocity'] - info['rate']).abs()[:, 2] * info['commanded'],
                    info['commanded'],
                    ~info['position_only'],
                ),
                dim=-1,
            )
        )
        done = env.ids[failed | timeout]
        if len(done):
            env.reset(done)
    batch = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
    mask = batch['active']
    count = mask.sum().clamp_min(1)
    stats = (torch.stack(metrics) * mask[:, :, None]).sum((0, 1)) / count
    # Exclude autonomous reaches from chassis command error denominators.
    stats[8:11] /= stats[11].clamp_min(1.0e-6)
    stats[1] /= stats[12].clamp_min(1.0e-6)
    stats[3] /= stats[12].clamp_min(1.0e-6)
    rewards = batch['reward'].sum((0, 1)) / count
    names = (
        'position_m',
        'orientation_rad',
        'linear_error',
        'angular_error',
        'slip_m_s',
        'power_w',
        'pose_fraction',
        'four_wheel_fraction',
        'vx_mae',
        'vy_mae',
        'yaw_rate_mae',
        'commanded_fraction',
        'orientation_requested_fraction',
        'tracking_reward',
        'locomotion_reward',
    )
    fields = dict(zip(names, torch.cat((stats, rewards)).tolist(), strict=True))
    fields.update(failures=int(batch['terminated'].sum()), timeouts=int(batch['truncated'].sum()))
    return batch, fields


def validate(run, checkpoint, config, writer):
    from .commands import VALIDATION_SEED, benchmark_modes, paired

    folder = run / 'validation' / checkpoint.stem
    summary = evaluate(
        paired(benchmark_modes(VALIDATION_SEED, config['validation_count'], config['target_mode']), VALIDATION_SEED),
        folder,
        checkpoint=checkpoint,
    )['summary']
    candidate = rank(summary)
    selection = run / 'selection.json'
    # Iteration zero is a reported baseline, never a trained checkpoint.
    iteration = int(checkpoint.stem.split('_')[-1])
    if iteration > 0 and (not selection.exists() or candidate > json.loads(selection.read_text())['rank']):
        point_to(run / 'best.pt', checkpoint)
        write_json(selection, dict(checkpoint=checkpoint.name, rank=candidate, summary=summary))
    if writer:
        for key, value in summary.items():
            if value is not None:
                writer.add_scalar('validation/' + key, value, iteration)
    print('validation', checkpoint.name, json.dumps(summary), flush=True)


def test_selected(run, config):
    from .commands import TEST_SEED, benchmark_modes, paired

    cases = paired(benchmark_modes(TEST_SEED, config['test_count'], config['target_mode']), TEST_SEED)
    comparisons = {}
    for name, path in [
        ('zero', None),
        ('initial', run / 'checkpoint_000000.pt'),
        ('selected', run / 'best.pt'),
        ('latest', run / 'latest.pt'),
    ]:
        # Reuse identical checkpoints in the comparison to avoid repeating a simulation.
        if name == 'latest' and path.resolve() == (run / 'best.pt').resolve():
            comparisons[name] = comparisons['selected']
            continue
        report = evaluate(cases, run / 'test' / name, checkpoint=path)
        comparisons[name] = dict(iteration=report['iteration'], report=f'{name}/report.json', **report['summary'])
    write_json(run / 'test' / 'comparison.json', comparisons)
    print('test', json.dumps(comparisons), flush=True)


def train(args):
    import torch

    from .actuation import Settings
    from .policy import WQACPolicy, optimize
    from .task import create_environment

    run = args.resume or args.output or Path('logs/wqac/v2') / datetime.now().strftime('%Y%m%d_%H%M%S')
    saved = load(run / 'latest.pt') if args.resume else None
    config = configuration(args, saved)
    cfg = Settings(**saved['settings']) if saved else Settings()
    start = saved['iteration'] if saved else 0
    updates = saved['optimizer_steps'] if saved else 0
    torch.manual_seed(config['seed'] + start)
    run.mkdir(parents=True, exist_ok=bool(saved))
    print('WQAC V2', run, config, flush=True)
    env = create_environment(args.backend, config['num_envs'], cfg, run / 'scene', training=True)
    env.target_mode = config['target_mode']
    writer = None
    try:
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(str(run / 'tensorboard'))

        def difficulty(i):
            return min(1.0, i / config['curriculum']) if config['curriculum'] else 1.0

        env.next_difficulty = difficulty(start)
        env.reset(env.ids)
        policy = WQACPolicy(env.observation_size, env.critic_size, env.history.shape[-1]).to(env.device)
        teacher_end = config['teacher_iterations']
        policy.set_stage('teacher' if start < teacher_end else 'student')
        optimizer = make_optimizer(policy, config)
        if saved:
            policy.load_state_dict(saved['policy'])
            optimizer.load_state_dict(saved['optimizer'])
        else:
            write_json(run / 'config.json', dict(training=config, settings=asdict(cfg)))
            save(run, 0, policy, optimizer, config, env, 0)
        if args.eval_every and not (run / 'validation/checkpoint_000000/report.json').exists():
            validate(run, run / 'checkpoint_000000.pt', config, writer)
        # Prime the observation history without consuming the first active batch.
        for _ in range(env.settle_steps):
            env.step(env.zeros(env.num_envs, env.action_size))
        for i in range(start + 1, args.iterations + 1):
            if i == teacher_end + 1 and policy.stage == 'teacher':
                # Keep the trained action head and freeze the teacher encoder.
                # No teacher actions are carried over in the student's history.
                policy.set_stage('student')
                env.reset(env.ids)
                for _ in range(env.settle_steps):
                    env.step(env.zeros(env.num_envs, env.action_size))
            begin = perf_counter()
            env.next_difficulty = difficulty(i)
            batch, stats = collect(env, policy, config['steps'])
            diagnostics = optimize(
                policy, optimizer, batch, config['epochs'], config['minibatches'], config['target_kl']
            )
            del batch
            updates += diagnostics['optimizer_steps']
            row = dict(
                iteration=i,
                student=int(policy.stage == 'student'),
                difficulty=env.next_difficulty,
                elapsed_s=perf_counter() - begin,
                total_optimizer_steps=updates,
                **stats,
                **diagnostics,
            )
            with (run / 'history.jsonl').open('a') as stream:
                print(json.dumps(row, allow_nan=False), file=stream)
            if writer:
                for key, value in row.items():
                    writer.add_scalar('training/' + key, value, i)
            print(
                f'{policy.stage} {i}/{args.iterations} n={row["active_samples"]} p={1000 * row["position_m"]:.2f}mm '
                f'rewards={row["tracking_reward"]:.3f}/{row["locomotion_reward"]:.3f} '
                f'falls_or_limits={row["failures"]} kl={row["analytic_kl"]:.4f} time={row["elapsed_s"]:.2f}s',
                flush=True,
            )
            validate_now = (
                policy.stage == 'student' and args.eval_every and (i % args.eval_every == 0 or i == args.iterations)
            )
            if i % args.save_every == 0 or i in (args.iterations, teacher_end) or validate_now:
                path = save(run, i, policy, optimizer, config, env, updates)
                if validate_now:
                    validate(run, path, config, writer)
        if args.iterations <= teacher_end:
            print(
                'Stopped in the teacher stage. Resume past',
                teacher_end,
                'iterations to train and export the student.',
                flush=True,
            )
            return
        if args.eval_every and not (run / 'best.pt').exists():
            validate(run, (run / 'latest.pt').resolve(), config, writer)
        chosen = run / ('best.pt' if args.eval_every else 'latest.pt')
        export(run, chosen, env)
        print('exported', run / 'actor.pt', 'from', chosen.resolve().name, flush=True)
    finally:
        if writer:
            writer.close()
        env.close()
    if args.eval_every and not args.skip_final_test:
        test_selected(run, config)


def main():
    from wqac.sim import launch_isaac

    args = options()
    app = launch_isaac(args.backend)
    try:
        train(args)
    finally:
        if app:
            app.close()


if __name__ == '__main__':
    main()
