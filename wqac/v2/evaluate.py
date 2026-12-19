"""Score whole-body tracking, chassis motion and their simultaneous execution."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

from .artifacts import load, write_json


def measure(case, trace, settle):
    """Keep the first failure in the score, ignoring all frames after it."""
    import torch

    failures = trace['failed'].nonzero().flatten()
    failed = bool(len(failures))
    last = int(failures[0]) + 1 if failed else len(trace['failed'])
    start = min(settle, last - 1)
    z = {k: v[start:last] for k, v in trace.items()}
    p, r = z['position'], z['orientation']
    xyz = 'xyz' in case or case.get('position_only', False)
    pose = (p <= 0.035) if xyz else (p <= 0.035) & (r <= 0.21)
    good_support = z['contacts'] >= torch.where(z['lateral'], 2, 4)
    desired = z['desired_travel'][-1]
    actual = z['travel'][-1]
    commanded = bool(z['commanded'][0])
    moving = bool(any(case.get('velocity', [])))
    speed = z['velocity']
    rate_error = z['rate'] - speed
    limit = speed.new_tensor([0.018, 0.010, 0.030])
    rate_rmse = rate_error.square().mean(0).sqrt()
    match = (rate_error.abs() <= limit + speed.abs() * 0.40).all(1)
    # Integrated motion has a signed relative test on each requested axis.
    tolerance = torch.where(desired.abs() > 1e-6, 0.30 * desired.abs(), speed.new_tensor([0.018, 0.016, 0.042]))
    travel_ok = bool(((actual - desired).abs() <= tolerance).all())
    running = (speed.abs() > 1e-5).any(1)
    stopped = ~running

    def fraction(v):
        return float(v.float().mean())

    def rms(v):
        return float(v.square().mean().sqrt())

    joint = pose & match if commanded else pose
    simultaneous = fraction(joint[running]) if moving and running.any() else fraction(joint)
    rest = fraction(match[stopped]) if commanded and stopped.any() else None
    drive = not commanded or (travel_ok and bool((rate_rmse <= limit).all()) and (rest is None or rest >= 0.75))
    pose_ok = fraction(pose) >= 0.80 and rms(p) <= 0.035 and (xyz or rms(r) <= 0.21) and fraction(pose[-25:]) >= 0.90
    peak = float(trace['arm_contact'][:last].max())
    excess = float(trace['joint_excess'][:last].max())
    stable = not failed and peak <= 1.0 and excess <= 0.01 and fraction(good_support) >= 0.90
    return dict(
        name=case.get('name', 'case'),
        request=case,
        failed=failed,
        failure_step=last if failed else None,
        work_steps=max(0, last - settle),
        passed=stable and pose_ok and drive and simultaneous >= 0.75,
        pose_passed=pose_ok,
        position_only=xyz,
        drive_passed=drive if commanded else None,
        stable=stable,
        moving=moving,
        autonomous=not commanded,
        position_rmse_m=rms(p),
        orientation_rmse_rad=None if xyz else rms(r),
        final_position_m=float(p[-1]),
        final_orientation_rad=None if xyz else float(r[-1]),
        linear_rmse_m_s=rms(z['linear_error']),
        angular_rmse_rad_s=None if xyz else rms(z['angular_error']),
        pose_fraction=fraction(pose),
        simultaneous_fraction=simultaneous,
        rest_fraction=rest,
        desired_travel=desired.tolist() if commanded else None,
        travel=actual.tolist(),
        rate_rmse=rate_rmse.tolist() if commanded else None,
        world_xy_m=z['world_displacement'][-1].tolist(),
        support_fraction=fraction(good_support),
        four_wheel_fraction=fraction(z['contacts'] == 4),
        peak_tilt_rad=float(z['tilt'].max()),
        peak_arm_contact_n=peak,
        joint_excess_rad=excess,
        slip_rms_m_s=rms(z['slip']),
        power_w=float(z['power'].mean()),
    )


def summarize(rows):
    moving = [r for r in rows if r['moving']]
    free = [r for r in rows if r['autonomous']]
    pose = [r for r in rows if not r['position_only']]
    return dict(
        requested=len(rows),
        position_only=len(rows) - len(pose),
        position_only_passed=sum(r['passed'] and r['position_only'] for r in rows),
        passed=sum(r['passed'] for r in rows),
        moving=len(moving),
        moving_passed=sum(r['passed'] for r in moving),
        autonomous=len(free),
        autonomous_passed=sum(r['passed'] for r in free),
        failures=sum(r['failed'] for r in rows),
        unstable=sum(not r['stable'] for r in rows),
        mean_position_mm=1000 * mean(r['position_rmse_m'] for r in rows),
        mean_orientation_rad=mean(r['orientation_rmse_rad'] for r in pose) if pose else None,
        mean_linear_error=mean(r['linear_rmse_m_s'] for r in rows),
        mean_angular_error=mean(r['angular_rmse_rad_s'] for r in pose) if pose else None,
        mean_simultaneous=mean(r['simultaneous_fraction'] for r in rows),
        mean_rate_error=mean(
            sum(e / limit for e, limit in zip(r['rate_rmse'], [0.018, 0.010, 0.030], strict=True)) / 3
            for r in rows
            if not r['autonomous']
        )
        if len(free) < len(rows)
        else None,
    )


def rank(summary):
    cost = (
        summary['mean_position_mm'] / 35.0
        + (summary['mean_orientation_rad'] or 0.0) / 0.21
        + summary['mean_linear_error'] / 0.095
        + (summary['mean_angular_error'] or 0.0) / 0.32
        + (summary['mean_rate_error'] or 0.0)
    )
    return [
        -summary['failures'],
        -summary['unstable'],
        summary['passed'],
        summary['moving_passed'],
        summary['mean_simultaneous'] - cost,
    ]


def evaluate(cases, output, *, backend='mujoco', checkpoint=None, save_trace=False):
    import torch

    from .actuation import Settings
    from .policy import WQACPolicy
    from .task import create_environment

    saved = load(checkpoint) if checkpoint else None
    if saved and saved['stage'] == 'teacher':
        raise ValueError(
            'Evaluation requires a student or iteration-zero checkpoint. The teacher needs simulator truth.'
        )
    cfg = Settings(**saved['settings']) if saved else Settings()
    output.mkdir(parents=True, exist_ok=True)
    env = create_environment(backend, len(cases), cfg, output / 'scene')
    try:
        obs, _ = env.reset(env.ids, cases=cases)
        policy = None
        if saved:
            # Validation should not change the sequence of PPO draws on CPU.
            with torch.random.fork_rng(devices=[]):
                policy = WQACPolicy(env.observation_size, env.critic_size, saved['frame_size'])
            policy.load_state_dict(saved['policy'])
            policy.to(env.device).eval()
        zero = env.zeros(len(cases), env.action_size)
        dead = torch.zeros_like(env.ids, dtype=torch.bool)
        frames = []
        for step in range(env.settle_steps + env.work_steps):
            action = zero
            if policy is not None and step >= env.settle_steps:
                action = policy.act(obs).masked_fill(dead[:, None], 0.0)
            _, failed, _, info = env.step(action)
            dead |= failed
            if save_trace:
                info.update(
                    actor_observation=obs,
                    action=action,
                    filtered_action=env.drives.filtered,
                    joint_position=env.state['q'][:, :22].clone(),
                    joint_velocity=env.state['dq'][:, :22].clone(),
                    push=env.force.clone(),
                )
            frames.append(info)
            obs, _ = env.observation()
        trace = {k: torch.stack([z[k] for z in frames]).cpu() for k in frames[0]}
        rows = [measure(case, {k: v[:, i] for k, v in trace.items()}, env.settle_steps) for i, case in enumerate(cases)]
        if save_trace:
            torch.save(trace, output / 'trace.pt')
        report = dict(
            backend=backend,
            policy=saved['stage'] if saved else 'zero_action',
            iteration=saved['iteration'] if saved else None,
            dt=cfg.policy_dt,
            settle_steps=env.settle_steps,
            summary=summarize(rows),
            cases=rows,
        )
        for label, disturbed in [('nominal', False), ('perturbed', True)]:
            group = [r for r in rows if ('disturbance' in r['request']) == disturbed]
            if group:
                report[label] = summarize(group)
        write_json(output / 'report.json', report)
        return report
    finally:
        env.close()


def main():
    from wqac.sim import launch_isaac

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('mujoco', 'isaac'), default='mujoco')
    parser.add_argument('--checkpoint', type=Path, help='V2 checkpoint. Omit for zero normalized actions')
    parser.add_argument(
        '--output', type=Path, default=Path('outputs/wqac/v2') / datetime.now().strftime('%Y%m%d_%H%M%S')
    )
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument('--cases', type=Path, help='JSON array of explicit TCP and chassis requests')
    tasks.add_argument('--xyz', type=float, nargs=3, help='External TCP target in metres, requires --start-xyz')
    tasks.add_argument('--offset', type=float, nargs=3, help='TCP displacement in initial heading axes, metres')
    parser.add_argument(
        '--start-xyz', type=float, nargs=3, help='Measured initial TCP position in the same world frame'
    )
    parser.add_argument('--start-yaw', type=float, default=0.0, help='Initial heading in world frame, radians')
    parser.add_argument(
        '--target-mode', choices=('pose', 'xyz', 'mixed'), help='Benchmark suite. Default same as training'
    )
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--seed', type=int, help='Default is the held-out test seed')
    parser.add_argument('--trace', action='store_true', help='Write full time series to trace.pt')
    parser.add_argument('--paired', action='store_true', help='Repeat each case under fixed perturbations')
    args = parser.parse_args()
    if (args.xyz is None) != (args.start_xyz is None) or (args.start_yaw and args.xyz is None):
        parser.error('Use --xyz with --start-xyz and optional --start-yaw, or use --offset')
    app = launch_isaac(args.backend)
    try:
        from .commands import TEST_SEED, benchmark_modes, paired

        seed = TEST_SEED if args.seed is None else args.seed
        if args.cases:
            cases = json.loads(args.cases.read_text())
        elif args.xyz is not None:
            cases = [
                dict(
                    name='world_xyz',
                    autonomous=True,
                    xyz=args.xyz,
                    start_xyz=args.start_xyz,
                    start_yaw=args.start_yaw,
                    trajectory='track',
                )
            ]
        elif args.offset is not None:
            cases = [
                dict(name='relative_xyz', autonomous=True, offset=args.offset, position_only=True, trajectory='track')
            ]
        else:
            mode = args.target_mode or (load(args.checkpoint)['training']['target_mode'] if args.checkpoint else 'pose')
            cases = benchmark_modes(seed, args.count, mode)
        if args.paired:
            cases = paired(cases, seed)
        report = evaluate(cases, args.output, backend=args.backend, checkpoint=args.checkpoint, save_trace=args.trace)
        print(json.dumps(report['summary']), args.output / 'report.json', flush=True)
    finally:
        if app:
            app.close()


if __name__ == '__main__':
    main()
