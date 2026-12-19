"""Measure WQAC on fixed requests without dropping infeasible goals."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import FORMAT


def parameters():
    from wqac.v1.control import motion_limits

    from .task import WQACSettings

    return WQACSettings(w2_motion_limits=motion_limits())


def robot_signature():
    from wqac.sim.workspace import robot_spec

    asset = robot_spec()
    paths = (
        asset.URDF_PATH,
        asset.ASSET_DIR / 'config/robot.json',
        asset.ASSET_DIR / 'config/robot_calibration.json',
        asset.ASSET_DIR / 'config/operating_limits.json',
    )
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def load_state(checkpoint):
    import torch

    return torch.load(checkpoint, map_location='cpu', weights_only=True)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def drive_metrics(speed, period, span, reference_span, rmse):
    """Reject standstill and wrong-phase motion even when the TCP stays on target."""
    amplitude = abs(speed) * period / (2.0 * math.pi)
    tracking = reference_span > 0.0 and span >= 0.5 * reference_span and rmse <= 0.5 * amplitude
    return dict(
        base_longitudinal_span_m=span,
        reference_longitudinal_span_m=reference_span,
        longitudinal_rmse_m=rmse,
        drive_passed=bool(not speed or tracking),
    )


def drive_passed(mode, speed, period, route, mean_x, mean_yaw, longitudinal, lateral, yaw_rmse, span, ref_span):
    if mode in ('tracking', 'mobile'):
        if not drive_metrics(speed, period, span, ref_span, longitudinal)['drive_passed']:
            return False
    x, yaw = route
    # A robot that ignores a nonzero route can never pass by holding its arm.
    travel = not x or 0.70 <= mean_x / x <= 1.30
    turn = not yaw or 0.65 <= mean_yaw / yaw <= 1.35
    return travel and turn and longitudinal <= 0.04 and lateral <= 0.04 and yaw_rmse <= 0.08


def summarize(cases):
    from statistics import mean

    rows = list(cases.values())
    success = [r for r in rows if r['passed']]
    moving = [r for r in rows if r['motion_required']]
    return dict(
        requested=len(rows),
        planned=sum(r['planned'] for r in rows),
        rejected_path=sum(r['collision_plan_blocked'] for r in rows),
        rejected_ik=sum(not r['planned'] and not r['collision_plan_blocked'] for r in rows),
        passed=len(success),
        motion_required=len(moving),
        motion_passed=sum(r['passed'] for r in moving),
        turns_required=sum(bool(r['requested_route'][1]) for r in rows),
        route_mismatches=sum(not r['route_matched'] for r in rows),
        turns_passed=sum(bool(r['requested_route'][1]) and r['passed'] for r in rows),
        stops=sum(r['stopped'] for r in rows),
        failures=sum(r['failed_physics'] for r in rows),
        contacts=sum(r['peak_arm_contact_n'] > 1.0 for r in rows),
        peak_arm_contact_n=max(r['peak_arm_contact_n'] for r in rows),
        passed_mean_position_mm=mean(r['position_rmse_m'] * 1000 for r in success) if success else None,
        passed_mean_angle_rad=mean(r['orientation_rmse_rad'] for r in success) if success else None,
    )


def measure(env, policy, names, routes=None):
    import torch

    live = torch.ones_like(env.plan_valid)
    stopped = ~live
    failed = ~live
    rows = []
    with torch.inference_mode():
        steps = round(env.cfg.episode_seconds / env.cfg.policy_dt)
        for i in range(steps):
            action = policy.act(env.observation()) if policy else env.zeros(env.num_envs, env.action_size)
            _, _, end, timeout, s = env.step(action)
            if not s['finite'].all():
                raise FloatingPointError('Nonfinite W2 evaluation state')
            stopped |= live & s['collision_limited']
            failed |= live & end & ~s['collision_limited']
            hold = live & ~end & s['hold']
            reached = (s['position'] < 0.035) & (s['orientation'] < 0.21)
            rows.append(
                torch.stack(
                    (
                        hold,
                        s['position'],
                        s['orientation'],
                        s['support'],
                        s['stance'],
                        reached,
                        s['base_x'],
                        s['base_y'],
                        s['base_yaw'],
                        s['desired_x'],
                        s['path_error'],
                        s['yaw_error'],
                        s['slip'],
                        s['arm_contact'] * live,
                        live & (env.time > env.cfg.settle_seconds) & ~s['hold'],
                        s['lateral_error'],
                    ),
                    dim=-1,
                )
            )
            live &= ~(end | timeout)
            if env.device.type == 'cuda' and (i + 1) % 100 == 0:
                print(f'[WQAC V1] {i + 1}/{steps} control steps', flush=True)
    history = torch.stack(rows).cpu().numpy()
    cases = {}
    for j, name in enumerate(names):
        trace = history[:, j]
        hold = trace[trace[:, 0] > 0].astype('float64')
        route = env.route[j].tolist()
        expected = routes[name] if routes else route
        matched = all(abs(a - b) < 1.0e-5 for a, b in zip(route, expected, strict=True))
        moving = trace[trace[:, 14] > 0].astype('float64')
        row = dict(
            requested_route=expected,
            route_matched=matched,
            requested_target=env.targets[j].tolist(),
            route=route,
            motion_required=bool(any(expected) or env.mode in ('tracking', 'mobile')),
            planned=bool(env.plan_valid[j]),
            collision_plan_blocked=bool(env.collision_plan_blocked[j]),
            stopped=bool(stopped[j]),
            failed_physics=bool(failed[j]),
            peak_arm_contact_n=float(trace[:, 13].max()),
            hold_frames=len(hold),
            passed=False,
            drive_passed=False,
        )
        if len(moving):
            transient = (moving**2).mean(0) ** 0.5
            row.update(
                transition_position_rmse_m=transient[1],
                transition_angle_rmse_rad=transient[2],
                transition_x_rmse_m=transient[10],
                transition_yaw_rmse_rad=transient[11],
                transition_support=moving[:, 3].mean(),
                coordinated=bool(
                    transient[1] <= 0.05
                    and transient[2] <= 0.25
                    and transient[10] <= 0.04
                    and transient[11] <= 0.08
                    and moving[:, 3].mean() >= 0.90
                ),
            )
        if len(hold):
            mean = hold.mean(0)
            rms = (hold**2).mean(0) ** 0.5
            span = hold[:, 6].max() - hold[:, 6].min()
            ref_span = hold[:, 9].max() - hold[:, 9].min()
            drive = drive_passed(
                env.mode,
                env.cfg.mobile_speed,
                env.cfg.mobile_period,
                route,
                route[0] + mean[10],
                mean[8],
                rms[10],
                rms[15],
                rms[11],
                span,
                ref_span,
            )
            row.update(
                drive_passed=bool(drive),
                mean_base_x_m=mean[6],
                mean_base_yaw_rad=mean[8],
                longitudinal_rmse_m=rms[10],
                lateral_rmse_m=rms[15],
                yaw_rmse_rad=rms[11],
                position_rmse_m=rms[1],
                orientation_rmse_rad=rms[2],
                support_fraction=mean[3],
                stance_ratio=mean[4],
                hold_success=mean[5],
                wheel_slip_rms_m_s=mean[12] ** 0.5,
                base_span_m=span,
                reference_span_m=ref_span,
                passed=bool(
                    matched
                    and row['planned']
                    and row['coordinated']
                    and not row['stopped']
                    and not row['failed_physics']
                    and drive
                    and row['peak_arm_contact_n'] <= 1.0
                    and mean[3] >= 0.95
                    and mean[4] >= 0.75
                    and mean[5] >= 0.8
                ),
            )
        cases[name] = row
    return cases


def evaluate(
    goals, output, mode, *, backend='mujoco', checkpoint=None, cfg=None, iterations=75, routes=None, actuator_test=False
):
    import torch

    from wqac.sim.workspace import validate_goal

    from .policy import WQACPolicy
    from .task import create_environment

    if not isinstance(goals, dict) or not goals:
        raise ValueError('Use a nonempty JSON object mapping names to xyz and wxyz')
    if routes is not None and (mode not in ('approach', 'mobile') or routes.keys() != goals.keys()):
        raise ValueError('Preferred approach routes must match the goal names')
    targets = torch.stack([validate_goal(v) for v in goals.values()])
    cfg = cfg or parameters()
    saved = load_state(checkpoint) if checkpoint else None
    output.mkdir(parents=True, exist_ok=False)
    env = create_environment(backend, len(goals), cfg, output / 'scene')
    try:
        env.configure(
            targets=targets, mode=mode, iterations=iterations, preferred=[routes[k] for k in goals] if routes else None
        )
        # Paired ablation inside the training distribution. Both controllers
        # receive exactly the same signed motor offsets and previous-command lag.
        if actuator_test:
            env.arm_bias[:] = env.tensor([0.018, -0.020, 0.014, -0.017, 0.016, -0.012])
            env.delay[:] = 0.5
        actuator = dict(arm_bias_rad=env.arm_bias[0].tolist(), previous_command_weight=float(env.delay[0]))
        policy = None
        if saved is not None:
            policy = WQACPolicy(env.observation_size).to(env.device)
            policy.load_state_dict(saved['policy'])
            policy.eval()
        cases = measure(env, policy, list(goals), routes)
    finally:
        env.close()
    report = dict(
        format=FORMAT,
        robot='w2-arm',
        mode=mode,
        backend=backend,
        settings=asdict(cfg),
        actuator=actuator,
        assets=robot_signature(),
        iterations=iterations,
        checkpoint=str(checkpoint) if checkpoint else None,
        training_iteration=saved['iteration'] if saved else None,
        summary=summarize(cases),
        cases=cases,
    )
    write_json(output / 'report.json', report)
    print(mode, json.dumps(report['summary']), flush=True)
    return report


def main():
    from wqac.sim import launch_isaac

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('mujoco', 'isaac'), default='mujoco')
    parser.add_argument('--mode', choices=('tracking', 'mobile', 'approach', 'stationary'), default='mobile')
    parser.add_argument('--goals', type=Path, help='JSON task poses. Default: eight W2 examples')
    parser.add_argument('--output', type=Path, help='New directory. Default: outputs/wqac/v1/<timestamp>')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--routes', type=Path, help='Required approach trajectory per test goal')
    parser.add_argument('--actuator-test', action='store_true', help='Apply paired arm target offsets and lag')
    args = parser.parse_args()
    app = launch_isaac(args.backend)
    try:
        import torch

        torch.set_num_threads(1)
        from .goals import example_cases

        routes = None
        if args.goals:
            goals = json.loads(args.goals.read_text())
        else:
            goals, routes = example_cases()
            if args.mode not in ('mobile', 'approach'):
                routes = None
        if args.routes:
            routes = json.loads(args.routes.read_text())
        output = args.output or Path('outputs/wqac/v1') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        print(f'[WQAC V1] {output.resolve()} | {args.checkpoint or "zero residual"}', flush=True)
        evaluate(
            goals,
            output,
            args.mode,
            backend=args.backend,
            checkpoint=args.checkpoint,
            actuator_test=args.actuator_test,
            routes=routes,
        )
    finally:
        if app is not None:
            app.close()


if __name__ == '__main__':
    main()
