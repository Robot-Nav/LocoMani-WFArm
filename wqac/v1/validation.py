"""Paired CPU validation and independent final testing for WQAC."""

import json
import tempfile
from pathlib import Path
from statistics import mean

import torch

from wqac.v1.goals import generate

from .evaluate import evaluate, load_state, write_json

VALIDATION_SEED = 94321
TEST_SEED = 94349
MODES = ('approach', 'tracking', 'mobile', 'actuator', 'routes')
RANK_FIELDS = (
    'contacts',
    'failures',
    'stops',
    '-passed',
    '-worst_mode_passed',
    '-motion_passed',
    'missing_holds',
    'normalized_pose_error',
)


def mobile_cases(seed, count):
    """Exercise both signs of straight, turning and mixed routes with independent TCP jitter."""
    from wqac.sim.robot.robot_spec import load_w2_arm_spec
    from .task import work_pose

    patterns = ((0.30, 0.0), (0.0, -0.18), (-0.30, 0.12), (-0.25, 0.0), (0.0, 0.18), (0.25, -0.24))
    generator = torch.Generator().manual_seed(seed)
    routes = torch.tensor([patterns[i % len(patterns)] for i in range(count)])
    # Targets are specified relative to the end of the approach, then fixed in the work frame.
    local = torch.tensor(load_w2_arm_spec().TRAINING_PROFILE['validation_pose']).repeat(count, 1)
    local[:, :3] += torch.empty(count, 3).uniform_(-0.012, 0.012, generator=generator)
    local[:, 3:] /= local[:, 3:].norm(dim=-1, keepdim=True)
    targets = work_pose(local, *routes.unbind(-1))
    keys = [f'mobile_{i:03}' for i in range(count)]
    return dict(zip(keys, targets.tolist())), dict(zip(keys, routes.tolist()))


def _rank(reports):
    """Minimize lexicographically. Compare pose errors over all measured holds."""
    scores = [r['summary'] for r in reports.values()]
    rows = [row for report in reports.values() for row in report['cases'].values() if row['planned']]
    # The two scales are the simultaneous success tolerances in evaluate.measure.
    errors = [row['position_rmse_m'] / 0.035 + row['orientation_rmse_rad'] / 0.21 for row in rows if row['hold_frames']]
    return [
        *(sum(s[k] for s in scores) for k in ('contacts', 'failures', 'stops')),
        -sum(s['passed'] for s in scores),
        -min(s['passed'] for s in scores),
        -sum(s['motion_passed'] for s in scores),
        len(rows) - len(errors),
        mean(errors) if errors else 0.0,
    ]


def _comparison(reference, candidate):
    a, b = reference['cases'], candidate['cases']
    common = [k for k in a if a[k]['passed'] and b[k]['passed']]
    return dict(
        newly_passed=[k for k in a if not a[k]['passed'] and b[k]['passed']],
        newly_failed=[k for k in a if a[k]['passed'] and not b[k]['passed']],
        shared_successes=len(common),
        shared_position_delta_mm=mean((b[k]['position_rmse_m'] - a[k]['position_rmse_m']) * 1000.0 for k in common)
        if common
        else None,
        shared_angle_delta_rad=mean(b[k]['orientation_rmse_rad'] - a[k]['orientation_rmse_rad'] for k in common)
        if common
        else None,
    )


def validate(run: Path, checkpoint: Path, count: int, *, final=False):
    """Use fixed targets per split. Training validates the zero policy first."""
    checkpoint = checkpoint.resolve()
    iteration = load_state(checkpoint)['iteration']
    seed = TEST_SEED if final else VALIDATION_SEED
    folder = run / ('test' if final else 'validation')
    poses = folder / 'poses.json'
    if not poses.exists():
        write_json(poses, generate(seed, count))
    goals = json.loads(poses.read_text())
    mobile, routes = mobile_cases(seed, len(goals))
    write_json(folder / 'mobile_poses.json', mobile)
    write_json(folder / 'mobile_routes.json', routes)
    directory = folder / f'{iteration:06d}'
    reports = {}
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        for mode in MODES:
            print(f'[WQAC V1] {folder.name} {iteration} | {mode} | {len(goals)} targets', flush=True)
            path = directory / mode / 'report.json'
            if path.exists():
                reports[mode] = json.loads(path.read_text())
            else:
                # Keep reports without duplicating MuJoCo meshes at every iteration.
                with tempfile.TemporaryDirectory() as tmp:
                    fixed = mode == 'routes'
                    reports[mode] = evaluate(
                        mobile if fixed else goals,
                        Path(tmp) / mode,
                        'mobile' if fixed or mode == 'actuator' else mode,
                        backend='mujoco',
                        checkpoint=checkpoint,
                        routes=routes if fixed else None,
                        actuator_test=mode == 'actuator',
                    )
                write_json(path, reports[mode])

    result = dict(
        iteration=iteration,
        checkpoint=checkpoint.name,
        seed=seed,
        count=len(goals),
        rank=_rank(reports),
        rank_fields=list(RANK_FIELDS),
        **{mode: report['summary'] for mode, report in reports.items()},
    )
    if iteration and not final:
        result['baseline'] = {}
        for mode in MODES:
            reference = json.loads((folder / '000000' / mode / 'report.json').read_text())
            result['baseline'][mode] = _comparison(reference, reports[mode])
    write_json(directory / 'summary.json', result)
    if final:
        return result

    selection = run / 'best.json'
    best = json.loads(selection.read_text()) if selection.exists() else None
    if best is None or result['rank'] < best['rank']:
        best = result
        link = run / 'best.tmp'
        link.symlink_to(checkpoint.name)
        link.replace(run / 'best.pt')
        write_json(selection, best)
    return dict(result, best_iteration=best['iteration'], best_checkpoint=best['checkpoint'])
