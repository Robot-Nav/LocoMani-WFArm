"""Generate external TCP tests with no access to kinematics or the training sampler."""

import argparse
import json
import math
import random
from pathlib import Path

# Same spatial envelope as the original 72-goal sweep. Sampling is stratified
# independently within the central and wider regions, without screening.
REGIONS = {
    'central': ((0.25, -0.50, 0.25), (0.72, 0.50, 1.10)),
    'boundary': ((0.12, -0.78, 0.07), (0.88, 0.78, 1.22)),
}


def generate(seed, count):
    if count < 3 or count % 3:
        raise ValueError('Use a positive multiple of three for the 2:1 regional split')
    rng = random.Random(seed)
    poses = {}
    for name, (lo, hi) in REGIONS.items():
        n = count // 3 * (2 if name == 'central' else 1)
        columns = []
        for lower, upper in zip((*lo, -33.0, 42.0, -22.0), (*hi, 33.0, 120.0, 22.0), strict=True):
            column = [lower + (upper - lower) * (i + rng.random()) / n for i in range(n)]
            rng.shuffle(column)
            columns.append(column)
        for j, (x, y, z, roll, pitch, offset) in enumerate(zip(*columns, strict=True)):
            r, p, b = (math.radians(angle) / 2.0 for angle in (roll, pitch, offset))
            yaw = b + math.atan2(y, x) / 2.0
            cr, cp, cy = map(math.cos, (r, p, yaw))
            sr, sp, sy = map(math.sin, (r, p, yaw))
            poses[f'{name}_{j:03}'] = [
                x,
                y,
                z,
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ]
    return poses


def example_cases():
    """Straight, in-place yaw, combined and stationary routes with a fixed local target."""
    import torch

    from wqac.sim.robot.robot_spec import load_w2_arm_spec
    from .task import work_pose

    routes = {
        'forward': [0.3, 0.0],
        'back': [-0.3, 0.0],
        'left': [0.0, 0.12],
        'right': [0.0, -0.24],
        'forward_left': [0.2, 0.24],
        'back_right': [-0.3, -0.12],
        'forward_right': [0.4, -0.24],
        'stationary': [0.0, 0.0],
    }
    local = torch.tensor(
        load_w2_arm_spec().TRAINING_PROFILE['route_pose']
    ).expand(len(routes), -1)
    targets = work_pose(local, *torch.tensor(list(routes.values())).unbind(-1))
    return dict(zip(routes, targets.tolist())), routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, default=72)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    poses = generate(args.seed, args.count)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        seed=args.seed,
        count=args.count,
        regions=REGIONS,
        frame='fixed work-start heading, metres, wxyz',
        distribution='Latin hypercube per region, central:boundary 2:1, no rejection or filtering',
        orientation_deg='Rz(bearing +/-22) Ry(42 to 120) Rx(+/-33)',
    )
    for name, content in [
        ('protocol', protocol),
        ('poses', poses),
        ('positions', {k: v[:3] for k, v in poses.items()}),
    ]:
        (args.output / f'{name}.json').write_text(json.dumps(content, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
