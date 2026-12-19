"""W2 velocity and fixed-work-frame TCP references for whole-body learning.

Each external case has a name and either velocity=[vx,vy,wz] in the heading
frame or autonomous=true. Supply an absolute pose=[x,y,z,qw,qx,qy,qz] or
offset=[dx,dy,dz] and rotation=[rx,ry,rz] relative to the supplied TCP origin.
For relative requests the origin is identity. The task anchors the reference
to the settled TCP for scoring and privileged observations. Absolute requests
start from the externally specified TCP pose in the work frame.
For position tracking alone use offset and position_only=true, or supply xyz
and start_xyz in the same external frame with optional start_yaw in radians.
Offsets and rotation vectors use the fixed work axes, metres and radians.
trajectory='hold' reaches early, 'track' moves for most of the work interval.
stop_go=true inserts a full stop between two constant-speed segments.
"""

import math
import random

import torch

from wqac.sim import torch_geometry as g

VALIDATION_SEED = 61403
TEST_SEED = 81371
XYZ_PROBABILITY = {'mixed': 0.5, 'xyz': 1.0, 'pose': 0.0}


def _quaternion(vector):
    """Rotation vector exponential, including the identity at zero angle."""
    half = vector.norm(dim=-1, keepdim=True) * 0.5
    return torch.cat((half.cos(), 0.5 * torch.sinc(half / math.pi) * vector), dim=-1)


def _resolve_target(case):
    """Convert externally measured coordinates to a displacement in the initial heading frame."""
    if 'xyz' in case:
        if 'start_xyz' not in case:
            raise ValueError('xyz requires the externally measured initial TCP position start_xyz')
        if {'pose', 'start_pose', 'offset', 'rotation'} & case.keys() or not case.get('position_only', True):
            raise ValueError('xyz is position-only and cannot be combined with pose, start_pose, offset or rotation')
        # Subtract before casting to float32 so large common offsets cancel accurately.
        dx, dy, dz = (goal - start for goal, start in zip(case['xyz'], case['start_xyz'], strict=True))
        yaw = case.get('start_yaw', 0.0)
        c, s = math.cos(yaw), math.sin(yaw)
        return dict(case, offset=[c * dx + s * dy, -s * dx + c * dy, dz], position_only=True)
    if 'start_xyz' in case or 'start_yaw' in case:
        raise ValueError('start_xyz and start_yaw require xyz')
    if 'start_pose' in case and 'pose' not in case:
        raise ValueError('start_pose requires pose')
    if 'pose' in case and ('offset' in case or 'rotation' in case):
        raise ValueError('Use either absolute pose or relative offset and rotation')
    if case.get('position_only', False) and ('pose' in case or 'rotation' in case):
        raise ValueError('position_only=true conflicts with pose or rotation')
    return case


class Commands:
    def __init__(self, n, device, seconds=6.0):
        if seconds <= 0:
            raise ValueError('Work duration must be positive')
        self.seconds = seconds
        self.origin = torch.zeros(n, 7, device=device)
        self.origin[:, 3] = 1.0
        self.final_pose = self.origin.clone()
        self.rotation = torch.zeros(n, 3, device=device)
        self.velocity = torch.zeros_like(self.rotation)
        self.commanded = torch.ones(n, dtype=torch.bool, device=device)
        self.position_only = torch.zeros_like(self.commanded)
        self.stop_go = torch.zeros_like(self.commanded)
        self.duration = torch.full((n,), 0.35 * seconds, device=device)
        self.knots = self.origin.new_tensor([0, 3, 5, 8])

    def _set(self, ids, origin, velocity, commanded, stop_go, track, position, rotation, position_only):
        self.origin[ids] = origin
        self.velocity[ids] = velocity
        self.commanded[ids] = commanded
        self.position_only[ids] = position_only
        self.stop_go[ids] = stop_go
        self.duration[ids] = (0.35 + 0.50 * track.to(self.duration)) * self.seconds
        rotation = rotation.masked_fill(position_only[:, None], 0.0)
        self.final_pose[ids, :3] = position
        self.final_pose[ids, 3:] = g.multiply(_quaternion(rotation), origin[:, 3:])
        self.rotation[ids] = rotation

    @torch.no_grad()
    def reset(self, ids, origin, difficulty, target_mode='mixed'):
        """Grow each command family gradually while keeping early tasks in the mixture."""
        if target_mode not in XYZ_PROBABILITY:
            raise ValueError('Expected target_mode mixed, xyz or pose')
        origin = origin.to(self.origin)
        u = torch.rand(len(ids), 15, device=self.origin.device)
        position_only = u[:, 14] < XYZ_PROBABILITY[target_mode]

        def ramp(begin, end):
            return min(1.0, max(0.0, (difficulty - begin) / (end - begin)))

        # The fractional last interval adds each family without a sudden jump
        # in its probability. At difficulty zero 3/4 stand and 1/4 roll.
        # Stand, straight, yaw, stop-go, curve, moving TCP, autonomous, lateral.
        slots = 4 / 3 + (2 / 3) * ramp(0, 0.15) + 6 * ramp(0.15, 0.75)
        family = (u[:, 0] * slots).long()
        forward = (family == 1) | (family == 3) | (family == 4) | (family == 5)
        yaw = (family == 2) | (family == 4)
        autonomous = family == 6
        # Keep both signs at low speed. Grow new axes only after introduction.
        direction = torch.where(u[:, 1:4] < 0.5, -1.0, 1.0)
        speed = (0.65 + 0.35 * u[:, 4:7]) * direction
        speed *= min(1.0, 6.0 / self.seconds)
        vx = speed[:, 0] * (0.004 + 0.026 * ramp(0, 0.85)) * forward
        vy = speed[:, 1] * (0.003 + 0.011 * ramp(0.65, 1)) * (family == 7)
        wz = speed[:, 2] * (0.008 + 0.042 * ramp(0.15, 0.90)) * yaw
        velocity = torch.stack((vx, vy, wz), dim=-1)

        # Start with exact balance, small TCP translations at rest, or rolling
        # while holding the tool still. Later combine motion and pose changes.
        stand_motion = u[:, 13] < 1 / 3 + 0.5 * ramp(0, 0.55)
        drive_motion = u[:, 13] < ramp(0.10, 0.55)
        move = torch.where(family == 0, stand_motion, drive_motion) | (family == 5) | autonomous
        # Draw the work target independently of chassis speed and direction.
        # Progress from +/-4 mm to the low, retracted region of the benchmark.
        extent = ramp(0, 0.90)
        x = 0.004 - 0.008 * u[:, 7] - extent * (0.014 + 0.077 * u[:, 7])
        y = (2 * u[:, 8] - 1) * (0.004 + 0.066 * extent)
        z = 0.004 - 0.008 * u[:, 9] - extent * (0.014 + 0.072 * u[:, 9])
        rotation = (2 * u[:, 10:13] - 1) * (0.12 * ramp(0.10, 0.95)) * move[:, None]
        # Half of autonomous requests grow from a near reach to a mix of
        # intermediate and distant goals without prescribing a base route.
        far = autonomous & (u[:, 13] >= 0.5)
        reach = 0.04 + ramp(0.55, 1) * (0.30 + 0.34 * u[:, 7].sqrt())
        offset = torch.stack((torch.where(far, reach, x), y, z), dim=-1)
        position = origin[:, :3] + offset * move[:, None]
        self._set(
            ids, origin, velocity, ~autonomous, family == 3, (family == 5) | far, position, rotation, position_only
        )

    @torch.no_grad()
    def assign(self, ids, origin, cases):
        """Install a JSON list without sampling, rescaling or screening goals for reachability."""
        if len(ids) != len(cases):
            raise ValueError('Expected one case per selected environment')
        if not cases:
            return
        origin = origin.to(self.origin)
        cases = [_resolve_target(case) for case in cases]
        for case in cases:
            if ('velocity' in case) == case.get('autonomous', False):
                raise ValueError('Specify either velocity or autonomous=true')
            if case.get('trajectory', 'hold') not in ('hold', 'track'):
                raise ValueError('Expected trajectory hold or track')

        def vectors(key):
            data = self.origin.new_tensor([c.get(key, [0, 0, 0]) for c in cases])
            if data.shape != (len(cases), 3) or not data.isfinite().all():
                raise ValueError(f'Expected three finite numbers for {key}')
            return data

        def flags(key, value):
            return torch.tensor([c.get(key) == value for c in cases], device=self.origin.device)

        velocity = vectors('velocity')
        offset = vectors('offset')
        relative = _quaternion(vectors('rotation'))
        absolute = self.origin.new_tensor([c.get('pose', [0, 0, 0, 1, 0, 0, 0]) for c in cases])
        if (
            absolute.shape != origin.shape
            or not absolute.isfinite().all()
            or ((absolute[:, 3:].norm(dim=1) - 1).abs() > 1.0e-3).any()
        ):
            raise ValueError('Expected xyz and unit wxyz for each absolute pose')
        use_pose = torch.tensor(['pose' in c for c in cases], device=self.origin.device)[:, None]
        position = torch.where(use_pose, absolute[:, :3], origin[:, :3] + offset)
        target = torch.where(use_pose, absolute[:, 3:], g.multiply(relative, origin[:, 3:]))
        rotation = g.rotation_error(target, origin[:, 3:])
        self._set(
            ids,
            origin,
            velocity,
            ~flags('autonomous', True),
            flags('stop_go', True),
            flags('trajectory', 'track'),
            position,
            rotation,
            flags('position_only', True),
        )

    def reference(self, t):
        """Evaluate continuous references at each row's active time in seconds."""
        t = t.to(self.origin)
        # Every speed transition takes 10% of the interval. Integrate each
        # cubic ramp analytically, including the constant part after it ends.
        u = (10 * (t / self.seconds).clamp(0, 1))[:, None] - self.knots
        x = u.clamp(0, 1)

        def envelope(ramps):
            start, brake, restart, end = ramps.unbind(-1)
            return (start - end + (restart - brake) * self.stop_go)[:, None]

        speed = envelope(x.square() * (3 - 2 * x))
        integral = envelope(x.pow(3) * (1 - 0.5 * x) + (u - 1).clamp_min(0))
        travel = self.velocity * (0.1 * self.seconds * integral)

        # Left multiplication makes the shortest-arc angular velocity a
        # world-frame vector, even when the initial TCP is tilted.
        s = (t / self.duration).clamp(0, 1)
        progress = g.smooth(s)[:, None]
        rate = (6 * s * (1 - s) / self.duration)[:, None]
        position = torch.lerp(self.origin[:, :3], self.final_pose[:, :3], progress)
        rotation = g.multiply(_quaternion(progress * self.rotation), self.origin[:, 3:])
        twist = torch.cat((self.final_pose[:, :3] - self.origin[:, :3], self.rotation), -1) * rate
        # Preserve the outgoing transition across asynchronous row resets.
        return dict(
            velocity=self.velocity * speed,
            commanded=self.commanded.clone(),
            position_only=self.position_only.clone(),
            pose=torch.cat((position, rotation), -1),
            twist=twist,
            final_pose=self.final_pose.clone(),
            travel=travel,
        )


def benchmark(seed=VALIDATION_SEED, count=12):
    """Reproducible fixed requests, independent of Torch and the training sampler."""
    rng = random.Random(seed)
    patterns = (
        ('stationary', [0, 0, 0]),
        ('forward', [0.025, 0, 0]),
        ('backward', [-0.025, 0, 0]),
        ('left', [0, 0.012, 0]),
        ('right', [0, -0.012, 0]),
        ('yaw_left', [0, 0, 0.045]),
        ('yaw_right', [0, 0, -0.045]),
        ('curve', [0.02, 0, -0.035]),
        ('stop_go', [0.025, 0, 0]),
        ('tracking', [-0.018, 0, 0]),
        ('reach_near', None),
        ('reach_far', None),
    )
    cases = []
    for i in range(count):
        name, velocity = patterns[i % len(patterns)]
        case = {'name': name if i < len(patterns) else f'{name}_{i}'}
        if velocity is None:
            case['autonomous'] = True
        else:
            case['velocity'] = velocity.copy()
        if name == 'stop_go':
            case['stop_go'] = True
        case['trajectory'] = 'track' if name in ('tracking', 'reach_far') else 'hold'
        x = rng.uniform(-0.045, -0.025)
        if name == 'reach_far':
            x = rng.uniform(0.55, 0.63)
        elif name in ('backward', 'tracking'):
            x -= 0.045
        case['offset'] = [x, rng.uniform(-0.05, 0.05), rng.uniform(-0.075, -0.035)]
        case['rotation'] = [rng.uniform(-0.075, 0.075) for _ in range(3)]
        cases.append(case)
    return cases


def benchmark_modes(seed, count, target_mode):
    """Use identical base commands and TCP positions for the two tracking tasks."""
    if target_mode not in XYZ_PROBABILITY:
        raise ValueError('Expected target_mode mixed, xyz or pose')
    cases = benchmark(seed, count)
    if target_mode == 'pose':
        return cases
    xyz = []
    for case in cases:
        request = dict(case, name=case['name'] + '_xyz', position_only=True)
        del request['rotation']
        xyz.append(request)
    return cases + xyz if target_mode == 'mixed' else xyz


def paired(cases, seed):
    """Repeat the same goals with reproducible drive and encoder errors and pushes."""
    rng = random.Random(seed + 193)
    perturbed = []
    for i, case in enumerate(cases):
        changes = dict(
            bias=[rng.uniform(-0.018, 0.018) for _ in range(6)],
            lag=rng.uniform(0.15, 0.50),
            encoder_gain=rng.uniform(0.955, 1.045),
            force=[rng.uniform(-32, 32), rng.uniform(-32, 32), 0.0],
            push_phase=rng.uniform(0.22, 0.78),
        )
        perturbed.append(dict(case, name=case.get('name', str(i)) + '_perturbed', disturbance=changes))
    return cases + perturbed
