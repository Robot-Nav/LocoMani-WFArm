"""Plan a straight approach and a turn before reaching a fixed TCP target.

All poses use metres and wxyz. The route is expressed in the starting heading
frame. The IK solution and residual error are in the final heading frame.
Planning never writes to the physics state.
"""

import torch

from wqac.sim import torch_geometry as geometry
from wqac.v1.solver import pose_error

# Wheel-centre displacement required for approximately zero lateral slip.
FOOTPRINT_GAIN = 0.80
TURN_SECONDS = 6.0
COMBINED_DRIVE_SECONDS = 3.2


def arrival_targets(targets, route):
    """Express fixed targets in the frame after driving along X, then turning."""
    distance, yaw = route.unbind(-1)
    zero = torch.zeros_like(yaw)
    origin = torch.stack((distance, zero, zero), dim=-1)
    inverse = geometry.from_euler(zero, zero, -yaw)
    return torch.cat(
        (geometry.rotate(inverse, targets[..., :3] - origin), geometry.multiply(inverse, targets[..., 3:])), dim=-1
    )


def _alternatives(max_distance, max_yaw, like):
    # Include pure translation, pure yaw and mixed approaches. A zero limit
    # removes the corresponding degree of freedom without duplicating routes.
    distances = range(-4, 5) if max_distance else (0,)
    turns = range(-4, 5) if max_yaw else (0,)
    routes = [(i * max_distance / 4, j * max_yaw / 4) for i in distances for j in turns if i or j]
    if max_distance:
        # Refine straight approaches halfway between each pair of grid points.
        routes.extend((i * max_distance / 8, 0.0) for i in range(-7, 8, 2))
    return like.new_tensor(routes).reshape(-1, 2)


def _sweep(env, start, end, route, working=False):
    """Use the same turning stance in the IK support check and geometry sweep."""
    support, guard = env.support_workspace, env.collision_guard
    turning = route[:, 1].ne(0)
    ids = turning.nonzero().flatten()
    if not len(ids):
        return guard.planned_paths(start, end, support)
    straight = (~turning).nonzero().flatten()
    blocked = torch.zeros_like(turning)
    if len(straight):
        blocked[straight] = guard.planned_paths(start[straight], end[straight], support)

    t = torch.linspace(0.0, 1.0, 65, device=start.device)
    fraction = t if working else geometry.smooth(t)
    path = start[ids, None].lerp(end[ids, None], fraction[None, :, None])
    yaw = route[ids, 1:2].expand(-1, len(t))
    if not working:
        delay = COMBINED_DRIVE_SECONDS * route[ids, 0:1].ne(0)
        yaw = yaw * geometry.smooth((t * (delay + TURN_SECONDS) - delay) / TURN_SECONDS)
    foot_xy = support.turn_footprint(FOOTPRINT_GAIN * yaw.flatten())
    q = path.flatten(0, 1)
    feasible = env.solver.feasible(q, hand=env.solver.pose(q)[:, :3], foot_xy=foot_xy)[0]
    blocked[ids] = ~feasible.view(len(ids), -1).all(1) | guard.posture_path(path, support, foot_xy)
    return blocked


def _solve(env, targets, routes, iterations, stroke):
    """Batch IK over targets and alternatives, sweeping in order of preference."""
    n, count = routes.shape[:2]
    solver = env.solver
    local = arrival_targets(targets[:, None], routes).reshape(-1, 7)
    start = solver.home.expand(len(local), -1)
    plan, valid, error = solver.plan(local, start, iterations, retry=env.cfg.retry_plan)
    # The approach is only useful if the fixed TCP is reachable at both
    # extremes of the commanded stroke. Positive wheel travel moves the
    # target backwards in the arrival frame, including after a turn.
    travel = stroke.repeat_interleave(count)
    work = plan.clone()
    moving = (valid & travel.ne(0)).nonzero().flatten()
    sweep_cost = travel.new_zeros(len(travel))
    if len(moving):
        extreme = local[moving].clone()
        extreme[:, 0] -= travel[moving]
        end, ok, residual = solver.plan(extreme, plan[moving], min(iterations, 24), retry=False)
        valid[moving] = ok
        work[moving] = end
        sweep_cost[moving] = residual[:, :3].norm(dim=-1) / 0.020 + residual[:, 3:].norm(dim=-1) / 0.12
    valid = valid.view(n, count)
    possible = valid.any(dim=1)

    # Prefer short approaches with small endpoint residuals. Yaw requires a
    # second maneuver, so straight approaches win when other costs are close.
    distance, yaw = routes.abs().unbind(-1)
    cost = distance / max(env.cfg.max_distance, 1.0e-6) + yaw / max(env.cfg.max_yaw, 1.0e-6)
    cost += (error[:, :3].norm(dim=-1) / 0.020 + error[:, 3:].norm(dim=-1) / 0.12).view(n, count)
    cost += sweep_cost.view(n, count)
    cost.masked_fill_(~valid, torch.inf)
    choice = torch.zeros(n, device=plan.device, dtype=torch.long)
    accepted = torch.zeros_like(possible)
    remaining = possible.nonzero().flatten()
    # MuJoCo geometry runs on the host for both physics backends. Check only
    # the best remaining proposal per request, then retry rejected sweeps.
    while len(remaining):
        column = cost[remaining].argmin(dim=1)
        indices = remaining * count + column
        selected_routes = routes.reshape(-1, 2)[indices]
        blocked = _sweep(env, solver.home.expand(len(indices), -1), plan[indices], selected_routes)
        sweep = travel[indices].ne(0) & ~blocked
        swept_ids = indices[sweep]
        if len(swept_ids):
            blocked[sweep] = _sweep(env, plan[swept_ids], work[swept_ids], selected_routes[sweep], working=True)
        choice[remaining] = indices
        accepted[remaining] = ~blocked
        cost[remaining, column] = torch.inf
        remaining = remaining[blocked & cost[remaining].isfinite().any(dim=1)]
    return plan[choice], work[choice], accepted, possible & ~accepted, routes.reshape(-1, 2)[choice]


@torch.no_grad()
def plan_approach(env, targets, iterations, preferred=None, *, allow_approach=None, fixed_route=False, stroke=None):
    """Return both endpoint postures, validity, arrival error, path rejection and route.

    A nonzero preferred route takes precedence for training. Entries where
    allow_approach is false can only reach in place. Otherwise keep a valid
    stationary reach. Failed requests stay at home with a zero route.
    A path rejection means at least one supported IK candidate existed, but
    none passed the collision sweep. Search is finite and assumes flat ground.
    """
    home = env.solver.home
    targets = torch.as_tensor(targets, device=home.device, dtype=home.dtype)
    bounds = env.cfg.max_distance, env.cfg.max_yaw
    if getattr(env, 'randomize', False):
        d = env.residual_difficulty
        bounds = bounds[0] * (0.2 + 0.8 * d), bounds[1] * d
    n = len(targets)
    route = home.new_zeros(n, 2)
    plan = home.expand(n, -1).clone()
    work = plan.clone()
    if stroke is None:
        stroke = home.new_zeros(n)
    valid = torch.zeros(n, device=home.device, dtype=torch.bool)
    blocked = torch.zeros_like(valid)
    allowed = torch.ones_like(valid) if allow_approach is None else torch.as_tensor(allow_approach, device=home.device)

    def attempt(ids, routes):
        # Bound temporary buffers for large parallel training batches.
        chunk = max(1, 2048 // routes.shape[1])
        for rows, choices in zip(ids.split(chunk), routes.split(chunk), strict=True):
            if not len(rows):
                continue
            candidate, end, ok, rejected, selected = _solve(env, targets[rows], choices, iterations, stroke[rows])
            take = rows[ok]
            plan[take], route[take] = candidate[ok], selected[ok]
            work[take] = end[ok]
            valid[take] = True
            blocked[rows] |= rejected

    if preferred is not None:
        preferred = torch.as_tensor(preferred, device=home.device, dtype=home.dtype)
        if fixed_route and (preferred.abs() > home.new_tensor(bounds)).any():
            raise ValueError('Requested route exceeds the W2 travel or yaw range')
        requested = allowed if fixed_route else allowed & preferred.ne(0).any(dim=1)
        ids = requested.nonzero().flatten()
        attempt(ids, preferred[ids, None])
    if not fixed_route:
        remaining = (~valid).nonzero().flatten()
        attempt(remaining, route[remaining, None])
        remaining = (allowed & ~valid).nonzero().flatten()
        if len(remaining):
            alternatives = _alternatives(*bounds, home)
            if len(alternatives):
                attempt(remaining, alternatives.expand(len(remaining), -1, -1))

    error = pose_error(arrival_targets(targets, route), env.solver.pose(plan))
    return plan, work, valid, error, blocked & ~valid, route
