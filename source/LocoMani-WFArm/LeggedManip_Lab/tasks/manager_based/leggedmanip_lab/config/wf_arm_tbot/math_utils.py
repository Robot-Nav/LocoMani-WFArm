"""Tensor geometry for WF-arm-tbot, usable without Isaac Sim.

Quaternions use (w, x, y, z); tensors may have arbitrary leading batch axes.
"""

from __future__ import annotations

import torch


def workspace_boundary_pool(positions,tail_fraction=.01):
    """Indices near the six Cartesian faces of the current arm workspace.

    Index zero is reserved for home. The pool changes with the actual FK
    positions at each curriculum fraction, independently of evaluation seeds.
    """
    import math
    if positions.ndim!=2 or positions.shape[1]!=3 or len(positions)<2 or not torch.isfinite(positions).all():
        raise ValueError('Workspace boundary sampling requires finite Nx3 FK positions including home')
    if not 0.<tail_fraction<=.5:raise ValueError('Boundary tail fraction must be in (0,.5]')
    count=max(1,math.ceil((len(positions)-1)*tail_fraction))
    candidates=positions[1:]
    return torch.unique(torch.cat([torch.topk(candidates[:,axis],count,largest=largest).indices+1
        for axis in range(3) for largest in (False,True)]))


def sample_workspace_indices(goal_count,count,device,home_fraction=.2,boundary_fraction=0.,boundary_pool=None,generator=None):
    """Mix uniform, boundary and home training targets without choosing a gait."""
    if goal_count<2 or not 0<=home_fraction<=1 or not 0<=boundary_fraction<=1:
        raise ValueError('Invalid workspace goal sampling probabilities')
    chosen=torch.randint(1,goal_count,(count,),device=device,generator=generator)
    if boundary_fraction:
        if boundary_pool is None or not len(boundary_pool) or (boundary_pool<=0).any() or (boundary_pool>=goal_count).any():
            raise ValueError('Boundary sampling requires non-home bank indices')
        boundary=boundary_pool[torch.randint(len(boundary_pool),(count,),device=device,generator=generator)]
        chosen=torch.where(torch.rand(count,device=device,generator=generator)<boundary_fraction,boundary,chosen)
    chosen[torch.rand(count,device=device,generator=generator)<home_fraction]=0
    return chosen


def stratify_velocity_commands(velocity, selector, endpoint_mask, lower, upper, standing_fraction=.3,moving_proportions=None,mixed_plane_proportions=None):
    """Include stand, straight, pure turns and mixed motion in training.

    Continuous uniform sampling gives zero probability to straight/pure-turn
    commands and exact speed limits, despite these being common joystick inputs.
    Among moving environments, 2/7 go straight, 2/7 turn in place and 3/7
    use the original mixed command. Endpoint samples keep the sampled sign.
    """
    velocity = torch.where(endpoint_mask, torch.where(velocity >= 0, upper, lower), velocity).clone()
    standing = selector < standing_fraction
    moving_selector = (selector - standing_fraction) / (1. - standing_fraction)
    if moving_proportions is not None:
        if len(moving_proportions)!=4 or min(moving_proportions)<0 or abs(sum(moving_proportions)-1.)>1e-6:
            raise ValueError('Moving command proportions must be four nonnegative values summing to one')
        a,b,c,_=moving_proportions
        straight=~standing & (moving_selector<a)
        turning=~standing & (moving_selector>=a)&(moving_selector<a+b)
        lateral=~standing & (moving_selector>=a+b)&(moving_selector<a+b+c)
        velocity[straight,1:]=0.;velocity[turning,:2]=0.
        velocity[lateral,0]=0.;velocity[lateral,2]=0.;velocity[standing]=0.
        if mixed_plane_proportions is not None:
            if len(mixed_plane_proportions)!=3 or min(mixed_plane_proportions)<0 or abs(sum(mixed_plane_proportions)-1.)>1e-6:
                raise ValueError('Mixed command proportions must be three nonnegative values summing to one')
            # Cover commonly requested two-axis commands as well as arbitrary
            # three-axis commands. This samples tasks, never limb/contact motion.
            diagonal_fraction,arc_fraction,_=mixed_plane_proportions
            mixed=~standing & (moving_selector>=a+b+c)
            mixed_selector=(moving_selector-(a+b+c))/max(moving_proportions[3],1e-12)
            velocity[mixed & (mixed_selector<diagonal_fraction),2]=0.
            velocity[mixed & (mixed_selector>=diagonal_fraction)&(mixed_selector<diagonal_fraction+arc_fraction),1]=0.
        return velocity,standing
    straight = ~standing & (moving_selector < 2. / 7.)
    turning = ~standing & (moving_selector >= 2. / 7.) & (moving_selector < 4. / 7.)
    velocity[straight, 2] = 0.
    velocity[turning, :2] = 0.
    # Sample pure lateral *commands* when that axis is trained. This selects
    # goals only: contacts, leg trajectories and wheel motion remain learned.
    if upper[1] > lower[1]:
        lateral = ~standing & (moving_selector >= 4. / 7.) & (moving_selector < 5. / 7.)
        velocity[straight, 1] = 0.
        velocity[lateral, 0] = 0.
        velocity[lateral, 2] = 0.
    velocity[standing] = 0.
    return velocity, standing


def support_force_deficit(vertical_force, required_force):
    """Soft total support objective, independent of which/how many tires bear load."""
    total = vertical_force.clamp_min(0.).sum(-1)
    return ((required_force - total) / required_force).clamp(0., 1.).square()


def bounded_precision_cost(error_squared,max_cost,precision_scale,coarse_scale=None):
    """Resolve fine errors while retaining learning signal for larger errors.

    Both scales share the original budget. The optional coarse term prevents
    an almost saturated fine-scale cost from hiding improvements toward rest.
    """
    fine=error_squared/(error_squared+precision_scale**2)
    if coarse_scale is None:return max_cost*fine
    if not coarse_scale>precision_scale>0:raise ValueError('Cost scales must satisfy coarse > fine > 0')
    coarse=error_squared/(error_squared+coarse_scale**2)
    return .5*max_cost*(fine+coarse)


def zero_command_motion_cost(command, velocity_xy, yaw_velocity, max_cost=.0025,precision_scale=None,coarse_scale=None):
    """Bound the rest correction so it cannot dominate tracking or braking."""
    cost = velocity_xy.square().sum(-1) + .1 * yaw_velocity.square()
    cost=cost.clamp(max=max_cost) if precision_scale is None else bounded_precision_cost(cost,max_cost,precision_scale,coarse_scale)
    return cost * (command.abs().amax(-1) < 1e-6)


def action_curvature_cost(delta,previous_delta):
    """Penalize rapid reversals while allowing a constant-rate limb command."""
    return (delta-previous_delta).square().sum(-1)


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply two quaternion tensors with broadcasting."""
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    av, bv = torch.broadcast_tensors(av, bv)
    scalar = aw * bw - (av * bv).sum(dim=-1, keepdim=True)
    vector = aw * bv + bw * av + torch.linalg.cross(av, bv, dim=-1)
    return torch.cat((scalar, vector), dim=-1)


def quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
    return torch.cat((quat[..., :1], -quat[..., 1:]), dim=-1)


def quat_rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate a vector by a unit quaternion, with broadcasting."""
    quat_vector, vector = torch.broadcast_tensors(quat[..., 1:], vector)
    cross = 2.0 * torch.linalg.cross(quat_vector, vector, dim=-1)
    return vector + quat[..., :1] * cross + torch.linalg.cross(quat_vector, cross, dim=-1)


def gripper_joint_targets(actions: torch.Tensor, max_opening: float = 0.1) -> torch.Tensor:
    """Map one normalized opening action to the two opposing prismatic joints.

    -1 closes the gripper, 0 requests half opening, and +1 opens it fully.
    """
    if actions.shape[-1] != 1:
        raise ValueError("A symmetric gripper expects one action per environment.")
    half_opening = (actions.clamp(-1.0, 1.0) + 1.0) * (0.25 * max_opening)
    return torch.cat((half_opening, -half_opening), dim=-1)


def tcp_pose_relative(
    body_pos_w: torch.Tensor,
    body_quat_w: torch.Tensor,
    reference_pos_w: torch.Tensor,
    reference_quat_w: torch.Tensor,
    offset: torch.Tensor,
    world_height: bool = False,
    env_origin_z: torch.Tensor | None = None,
) -> torch.Tensor:
    """Measure the offset TCP in a reference frame or in the WBC mixed frame.

    In WBC mode XY and orientation are in the reference frame, while Z is the
    world height above the environment origin. The offset is in the body frame.
    """
    tcp_pos_w = body_pos_w + quat_rotate(body_quat_w, offset)
    reference_inv = quat_conjugate(reference_quat_w)
    position = quat_rotate(reference_inv, tcp_pos_w - reference_pos_w)
    if world_height:
        position = position.clone()
        position[..., 2] = tcp_pos_w[..., 2]
        if env_origin_z is not None:
            position[..., 2] -= env_origin_z
    orientation = quat_multiply(reference_inv, body_quat_w)
    orientation = orientation / orientation.norm(dim=-1, keepdim=True).clamp_min(1.0e-9)
    orientation = torch.where(orientation[..., :1] < 0.0, -orientation, orientation)
    orientation = orientation.expand(*position.shape[:-1], 4)
    return torch.cat((position, orientation), dim=-1)


def tcp_pose_to_world(
    pose: torch.Tensor,
    reference_pos_w: torch.Tensor,
    reference_quat_w: torch.Tensor,
    world_height: bool = False,
    env_origin_z: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invert the TCP command convention for visualization.

    WBC inversion solves for the missing reference-frame Z. The reference
    frame must not have its Z axis parallel to the ground.
    """
    position = pose[..., :3].clone()
    if world_height:
        planar = position.clone()
        planar[..., 2] = 0.0
        planar_w = quat_rotate(reference_quat_w, planar)
        local_z = torch.zeros_like(position)
        local_z[..., 2] = 1.0
        z_axis_w = quat_rotate(reference_quat_w, local_z)
        denominator = z_axis_w[..., 2]
        # Fallen robots are terminated; keep the debug callback finite on that frame.
        denominator = torch.where(
            denominator.abs() < 1.0e-4,
            torch.where(denominator < 0.0, -1.0e-4, 1.0e-4),
            denominator,
        )
        target_z = position[..., 2]
        if env_origin_z is not None:
            target_z = target_z + env_origin_z
        position[..., 2] = (target_z - reference_pos_w[..., 2] - planar_w[..., 2]) / denominator
    position_w = reference_pos_w + quat_rotate(reference_quat_w, position)
    orientation_w = quat_multiply(reference_quat_w, pose[..., 3:])
    return torch.cat((position_w, orientation_w), dim=-1)


def wheel_contact_velocity(
    linear_velocity_w: torch.Tensor,
    angular_velocity_w: torch.Tensor,
    radius: float,
    center_offset_w: torch.Tensor | None = None,
    axle_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Velocity at a cylindrical wheel's lowest radial point on level ground.

    Linear/angular velocity are both at the same link origin. Angular velocity
    includes the wheel spin and all upstream motion. Thus v + omega x r also
    handles turning and moving legs without penalizing valid rolling.
    """
    down = torch.zeros_like(linear_velocity_w)
    down[..., 2] = -1.0
    if axle_w is not None:
        axle_w = axle_w / axle_w.norm(dim=-1, keepdim=True).clamp_min(1.0e-9)
        down = down - (down * axle_w).sum(dim=-1, keepdim=True) * axle_w
        down = down / down.norm(dim=-1, keepdim=True).clamp_min(1.0e-9)
    radius_vector = down * radius
    if center_offset_w is not None:
        radius_vector = radius_vector + center_offset_w
    return linear_velocity_w + torch.linalg.cross(angular_velocity_w, radius_vector, dim=-1)


def wheel_ground_clearance(body_pos_w, body_quat_w, center_offsets, radius, half_width, ground_z):
    """Lowest point of a cylindrical tire above a flat environment ground.

    Includes the finite tire width when the axle tilts; continuous wheel spin
    must not change either the axle or the radial support distance.
    """
    center = body_pos_w + quat_rotate(body_quat_w, center_offsets)
    axle = torch.zeros_like(body_pos_w)
    axle[..., 1] = 1.0
    axle_z = quat_rotate(body_quat_w, axle)[..., 2].clamp(-1.0, 1.0)
    extent = radius * (1.0 - axle_z.square()).clamp_min(0.0).sqrt() + half_width * axle_z.abs()
    return center[..., 2] - extent - ground_z[..., None]


def wheel_support_mask(clearance, vertical_force, force_threshold=5.0, clearance_threshold=0.005):
    """Require upward support near ground, rather than an arbitrary self-contact."""
    return (vertical_force > force_threshold) & (clearance <= clearance_threshold)


def wheel_rolling_targets(command, wheel_centers_b, radius=0.093, max_speed=12.0):
    """Native wheel rates for a flat, non-steered rolling base.

    Counterclockwise yaw makes left wheels roll backward and right wheels
    forward. Keep native URDF axis signs separate from rolling direction.
    This is a soft training reference, not an override of policy actions.
    """
    rolling_speed = command[..., 0, None] - command[..., 2, None] * wheel_centers_b[..., 1]
    signs = rolling_speed.new_tensor([-1., 1., -1., 1.])
    return (rolling_speed / radius * signs).clamp(-max_speed, max_speed)


def velocity_command_progress(command,velocity,epsilon=.01):
    """Reward bounded progress along the requested planar direction.

    Exact rest contributes zero. Overshooting cannot earn more than tracking;
    sideways motion, wheel contact choices and gait timing are unspecified.
    """
    requested=command[...,:2]
    return ((velocity[...,:2]*requested).sum(-1)/(requested.square().sum(-1)+epsilon**2)).clamp(-1.,1.)
