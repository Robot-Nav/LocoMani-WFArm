"""Rough-v2 wheel posture and rest costs; no gait or actuator intervention."""
import math
import torch

from experiments.rough.mdp import flat_mask


def alignment_cost(axles_w, forward_w, command, flat, tolerance_deg=2.,
                   component_scale=.2, straight_scale=.25, nonflat_scale=.25,
                   command_epsilon=1e-6):
    """Mean over wheels of deadbanded toe/camber component squares.

    The forward direction follows chassis yaw, rather than world X. Axle sign
    and wheel spin do not change the cost. Normalization is applied before
    squaring: ((abs(component) - sin(2 degrees)).clamp_min(0) / 0.2)**2.
    """
    heading = forward_w.clone()
    heading[..., 2] = 0.
    heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    forward = (axles_w * heading[:, None, :]).sum(-1)
    components = torch.stack((forward, axles_w[..., 2]), dim=-1)
    excess = (components.abs() - math.sin(math.radians(tolerance_deg))).clamp_min(0.)
    cost = (excess / component_scale).square().sum(-1).mean(-1)
    rest = command.abs().amax(-1) <= command_epsilon
    straight = command[:, 1:].abs().amax(-1) <= command_epsilon
    command_weight = torch.where(rest, 1., torch.where(straight, straight_scale, 0.))
    terrain_weight = torch.where(flat, 1., nonflat_scale)
    return cost * command_weight * terrain_weight


def rest_velocity_cost(leg_velocity, wheel_velocity, command, flat,
                       leg_scale=1., wheel_scale=5., command_epsilon=1e-6):
    """Separate squared means for 12 legs and four wheels, excluding the arm."""
    rest = command.abs().amax(-1) <= command_epsilon
    cost = (leg_velocity / leg_scale).square().mean(-1)
    cost = cost + (wheel_velocity / wheel_scale).square().mean(-1)
    return cost * rest * flat


def wheel_axis_alignment_l2(env, asset_cfg, command_name='base_velocity',
                            tolerance_deg=2., component_scale=.2,
                            straight_scale=.25, nonflat_scale=.25):
    from isaaclab.utils.math import quat_apply
    robot = env.scene[asset_cfg.name]
    quaternions = robot.data.body_link_quat_w[:, asset_cfg.body_ids]
    axles = quat_apply(quaternions, quaternions.new_tensor([0., 1., 0.]).expand_as(quaternions[..., 1:]))
    root = robot.data.root_link_quat_w
    forward = quat_apply(root, root.new_tensor([1., 0., 0.]).expand_as(root[..., 1:]))
    return alignment_cost(axles, forward, env.command_manager.get_command(command_name),
                          flat_mask(env), tolerance_deg, component_scale,
                          straight_scale, nonflat_scale)


def standing_joint_vel_l2(env, leg_cfg, wheel_cfg, command_name='base_velocity',
                          leg_scale=1., wheel_scale=5.):
    legs = env.scene[leg_cfg.name].data.joint_vel[:, leg_cfg.joint_ids]
    wheels = env.scene[wheel_cfg.name].data.joint_vel[:, wheel_cfg.joint_ids]
    return rest_velocity_cost(legs, wheels, env.command_manager.get_command(command_name),
                              flat_mask(env), leg_scale, wheel_scale)


def configure(cfg):
    """Opt-in rewards for the new run only; retain the archived v1 config."""
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg
    from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import LEG_JOINTS, WHEEL_JOINTS, WHEEL_BODIES
    # The new combined toe/camber term replaces the old camber-only penalty,
    # avoiding a second, unconditional vertical-axis cost in turns/on rough.
    cfg.rewards.wheel_camber = None
    cfg.rewards.wheel_axis_alignment_l2 = RewardTermCfg(func=wheel_axis_alignment_l2,
        weight=-.6, params=dict(asset_cfg=SceneEntityCfg('robot', body_names=WHEEL_BODIES,
            preserve_order=True), tolerance_deg=2., component_scale=.2,
            straight_scale=.25, nonflat_scale=.25))
    cfg.rewards.standing_joint_vel_l2 = RewardTermCfg(func=standing_joint_vel_l2,
        weight=-.02, params=dict(leg_cfg=SceneEntityCfg('robot', joint_names=LEG_JOINTS,
            preserve_order=True), wheel_cfg=SceneEntityCfg('robot', joint_names=WHEEL_JOINTS,
            preserve_order=True), leg_scale=1., wheel_scale=5.))
    cfg.wf_rough_version = 'asymmetric_ppo_workspace90_wheel_posture_v2'
    return cfg
