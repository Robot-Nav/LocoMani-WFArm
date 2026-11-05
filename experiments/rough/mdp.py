"""Terrain-aware value observations and a task-performance terrain curriculum."""
import torch


def flat_mask(env):
    terrain = env.scene.terrain
    if terrain.cfg.terrain_type != 'generator':
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    return (terrain.terrain_types.float()+.5)/terrain.cfg.terrain_generator.num_cols < .5


def terrain_critic(env):
    hits = env.scene['height_scanner'].data.ray_hits_w[..., 2]
    height = env.scene['robot'].data.root_link_pos_w[:, 2:3]-hits-.5
    return torch.nan_to_num(height/.1, nan=0., posinf=5., neginf=-5.).clamp(-5., 5.)


def flat_context(env):
    return flat_mask(env).float()[:, None]


def statistics(env):
    if not hasattr(env, '_rough_statistics'):
        env._rough_statistics = torch.zeros(env.num_envs, 5, device=env.device)
    return env._rough_statistics


def accumulate(env):
    stats = statistics(env)
    command = env.command_manager.get_command('base_velocity')[:, :2]
    velocity = env.scene['robot'].data.root_lin_vel_b[:, :2]
    speed = command.norm(dim=-1)
    moving = speed > .05
    direction = command/speed.clamp_min(.05)[:, None]
    dt = env.step_dt
    stats[:, 0] += speed*dt
    stats[:, 1] += (velocity*direction).sum(-1)*moving*dt
    stats[:, 2] += (velocity-command).square().sum(-1)*moving*dt
    stats[:, 3] += moving*dt
    stats[:, 4] += dt


def curriculum(env, env_ids):
    stats = statistics(env)
    selected = stats[env_ids]
    required, progress, squared_error, moving_time, elapsed = selected.unbind(-1)
    fraction = progress/required.clamp_min(.1)
    rms = (squared_error/moving_time.clamp_min(.1)).sqrt()
    failure = env.termination_manager.terminated[env_ids]
    enough = (moving_time >= 5.) & (required >= 1.)
    up = enough & ~failure & (fraction >= .7) & (rms <= .15)
    down = failure | (enough & (fraction < .35))
    # Rest alone does not change levels; an actual physical fall may demote.
    terrain = env.scene.terrain
    terrain.update_env_origins(env_ids, up, down)
    stats[env_ids] = 0.
    return terrain.terrain_levels.float().mean()
