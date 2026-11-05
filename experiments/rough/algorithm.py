"""Asymmetric PPO warm start and domain-selective Flat behavior retention."""
import torch


@torch.no_grad()
def warm_start(policy, checkpoint):
    source = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
    destination = policy.state_dict()
    for key, old in source.items():
        new = destination[key]
        if old.shape == new.shape:
            new.copy_(old)
        elif key == 'critic.0.weight':
            new.zero_()
            new[:, :old.shape[1]].copy_(old)
        elif key.startswith('critic_obs_normalizer.') and old.ndim == 2:
            new.fill_(0. if key.endswith('_mean') else 1.)
            new[:, :old.shape[1]].copy_(old)
        else:
            raise ValueError(f'Unexpected checkpoint layout change: {key}: {old.shape} -> {new.shape}')
    policy.load_state_dict(destination, strict=True)
    policy.actor_obs_normalizer.until = 0


def install(algorithm, checkpoint, retain_arm=True):
    from wf_grouped_ppo import (install_headwise_optimizer, install_grouped_ppo,
                                clip_head_gradients, freeze_actor_heads)
    from wf_rehearsal import bounded_auxiliary_gradients, observer_velocity_loss
    from wf_arm_tbot import CheckpointActor
    policy = algorithm.policy
    install_headwise_optimizer(algorithm, base_lr=3e-5, arm_lr=1e-5,
                               separate_critic=True, separate_variance=True)
    for group in algorithm.optimizer.param_groups:
        if group['wf_group'] == 'critic':
            group['lr'] = group['wf_initial_lr'] = 3e-4
    grouped = install_grouped_ppo(algorithm, headwise=True, joint_surrogate=False,
        variance_adaptive=True, transactional_updates=True, backtracking_updates=True)
    # Permit useful adaptation instead of shrinking into effectively frozen heads.
    for group in algorithm.optimizer.param_groups:
        if group['wf_group'] in ('body', 'arm'):
            group['wf_lr_floor'] = 1e-6
    reference = CheckpointActor(checkpoint).to(algorithm.device).eval().requires_grad_(False)
    named = list(policy.actor.named_parameters())
    parameters = [parameter for _, parameter in named]
    record = dict(version='flat_domain_rehearsal_v1', reference=str(checkpoint),
                  copied_gaits=False, actuator_override=False, updates=0,
                  actor_privileged_inputs=False, critic_terrain_privileged_inputs=True,
                  flat_base_retention_excludes_exact_rest=True,
                  arm_rehearsal_enabled=retain_arm)

    def before_step(optimizer, args, kwargs):
        storage = algorithm.storage.observations
        raw = storage['policy'].flatten(0, 1)
        flat = storage['rough_context'].flatten(0, 1)[:, 0] > .5
        flat_indices = flat.nonzero(as_tuple=False).flatten()
        loss = raw.new_zeros(())
        if len(flat_indices):
            ids = flat_indices[torch.randint(len(flat_indices), (min(1024, len(flat_indices)),), device=raw.device)]
            observations = raw[ids]
            with torch.no_grad():
                targets = reference(observations)
            predictions = policy.actor(policy.actor_obs_normalizer(observations))
            difference = (predictions-targets).square()
            moving = observations[:, 225:228].abs().amax(-1) > 1e-6
            # Expanded-workspace training must not imitate the old arm actor
            # on targets outside its training support. PPO still updates all
            # arm parameters with the original task rewards and KL protection.
            if retain_arm:
                loss = 200.*difference[:, 16:].mean()
            if moving.any():
                loss = loss+20.*difference[moving, :16].mean()
            record['flat_retention_loss'] = float(loss.detach())
        ids = torch.randint(len(raw), (min(1024, len(raw)),), device=raw.device)
        estimate = policy.actor.base.estimate(policy.actor_obs_normalizer(raw[ids]))
        target = storage['critic'].flatten(0, 1)[ids, 91:94]/2.
        velocity_loss = observer_velocity_loss(estimate, target)
        loss = loss+50.*velocity_loss
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        record['gradient_groups'] = bounded_auxiliary_gradients(named, gradients, ratio=.3,
                                                               separate_observer=True)
        clip_head_gradients(policy, algorithm.max_grad_norm)
        if getattr(algorithm, 'wf_frozen_actor_heads', None):
            freeze_actor_heads(policy, optimizer, algorithm.wf_frozen_actor_heads)
        record.update(updates=record['updates']+1, velocity_estimation_loss=float(velocity_loss.detach()),
                      flat_sample_fraction=float(flat.float().mean()))

    handle = algorithm.optimizer.register_step_pre_hook(before_step)
    algorithm.rough_reference = reference, handle, record
    return grouped, record
