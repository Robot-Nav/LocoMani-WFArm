"""One bounded W2 actor with separate tracking and locomotion value functions."""

import math

import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

DISCOUNT = 0.99
# Approximate rates during the initial, low-difficulty tracking curriculum.
INITIAL_REWARD_RATES = (0.85, 0.95)


def _network(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 128),
        nn.ELU(),
        nn.Linear(128, 96),
        nn.ELU(),
        nn.Linear(96, outputs),
    )


class WQACPolicy(nn.Module):
    """Sample a joint tanh-Gaussian. Both critics see the same physical state."""

    def __init__(self, obs_size, action_size=10, *, policy_dt=0.02):
        super().__init__()
        self.obs_size = obs_size
        self.action_size = action_size
        # The task scales each sensor in physical units. Keep this transform
        # fixed so a statistics update cannot move the actor after its KL check.
        self.normalizer = nn.Hardtanh(-10.0, 10.0)
        self.actor = _network(obs_size, action_size)
        self.critics = nn.ModuleList([_network(obs_size, 1) for _ in range(2)])
        # A 0.06 posture sigma requests about 0.006 rad of arm correction,
        # below the QP's 0.018 rad per-tick change limit. The last two act on speed.
        sigma = torch.full((action_size,), 0.06)
        sigma[8:] = 0.12
        self.log_std = nn.Parameter(sigma.log())
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        # Match the bootstrap to a continuing trajectory. Otherwise even a
        # constant positive reward creates a ramp across a short GAE rollout.
        for critic, rate in zip(self.critics, INITIAL_REWARD_RATES, strict=True):
            nn.init.zeros_(critic[-1].weight)
            nn.init.constant_(critic[-1].bias, rate * policy_dt / (1.0 - DISCOUNT))

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.exp(), validate_args=False)

    @staticmethod
    def log_probability(distribution, latent):
        # Evaluate log(1 - tanh(z)^2) before rounding to saturated actions.
        log_jacobian = 2 * (math.log(2.0) - latent - nn.functional.softplus(-2 * latent))
        return (distribution.log_prob(latent) - log_jacobian).sum(-1)

    def value(self, obs):
        return torch.cat([critic(obs) for critic in self.critics], dim=-1)

    def forward(self, rawobs):
        return self.actor(self.normalizer(rawobs)).tanh()

    @torch.no_grad()
    def act(self, rawobs):
        return self(rawobs)

    @torch.no_grad()
    def values(self, rawobs):
        return self.value(self.normalizer(rawobs))

    @torch.no_grad()
    def sample(self, rawobs):
        obs = self.normalizer(rawobs)
        dist = self.distribution(obs)
        latent = dist.sample()
        return dict(
            obs=obs,
            latent=latent,
            action=latent.tanh(),
            old_logp=self.log_probability(dist, latent),
            old_mean=dist.mean,
            old_std=dist.stddev,
            value=self.value(obs),
        )


@torch.no_grad()
def advantages(reward, value, bootstrap, terminated, truncated, active, gamma=DISCOUNT, lam=0.95):
    """GAE per channel. Bootstrap must be evaluated on the state before reset."""
    valid = active.bool().unsqueeze(-1)
    failed = terminated.bool().unsqueeze(-1)
    # True failures can have NaN terminal sensors. A timeout instead keeps
    # the final state's value, while both cases break the trace at reset.
    delta = reward + gamma * bootstrap.masked_fill(failed, 0.0) - value
    boundary = failed | truncated.bool().unsqueeze(-1)
    gae = torch.empty_like(reward)
    carry = reward.new_zeros(reward.shape[1:])
    for t in reversed(range(len(reward))):
        carry = delta[t] + gamma * lam * carry.masked_fill(boundary[t], 0.0)
        carry = carry.masked_fill(~valid[t], 0.0)
        gae[t] = carry
    return gae, (gae + value).masked_fill(~valid, 0.0)


@torch.no_grad()
def _kl(policy, obs, previous):
    # The same invertible tanh is applied to both distributions.
    return kl_divergence(previous, policy.distribution(obs)).sum(-1).mean().clamp_min(0.0)


@torch.no_grad()
def _check_step(policy, obs, previous, actor_params, before, target):
    """Bound the final Adam step too, even when there is only one minibatch."""
    policy.log_std.clamp_(math.log(0.03), math.log(0.45))
    kl = _kl(policy, obs, previous)
    if not target or kl <= target:
        return kl, 1.0
    # Shrink only the actor proposal. Adam's gradient moments are independent
    # of its learning rate. Neither critic nor its optimizer is stepped again.
    for i in range(1, 13):
        for p, old in zip(actor_params, before):
            p.lerp_(old, 0.5)
        kl = _kl(policy, obs, previous)
        if kl <= target:
            return kl, 0.5**i
    for p, old in zip(actor_params, before):
        p.copy_(old)
    return _kl(policy, obs, previous), 0.0


def optimize(policy, optimizer, batch, epochs, minibatches, target_kl=0.03):
    """Optimize the joint likelihood using equally weighted, standardized GAE."""
    active = batch['active'].bool()
    count = int(active.sum())
    metrics = dict(
        active_samples=count,
        optimizer_steps=0,
        kl_early_stop=False,
        approx_kl=0.0,
        analytic_kl=0.0,
        actor_step_scale=0.0,
        clip_fraction=0.0,
        actor_loss=0.0,
        value_loss=0.0,
        tracking_value_loss=0.0,
        locomotion_value_loss=0.0,
        tracking_adv_std=0.0,
        locomotion_adv_std=0.0,
        advantage_correlation=0.0,
        entropy=0.0,
    )
    if count < 2:
        return metrics

    gae, returns = advantages(
        batch['reward'], batch['value'], batch['bootstrap'], batch['terminated'], batch['truncated'], active
    )
    with torch.no_grad():
        # Filter before computing any moments. Inactive samples contain no
        # policy decision and may include failed plans or settling transitions.
        adv, returns = gae[active], returns[active]
        obs, latent, old_logp, old_mean, old_std = (
            batch[key].detach()[active] for key in ('obs', 'latent', 'old_logp', 'old_mean', 'old_std')
        )
        sigma = adv.std(0, unbiased=False)
        normalized = (adv - adv.mean(0)) / sigma.clamp_min(1.0e-5)
        metrics['tracking_adv_std'], metrics['locomotion_adv_std'] = sigma.tolist()
        metrics['advantage_correlation'] = float(normalized.prod(-1).mean())
        advantage = normalized.mean(-1)
        previous = Normal(old_mean, old_std, validate_args=False)
        kl = _kl(policy, obs, previous)
        metrics['analytic_kl'] = float(kl)
        if target_kl and kl > target_kl:
            metrics['kl_early_stop'] = True
            return metrics

    actor_params = [policy.log_std, *policy.actor.parameters()]
    losses = []
    processed = 0
    for _ in range(epochs):
        order = torch.randperm(count, device=obs.device)
        for ids in order.tensor_split(min(count, minibatches)):
            dist = policy.distribution(obs[ids])
            logp = policy.log_probability(dist, latent[ids])
            log_ratio = (logp - old_logp[ids]).clamp(-20.0, 20.0)
            ratio = log_ratio.exp()
            weight = advantage[ids]
            actor_loss = -torch.minimum(ratio * weight, ratio.clamp(0.8, 1.2) * weight).mean()
            value_losses = (policy.value(obs[ids]) - returns[ids]).square().mean(0)
            entropy = dist.entropy().sum(-1).mean()
            loss = actor_loss + 0.5 * value_losses.mean() - 0.001 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Large tracking errors must not throttle the locomotion critic
            # or the policy through a single global gradient norm.
            nn.utils.clip_grad_norm_(actor_params, 1.0, error_if_nonfinite=True)
            for critic in policy.critics:
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
            before = [p.detach().clone() for p in actor_params] if target_kl else []
            optimizer.step()
            kl, scale = _check_step(policy, obs, previous, actor_params, before, target_kl)
            metrics['actor_step_scale'] = scale
            losses.append(torch.stack((actor_loss, *value_losses.unbind(), entropy)).detach() * len(ids))
            processed += len(ids)
            metrics['optimizer_steps'] += 1
            if scale < 1.0:
                metrics['kl_early_stop'] = True
                break
        if metrics['kl_early_stop']:
            break

    with torch.no_grad():
        current = policy.distribution(obs)
        shift = (policy.log_probability(current, latent) - old_logp).clamp(-20.0, 20.0)
        metrics['approx_kl'] = float((shift.expm1() - shift).mean().clamp_min(0.0))
        metrics['analytic_kl'] = float(kl)
        metrics['clip_fraction'] = float(((shift.exp() - 1.0).abs() > 0.2).float().mean())
        averaged = torch.stack(losses).sum(0) / processed
        actor, tracking, locomotion, entropy = averaged.tolist()
        metrics.update(
            actor_loss=actor,
            tracking_value_loss=tracking,
            locomotion_value_loss=locomotion,
            value_loss=0.5 * (tracking + locomotion),
            entropy=entropy,
        )
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError('Nonfinite PPO diagnostics')
    return metrics
