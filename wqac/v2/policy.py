"""WQM teacher/student training with a shared whole-body policy and two critics."""

import math

import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from torch.nn import functional as F

DISCOUNT = 0.99
# With per-step rewards of order one, (1-gamma)*V stays on the same scale.
RETURN_SCALE = 1.0 / (1.0 - DISCOUNT)
ACTION_SIZE = 22
LATENT_SIZE = 32
INITIAL_STD = 0.06


def _network(inputs, outputs, gain=0.01):
    head = nn.Linear(128, outputs)
    nn.init.orthogonal_(head.weight, gain=gain)
    nn.init.zeros_(head.bias)
    return nn.Sequential(nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), head)


class _Actor(nn.Module):
    """The exported model contains the history estimator and the shared action MLP."""

    def __init__(self, obs_size, frame_size):
        super().__init__()
        self.frame_size = frame_size
        self.estimator = _network(obs_size, LATENT_SIZE, gain=1.0)
        self.network = _network(frame_size + LATENT_SIZE, ACTION_SIZE)

    def mean(self, obs, code):
        return self.network(torch.cat((obs[..., -self.frame_size :], code), dim=-1))

    def forward(self, obs):
        return self.mean(obs, self.estimator(obs)).tanh()


class WQACPolicy(nn.Module):
    """The teacher embeds simulator truth. The student estimates that embedding from history."""

    def __init__(self, obs_size, critic_size, frame_size=None):
        super().__init__()
        self.obs_size = obs_size
        self.critic_size = critic_size
        self.frame_size = obs_size if frame_size is None else frame_size
        self.action_size = ACTION_SIZE
        self.actor = _Actor(obs_size, self.frame_size)
        self.privilege_encoder = _network(critic_size - obs_size, LATENT_SIZE, gain=1.0)
        # Start all channels alike and let PPO adapt each variance independently.
        self.log_std = nn.Parameter(torch.full((ACTION_SIZE,), math.log(INITIAL_STD)))
        self.critics = nn.ModuleList([_network(critic_size, 1) for _ in range(2)])
        self.set_stage('student')

    def set_stage(self, stage):
        """Switch latent sources in place, preserving the policy and its optimizer state."""
        if stage not in ('teacher', 'student'):
            raise ValueError(f'Unknown training stage: {stage}')
        self.stage = stage
        self.privilege_encoder.requires_grad_(stage == 'teacher')
        self.actor.estimator.requires_grad_(stage == 'student')
        frozen = self.actor.estimator if stage == 'teacher' else self.privilege_encoder
        frozen.zero_grad(set_to_none=True)

    def __prepare_scriptable__(self):
        # Exclude the privileged networks and exploration parameters from the archive.
        return self.actor

    def forward(self, obs):
        return self.actor(obs)

    @torch.no_grad()
    def act(self, obs):
        return self(obs)

    def _teacher_code(self, critic_obs):
        return self.privilege_encoder(critic_obs[..., self.obs_size :])

    @torch.no_grad()
    def teacher_act(self, obs, critic_obs):
        return self.actor.mean(obs, self._teacher_code(critic_obs)).tanh()

    def _distribution(self, obs, code):
        return Normal(self.actor.mean(obs, code), self.log_std.exp(), validate_args=False)

    def distribution(self, obs, critic_obs=None):
        if self.stage == 'teacher':
            if critic_obs is None:
                raise ValueError('Teacher inference requires privileged observations')
            return self._distribution(obs, self._teacher_code(critic_obs))
        return self._distribution(obs, self.actor.estimator(obs))

    @staticmethod
    def log_probability(dist, latent):
        # Evaluate the Jacobian before tanh rounds to +/-1.
        log_jacobian = 2 * (math.log(2.0) - latent - F.softplus(-2 * latent))
        return (dist.log_prob(latent) - log_jacobian).sum(-1)

    def _scaled_values(self, critic_obs):
        return torch.cat([critic(critic_obs) for critic in self.critics], dim=-1)

    @torch.no_grad()
    def values(self, critic_obs):
        return self._scaled_values(critic_obs) * RETURN_SCALE

    @torch.no_grad()
    def sample(self, obs, critic_obs):
        dist = self.distribution(obs, critic_obs)
        latent = dist.sample()
        return dict(
            # The simulator can reuse both input buffers on the next step.
            obs=obs.clone(),
            critic_obs=critic_obs.clone(),
            action=latent.tanh(),
            latent=latent,
            old_mean=dist.mean,
            old_std=dist.stddev,
            old_logp=self.log_probability(dist, latent),
            value=self.values(critic_obs),
        )


@torch.no_grad()
def advantages(reward, value, bootstrap, terminated, truncated, active, gamma=DISCOUNT, lam=0.95):
    """Compute two GAEs in reward units using values of pre-reset observations."""
    failure = terminated.bool().unsqueeze(-1)
    boundary = failure | truncated.bool().unsqueeze(-1)
    valid = active.bool().unsqueeze(-1)
    delta = reward + gamma * bootstrap.masked_fill(failure, 0.0) - value
    gae = torch.empty_like(delta)
    carry = delta.new_zeros(delta.shape[1:])
    for t in reversed(range(len(delta))):
        # A time limit bootstraps once. Both episode boundaries stop the trace.
        carry = delta[t] + gamma * lam * carry.masked_fill(boundary[t], 0.0)
        carry = carry.masked_fill(~valid[t], 0.0)
        gae[t] = carry
    return gae, (value + gae).masked_fill(~valid, 0.0)


@torch.no_grad()
def _kl(policy, obs, critic_obs, previous):
    # KL is invariant under the shared, invertible tanh transformation.
    return kl_divergence(previous, policy.distribution(obs, critic_obs)).sum(-1).mean().clamp_min(0.0)


@torch.no_grad()
def _limit_epoch(policy, obs, critic_obs, previous, params, start, target):
    """Check all active states once per epoch and shorten an oversized actor step."""
    kl = _kl(policy, obs, critic_obs, previous)
    if not target or kl <= target:
        return kl, 1.0
    for i in range(1, 13):
        for p, old in zip(params, start, strict=True):
            p.lerp_(old, 0.5)
        kl = _kl(policy, obs, critic_obs, previous)
        if kl <= target:
            return kl, 0.5**i
    for p, old in zip(params, start, strict=True):
        p.copy_(old)
    return _kl(policy, obs, critic_obs, previous), 0.0


def optimize(policy, optimizer, batch, epochs, minibatches, target_kl=0.03):
    """Update the joint actor and two critics from time-major on-policy samples."""
    active = batch['active'].bool()
    ids = active.flatten().nonzero().flatten()
    count = len(ids)
    metrics = dict(
        active_samples=count,
        optimizer_steps=0,
        actor_steps=0,
        kl_early_stop=False,
        analytic_kl=0.0,
        approx_kl=0.0,
        actor_step_scale=0.0,
        clip_fraction=0.0,
        actor_loss=0.0,
        estimator_loss=0.0,
        value_loss=0.0,
        tracking_value_loss=0.0,
        locomotion_value_loss=0.0,
        tracking_adv_std=0.0,
        locomotion_adv_std=0.0,
        advantage_correlation=0.0,
        entropy=0.0,
    )
    if count < 2 or epochs == 0:
        return metrics

    def select(x):
        return x.detach().flatten(0, 1).index_select(0, ids)

    gae, returns = advantages(
        batch['reward'], batch['value'], batch['bootstrap'], batch['terminated'], batch['truncated'], active
    )
    advantages_by_task = select(gae)
    std, mean = torch.std_mean(advantages_by_task, dim=0, unbiased=False)
    standardized = (advantages_by_task - mean) / std.clamp_min(1.0e-5)
    advantage = standardized.mean(-1)
    metrics['tracking_adv_std'], metrics['locomotion_adv_std'] = std.tolist()
    metrics['advantage_correlation'] = float(standardized.prod(-1).mean())
    targets = select(returns) / RETURN_SCALE
    obs, critic_obs, latent, old_logp, old_mean, old_std = (
        select(batch[k]) for k in ('obs', 'critic_obs', 'latent', 'old_logp', 'old_mean', 'old_std')
    )
    previous = Normal(old_mean, old_std, validate_args=False)
    kl = _kl(policy, obs, critic_obs, previous)
    if target_kl and kl > target_kl:
        metrics.update(kl_early_stop=True, analytic_kl=float(kl))
        return metrics

    # WQM III-B. The teacher encoder learns from PPO. After switching, it
    # supplies fixed targets for the estimator while PPO fine-tunes the policy.
    student = policy.stage == 'student'
    branch = policy.actor.estimator if student else policy.privilege_encoder
    shared = [policy.log_std, *policy.actor.network.parameters()]
    actor_params = [*shared, *branch.parameters()]
    teacher_code = policy._teacher_code(critic_obs).detach() if student else None
    actor_total = obs.new_zeros(())
    estimator_total = obs.new_zeros(())
    value_totals = obs.new_zeros(2)
    actor_count = 0
    for _ in range(epochs):
        train_actor = not metrics['kl_early_stop']
        start = [p.detach().clone() for p in actor_params] if train_actor and target_kl else []
        order = torch.randperm(count, device=obs.device)
        for idx in order.tensor_split(min(count, minibatches)):
            # set_to_none prevents Adam momentum from moving the actor during
            # critic-only updates after the KL budget has been exhausted.
            optimizer.zero_grad(set_to_none=True)
            prediction = policy._scaled_values(critic_obs[idx])
            value_losses = (prediction - targets[idx]).square().mean(0)
            loss = 0.5 * value_losses.sum()
            value_totals += value_losses.detach() * len(idx)
            if train_actor:
                if teacher_code is None:
                    dist = policy.distribution(obs[idx], critic_obs[idx])
                else:
                    estimate = policy.actor.estimator(obs[idx])
                    estimator_loss = F.mse_loss(estimate, teacher_code[idx])
                    loss = loss + estimator_loss
                    estimator_total += estimator_loss.detach() * len(idx)
                    dist = policy._distribution(obs[idx], estimate.detach())
                logp = policy.log_probability(dist, latent[idx])
                ratio = (logp - old_logp[idx]).clamp(-20.0, 20.0).exp()
                weight = advantage[idx]
                actor_loss = -torch.minimum(ratio * weight, ratio.clamp(0.8, 1.2) * weight).mean()
                loss = loss + actor_loss - 0.001 * dist.entropy().sum(-1).mean()
                actor_total += actor_loss.detach() * len(idx)
                actor_count += len(idx)
                metrics['actor_steps'] += 1
            loss.backward()
            if train_actor:
                # In the student stage policy gradients should not rescale
                # the supervised update. Both still affect the joint KL.
                nn.utils.clip_grad_norm_(shared if student else actor_params, 1.0, error_if_nonfinite=True)
                if student:
                    nn.utils.clip_grad_norm_(branch.parameters(), 1.0, error_if_nonfinite=True)
            for critic in policy.critics:
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            metrics['optimizer_steps'] += 1
        if train_actor:
            with torch.no_grad():
                policy.log_std.clamp_(math.log(0.006), math.log(0.50))
            kl, scale = _limit_epoch(policy, obs, critic_obs, previous, actor_params, start, target_kl)
            metrics.update(actor_step_scale=scale, kl_early_stop=scale < 1.0)

    with torch.no_grad():
        current = policy.distribution(obs, critic_obs)
        shift = (policy.log_probability(current, latent) - old_logp).clamp(-20.0, 20.0)
        tracking, locomotion = (value_totals / (epochs * count)).tolist()
        metrics.update(
            analytic_kl=float(kl),
            approx_kl=float((shift.expm1() - shift).mean().clamp_min(0.0)),
            clip_fraction=float(((shift.exp() - 1.0).abs() > 0.2).float().mean()),
            actor_loss=float(actor_total / actor_count),
            estimator_loss=float(estimator_total / actor_count),
            value_loss=0.5 * (tracking + locomotion),
            tracking_value_loss=tracking,
            locomotion_value_loss=locomotion,
            entropy=float(current.entropy().sum(-1).mean()),
        )
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError('Nonfinite PPO diagnostics')
    return metrics
