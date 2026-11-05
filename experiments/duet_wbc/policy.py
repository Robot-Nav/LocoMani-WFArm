"""Two policies forming one controller, with an explicit learned command link."""
import torch
from torch import nn
from torch.distributions import Normal

from .config import BODY_OBS, COORD_OBS, CRITIC_OBS


class RunningNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('variance', torch.ones(width))
        self.register_buffer('count', torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        n = x.shape[0]
        if not n:
            return
        delta = x.mean(0)-self.mean
        total = self.count+n
        merged = (self.variance*self.count+x.var(0, unbiased=False)*n
                  +delta.square()*self.count*n/total)
        self.mean.add_(delta*n/total)
        self.variance.copy_(merged/total)
        self.count.copy_(total)

    def forward(self, x):
        return ((x-self.mean)/torch.sqrt(self.variance+1e-6)).clamp(-10., 10.)


def mlp(inputs, outputs, hidden):
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(inputs, width), nn.ELU()])
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class Agent(nn.Module):
    def __init__(self, observation_dim, actions, hidden):
        super().__init__()
        self.normalizer = RunningNorm(observation_dim)
        self.critic_normalizer = RunningNorm(CRITIC_OBS)
        self.actor = mlp(observation_dim, actions, hidden)
        self.critic = mlp(CRITIC_OBS, 1, hidden)
        self.log_std = nn.Parameter(torch.full((actions,), -2.1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self, normalized_observation):
        return Normal(self.actor(normalized_observation), self.log_std.clamp(-5., .5).exp())

    def value(self, normalized_critic):
        return self.critic(normalized_critic).squeeze(-1)

    def evaluate(self, observation, latent):
        distribution = self.distribution(observation)
        action = torch.tanh(latent)
        correction = torch.log(1-action.square()+1e-6)
        log_probability = (distribution.log_prob(latent)-correction).sum(-1)
        # Entropy of the squashed distribution is estimated at the same sample.
        # PPO uses an explicit fresh sample for the entropy term in optimization.
        return log_probability

    @torch.no_grad()
    def sample(self, observation, critic, update_statistics=True, deterministic=False):
        if update_statistics:
            self.normalizer.update(observation)
            self.critic_normalizer.update(critic)
        obs = self.normalizer(observation)
        c = self.critic_normalizer(critic)
        distribution = self.distribution(obs)
        latent = distribution.mean if deterministic else distribution.sample()
        action = torch.tanh(latent)
        return dict(action=action, latent=latent, logp=self.evaluate(obs, latent),
                    value=self.value(c), observation=obs, critic=c)


class CooperativeController(nn.Module):
    """Coordinator: 6 arm + 1 gripper + 6 guidance; body policy: 12 legs + 4 wheels.

    Guidance order: roll, pitch, height delta, vx, vy, yaw rate. It becomes a
    bounded/slew-limited six-dimensional body command, not an actuator override.
    Both networks train in stage two; stage one trains only the body agent.
    """
    def __init__(self, hidden=(512, 256, 128)):
        super().__init__()
        self.body = Agent(BODY_OBS, 16, hidden)
        self.coordinator = Agent(COORD_OBS, 13, hidden)
