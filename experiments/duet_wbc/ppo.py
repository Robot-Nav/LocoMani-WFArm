"""Separate PPO objectives and centralized critics for the cooperative pair."""
import numpy as np
import torch


def tensor(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def advantages(rewards, values, bootstrap, terminated, truncated, gamma, lam):
    """Timeouts bootstrap their terminal state; true failures never bootstrap.

    The recurrence stops at either kind of boundary, so a reset episode cannot
    leak into its predecessor. bootstrap is evaluated BEFORE any auto-reset.
    """
    result = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for step in reversed(range(rewards.shape[0])):
        delta = rewards[step]+gamma*(1-terminated[step])*bootstrap[step]-values[step]
        carry = delta+gamma*lam*(1-torch.maximum(terminated[step], truncated[step]))*carry
        result[step] = carry
    return result, result+values


class CooperativePPO:
    def __init__(self, controller, config, device, stage):
        self.controller, self.cfg, self.device, self.stage = controller, config, device, stage
        self.optimizers = {name: torch.optim.Adam(getattr(controller, name).parameters(), lr=config.learning_rate)
                           for name in ('body', 'coordinator')}

    def collect(self, environment):
        controller, device = self.controller, self.device
        records = {name: [] for name in ('body', 'coordinator')}
        info_rows = []
        observation = environment.observations()
        with torch.no_grad():
            for _ in range(self.cfg.rollout_steps):
                # Both critics value the pre-decision global state. The body
                # actor additionally sees the coordinator's CURRENT guidance.
                # No guide gradient is backpropagated through the other policy.
                critic = tensor(observation['critic'], device)
                if self.stage == 'cooperative':
                    coord = controller.coordinator.sample(tensor(observation['coordinator'], device), critic)
                    coord_actions = coord['action'].cpu().numpy()
                else:
                    coord = None
                    coord_actions = np.zeros((len(environment.envs), 13), dtype=np.float32)
                body_observation, _ = environment.prepare_body(coord_actions)
                body = controller.body.sample(tensor(body_observation, device), critic)
                next_obs, reward, end, timeout, infos, terminal_critic = environment.step(body['action'].cpu().numpy())
                terminal = tensor(terminal_critic, device)
                for index, name, sample in [(0, 'body', body), (1, 'coordinator', coord)]:
                    if sample is None:
                        continue
                    agent = getattr(controller, name)
                    record = {key: sample[key].clone() for key in
                              ('observation', 'critic', 'latent', 'logp', 'value')}
                    record.update(reward=tensor(reward[:, index], device),
                                  terminated=tensor(end, device), truncated=tensor(timeout, device),
                                  bootstrap=agent.value(agent.critic_normalizer(terminal)),
                                  mask=tensor(np.ones(len(infos)) if name == 'body' else
                                              [i['active_mask'] for i in infos], device))
                    records[name].append(record)
                info_rows.extend(infos)
                observation = next_obs
        stacked = {}
        for name, rows in records.items():
            if not rows:
                continue
            data = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
            adv, returns = advantages(data['reward'], data['value'], data['bootstrap'],
                                      data['terminated'], data['truncated'], self.cfg.gamma, self.cfg.gae_lambda)
            data['advantage'], data['return'] = adv, returns
            stacked[name] = {key: value.flatten(0, 1) for key, value in data.items()}
        return stacked, info_rows

    def update(self, batch):
        metrics = {}
        for name, data in batch.items():
            agent = getattr(self.controller, name)
            optimizer = self.optimizers[name]
            valid = (data['mask'] > .5).nonzero(as_tuple=False).flatten()
            if not len(valid):
                metrics[name] = {'samples': 0}
                continue
            mean = data['advantage'][valid].mean()
            std = data['advantage'][valid].std(unbiased=False).clamp_min(1e-6)
            advantage = (data['advantage']-mean)/std
            logs = []
            stop = False
            for _ in range(self.cfg.epochs):
                order = valid[torch.randperm(len(valid), device=valid.device)]
                for indices in torch.tensor_split(order, min(self.cfg.minibatches, len(order))):
                    logp = agent.evaluate(data['observation'][indices], data['latent'][indices])
                    difference = logp-data['logp'][indices]
                    ratio = difference.exp()
                    surrogate = torch.minimum(ratio*advantage[indices],
                        ratio.clamp(1-self.cfg.clip, 1+self.cfg.clip)*advantage[indices])
                    value = agent.value(data['critic'][indices])
                    value_loss = (value-data['return'][indices]).square().mean()
                    distribution = agent.distribution(data['observation'][indices])
                    fresh_latent = distribution.rsample()
                    # Reparameterized entropy estimate includes tanh's Jacobian.
                    fresh_logp = agent.evaluate(data['observation'][indices], fresh_latent)
                    entropy = -fresh_logp.mean()
                    loss = -surrogate.mean()+self.cfg.value_coef*value_loss-self.cfg.entropy_coef*entropy
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite PPO loss')
                    with torch.no_grad():
                        kl = ((ratio-1)-difference).mean()
                    if kl > self.cfg.target_kl:
                        stop = True
                        break
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(agent.parameters(), self.cfg.max_grad_norm,
                                                          error_if_nonfinite=True)
                    optimizer.step()
                    logs.append([float(loss.detach()), float(value_loss.detach()),
                                 float(entropy.detach()), float(kl), float(norm)])
                if stop:
                    break
            averages = np.mean(logs, axis=0).tolist() if logs else [None]*5
            metrics[name] = dict(zip(('loss', 'value_loss', 'entropy', 'kl', 'gradient_norm'), averages),
                                 samples=int(len(valid)), early_stop=stop)
        return metrics

