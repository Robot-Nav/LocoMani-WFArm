"""Learn state-dependent locomotion exploration; deployed mean actions are unchanged."""
import torch
from torch import nn


class WheelStateNoise(nn.Module):
    def __init__(self,observation_dim,action_count=4):
        super().__init__()
        if action_count not in [4,16]:raise ValueError('State noise supports four wheels or all sixteen base actions')
        self.start=12 if action_count==4 else 0
        self.encoder=nn.Sequential(nn.Linear(observation_dim,32),nn.ELU(),nn.Linear(32,action_count))
        nn.init.zeros_(self.encoder[-1].weight);nn.init.zeros_(self.encoder[-1].bias)

    def forward(self,observation,std):
        # Initially identical to the inherited Gaussian. The global standard
        # deviation remains learnable; there is no physical exploration floor.
        factor=2*torch.sigmoid(self.encoder(observation))
        base=(std[...,self.start:16]*factor).clamp_min(torch.finfo(std.dtype).tiny)
        return torch.cat((std[...,:self.start],base,std[...,16:]),dim=-1)
