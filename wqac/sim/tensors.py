"""Shared tensor allocation for the batched physics adapters."""

import torch


class TensorBatch:
    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def zeros(self, *shape):
        return torch.zeros(*shape, device=self.device)

    def uniform(self, count, bounds, width=None):
        shape = (count,) if width is None else (count, width)
        return torch.rand(shape, device=self.device) * (bounds[1] - bounds[0]) + bounds[0]
