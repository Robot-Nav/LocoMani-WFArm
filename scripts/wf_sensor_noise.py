"""Reproducible proprioceptive noise with consistent three-frame histories."""
import numpy as np


class SensorNoise:
    def __init__(self, environments, scale, seed):
        if environments < 1 or not 0 < scale <= 1:
            raise ValueError('Require environments >=1 and noise scale in (0,1]')
        self.rng = np.random.default_rng(seed)
        self.scale = scale
        # Amplitudes after the observation term's physical-unit scaling.
        self.blocks = [(0, 3, .1 * .25), (9, 3, .02),
                       (18, 20, .01), (78, 24, .5 * .05)]
        self.history = [np.zeros((environments, 3, width), dtype=np.float32)
                        for _, width, _ in self.blocks]

    def sample(self):
        result = np.zeros((len(self.history[0]), 273), dtype=np.float32)
        for history, (start, width, amplitude) in zip(self.history, self.blocks):
            history[:, :2] = history[:, 1:].copy()
            history[:, 2] = self.rng.uniform(-amplitude * self.scale, amplitude * self.scale,
                                            size=history[:, 2].shape)
            result[:, start:start + 3 * width] = history.reshape(len(history), -1)
        return result
