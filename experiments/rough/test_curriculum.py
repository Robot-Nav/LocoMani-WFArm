"""Tests for meaningful terrain progression, independent of simulator startup."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.rough import mdp


class CurriculumTests(unittest.TestCase):
    def test_progress_requires_tracking_and_excludes_stationary_episodes(self):
        called = []
        terrain = SimpleNamespace(terrain_levels=torch.zeros(4),
            update_env_origins=lambda ids, up, down: called.append((up.clone(), down.clone())))
        env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain), num_envs=4, device='cpu',
            termination_manager=SimpleNamespace(terminated=torch.tensor([False, False, False, True])),
            _rough_statistics=torch.tensor([[0., 0., 0., 0., 20.],
                                             [4., 3.5, .01, 10., 20.],
                                             [4., .5, 1., 10., 20.],
                                             [0., 0., 0., 0., 2.]]))
        mdp.curriculum(env, torch.arange(4))
        self.assertEqual(called[0][0].tolist(), [False, True, False, False])
        self.assertEqual(called[0][1].tolist(), [False, False, True, True])
        self.assertTrue((env._rough_statistics == 0).all())

    def test_plane_is_flat_context_without_terrain_column_state(self):
        env = SimpleNamespace(num_envs=3, device='cpu', scene=SimpleNamespace(
            terrain=SimpleNamespace(cfg=SimpleNamespace(terrain_type='plane'))))
        self.assertTrue(mdp.flat_mask(env).all())

    def test_flat_column_selection_matches_declared_half_of_terrain(self):
        terrain = SimpleNamespace(terrain_types=torch.arange(20), cfg=SimpleNamespace(
            terrain_type='generator', terrain_generator=SimpleNamespace(num_cols=20)))
        env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
        self.assertEqual(mdp.flat_mask(env).tolist(), [True]*10+[False]*10)


if __name__ == '__main__':
    unittest.main()
