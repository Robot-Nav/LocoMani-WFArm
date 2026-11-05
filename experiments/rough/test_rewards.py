"""Physical symmetries, deadbands and task gating of the requested rewards."""
import math
import unittest
import torch

from experiments.rough.rewards import alignment_cost, rest_velocity_cost


class RewardTests(unittest.TestCase):
    def test_two_degree_tolerance_and_component_normalization(self):
        angle = math.radians(2.)
        axles = torch.tensor([[[math.sin(angle), math.cos(angle), 0.]]], dtype=torch.float64)
        forward = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
        rest = torch.zeros(1, 3, dtype=torch.float64)
        flat = torch.ones(1, dtype=torch.bool)
        self.assertAlmostEqual(alignment_cost(axles, forward, rest, flat).item(), 0., places=12)
        axles[0, 0, 0] = .2 + math.sin(angle)
        axles[0, 0, 1] = (1.-axles[0, 0, 0]**2).sqrt()
        self.assertAlmostEqual(alignment_cost(axles, forward, rest, flat).item(), 1., places=12)

    def test_gate_straight_lateral_turn_and_nonflat(self):
        axles = torch.tensor([[[.3, .9, .1]]]).expand(7, 4, 3)
        forward = torch.tensor([[1., 0., 0.]]).expand(7, 3)
        command = torch.tensor([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.],
                                [0., .1, 0.], [0., 0., .1], [0., 0., 0.], [1., 0., 0.]])
        flat = torch.tensor([True]*5+[False]*2)
        cost = alignment_cost(axles, forward, command, flat)
        torch.testing.assert_close(cost/cost[0], torch.tensor([1., .25, .25, 0., 0., .25, .0625]))

    def test_yaw_and_axle_sign_invariance(self):
        axles = torch.tensor([[[.2, .95, .1]]])
        forward = torch.tensor([[1., 0., 0.]])
        command, flat = torch.zeros(1, 3), torch.ones(1, dtype=torch.bool)
        expected = alignment_cost(axles, forward, command, flat)
        angle = .83
        rotation = torch.tensor([[math.cos(angle), -math.sin(angle), 0.],
                                 [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]])
        torch.testing.assert_close(alignment_cost(-axles@rotation.T, forward@rotation.T, command, flat), expected)

    def test_normalized_rest_velocity_uses_only_exact_flat_rest(self):
        legs, wheels = torch.ones(5, 12), torch.full((5, 4), 5.)
        command = torch.tensor([[0., 0., 0.], [.001, 0., 0.], [0., .001, 0.],
                                [0., 0., .001], [0., 0., 0.]])
        flat = torch.tensor([True]*4+[False])
        torch.testing.assert_close(rest_velocity_cost(legs, wheels, command, flat),
                                   torch.tensor([2., 0., 0., 0., 0.]))


if __name__ == '__main__':
    unittest.main()
