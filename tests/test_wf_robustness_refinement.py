"""Training precision changes must preserve the arm start and clean critic."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
from wf_training import configure_robustness_refinement


def configuration():
    # Deliberately share noise defaults between policy and critic to catch
    # inherited configuration mutations.
    policy=NS(**{name:NS(noise=NS(n_min=-v,n_max=v)) for name,v in
        [('base_ang_vel',.1),('projected_gravity',.02),('joint_pos',.01),('joint_vel',.5)]})
    critic=NS(**{name:NS(noise=term.noise) for name,term in vars(policy).items()})
    return NS(events=NS(reset_joints=NS(params={'arm_home':(0.,)*6,'position_range':(-.03,.03)})),
              observations=NS(policy=policy,critic=critic),rewards={'stationary_cap':.25})


def test_broader_leg_starts_preserve_the_fixed_arm_and_critic_noise():
    cfg=configuration();original=copy.deepcopy(cfg)
    report=configure_robustness_refinement(cfg,.12,.2)
    assert cfg.events.reset_joints.params['arm_home']==(0.,)*6
    assert cfg.events.reset_joints.params['position_range']==(-.12,.12)
    assert cfg.rewards==original.rewards
    for name in vars(cfg.observations.policy):
        assert getattr(cfg.observations.policy,name).noise.n_max==pytest.approx(getattr(original.observations.policy,name).noise.n_max*.2)
        assert vars(getattr(cfg.observations.critic,name).noise)==vars(getattr(original.observations.critic,name).noise)
    assert report['reward_weights_changed'] is False


@pytest.mark.parametrize('leg,noise',[(.3,.2),(-.1,.2),(.12,0.),(.12,1.1)])
def test_invalid_refinement_parameters_cannot_mutate_configuration(leg,noise):
    cfg=configuration();original=copy.deepcopy(cfg)
    with pytest.raises(ValueError):configure_robustness_refinement(cfg,leg,noise)
    assert cfg==original


def test_randomized_arm_start_is_rejected():
    cfg=configuration();cfg.events.reset_joints.params.pop('arm_home')
    with pytest.raises(ValueError,match='fixed zero-joint arm start'):
        configure_robustness_refinement(cfg,.12,.2)
