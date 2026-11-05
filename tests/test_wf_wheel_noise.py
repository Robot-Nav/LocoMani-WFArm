import sys
from pathlib import Path
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
from wf_wheel_noise import WheelStateNoise


@pytest.mark.parametrize('logarithmic',[False,True])
def test_wheel_precision_initialization_preserves_mean_legs_and_learnable_variance(logarithmic):
    from types import SimpleNamespace
    from wf_policy import scale_initial_wheel_exploration
    actor=torch.nn.Linear(273,23);x=torch.randn(8,273);before_mean=actor(x).detach()
    initial=torch.linspace(.02,.2,23);parameter=torch.nn.Parameter(initial.log() if logarithmic else initial.clone())
    policy=SimpleNamespace(actor=actor,wheel_min_std=0.)
    setattr(policy,'log_std' if logarithmic else 'std',parameter)
    report=scale_initial_wheel_exploration(policy,.1)
    actual=parameter.exp() if logarithmic else parameter
    torch.testing.assert_close(actual[12:16],initial[12:16]*.1)
    torch.testing.assert_close(actual[:12],initial[:12]);torch.testing.assert_close(actual[16:],initial[16:])
    torch.testing.assert_close(actor(x),before_mean,rtol=0,atol=0)
    parameter.sum().backward();assert parameter.grad[12:16].abs().sum()>0
    assert not report['runtime_floor_added'] and not report['leg_sampling_changed']


@pytest.mark.parametrize('scale',[0.,.001,1.1])
def test_invalid_wheel_precision_initialization_cannot_change_parameters(scale):
    from types import SimpleNamespace
    from wf_policy import scale_initial_wheel_exploration
    parameter=torch.nn.Parameter(torch.full((23,),-.5));before=parameter.detach().clone()
    with pytest.raises(ValueError):scale_initial_wheel_exploration(SimpleNamespace(log_std=parameter,wheel_min_std=0.),scale)
    torch.testing.assert_close(parameter,before,rtol=0,atol=0)


def test_existing_wheel_floor_cannot_silently_override_precision_initialization():
    from types import SimpleNamespace
    from wf_policy import scale_initial_wheel_exploration
    with pytest.raises(ValueError,match='no wheel exploration floor'):
        scale_initial_wheel_exploration(SimpleNamespace(wheel_min_std=.3),.1)


def test_new_noise_head_preserves_the_inherited_distribution():
    head=WheelStateNoise(273);obs=torch.randn(19,273);std=torch.rand(19,23)+.01
    torch.testing.assert_close(head(obs,std),std,rtol=0,atol=0)
    loss=head(obs,std)[:,12:16].log().mean();loss.backward()
    assert head.encoder[-1].bias.grad.abs().sum()>0


def test_wheel_noise_can_learn_precision_without_a_physical_minimum_or_other_actuator_changes():
    head=WheelStateNoise(273);std=torch.full((4,23),.08)
    with torch.no_grad():head.encoder[-1].bias.fill_(-20.)
    actual=head(torch.randn(4,273),std)
    assert actual[:,12:16].max()<1e-8 and actual[:,12:16].min()>0
    torch.testing.assert_close(actual[:,:12],std[:,:12],rtol=0,atol=0)
    torch.testing.assert_close(actual[:,16:],std[:,16:],rtol=0,atol=0)


def test_leg_and_wheel_noise_can_adapt_independently_of_the_arm():
    head=WheelStateNoise(395,action_count=16);std=torch.full((3,23),.2);obs=torch.randn(3,395)
    torch.testing.assert_close(head(obs,std),std,rtol=0,atol=0)
    with torch.no_grad():head.encoder[-1].bias[:12].fill_(-10.)
    actual=head(obs,std)
    assert actual[:,:12].max()<1e-4
    torch.testing.assert_close(actual[:,12:],std[:,12:],rtol=0,atol=0)
