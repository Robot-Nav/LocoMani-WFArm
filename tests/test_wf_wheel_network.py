"""Dataset aggregation must not add an existing wheel correction twice."""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
from refine_wf_wheel_network import wheel_training_reference,measured_stationary_targets
from wf_actor import JointGoalWorkspaceActor


@pytest.mark.parametrize('continuation',[False,True])
def test_reference_retains_source_and_excludes_existing_wheel_correction(continuation):
    torch.manual_seed(49161)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()),body_velocity=True)
        def forward(self,x):return self.actor(x)
    model=Model()
    if continuation:
        model.actor.base.enable_wheel_precision()
        with torch.no_grad():model.actor.base.wheel_precision[-1].bias.fill_(.17)
    state={k:v.clone() for k,v in model.state_dict().items()}
    x=torch.randn(19,273);before=model(x).detach()
    target,bare_logits=wheel_training_reference(model,x)
    correction=model.actor.base.wheel_precision(x) if continuation else torch.zeros_like(bare_logits)
    torch.testing.assert_close(torch.tanh(bare_logits+correction),target[:,12:16],atol=1e-7,rtol=1e-6)
    torch.testing.assert_close(model(x),before,atol=0,rtol=0)
    for k,v in state.items():torch.testing.assert_close(model.state_dict()[k],v,atol=0,rtol=0)
    if continuation:assert not torch.allclose(torch.tanh(torch.atanh(target[:,12:16])+correction),target[:,12:16])


def test_measured_wheel_error_uses_signed_motor_scales_and_retains_moving_commands():
    obs=torch.zeros(4,273);obs[:,138:142]=.05;obs[2:,225]=1.
    original=torch.zeros(4,23);original[:,12:16]=.1
    labels=measured_stationary_targets(original,obs,torch.arange(4),[-12.,12.,-12.,12.],.05,window=1)
    torch.testing.assert_close(labels[:2],torch.tensor([[.1+1/12,.1-1/12,.1+1/12,.1-1/12]]).expand(2,-1))
    torch.testing.assert_close(labels[2:],original[2:,12:16],atol=0,rtol=0)
    assert torch.equal(original[:,12:16],torch.full((4,4),.1))


def test_load_smoothing_never_mixes_different_robot_trajectories():
    obs=torch.zeros(12,273);ids=torch.tensor([0,1]*6)
    obs[ids==0,138:142]=.05;obs[ids==1,138:142]=-.1
    target=measured_stationary_targets(torch.zeros(12,23),obs,ids,[12.]*4,.05,window=11)
    torch.testing.assert_close(target[ids==0],torch.full((6,4),-1/12))
    torch.testing.assert_close(target[ids==1],torch.full((6,4),2/12))
