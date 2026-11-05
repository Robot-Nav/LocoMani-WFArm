"""State estimation cannot consume commands or alter inherited mean actions."""
import copy,sys
from pathlib import Path
import torch
import pytest
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
from wf_velocity_estimator import VelocityBody,expand_velocity_actor_state


def test_base_observer_cannot_treat_planned_arm_goals_as_physical_velocity():
    from types import SimpleNamespace
    from wf_actor import JointGoalWorkspaceActor
    from wf_velocity_estimator import base_proprioception_indices,lock_base_proprioception
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from prepare_wf_proprioceptive_base import initialize_base_proprioception
    torch.manual_seed(814)
    actor=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()),body_velocity=True)
    with torch.no_grad():
        actor.base.estimator[-1].weight.normal_(0,.02)
        actor.base.core[0].weight[:,-3:].normal_(0,.02)
    original=copy.deepcopy(actor);mean=torch.randn(1,273);std=torch.rand(1,273)+.2
    canonical=torch.randn(1,273)
    initialize_base_proprioception(SimpleNamespace(actor=actor,mean=mean,std=std),canonical)
    allowed=base_proprioception_indices()+list(range(219,228));removed=[i for i in range(273) if i not in allowed]
    raw=canonical.repeat(32,1);raw[:,allowed]+=torch.randn(32,len(allowed))*.1
    normalized=(raw-mean)/(std+.01)
    torch.testing.assert_close(actor(normalized),original(normalized),rtol=1e-5,atol=1e-6)
    changed=normalized.clone();changed[:,removed]+=torch.randn(32,len(removed))
    optimizer=torch.optim.Adam(actor.parameters(),lr=.001)
    for _ in range(3):
        optimizer.zero_grad();actor(changed).square().mean().backward();optimizer.step()
    lock_base_proprioception(actor.base,validate=True)
    torch.testing.assert_close(actor(normalized)[:,:16],actor(changed)[:,:16],rtol=0,atol=0)
    torch.testing.assert_close(actor.base.estimate(normalized),actor.base.estimate(changed),rtol=0,atol=0)
    assert not torch.equal(actor(normalized)[:,16:],actor(changed)[:,16:])
    exported=torch.jit.script(actor.base)
    torch.testing.assert_close(exported(normalized),exported(changed),rtol=0,atol=0)
    actual_sensor_change=normalized.clone();actual_sensor_change[:,6]+=.2
    assert not torch.equal(actor.base.estimate(normalized),actor.base.estimate(actual_sensor_change))


def test_gripper_independence_survives_training_and_export():
    from wf_velocity_estimator import gripper_observation_indices,lock_gripper_independence
    from wf_actor import JointGoalWorkspaceActor
    torch.manual_seed(812)
    actor=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()),body_velocity=True)
    with torch.no_grad():
        actor.base.estimator[-1].weight.normal_(0,.02)
        actor.base.core[0].weight[:,-3:].normal_(0,.02)
    lock_gripper_independence(actor.base)
    optimizer=torch.optim.Adam(actor.parameters(),lr=.001)
    x=torch.randn(20,273);changed=x.clone();changed[:,gripper_observation_indices()]+=2
    for _ in range(3):
        optimizer.zero_grad();actor(changed).square().mean().backward();optimizer.step()
    lock_gripper_independence(actor.base,validate=True)
    torch.testing.assert_close(actor(x)[:,:16],actor(changed)[:,:16],rtol=0,atol=0)
    torch.testing.assert_close(actor.base.estimate(x),actor.base.estimate(changed),rtol=0,atol=0)
    assert not torch.equal(actor(x)[:,16:],actor(changed)[:,16:])
    exported=torch.jit.script(actor.base)
    torch.testing.assert_close(exported(x),exported(changed),rtol=0,atol=0)
    with torch.no_grad():actor.base.core[0].weight[0,gripper_observation_indices()[0]]=1
    with pytest.raises(ValueError,match='finger-to-base'):lock_gripper_independence(actor.base,validate=True)


def test_gripper_initialization_preserves_canonical_outputs_and_arm():
    from types import SimpleNamespace
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from refine_wf_braking_feedback import canonical_gripper,initialize_independence
    from wf_actor import JointGoalWorkspaceActor
    torch.manual_seed(813)
    actor=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()),body_velocity=True)
    with torch.no_grad():
        actor.base.estimator[-1].weight.normal_(0,.01)
        actor.base.core[0].weight[:,-3:].normal_(0,.01)
    before=copy.deepcopy(actor);mean=torch.randn(1,273);std=torch.rand(1,273)+.2
    initialize_independence(SimpleNamespace(actor=actor,mean=mean,std=std))
    raw=canonical_gripper(torch.randn(20,273));x=(raw-mean)/(std+.01)
    torch.testing.assert_close(actor(x),before(x),rtol=1e-5,atol=1e-6)
    changed=torch.randn(20,273)
    torch.testing.assert_close(actor(changed)[:,16:],before(changed)[:,16:],rtol=0,atol=0)


def test_wheel_precision_initialization_training_and_export_preserve_other_motors():
    from wf_actor import JointGoalWorkspaceActor
    torch.manual_seed(1501)
    actor=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()),body_velocity=True).eval()
    x=torch.randn(48,273)
    with torch.no_grad():before=actor(x).clone()
    old={k:v.clone() for k,v in actor.state_dict().items()}
    actor.base.enable_wheel_precision()
    torch.testing.assert_close(actor(x),before,rtol=0,atol=0)
    for p in actor.parameters():p.requires_grad_(False)
    for p in actor.base.wheel_precision.parameters():p.requires_grad_(True)
    optimizer=torch.optim.Adam(actor.base.wheel_precision.parameters(),lr=1e-3)
    for _ in range(8):
        loss=actor(x)[:,12:16].square().mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
    after=actor(x)
    torch.testing.assert_close(after[:,:12],before[:,:12],rtol=0,atol=0)
    torch.testing.assert_close(after[:,16:],before[:,16:],rtol=0,atol=0)
    assert not torch.equal(after[:,12:16],before[:,12:16])
    for k,v in old.items():torch.testing.assert_close(actor.state_dict()[k],v,rtol=0,atol=0)
    exported=torch.jit.script(actor.base)
    torch.testing.assert_close(exported(x),actor.base(x),rtol=0,atol=0)


def test_old_frozen_reference_cannot_inherit_student_wheel_correction():
    from wf_actor import JointGoalWorkspaceActor
    from wf_velocity_estimator import configure_wheel_reference
    torch.manual_seed(1502)
    old=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,16),nn.ELU(),nn.Linear(16,23),nn.Tanh()),body_velocity=True)
    live=copy.deepcopy(old);live.base.enable_wheel_precision()
    with torch.no_grad():live.base.wheel_precision[-1].bias.fill_(.5)
    frozen=copy.deepcopy(live)
    configure_wheel_reference(frozen,old.state_dict());frozen.load_state_dict(old.state_dict())
    x=torch.randn(16,273)
    torch.testing.assert_close(frozen(x),old(x),rtol=0,atol=0)
    assert not torch.equal(live(x),old(x))
    restored=copy.deepcopy(old)
    configure_wheel_reference(restored,live.state_dict());restored.load_state_dict(live.state_dict())
    torch.testing.assert_close(restored(x),live(x),rtol=0,atol=0)


@pytest.mark.parametrize('feature_scale',[1.,10.])
def test_zero_extended_body_preserves_all_old_motor_means_and_export(feature_scale):
    torch.manual_seed(917)
    old=nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()).eval()
    body=VelocityBody(copy.deepcopy(old)).eval();x=torch.randn(64,273)
    body.velocity_feature_scale=feature_scale
    with torch.no_grad():
        body.estimator[-1].weight.normal_();body.command_scale.fill_(.7);body.command_bias.fill_(.2)
    torch.testing.assert_close(body(x),old(x),atol=1e-6,rtol=1e-6)
    exported=torch.jit.script(body)
    torch.testing.assert_close(exported(x),body(x),atol=0,rtol=0)


def test_feature_conditioning_changes_only_appended_velocity_features():
    torch.manual_seed(93)
    body=VelocityBody(nn.Sequential(nn.Linear(273,16),nn.ELU(),nn.Linear(16,23),nn.Tanh())).eval()
    with torch.no_grad():body.core[0].weight[:,-3:].normal_(0,.02)
    x=torch.randn(32,273);body.velocity_feature_scale=10.
    velocity=body.estimate(x)
    extra=torch.cat((x[:,225:227]-velocity[:,:2],velocity[:,2:3]),dim=1)
    torch.testing.assert_close(body(x),body.core(torch.cat((x,10*extra),dim=1)),rtol=0,atol=0)


def test_observer_cannot_shortcut_velocity_from_command_or_goal_channels():
    torch.manual_seed(76);body=VelocityBody(nn.Sequential(nn.Linear(273,16),nn.Tanh()))
    with torch.no_grad():body.estimator[-1].weight.normal_()
    x=torch.randn(32,273);changed=x.clone();changed[:,219:252]=100*torch.randn(32,33)
    torch.testing.assert_close(body.estimate(x),body.estimate(changed),atol=0,rtol=0)
    changed=x.clone();changed[:,:219]+=torch.randn(32,219)
    assert not torch.equal(body.estimate(x),body.estimate(changed))


def test_legacy_actor_graft_preserves_the_independent_arm_head():
    from wf_actor import JointGoalWorkspaceActor
    torch.manual_seed(39)
    old=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()))
    new=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()),body_velocity=True)
    new.load_state_dict(expand_velocity_actor_state(old.state_dict(),new.state_dict()))
    x=torch.randn(64,273)
    torch.testing.assert_close(new(x),old(x),atol=1e-6,rtol=1e-6)
    for key,value in old.state_dict().items():
        if key.startswith('arm.') or not key.startswith('base.'):
            torch.testing.assert_close(new.state_dict()[key],value,atol=0,rtol=0)


def test_rehearsal_restores_the_reference_velocity_feature_scale(tmp_path):
    from types import SimpleNamespace
    from wf_actor import JointGoalWorkspaceActor
    from wf_rehearsal import install_rehearsal
    torch.manual_seed(723)
    reference=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,23),nn.Tanh()),body_velocity=True)
    with torch.no_grad():reference.base.core[0].weight[:,-3:].normal_(0,.1)
    live=copy.deepcopy(reference);live.base.velocity_feature_scale=10.
    params=tmp_path/'params';params.mkdir()
    (params/'agent.yaml').write_text('policy:\n  workspace_velocity_feature_scale: 1.0\n')
    checkpoint=tmp_path/'model.pt'
    torch.save({'model_state_dict':{'actor.'+key:value for key,value in reference.state_dict().items()}},checkpoint)
    class Policy(nn.Module):
        def __init__(self):
            super().__init__();self.actor=live;self.actor_obs_normalizer=nn.Identity()
    policy=Policy();algorithm=SimpleNamespace(policy=policy,device='cpu',optimizer=torch.optim.Adam(policy.parameters()))
    install_rehearsal(algorithm,checkpoint)
    frozen=algorithm.workspace_rehearsal[0];x=torch.randn(16,273)
    torch.testing.assert_close(frozen(x),reference(x),rtol=0,atol=0)
    assert not torch.equal(frozen(x)[:,:16],live(x)[:,:16])
