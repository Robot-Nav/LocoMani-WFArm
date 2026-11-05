"""Physical-success rehearsal retains a reference after on-policy failure."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
from wf_rehearsal import install_rehearsal,load_fixed_body_replay,bounded_auxiliary_gradients


def test_velocity_label_domain_weights_balance_gradient_mass_without_changing_inputs():
    from wf_rehearsal import observer_velocity_loss
    estimate=torch.ones(5,3,dtype=torch.float64,requires_grad=True);target=torch.zeros_like(estimate)
    weights=torch.tensor([.625]*4+[2.5],dtype=torch.float64)
    original=estimate.detach().clone()
    baseline=((estimate-target)/estimate.new_tensor([1.,.1,.2])).square().mean()
    torch.testing.assert_close(observer_velocity_loss(estimate,target),baseline,rtol=0,atol=0)
    loss=observer_velocity_loss(estimate,target,weights);loss.backward()
    torch.testing.assert_close(estimate.grad[:4].sum(0),estimate.grad[4],rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(estimate.detach(),original,rtol=0,atol=0)
    unequal=estimate.detach().clone();unequal[4]*=2
    per_state=((unequal-target)/unequal.new_tensor([1.,.1,.2])).square().mean(-1)
    torch.testing.assert_close(observer_velocity_loss(unequal,target,weights),
        (per_state[:4].mean()+per_state[4])/2,rtol=1e-12,atol=1e-12)


def test_velocity_label_weights_reject_invalid_or_nonpositive_states():
    from wf_rehearsal import observer_velocity_loss
    estimate=torch.zeros(5,3)
    for weights in (torch.zeros(5),-torch.ones(5),torch.full((5,),float('nan')),torch.ones(4),torch.ones(5,1)):
        with pytest.raises(ValueError,match='finite positive weights'):
            observer_velocity_loss(estimate,estimate,weights)


def test_large_observer_supervision_cannot_suppress_controller_retention():
    controller=nn.Parameter(torch.zeros(2));observer=nn.Parameter(torch.zeros(1));arm=nn.Parameter(torch.zeros(1))
    controller.grad=torch.tensor([1.,0.]);observer.grad=torch.tensor([.01]);arm.grad=torch.tensor([.2])
    parameters=[('base.core.weight',controller),('base.estimator.weight',observer),('arm.weight',arm)]
    old=[p.grad.clone() for name,p in parameters]
    record=bounded_auxiliary_gradients(parameters,[torch.tensor([.2,0.]),torch.tensor([1000.]),torch.tensor([.1])],
        separate_observer=True)
    assert (controller.grad-old[0]).norm()>.1
    assert (observer.grad-old[1]).norm()<.01
    combined=torch.cat([controller.grad-old[0],observer.grad-old[1]]).norm()
    assert combined<=record['base']['auxiliary_budget']+1e-7
    assert record['base']['components']['observer']['auxiliary_scale']<1e-4


@pytest.mark.parametrize('separate',[False,True])
@pytest.mark.parametrize('balanced',[False,True])
def test_online_observer_budget_does_not_require_fixed_replay(tmp_path,separate,balanced,monkeypatch):
    class Body(nn.Module):
        def __init__(self):
            super().__init__();self.core=nn.Linear(273,16);self.estimator=nn.Linear(273,3)
        def forward(self,x):return self.core(x)
        def estimate(self,x):return self.estimator(x)
    class Actor(nn.Module):
        def __init__(self):
            super().__init__();self.base=Body();self.arm=nn.Linear(273,7)
        def forward(self,x):return torch.cat((self.base(x),self.arm(x)),-1)
    class Policy(nn.Module):
        def __init__(self):
            super().__init__();self.actor=Actor();self.actor_obs_normalizer=nn.Identity()
        def get_actor_obs(self,obs):return obs['policy']
    policy=Policy();checkpoint=tmp_path/'model.pt'
    torch.save({'model_state_dict':policy.state_dict()},checkpoint)
    import yaml
    (tmp_path/'params').mkdir()
    (tmp_path/'params/env.yaml').write_text(yaml.safe_dump({'commands':{'base_velocity':{'ranges':{
        'lin_vel_x':[-1.,1.],'lin_vel_y':[-.1,.1],'ang_vel_z':[-.2,.2]}}}}))
    (tmp_path/'workspace_supervised.json').write_text(json.dumps({
        'separate_body_observer_gradient_budget':separate,'base_reference_replay_file':None}))
    with torch.no_grad():
        policy.actor.base.core.bias.add_(.2)
        policy.actor.base.estimator.bias.fill_(100.)
    current=torch.zeros(2,5,273);current[:,:,225]=.1
    algorithm=SimpleNamespace(policy=policy,device='cpu',optimizer=torch.optim.SGD(policy.parameters(),lr=.1),
        storage=SimpleNamespace(observations={'policy':current,'critic':torch.zeros(2,5,122)}),max_grad_norm=1.)
    domain_weights=torch.tensor([.625]*4+[2.5]) if balanced else None
    record=install_rehearsal(algorithm,checkpoint,weight=0.,base_weight=20.,bounded=True,retain_rest=False,
        observer_domain_weights=domain_weights)
    # Two time steps of five environments must retain their domain ordering
    # after flattening. Use every row once so objective mass is exactly half.
    monkeypatch.setattr(torch,'randint',lambda *args,**kwargs:torch.arange(9,-1,-1))
    before=policy.actor.base.core.bias.detach().clone()
    sum(parameter.sum()*0 for parameter in policy.parameters()).backward()
    algorithm.optimizer.step()
    assert record['fixed_body_replay'] is None
    assert record['body_auxiliary_budget_separates_observer'] is separate
    assert record['balanced_observer_domain_supervision'] is balanced
    if balanced:assert record['last_observer_domain_objective_fractions']=={'weight_0.625':.5,'weight_2.5':.5}
    change=(policy.actor.base.core.bias-before).norm()
    if separate:
        assert set(record['gradient_groups']['base']['components'])=={'controller','observer'}
        assert change>1e-5
    else:
        assert 'components' not in record['gradient_groups']['base']
        assert change<1e-8


def replay_fixture(tmp_path,checkpoint):
    (tmp_path/'params').mkdir(exist_ok=True)
    for name in ['env.yaml','agent.yaml']:
        if not (tmp_path/'params'/name).exists():(tmp_path/'params'/name).write_text('{}\n')
    observations=np.zeros((64,273),np.float32)
    observations[:,[220,223,226]]=.1
    path=tmp_path/'replay.npz'
    np.savez_compressed(path,observations=observations)
    metadata=dict(status='fixed_successful_body_replay_training_only',split='training',
        selection_protocol='wf_measured_successful_lateral_states_v1',rows=64,seed=49157,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        replay_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),label_channels_are_not_policy_inputs=True,
        reference_configuration_sha256={name:hashlib.sha256((tmp_path/'params'/name).read_bytes()).hexdigest()
            for name in ['env.yaml','agent.yaml']})
    path.with_suffix('.metadata.json').write_text(json.dumps(metadata))
    return path


def test_fixed_replay_rejects_stale_reference_validation_or_privileged_inputs(tmp_path):
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'reference')
    path=replay_fixture(tmp_path,checkpoint)
    observations,record=load_fixed_body_replay(path,checkpoint,'cpu')
    assert observations.shape==(64,273) and record['source_seed']==49157
    checkpoint.write_bytes(b'changed reference')
    with pytest.raises(ValueError,match='exact reference'):load_fixed_body_replay(path,checkpoint,'cpu')
    path=replay_fixture(tmp_path,checkpoint)
    meta_path=path.with_suffix('.metadata.json');meta=json.loads(meta_path.read_text());meta['split']='validation';meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='training states'):load_fixed_body_replay(path,checkpoint,'cpu')
    path=replay_fixture(tmp_path,checkpoint)
    np.savez_compressed(path,observations=observations.numpy(),velocity_targets=np.ones((64,3)))
    meta=json.loads(meta_path.read_text());meta['replay_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='only deployable'):load_fixed_body_replay(path,checkpoint,'cpu')
    path=replay_fixture(tmp_path,checkpoint)
    (tmp_path/'params/env.yaml').write_text('changed_action_contract: true\n')
    with pytest.raises(ValueError,match='configuration'):load_fixed_body_replay(path,checkpoint,'cpu')


def test_fixed_replay_rejects_static_states_even_with_valid_provenance(tmp_path):
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'reference')
    path=replay_fixture(tmp_path,checkpoint)
    np.savez_compressed(path,observations=np.zeros((64,273),np.float32))
    meta_path=path.with_suffix('.metadata.json');meta=json.loads(meta_path.read_text());meta['replay_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='static'):load_fixed_body_replay(path,checkpoint,'cpu')


@pytest.mark.parametrize('frozen',[False,True])
def test_successful_replay_survives_current_tracking_failure_and_respects_freeze(tmp_path,frozen):
    class Actor(nn.Module):
        def __init__(self):
            super().__init__();self.base=nn.Linear(273,16);self.arm=nn.Linear(273,7)
        def forward(self,x):return torch.cat((self.base(x),self.arm(x)),-1)
    class Policy(nn.Module):
        def __init__(self):
            super().__init__();self.actor=Actor();self.actor_obs_normalizer=nn.Identity();self.log_std=nn.Parameter(torch.zeros(23))
        def get_actor_obs(self,obs):return obs['policy']
    policy=Policy();checkpoint=tmp_path/'model.pt';torch.save({'model_state_dict':policy.state_dict()},checkpoint)
    import yaml
    (tmp_path/'params').mkdir();(tmp_path/'params/env.yaml').write_text(yaml.safe_dump(dict(commands=dict(base_velocity=dict(ranges=dict(
        lin_vel_x=[-1.,1.],lin_vel_y=[-.1,.1],ang_vel_z=[-.2,.2]))))))
    path=replay_fixture(tmp_path,checkpoint)
    (tmp_path/'workspace_supervised.json').write_text(json.dumps(dict(base_reference_replay_file=str(path),
        base_reference_tracking_tolerances_m_s=[.1,.04])))
    with torch.no_grad():policy.actor.base.bias.add_(.2)
    current=torch.zeros(2,5,273);current[:,:,[220,223,226]]=.1
    observations={'policy':current,'critic':torch.full((2,5,122),100.)}
    algorithm=SimpleNamespace(policy=policy,device='cpu',optimizer=torch.optim.SGD(policy.parameters(),lr=.1),
        storage=SimpleNamespace(observations=observations),max_grad_norm=1.,wf_frozen_actor_heads=['base'] if frozen else [])
    record=install_rehearsal(algorithm,checkpoint,weight=0.,base_weight=20.,bounded=True,retain_rest=False)
    before=policy.actor.base.bias.detach().clone();arm={k:v.clone() for k,v in policy.actor.arm.state_dict().items()}
    sum(p.sum()*0. for p in policy.parameters()).backward();algorithm.optimizer.step()
    assert record['reference_tracking_support_fraction']==0.
    assert record['fixed_body_replay_loss']>0. and record['fixed_body_replay']['retained_rows']==64
    assert record['gradient_groups']['base']['auxiliary_budget']==pytest.approx(.001)
    if frozen:torch.testing.assert_close(policy.actor.base.bias,before,rtol=0,atol=0)
    else:assert (policy.actor.base.bias-before).sum()<0.
    for key,value in policy.actor.arm.state_dict().items():torch.testing.assert_close(value,arm[key],rtol=0,atol=0)
