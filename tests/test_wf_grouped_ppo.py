"""Gradient equivalence at initialization and isolation of clipping conflicts."""
import sys
from pathlib import Path
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
from wf_grouped_ppo import grouped_surrogate,clip_head_gradients,install_headwise_optimizer


def test_domain_rollout_diagnostics_expose_critic_imbalance_without_changing_training_tensors():
    from wf_grouped_ppo import domain_rollout_diagnostics
    advantages=torch.tensor([[[1.],[3.],[-2.]],[[1.],[3.],[-2.]]])
    values=torch.zeros_like(advantages);returns=torch.tensor([[[1.],[1.],[4.]],[[1.],[1.],[4.]]])
    weights=torch.tensor([.75,.75,1.5]);before=[item.clone() for item in (advantages,values,returns,weights)]
    result=domain_rollout_diagnostics(advantages,values,returns,weights)
    first,second=result['weight_0.75'],result['weight_1.5']
    assert first['samples']==4 and second['samples']==2
    assert first['actor_objective_fraction']==second['actor_objective_fraction']==.5
    assert first['advantage_mean']==2. and first['advantage_std']==1.
    assert second['advantage_mean']==-2. and second['advantage_std']==0.
    assert first['value_error_rms']==1. and second['value_error_rms']==4.
    for item,original in zip((advantages,values,returns,weights),before):
        torch.testing.assert_close(item,original,rtol=0,atol=0)


def test_saturation_diagnostic_detects_a_boundary_fixed_leg_environment_only():
    from wf_grouped_ppo import leg_mean_saturation
    means=torch.zeros(4,2,23);means[:,0,:12]=.99
    means[:,:,12:]=1.  # Wheel/arm limits must not count as leg fixation.
    before=means.clone();result=leg_mean_saturation(means)
    assert result['fraction']==.5
    assert result['maximum_environment_time_joint_fraction']==1.
    torch.testing.assert_close(means,before,rtol=0,atol=0)


def test_mean_and_variance_kl_exactly_decompose_total_guard():
    from wf_grouped_ppo import gaussian_head_kl,gaussian_mean_head_kl,gaussian_variance_kl
    torch.manual_seed(39);old_mean=torch.randn(64,23)*.1
    old_std=torch.rand(64,23)*.2+.05;std=old_std*torch.exp(torch.randn(64,23)*.1)
    mean=old_mean+torch.randn_like(old_mean)*.01
    total=gaussian_head_kl(mean,std,old_mean,old_std)
    means=gaussian_mean_head_kl(mean,std,old_mean)
    variance=gaussian_variance_kl(std,old_std)
    torch.testing.assert_close(sum(total.values()),sum(means.values())+variance)
    assert gaussian_variance_kl(old_std,old_std)==0.


def test_variance_encoder_and_rate_are_independent_of_slow_mean_learning():
    from torch import nn
    from types import SimpleNamespace
    from wf_grouped_ppo import adapt_head_learning_rates
    policy=nn.Module();policy.actor=nn.Module();policy.actor.base=nn.Linear(2,16)
    policy.actor.arm=nn.Linear(2,7);policy.critic=nn.Linear(2,1)
    policy.wheel_noise=nn.Linear(2,16);policy.log_std=nn.Parameter(torch.zeros(23))
    algorithm=SimpleNamespace(policy=policy)
    install_headwise_optimizer(algorithm,base_lr=1e-4,separate_critic=True,separate_variance=True)
    groups={group['wf_group']:group for group in algorithm.optimizer.param_groups}
    variance_ids={id(parameter) for parameter in groups['distribution']['params']}
    assert all(id(parameter) in variance_ids for parameter in policy.wheel_noise.parameters())
    assert id(policy.log_std) in variance_ids
    assert all(id(parameter) not in variance_ids for parameter in policy.actor.base.parameters())
    groups['body']['lr']=2.6e-6;groups['distribution']['lr']=1e-5
    rates=adapt_head_learning_rates(algorithm.optimizer,{'base':.02,'arm':.005},.01,variance_kl=0.)
    assert rates['body']<2.6e-6 and rates['distribution']>1e-5
    previous=rates['distribution']
    rates=adapt_head_learning_rates(algorithm.optimizer,{'base':.001,'arm':.001},.01,variance_kl=.03)
    assert rates['distribution']<previous
    assert groups['critic']['lr']==1e-4


def test_grouped_initial_policy_gradient_matches_joint_surrogate():
    torch.manual_seed(119)
    old_mean=torch.randn(32,23);old_std=torch.rand(32,23)+.1
    mean=old_mean.clone().requires_grad_();std=old_std.clone().requires_grad_()
    actions=old_mean+old_std*torch.randn_like(mean);advantage=torch.randn(32)
    loss,_=grouped_surrogate(mean,std,actions,old_mean,old_std,advantage,.2)
    actual=torch.autograd.grad(loss,(mean,std),retain_graph=True)
    delta=(torch.distributions.Normal(mean,std).log_prob(actions)-torch.distributions.Normal(old_mean,old_std).log_prob(actions)).sum(-1)
    expected=torch.autograd.grad((-advantage*delta.exp()).mean(),(mean,std))
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)


def test_arm_ratio_cannot_clip_useful_base_gradient():
    old=torch.zeros(8,23);std=torch.full_like(old,.2);actions=torch.full_like(old,.1)
    mean=old.clone();mean[:,16:22]=.1;mean.requires_grad_()
    loss,stats=grouped_surrogate(mean,std,actions,old,std,torch.ones(8),.2)
    actual=torch.autograd.grad(loss,mean,retain_graph=True)[0]
    ratio=(torch.distributions.Normal(mean,std).log_prob(actions)-torch.distributions.Normal(old,std).log_prob(actions)).sum(-1).exp()
    original=torch.maximum(-ratio,-ratio.clamp(.8,1.2)).mean()
    original_gradient=torch.autograd.grad(original,mean)[0]
    assert stats['joint']['clip_fraction']==1. and stats['arm']['clip_fraction']==1.
    assert stats['base']['clip_fraction']==0.
    assert actual[:,:16].abs().sum()>0 and original_gradient[:,:16].abs().sum()==0


def test_joint_surrogate_matches_standard_ppo_away_from_initial_policy():
    torch.manual_seed(912)
    old=torch.randn(64,23)*.1;std=torch.rand(64,23)*.2+.05
    mean=(old+torch.randn_like(old)*.03).requires_grad_();actions=old+std*torch.randn_like(old)
    advantage=torch.randn(64)
    actual,_=grouped_surrogate(mean,std,actions,old,std,advantage,.2,joint_surrogate=True)
    ratio=(torch.distributions.Normal(mean,std).log_prob(actions)-torch.distributions.Normal(old,std).log_prob(actions)).sum(-1).clamp(-20,20).exp()
    expected=torch.maximum(-advantage*ratio,-advantage*ratio.clamp(.8,1.2)).mean()
    torch.testing.assert_close(actual,expected)
    first=torch.autograd.grad(actual,mean,retain_graph=True)[0];second=torch.autograd.grad(expected,mean)[0]
    torch.testing.assert_close(first,second)


def test_large_arm_gradient_does_not_shrink_small_base_gradient():
    from torch import nn
    policy=nn.Module();policy.actor=nn.Module()
    policy.actor.base=nn.Linear(2,1,bias=False);policy.actor.arm=nn.Linear(2,1,bias=False)
    policy.critic=nn.Linear(2,1,bias=False)
    for name,p in policy.named_parameters():p.grad=torch.full_like(p,.1 if 'base' in name else 100.)
    original=policy.actor.base.weight.grad.clone()
    norms=clip_head_gradients(policy,1.)
    torch.testing.assert_close(policy.actor.base.weight.grad,original,rtol=0,atol=0)
    assert norms['arm']>100. and policy.actor.arm.weight.grad.norm()<=1.00001


def test_headwise_optimizer_resume_keeps_matching_parameter_groups():
    from torch import nn
    from types import SimpleNamespace
    policy=nn.Module();policy.actor=nn.Module()
    policy.actor.base=nn.Linear(2,1);policy.actor.arm=nn.Linear(2,1);policy.critic=nn.Linear(2,1)
    first=SimpleNamespace(policy=policy);install_headwise_optimizer(first)
    sum(p.square().sum() for p in policy.parameters()).backward();first.optimizer.step()
    saved=first.optimizer.state_dict()
    resumed=SimpleNamespace(policy=policy);install_headwise_optimizer(resumed);resumed.optimizer.load_state_dict(saved)
    assert {g['wf_group']:g['lr'] for g in resumed.optimizer.param_groups}=={'body_and_critic':3e-4,'arm':3e-5}
    assert len(resumed.optimizer.state)==len(list(policy.parameters()))


def test_kl_rate_adaptation_slows_only_overshooting_actor_and_keeps_critic_rate():
    from torch import nn
    from types import SimpleNamespace
    from wf_grouped_ppo import adapt_head_learning_rates
    policy=nn.Module();policy.actor=nn.Module()
    policy.actor.base=nn.Linear(2,1);policy.actor.arm=nn.Linear(2,1);policy.critic=nn.Linear(2,1)
    policy.log_std=nn.Parameter(torch.zeros(23))
    algorithm=SimpleNamespace(policy=policy);install_headwise_optimizer(algorithm,base_lr=1e-4,separate_critic=True)
    groups={g['wf_group']:g for g in algorithm.optimizer.param_groups}
    assert set(groups)=={'body','arm','critic','distribution'}
    before={name:g['lr'] for name,g in groups.items()}
    rates=adapt_head_learning_rates(algorithm.optimizer,{'base':.12,'arm':.01},.01)
    assert rates['body']<before['body'] and rates['arm']==before['arm']
    assert groups['critic']['lr']==before['critic']
    assert groups['distribution']['lr']<=min(rates.values())
    for _ in range(100):adapt_head_learning_rates(algorithm.optimizer,{'base':float('inf'),'arm':.1},.01)
    assert groups['body']['lr']>=before['body']*.001 and groups['arm']['lr']>=before['arm']*.001
    for _ in range(200):adapt_head_learning_rates(algorithm.optimizer,{'base':0.,'arm':0.},.01)
    assert groups['body']['lr']==before['body'] and groups['arm']['lr']==before['arm']
    assert groups['critic']['lr']==before['critic']


def test_task_normalization_balances_signal_without_changing_sample_count_or_order():
    from wf_grouped_ppo import normalize_task_advantages
    rest=torch.linspace(-.2,.2,64);moving=torch.linspace(-2.,2.,192)
    advantage=torch.cat([rest,moving])[:,None]
    commands=torch.zeros(256,3,3);commands[64:,:,0]=.4
    result,record=normalize_task_advantages(advantage,commands)
    assert result.shape==advantage.shape
    torch.testing.assert_close(result[:64],advantage[:64]*3)
    assert result[64:].std(unbiased=False).item()==pytest.approx(1.)
    assert abs(float(result[:64].mean()))<1e-6
    assert record['rest']['samples']==64 and record['moving']['samples']==192
    assert torch.equal(advantage,torch.cat([rest,moving])[:,None])


def test_task_normalization_handles_empty_rare_and_constant_groups():
    from wf_grouped_ppo import normalize_task_advantages
    commands=torch.zeros(40,3,3);commands[-2:,:,0]=.4
    values=torch.ones(40,1)
    result,record=normalize_task_advantages(values,commands)
    assert not result[:38].any()
    torch.testing.assert_close(result[-2:],values[-2:])
    assert not record['moving']['normalized']
    result,_=normalize_task_advantages(torch.zeros(40,1),torch.zeros(40,3,3))
    assert torch.isfinite(result).all()


def test_balanced_retention_releases_rest_and_lateral_but_keeps_driving():
    from wf_rehearsal import base_retention_mask
    command=torch.tensor([[0.,0.,0.],[.1,0.,0.],[0.,0.,.1],[0.,.1,0.],[.1,.1,0.]])[:,None,:].repeat(1,3,1)
    assert base_retention_mask(command,retain_lateral=False).tolist()==[False,True,True,False,False]
    assert base_retention_mask(command,retain_lateral=True).all()
    assert base_retention_mask(command,retain_lateral=True,retain_rest=False).tolist()==[False,True,True,True,True]


def test_body_reference_releases_larger_arm_states_without_prescribing_body_actions():
    from wf_rehearsal import reference_workspace_mask
    obs=torch.zeros(4,273);scale=torch.ones(6);offset=torch.zeros(6)
    bounds=torch.tensor([[-.5,.5]]*6)
    for frame in range(3):obs[1,166+23*frame:172+23*frame]=.4
    obs[2,212]=.8;obs[3,166]=-.8
    original=obs.clone()
    assert reference_workspace_mask(obs,bounds,scale,offset).tolist()==[True,True,False,False]
    torch.testing.assert_close(obs,original)


def test_training_reference_does_not_preserve_a_stalled_motion_state():
    from wf_rehearsal import reference_tracking_mask
    command=torch.tensor([[.4,0.,0.],[0.,.1,0.],[0.,.1,0.]])
    measured=torch.tensor([[.39,.001,0.],[0.,.1,0.],[0.,0.,0.]])
    before=command.clone()
    assert reference_tracking_mask(command,measured,torch.tensor([.1,.04])).tolist()==[True,True,False]
    torch.testing.assert_close(command,before)


def test_domain_objective_weights_balance_physics_without_changing_observations():
    from wf_grouped_ppo import weight_domain_advantages
    advantage=torch.ones(4,3,1);weights=torch.tensor([.75,.75,1.5])
    result=weight_domain_advantages(advantage,weights)
    torch.testing.assert_close(result[:,:2].sum(),result[:,2:].sum())
    assert torch.equal(advantage,torch.ones_like(advantage))
    with pytest.raises(ValueError):weight_domain_advantages(advantage,torch.tensor([1.,1.,2.]))


def test_rejected_mean_step_restores_weights_and_adam_without_reverting_other_heads():
    from wf_grouped_ppo import snapshot_actor_step,reject_actor_step
    policy=torch.nn.Module();policy.actor=torch.nn.Module()
    policy.actor.base=torch.nn.Linear(2,2);policy.actor.arm=torch.nn.Linear(2,2);policy.critic=torch.nn.Linear(2,1)
    optimizer=torch.optim.Adam(policy.parameters(),lr=.1)
    x=torch.ones(4,2)
    def step():
        optimizer.zero_grad();loss=policy.actor.base(x).square().mean()+policy.actor.arm(x).square().mean()+policy.critic(x).square().mean()
        loss.backward();optimizer.step()
    # Check both a first update (no previous moments) and a resumed Adam state.
    for _ in range(2):
        before={name:p.detach().clone() for name,p in policy.named_parameters()}
        saved=snapshot_actor_step(policy,optimizer);step();reject_actor_step(optimizer,saved,{'base'})
        for name,p in policy.named_parameters():
            if name.startswith('actor.base.'):torch.testing.assert_close(p,before[name],rtol=0,atol=0)
        assert any(not torch.equal(p,before[name]) for name,p in policy.named_parameters() if name.startswith('critic.'))
        for parameter,_,state in saved['base']:
            if state is None:assert parameter not in optimizer.state
            else:
                for key,value in state.items():torch.testing.assert_close(optimizer.state[parameter][key],value,rtol=0,atol=0)
        step()


def test_backtracking_accepts_a_small_safe_step_without_repeating_adam_or_critic():
    from wf_grouped_ppo import snapshot_actor_step,backtrack_actor_step,gaussian_mean_head_kl
    from torch import nn
    torch.manual_seed(49162)
    class Policy(nn.Module):
        def __init__(self):
            super().__init__();self.actor=nn.Module();self.actor.base=nn.Linear(2,16);self.actor.arm=nn.Linear(2,7);self.critic=nn.Linear(2,1)
        def mean(self,x):return torch.cat((self.actor.base(x),self.actor.arm(x)),-1)
    p=Policy();opt=torch.optim.Adam(p.parameters(),lr=.1);x=torch.ones(16,2)
    old=p.mean(x).detach();std=torch.full_like(old,.01);snapshot=snapshot_actor_step(p,opt)
    (p.mean(x).square().sum()+p.critic(x).square().sum()).backward();opt.step()
    proposed={k:v.detach().clone() for k,v in p.named_parameters()}
    adam={parameter:{k:v.clone() if torch.is_tensor(v) else v for k,v in state.items()} for parameter,state in opt.state.items()}
    assert gaussian_mean_head_kl(p.mean(x),std,old)['base']>.015
    scales,failed=backtrack_actor_step(snapshot,{'base'},lambda:p.mean(x),old,std,.015)
    assert not failed and 0.<scales['base']<1.
    assert gaussian_mean_head_kl(p.mean(x),std,old)['base']<=.015
    assert any(not torch.equal(parameter,before) for parameter,before,_ in snapshot['base'])
    for k,v in p.named_parameters():
        if not k.startswith('actor.base.'):torch.testing.assert_close(v,proposed[k],rtol=0,atol=0)
    for parameter,state in adam.items():
        for k,v in state.items():torch.testing.assert_close(opt.state[parameter][k],v,rtol=0,atol=0)


def test_failed_backtracking_still_restores_actor_and_optimizer_exactly():
    from wf_grouped_ppo import snapshot_actor_step,backtrack_actor_step,reject_actor_step
    from torch import nn
    p=nn.Module();p.actor=nn.Module();p.actor.base=nn.Linear(2,16);p.actor.arm=nn.Linear(2,7)
    opt=torch.optim.Adam(p.parameters(),lr=.1);x=torch.ones(8,2)
    mean=lambda:torch.cat((p.actor.base(x),p.actor.arm(x)),-1)
    old=mean().detach();snapshot=snapshot_actor_step(p,opt)
    mean().square().sum().backward();opt.step()
    scales,failed=backtrack_actor_step(snapshot,{'base'},mean,old,torch.ones_like(old)*1e-5,.015,max_reductions=0)
    assert not scales and failed=={'base'}
    reject_actor_step(opt,snapshot,failed)
    for parameter,before,state in snapshot['base']:
        torch.testing.assert_close(parameter,before,rtol=0,atol=0);assert state is None and parameter not in opt.state


def test_head_kl_detects_a_body_change_without_blocking_unchanged_arm():
    from wf_grouped_ppo import gaussian_head_kl
    old=torch.zeros(32,23);std=torch.full_like(old,.2);mean=old.clone();mean[:,:16]=.05
    kl=gaussian_head_kl(mean,std,old,std)
    torch.testing.assert_close(kl['base'],torch.tensor(.5))
    torch.testing.assert_close(kl['arm'],torch.tensor(0.))


def test_kl_frozen_body_and_variance_do_not_move_from_adam_momentum():
    from torch import nn
    from wf_grouped_ppo import freeze_actor_heads,restore_frozen_distribution,project_body_exploration
    policy=nn.Module();policy.actor=nn.Module();policy.actor.base=nn.Linear(2,2);policy.actor.arm=nn.Linear(2,2)
    policy.critic=nn.Linear(2,1);policy.log_std=nn.Parameter(torch.zeros(23));policy.maximum_body_std=.5
    optimizer=torch.optim.Adam(policy.parameters(),lr=.01)
    sum(p.square().sum()+p.sum() for p in policy.parameters()).backward();optimizer.step();optimizer.zero_grad()
    before={k:p.clone() for k,p in policy.named_parameters()}
    sum(p.square().sum()+p.sum() for p in policy.parameters()).backward()
    snapshot=freeze_actor_heads(policy,optimizer,{'base'});optimizer.step();restore_frozen_distribution(optimizer,snapshot)
    for name,p in policy.named_parameters():
        if name.startswith('actor.base.'):torch.testing.assert_close(p,before[name],rtol=0,atol=0)
    torch.testing.assert_close(policy.log_std[:16],before['log_std'][:16],rtol=0,atol=0)
    assert not torch.equal(policy.actor.arm.weight,before['actor.arm.weight'])
    assert not torch.equal(policy.critic.weight,before['critic.weight'])
    arm_std=policy.log_std[16:].clone();project_body_exploration(policy)
    assert policy.log_std[:16].exp().max()<=.5
    torch.testing.assert_close(policy.log_std[16:],arm_std,rtol=0,atol=0)


def test_rest_retention_preserves_force_compensation_without_self_feedback(tmp_path):
    from torch import nn
    from types import SimpleNamespace
    from wf_rehearsal import install_rehearsal
    class Actor(nn.Module):
        def __init__(self):
            super().__init__();self.base=nn.Linear(273,16);self.arm=nn.Linear(273,7)
        def forward(self,x):return torch.cat((self.base(x),self.arm(x)),-1)
    class Policy(nn.Module):
        def __init__(self):
            super().__init__();self.actor=Actor();self.actor_obs_normalizer=nn.Identity()
        def get_actor_obs(self,obs):return obs['policy']
    policy=Policy();checkpoint=tmp_path/'model.pt';torch.save({'model_state_dict':policy.state_dict()},checkpoint)
    import yaml
    (tmp_path/'params').mkdir()
    (tmp_path/'params/env.yaml').write_text(yaml.safe_dump({'commands':{'base_velocity':{'ranges':{
        'lin_vel_x':[-1.,1.],'lin_vel_y':[-.1,.1],'ang_vel_z':[-.2,.2]}}}}))
    with torch.no_grad():policy.actor.base.bias[12:16]+=.2
    obs={'policy':torch.zeros(2,5,273),'critic':torch.full((2,5,122),100.)}
    algorithm=SimpleNamespace(policy=policy,device='cpu',optimizer=torch.optim.SGD(policy.parameters(),lr=.1),
        storage=SimpleNamespace(observations=obs),max_grad_norm=1.)
    record=install_rehearsal(algorithm,checkpoint,base_weight=2,bounded=True,retain_rest=False)
    before=policy.actor.base.bias.detach().clone()
    sum(p.sum()*0. for p in policy.parameters()).backward();algorithm.optimizer.step();algorithm.optimizer.zero_grad()
    torch.testing.assert_close(policy.actor.base.bias,before,rtol=0,atol=0)
    assert not record['training_only_stationary_velocity_feedback']
    # Moving commands still retain the independently measured reference.
    obs['policy'][:,:,225]=.1
    sum(p.sum()*0. for p in policy.parameters()).backward();algorithm.optimizer.step()
    assert not torch.equal(policy.actor.base.bias[12:16],before[12:16])
