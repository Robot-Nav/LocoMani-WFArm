"""WF PPO variants with one whole-body advantage and per-head KL protection.

Joint and factorized action likelihoods are available for controlled comparisons.
Current refinement retains the better measured factorized variant. The critic,
rewards, rollout actions and deployment inference are shared by both variants.
"""
from types import MethodType
import math
import torch

GROUPS={'base':slice(0,16),'arm':slice(16,22),'gripper':slice(22,23)}


def weight_domain_advantages(advantages,weights):
    """Importance-weight the training domain objective without actor inputs."""
    weights=torch.as_tensor(weights,device=advantages.device,dtype=advantages.dtype)
    if weights.ndim!=1 or len(weights)!=advantages.shape[1] or not torch.isfinite(weights).all() or not (weights>0).all():
        raise ValueError('Domain objective weights must be finite positive values for every environment')
    if not torch.isclose(weights.mean(),weights.new_tensor(1.),atol=1e-6):
        raise ValueError('Domain objective weights must have mean one')
    return advantages*weights.reshape(1,-1,1)


@torch.no_grad()
def domain_rollout_diagnostics(advantages,values,returns,weights):
    """Observe unequal-domain critic fit without modifying PPO tensors."""
    weights=torch.as_tensor(weights,device=advantages.device,dtype=advantages.dtype)
    if values.shape!=advantages.shape or returns.shape!=advantages.shape or weights.shape!=(advantages.shape[1],):
        raise ValueError('Expected matching rollout tensors and one domain weight per environment')
    result={}
    for weight in torch.unique(weights):
        mask=weights==weight;selected=advantages[:,mask]
        error=values[:,mask]-returns[:,mask]
        result[f'weight_{float(weight):g}']={
            'environment_count':int(mask.sum()),'samples':selected.numel(),
            'batch_fraction':float(mask.float().mean()),
            'actor_objective_fraction':float(weights[mask].sum()/weights.sum()),
            'advantage_mean':float(selected.mean()),'advantage_std':float(selected.std(unbiased=False)),
            'value_error_rms':float(error.square().mean().sqrt())}
    return result


def normalize_task_advantages(advantages,commands,maximum_scale=3.,minimum_samples=32):
    """Balance command-task variance without changing rewards or task frequency."""
    values=advantages.flatten()
    rest=commands.reshape(-1,3,3).abs().amax(dim=(1,2))<1e-6
    if len(rest)!=len(values):raise ValueError('One command history is required per advantage')
    result=values.clone();record={}
    for name,mask in [('rest',rest),('moving',~rest)]:
        selected=values[mask]
        if len(selected)<minimum_samples:
            record[name]={'samples':len(selected),'scale':1.,'normalized':False};continue
        sigma=selected.std(unbiased=False)
        scale=sigma.clamp_min(1./maximum_scale).reciprocal().clamp(min=1./maximum_scale,max=maximum_scale)
        result[mask]=(selected-selected.mean())*scale
        record[name]={'samples':len(selected),'scale':float(scale),'normalized':True}
    return result.reshape_as(advantages),record


@torch.no_grad()
def leg_mean_saturation(means,threshold=.95):
    """Measure boundary fixation; never change actions, losses or gradients."""
    saturated=(means[...,:12].abs()>threshold).float()
    return {'threshold_abs_mean':threshold,'fraction':float(saturated.mean()),
        'maximum_environment_time_joint_fraction':float(saturated.mean(dim=(0,2)).max())}


def gaussian_head_kl(mean,std,old_mean,old_std):
    """Analytic KL(old || current), with separate budgets for the two MLPs."""
    element=torch.log(std/old_std)+(old_std.square()+(old_mean-mean).square())/(2*std.square())-.5
    return {'base':element[:,:16].sum(-1).mean(),'arm':element[:,16:].sum(-1).mean()}


def gaussian_variance_kl(std,old_std):
    element=torch.log(std/old_std)+old_std.square()/(2*std.square())-.5
    return element.sum(-1).mean()


def gaussian_mean_head_kl(mean,std,old_mean):
    element=(old_mean-mean).square()/(2*std.square())
    return {'base':element[:,:16].sum(-1).mean(),'arm':element[:,16:].sum(-1).mean()}


def snapshot_actor_step(policy,optimizer,heads=('base','arm')):
    """Keep mean weights and Adam moments so an oversized step can be rejected."""
    saved={}
    for name,parameter in policy.named_parameters():
        head='base' if name.startswith('actor.base.') else 'arm' if name.startswith('actor.arm.') else None
        if head not in heads:continue
        state=optimizer.state.get(parameter)
        moments=None if state is None else {key:value.clone() if torch.is_tensor(value) else value for key,value in state.items()}
        saved.setdefault(head,[]).append((parameter,parameter.detach().clone(),moments))
    return saved


@torch.no_grad()
def reject_actor_step(optimizer,snapshot,heads):
    """Restore rejected actor branches; accepted actors and critic keep learning."""
    for head in heads:
        for parameter,value,state in snapshot.get(head,[]):
            parameter.copy_(value)
            if state is None:optimizer.state.pop(parameter,None)
            else:
                optimizer.state[parameter].clear();optimizer.state[parameter].update(state)


@torch.no_grad()
def backtrack_actor_step(snapshot,heads,evaluate_mean,old_mean,old_std,limit,max_reductions=12):
    """Shrink an Adam proposal without stepping the critic or other head again."""
    scales={};failed=set(heads)
    for head in sorted(heads):
        proposal=[(parameter,before,parameter.detach().clone()) for parameter,before,_ in snapshot[head]]
        for reduction in range(1,max_reductions+1):
            scale=2.**(-reduction)
            for parameter,before,after in proposal:
                parameter.copy_(before+scale*(after-before))
            kl=gaussian_mean_head_kl(evaluate_mean(),old_std,old_mean)[head]
            if torch.isfinite(kl) and kl<=limit:
                scales[head]=scale;failed.remove(head);break
    return scales,failed


def freeze_actor_heads(policy,optimizer,heads):
    """Stop a head for the remaining rollout update, including Adam momentum."""
    for name,parameter in policy.named_parameters():
        if ('base' in heads and (name.startswith('actor.base.') or name.startswith('wheel_noise.'))
                or 'arm' in heads and name.startswith('actor.arm.')):
            parameter.grad=None
    if not heads:return None
    parameter=policy.log_std if hasattr(policy,'log_std') else policy.std
    mask=torch.zeros_like(parameter,dtype=torch.bool)
    if 'base' in heads:mask[:16]=True
    if 'arm' in heads:mask[16:]=True
    if parameter.grad is not None:parameter.grad[mask]=0.
    # The variance vector spans both heads. A zero gradient alone still lets
    # Adam's accumulated momentum move frozen coordinates, so restore those.
    state={key:value[mask].clone() for key,value in optimizer.state.get(parameter,{}).items()
        if torch.is_tensor(value) and value.shape==parameter.shape}
    return parameter,mask,parameter.detach()[mask].clone(),state


@torch.no_grad()
def restore_frozen_distribution(optimizer,snapshot):
    if snapshot is None:return
    parameter,mask,value,state=snapshot;parameter[mask]=value
    for key,saved in state.items():optimizer.state[parameter][key][mask]=saved


@torch.no_grad()
def project_body_exploration(policy):
    maximum=getattr(policy,'maximum_body_std',None)
    if maximum is None:return
    if hasattr(policy,'log_std'):policy.log_std[:16].clamp_(max=math.log(maximum))
    else:policy.std[:16].clamp_(max=maximum)


def clip_head_gradients(policy,max_norm):
    """Keep a large arm/critic gradient from shrinking the locomotion update."""
    groups={}
    for name,parameter in policy.named_parameters():
        if parameter.grad is None:continue
        group=('base' if name.startswith('actor.base.') else 'arm' if name.startswith('actor.arm.')
               else 'critic' if name.startswith('critic.') else 'distribution')
        groups.setdefault(group,[]).append(parameter)
    return {name:float(torch.nn.utils.clip_grad_norm_(parameters,max_norm)) for name,parameters in groups.items()}


def install_headwise_optimizer(algorithm,base_lr=3e-4,arm_lr=3e-5,separate_critic=False,separate_variance=False):
    if separate_variance and not separate_critic:raise ValueError('Separate variance requires explicit critic groups')
    groups={}
    for name,parameter in algorithm.policy.named_parameters():
        if parameter.requires_grad:
            group=('arm' if name.startswith('actor.arm.') else
                'distribution' if separate_variance and name.startswith('wheel_noise.') else
                'body' if separate_critic and name.startswith(('actor.base.','wheel_noise.')) else
                'critic' if separate_critic and name.startswith('critic.') else
                'distribution' if separate_critic else 'body_and_critic')
            groups.setdefault(group,[]).append(parameter)
    algorithm.optimizer=torch.optim.Adam([
        {'params':parameters,'lr':arm_lr if name in ('arm','distribution') else base_lr,'wf_group':name,
            'wf_initial_lr':arm_lr if name in ('arm','distribution') else base_lr}
        for name,parameters in groups.items()])


def adapt_head_learning_rates(optimizer,head_kl,target,variance_kl=None):
    """Reduce repeated KL overshoots without slowing the value function fit."""
    rates={}
    for group in optimizer.param_groups:
        name=group.get('wf_group')
        if name not in ('body','arm'):continue
        kl=float(head_kl['base' if name=='body' else 'arm'])
        ceiling=group['wf_initial_lr'];floor=group.get('wf_lr_floor',ceiling*1e-3)
        if not math.isfinite(kl) or kl>1.5*target:group['lr']=max(floor,group['lr']/1.5)
        elif kl<.5*target:group['lr']=min(ceiling,group['lr']*1.1)
        rates[name]=group['lr']
    if rates:
        for group in optimizer.param_groups:
            if group.get('wf_group')=='distribution':
                if variance_kl is None:group['lr']=min(group['wf_initial_lr'],*rates.values())
                else:
                    variance_target=.5*target;kl=float(variance_kl)
                    ceiling=group['wf_initial_lr'];floor=ceiling*1e-3
                    if not math.isfinite(kl) or kl>1.5*variance_target:group['lr']=max(floor,group['lr']/1.5)
                    elif kl<.5*variance_target:group['lr']=min(ceiling,group['lr']*1.1)
                    rates['distribution']=group['lr']
    return rates


def grouped_surrogate(mean,std,actions,old_mean,old_std,advantage,clip,joint_surrogate=False):
    current=torch.distributions.Normal(mean,std).log_prob(actions)
    previous=torch.distributions.Normal(old_mean,old_std).log_prob(actions)
    advantage=advantage.reshape(-1)
    losses=[];diagnostics={}
    joint=(current-previous).sum(-1).clamp(-20,20).exp()
    diagnostics['joint']={'clip_fraction':float(((joint-1).abs()>clip).float().mean().detach())}
    for name,indices in GROUPS.items():
        delta=(current[:,indices]-previous[:,indices]).sum(-1)
        ratio=delta.clamp(-20,20).exp()
        losses.append(torch.maximum(-advantage*ratio,-advantage*ratio.clamp(1-clip,1+clip)).mean())
        diagnostics[name]={'clip_fraction':float(((ratio-1).abs()>clip).float().mean().detach()),
            'mean_log_ratio':float(delta.detach().mean())}
    if joint_surrogate:
        loss=torch.maximum(-advantage*joint,-advantage*joint.clamp(1-clip,1+clip)).mean()
        return loss,diagnostics
    return sum(losses),diagnostics


def install_grouped_ppo(algorithm,headwise=False,joint_surrogate=False,variance_adaptive=False,task_advantage_normalization=False,transactional_updates=False,domain_weights=None,backtracking_updates=False):
    if algorithm.policy.is_recurrent or algorithm.is_multi_gpu or algorithm.rnd or algorithm.symmetry or algorithm.schedule!='fixed':
        raise ValueError('WF PPO variants require a fixed runner schedule and feedforward single-GPU PPO without RND/symmetry')
    record={'version':'wf_joint_ppo_v1_kl_adaptive' if joint_surrogate else 'wf_grouped_ppo_v3_kl_adaptive' if headwise else 'wf_grouped_ppo_v2_kl_guarded','action_groups':{'base':[0,16],'arm':[16,22],'gripper':[22,23]},
        'whole_body_advantage_shared':True,'runtime_policy_changed':False,'updates':0,'headwise_gradient_clipping':headwise}
    record['joint_action_likelihood_surrogate']=joint_surrogate
    if variance_adaptive and not headwise:raise ValueError('Independent variance adaptation requires headwise updates')
    if variance_adaptive:record['version']='wf_grouped_ppo_v4_variance_adaptive'
    record['independent_variance_learning']=variance_adaptive
    if task_advantage_normalization and algorithm.normalize_advantage_per_mini_batch:
        raise ValueError('Task normalization requires one consistent rollout normalization')
    record['task_advantage_normalization']=task_advantage_normalization
    if transactional_updates:
        if not headwise or getattr(algorithm.policy,'yaw_assistance',0.) or getattr(algorithm.policy,'temporal_exploration_alpha',0.):
            raise ValueError('Transactional mean updates require unassisted headwise Gaussian refinement')
        record['version']='wf_grouped_ppo_v5_transactional_mean'
    record['transactional_mean_updates']=transactional_updates
    if backtracking_updates:
        if not transactional_updates:raise ValueError('Backtracking requires transactional actor protection')
        record['version']='wf_grouped_ppo_v6_backtracking_mean'
        for group in algorithm.optimizer.param_groups:
            if group.get('wf_group') in ('body','arm'):group['wf_lr_floor']=1e-10
    record['backtracking_mean_updates']=backtracking_updates
    record['backtracked_mean_steps']={'base':0,'arm':0}
    record['accepted_mean_steps']={'base':0,'arm':0}
    if domain_weights is not None:
        if algorithm.normalize_advantage_per_mini_batch:raise ValueError('Domain weighting requires rollout advantage normalization')
        record['domain_objective_weights']=[float(v) for v in torch.unique(domain_weights).cpu()]
        record['domain_weight_counts']=[int((domain_weights==v).sum()) for v in torch.unique(domain_weights)]
        record['domain_identifier_in_actor']=False
    record['rejected_mean_steps']={'base':0,'arm':0}
    kl_target=float(getattr(algorithm,'desired_kl',None) or .01)
    record['actor_head_kl_target']=kl_target
    record['maximum_body_std']=getattr(algorithm.policy,'maximum_body_std',None)
    algorithm.wf_headwise_updates=headwise
    # Rolling is already learned. Keep a smaller wheel entropy bonus during
    # precision refinement so stochastic torque does not hide fine rest errors.
    # Variance remains learned, with no additional floor or mean-action rule.
    wheel_entropy=min(algorithm.entropy_coef,.0001 if headwise else .001)
    entropy_weights=[algorithm.entropy_coef]*12+[wheel_entropy]*4+[min(algorithm.entropy_coef,.001)]*7
    record['entropy_weights_by_action']=entropy_weights
    def update(self):
        rejected_before=dict(record['rejected_mean_steps'])
        backtracked_before=dict(record['backtracked_mean_steps'])
        accepted_before=dict(record['accepted_mean_steps'])
        # Diagnose task credit before changing reward magnitudes. These values
        # do not alter PPO advantages or actor/critic updates.
        with torch.no_grad():
            raw=self.policy.get_actor_obs(self.storage.observations).flatten(0,1)
            rest=raw[:,219:228].abs().amax(-1)<1e-6
            advantage=self.storage.advantages.flatten()
            task_statistics={}
            for name,mask in [('rest',rest),('moving',~rest)]:
                values=advantage[mask]
                task_statistics[name]={'samples':int(mask.sum()),'mean':float(values.mean()) if len(values) else 0.,
                    'std':float(values.std(unbiased=False)) if len(values) else 0.}
            record['last_rollout_advantage_by_task']=task_statistics
            record['last_rollout_leg_mean_saturation']=leg_mean_saturation(self.storage.mu)
            if task_advantage_normalization:
                normalized,normalization=normalize_task_advantages(self.storage.advantages,raw[:,219:228])
                # RSL-RL builds returns/advantages inside inference_mode.
                with torch.inference_mode():self.storage.advantages.copy_(normalized)
                record['last_task_advantage_normalization']=normalization
            if domain_weights is not None:
                record['last_rollout_by_domain_weight']=domain_rollout_diagnostics(
                    self.storage.advantages,self.storage.values,self.storage.returns,domain_weights)
                weighted=weight_domain_advantages(self.storage.advantages,domain_weights)
                with torch.inference_mode():self.storage.advantages.copy_(weighted)
        sums={'value_function':0.,'surrogate':0.,'entropy':0.,'actor_kl_base':0.,'actor_kl_arm':0.,'actor_stopped_head_fraction':0.};batches=0;stopped=set()
        mean_gradient_ratios=[]
        for batch in self.storage.mini_batch_generator(self.num_mini_batches,self.num_learning_epochs):
            obs,actions,old_values,advantages,returns,old_log_prob,old_mean,old_std,hidden,masks=batch
            if self.normalize_advantage_per_mini_batch:
                advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
            self.policy.act(obs,masks=masks,hidden_state=hidden[0])
            with torch.no_grad():
                kl=gaussian_head_kl(self.policy.action_mean,self.policy.action_std,old_mean,old_std)
                stopped.update(name for name,value in kl.items() if not torch.isfinite(value) or value>1.5*kl_target)
                record['last_head_kl']={name:float(value) for name,value in kl.items()}
                if variance_adaptive:
                    record['last_mean_head_kl']={name:float(value) for name,value in gaussian_mean_head_kl(self.policy.action_mean,self.policy.action_std,old_mean).items()}
                    record['last_variance_kl']=float(gaussian_variance_kl(self.policy.action_std,old_std))
            value=self.policy.evaluate(obs,masks=masks,hidden_state=hidden[1])
            surrogate,diagnostics=grouped_surrogate(self.policy.action_mean,self.policy.action_std,actions,
                old_mean,old_std,advantages,self.clip_param,joint_surrogate=joint_surrogate)
            if self.use_clipped_value_loss:
                clipped=old_values+(value-old_values).clamp(-self.clip_param,self.clip_param)
                value_loss=torch.maximum((value-returns).square(),(clipped-returns).square()).mean()
            else:value_loss=(value-returns).square().mean()
            entropy=self.policy.entropy.mean()
            per_action_entropy=self.policy.distribution.entropy()
            entropy_bonus=(per_action_entropy*per_action_entropy.new_tensor(entropy_weights)).sum(-1).mean()
            loss=surrogate+self.value_loss_coef*value_loss-entropy_bonus
            mean_for_diagnostics=self.policy.action_mean
            if mean_for_diagnostics.requires_grad:mean_for_diagnostics.retain_grad()
            self.optimizer.zero_grad();loss.backward()
            if mean_for_diagnostics.grad is not None and 'base' not in stopped:
                gradient=mean_for_diagnostics.grad.detach()
                leg_rms=gradient[:,:12].square().mean().sqrt()
                wheel_rms=gradient[:,12:16].square().mean().sqrt()
                ratio=float(wheel_rms/leg_rms.clamp_min(1e-12))
                mean_gradient_ratios.append(ratio)
                record['last_ppo_mean_output_gradient_rms']={'legs':float(leg_rms),'wheels':float(wheel_rms),'wheel_leg_ratio':ratio}
            snapshot=freeze_actor_heads(self.policy,self.optimizer,stopped)
            self.wf_frozen_actor_heads=set(stopped)
            if headwise:record['gradient_norms_before_clip']=clip_head_gradients(self.policy,self.max_grad_norm)
            else:torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
            transaction=snapshot_actor_step(self.policy,self.optimizer,set(('base','arm'))-stopped) if transactional_updates else None
            self.optimizer.step()
            restore_frozen_distribution(self.optimizer,snapshot)
            if transaction is not None:
                with torch.no_grad():
                    normalized=self.policy.actor_obs_normalizer(self.policy.get_actor_obs(obs))
                    after=self.policy.actor(normalized)
                    post_kl=gaussian_mean_head_kl(after,old_std,old_mean)
                    rejected={name for name,value in post_kl.items() if name in transaction and (not torch.isfinite(value) or value>1.5*kl_target)}
                    if backtracking_updates and rejected:
                        scales,rejected=backtrack_actor_step(transaction,rejected,lambda:self.policy.actor(normalized),old_mean,old_std,1.5*kl_target)
                        for name in scales:record['backtracked_mean_steps'][name]+=1
                        record['last_backtracking_scales']=scales
                        for group in self.optimizer.param_groups:
                            head={'body':'base','arm':'arm'}.get(group.get('wf_group'))
                            if head in scales:group['lr']=max(group['wf_lr_floor'],group['lr']*scales[head])
                        post_kl=gaussian_mean_head_kl(self.policy.actor(normalized),old_std,old_mean)
                    reject_actor_step(self.optimizer,transaction,rejected)
                    for name in set(transaction)-rejected:record['accepted_mean_steps'][name]+=1
                    record['last_post_step_mean_kl']={name:float(value) for name,value in post_kl.items()}
                    for name in rejected:record['rejected_mean_steps'][name]+=1
                    for group in self.optimizer.param_groups:
                        head={'body':'base','arm':'arm'}.get(group.get('wf_group'))
                        if head in rejected:group['lr']=max(group.get('wf_lr_floor',group['wf_initial_lr']*1e-3),group['lr']/1.5)
                    stopped.update(rejected)
            project_body_exploration(self.policy)
            for name,term in [('value_function',value_loss),('surrogate',surrogate),('entropy',entropy)]:sums[name]+=float(term.detach())
            sums['actor_kl_base']+=float(kl['base']);sums['actor_kl_arm']+=float(kl['arm'])
            sums['actor_stopped_head_fraction']+=len(stopped)/2
            record['last_groups']=diagnostics;record['stopped_actor_heads']=sorted(stopped);batches+=1
        self.storage.clear();record['updates']+=1
        result={name:value/batches for name,value in sums.items()}
        if mean_gradient_ratios:result['ppo_mean_gradient_wheel_leg_ratio']=sum(mean_gradient_ratios)/len(mean_gradient_ratios)
        result.update({f'{name}_advantage_std':value['std'] for name,value in task_statistics.items()})
        if domain_weights is not None:
            for name,item in record['last_rollout_by_domain_weight'].items():
                for metric in ('advantage_mean','advantage_std','value_error_rms'):
                    result[f'domain_{name}_{metric}']=item[metric]
        result['leg_mean_saturation_fraction']=record['last_rollout_leg_mean_saturation']['fraction']
        if transactional_updates:
            result.update({f'actor_rejected_{name}_steps':float(value-rejected_before[name]) for name,value in record['rejected_mean_steps'].items()})
            result.update({f'actor_accepted_{name}_steps':float(value-accepted_before[name]) for name,value in record['accepted_mean_steps'].items()})
        if backtracking_updates:
            result.update({f'actor_backtracked_{name}_steps':float(value-backtracked_before[name]) for name,value in record['backtracked_mean_steps'].items()})
        if headwise:
            rates=adapt_head_learning_rates(self.optimizer,
                record['last_mean_head_kl'] if variance_adaptive else record['last_head_kl'],kl_target,
                record['last_variance_kl'] if variance_adaptive else None)
            record['actor_learning_rates']=rates
            result.update({f'actor_learning_rate_{name}':value for name,value in rates.items()})
        return result
    algorithm.update=MethodType(update,algorithm);algorithm.wf_grouped_ppo=record
    return record
