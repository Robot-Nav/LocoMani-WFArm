"""Training-only actor retention during folded workspace PPO refinement.

Add the gradient of a deterministic reference-policy loss to each PPO update.
The reference is used only by the optimizer; exported inference is unchanged.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import torch


def observer_velocity_loss(estimate,target,sample_weights=None):
    """Use domain weights for labels only; never expose them to the actor."""
    error=((estimate-target)/estimate.new_tensor([1.,.1,.2])).square()
    if sample_weights is None:return error.mean()
    weights=torch.as_tensor(sample_weights,device=estimate.device,dtype=estimate.dtype)
    if weights.shape!=estimate.shape[:-1] or not torch.isfinite(weights).all() or not (weights>0).all():
        raise ValueError('Observer labels require finite positive weights per sampled state')
    return (error.mean(-1)*weights).sum()/weights.sum()


def base_retention_mask(commands,bounds=None,retain_lateral=True,retain_rest=None):
    if retain_rest is None:retain_rest=retain_lateral
    retained=torch.ones(len(commands),device=commands.device,dtype=torch.bool) if bounds is None else ((commands>=bounds[:,0]-1e-6)&(commands<=bounds[:,1]+1e-6)).all(dim=(1,2))
    if not retain_lateral:
        retained&=commands[:,:,1].abs().amax(-1)<1e-6
    if not retain_rest:retained&=commands.abs().amax(dim=(1,2))>=1e-6
    return retained


def reference_workspace_mask(observations,joint_bounds,scale,offset):
    """Keep a body reference only inside its covered arm-state neighborhood."""
    goals=torch.stack([observations[:,166+23*frame:172+23*frame] for frame in range(3)],dim=1)
    joints=goals*scale+offset
    return ((joints>=joint_bounds[:,0]-1e-6)&(joints<=joint_bounds[:,1]+1e-6)).all(dim=(1,2))


def reference_tracking_mask(commands,measured_velocity,tolerances):
    """Release old actor targets on physically unsuccessful training states."""
    return ((commands[:,:2]-measured_velocity[:,:2])/tolerances).square().sum(-1)<=1.


def load_fixed_body_replay(path,checkpoint,device,bounds=None):
    """Load measured successful moving states of this exact frozen reference."""
    import numpy as np
    path=Path(path)
    metadata=json.loads(path.with_suffix('.metadata.json').read_text())
    if (metadata.get('status')!='fixed_successful_body_replay_training_only'
            or metadata.get('split')!='training'
            or metadata.get('selection_protocol')!='wf_measured_successful_lateral_states_v1'
            or metadata.get('checkpoint_sha256')!=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            or metadata.get('replay_sha256')!=hashlib.sha256(path.read_bytes()).hexdigest()
            or not metadata.get('label_channels_are_not_policy_inputs')):
        raise ValueError('Fixed body replay must be measured training states of the exact reference')
    configurations=metadata.get('reference_configuration_sha256',{})
    if set(configurations)!={'env.yaml','agent.yaml'} or any(
            configurations[name]!=hashlib.sha256((Path(checkpoint).parent/'params'/name).read_bytes()).hexdigest()
            for name in configurations):
        raise ValueError('Fixed body replay requires the exact reference observation and action configuration')
    with np.load(path,allow_pickle=False) as data:
        if set(data.files)!={'observations'}:
            raise ValueError('Fixed replay may contain only deployable actor observations')
        observations=torch.as_tensor(data['observations'].copy(),device=device,dtype=torch.float32)
    if (observations.ndim!=2 or observations.shape[1]!=273 or len(observations)<32
            or len(observations)!=metadata.get('rows') or not torch.isfinite(observations).all()):
        raise ValueError('Fixed body replay requires finite 273-input training states')
    commands=observations[:,219:228].reshape(-1,3,3)
    if not base_retention_mask(commands,bounds,True,False).all() or (observations[:,225:228].abs().amax(-1)<1e-6).any():
        raise ValueError('Fixed body replay cannot retain static or out-of-range commands')
    return observations,{'path':str(path.resolve()),'sha256':metadata['replay_sha256'],
        'rows':len(observations),'source_seed':metadata.get('seed'),
        'source_sha256':metadata['checkpoint_sha256'],'inference_reference':False,
        'selection_protocol':metadata['selection_protocol'],'reference_configuration_sha256':configurations}


def bounded_auxiliary_gradients(parameters,gradients,ratio=.5,floor=.001,separate_observer=False):
    """Bound auxiliary influence in each neural head, preserving the PPO step."""
    if separate_observer:
        pairs=list(zip(parameters,gradients))
        components={name:[(parameter,gradient) for parameter,gradient in pairs if predicate(parameter[0])]
            for name,predicate in {
                'controller':lambda name:not name.startswith(('arm.','base.estimator.')),
                'observer':lambda name:name.startswith('base.estimator.'),
                'arm':lambda name:name.startswith('arm.')}.items()}
        if components['controller'] and components['observer']:
            records={}
            for name,entries in components.items():
                if entries:
                    records[name]=bounded_auxiliary_gradients([p for p,g in entries],[g for p,g in entries],
                        ratio,floor if name=='arm' else floor/math.sqrt(2.))['arm' if name=='arm' else 'base']
            main=math.hypot(records['controller']['ppo_gradient_norm'],records['observer']['ppo_gradient_norm'])
            auxiliary=math.hypot(records['controller']['auxiliary_gradient_norm'],records['observer']['auxiliary_gradient_norm'])
            applied=math.hypot(*(records[name]['auxiliary_gradient_norm']*records[name]['auxiliary_scale']
                for name in ['controller','observer']))
            result={'base':dict(ppo_gradient_norm=main,auxiliary_gradient_norm=auxiliary,
                auxiliary_scale=applied/max(auxiliary,1e-12),auxiliary_budget=ratio*main+floor,
                applied_auxiliary_gradient_norm=applied,components={name:records[name] for name in ['controller','observer']})}
            if 'arm' in records:result['arm']=records['arm']
            return result
    groups={}
    for (name,parameter),gradient in zip(parameters,gradients):
        group='arm' if name.startswith('arm.') else 'base'
        groups.setdefault(group,[]).append((parameter,gradient))
    record={}
    for name,entries in groups.items():
        reference=entries[0][0]
        main=torch.sqrt(sum((p.grad.detach().square().sum() for p,g in entries if p.grad is not None),reference.new_tensor(0.)))
        auxiliary=torch.sqrt(sum((g.detach().square().sum() for p,g in entries if g is not None),reference.new_tensor(0.)))
        budget=ratio*main+floor
        scale=(budget/auxiliary.clamp_min(1e-12)).clamp(max=1.)
        for parameter,gradient in entries:
            if gradient is not None:
                update=gradient*scale
                if parameter.grad is None:parameter.grad=update
                else:parameter.grad.add_(update)
        record[name]={'ppo_gradient_norm':float(main),'auxiliary_gradient_norm':float(auxiliary),
            'auxiliary_scale':float(scale),'auxiliary_budget':float(budget)}
    return record


def _frozen_reference(policy,checkpoint,device):
    actor=copy.deepcopy(policy.actor).eval()
    normalizer=copy.deepcopy(policy.actor_obs_normalizer).eval()
    state=torch.load(checkpoint,map_location=device,weights_only=True)['model_state_dict']
    from wf_velocity_estimator import expand_velocity_actor_state,configure_wheel_reference
    configure_wheel_reference(actor,{k.removeprefix('actor.'):v for k,v in state.items() if k.startswith('actor.')})
    actor.load_state_dict(expand_velocity_actor_state(
        {k.removeprefix('actor.'):v for k,v in state.items() if k.startswith('actor.')},actor.state_dict()))
    if hasattr(getattr(actor,'base',None),'velocity_feature_scale'):
        import yaml
        saved=yaml.safe_load((Path(checkpoint).parent/'params/agent.yaml').read_text())['policy']
        actor.base.velocity_feature_scale=float(saved.get('workspace_velocity_feature_scale',1.))
    normalizer.load_state_dict({k.removeprefix('actor_obs_normalizer.'):v for k,v in state.items() if k.startswith('actor_obs_normalizer.')})
    for module in (actor,normalizer):
        for parameter in module.parameters():parameter.requires_grad_(False)
    return actor,normalizer


def load_static_base_replay(path,checkpoint,device):
    """Protect successful home states; release unqualified post-stop states."""
    import numpy as np
    path=Path(path);metadata=json.loads(path.with_suffix('.metadata.json').read_text())
    sha=lambda file:hashlib.sha256(Path(file).read_bytes()).hexdigest()
    if (metadata.get('status')!='fixed_static_base_replay_training_only'
            or metadata.get('selection_protocol')!='wf_measured_static_base_states_v1'
            or metadata.get('split')!='training' or not metadata.get('label_channels_are_not_policy_inputs')
            or metadata.get('checkpoint_sha256')!=sha(checkpoint) or metadata.get('replay_sha256')!=sha(path)
            or 42 in metadata.get('source_seeds',[])):
        raise ValueError('Static replay must contain independent measured training states of its exact reference')
    hashes=metadata.get('reference_configuration_sha256',{})
    if set(hashes)!={'env.yaml','agent.yaml'} or any(hashes[name]!=sha(Path(checkpoint).parent/'params'/name) for name in hashes):
        raise ValueError('Static replay requires its exact saved observation/action and physics configuration')
    with np.load(path,allow_pickle=False) as data:
        if set(data.files)!={'observations'}:raise ValueError('Static replay may contain only deployable actor inputs')
        obs=torch.as_tensor(data['observations'].copy(),device=device,dtype=torch.float32)
    if (obs.ndim!=2 or obs.shape[1]!=273 or len(obs)<32 or len(obs)!=metadata.get('rows')
            or not torch.isfinite(obs).all() or (obs[:,219:228].abs().amax(-1)>1e-6).any()
            or (obs[:,70:76].abs().amax(-1)>.03).any()):
        raise ValueError('Static replay must contain finite folded-home states with exact zero commands')
    return obs,dict(path=str(path.resolve()),sha256=metadata['replay_sha256'],rows=len(obs),
        checkpoint=str(Path(checkpoint).resolve()),checkpoint_sha256=metadata['checkpoint_sha256'],
        leg_weight=20.,wheel_weight=5.,inference_reference=False,selected_successful_states_only=True,
        unqualified_braking_states_released=True)


def install_rehearsal(algorithm, checkpoint, weight=200., batch_size=2048, base_weight=50., stationary_weight=0.,bounded=False,retain_lateral=True,wheel_lateral_positions=None,retain_rest=None,observer_domain_weights=None,static_base_replay=None,static_base_checkpoint=None):
    if not math.isfinite(base_weight) or not 0.<=base_weight<=50.:
        raise ValueError('Body retention weight must be finite and in [0,50]')
    if wheel_lateral_positions is not None:
        raise ValueError('Self-referential stationary feedback was removed after a measured 25 Hz instability')
    if bool(static_base_replay)!=bool(static_base_checkpoint) or static_base_replay and not bounded:
        raise ValueError('Static replay requires a paired reference and bounded auxiliary gradients')
    policy=algorithm.policy
    actor,normalizer=_frozen_reference(policy,checkpoint,algorithm.device)
    static_data=static_record=static_actor=static_normalizer=None
    if static_base_replay:
        static_data,static_record=load_static_base_replay(static_base_replay,static_base_checkpoint,algorithm.device)
        static_actor,static_normalizer=_frozen_reference(policy,static_base_checkpoint,algorithm.device)
    named_parameters=[(n,p) for n,p in policy.actor.named_parameters() if p.requires_grad]
    parameters=[p for _,p in named_parameters]
    if observer_domain_weights is not None:
        observer_domain_weights=torch.as_tensor(observer_domain_weights,device=algorithm.device).detach().clone()
        if (observer_domain_weights.ndim!=1 or not len(observer_domain_weights)
                or not torch.isfinite(observer_domain_weights).all() or not (observer_domain_weights>0).all()):
            raise ValueError('Observer domain weights must cover physical environments')
    # Only retain behavior inside the reference policy's trained command range.
    bounds=None
    workspace_bounds=None
    restrict_arm_reference=False
    tracking_tolerances=None
    fixed_replay=None
    fixed_replay_record=None
    fixed_replay_weight=0.
    separate_observer_budget=False
    if bounded:
        from wf_training import ConfigLoader
        import yaml
        cfg=yaml.load((Path(checkpoint).parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
        ranges=cfg['commands']['base_velocity']['ranges']
        bounds=torch.tensor([ranges[k] for k in ['lin_vel_x','lin_vel_y','ang_vel_z']],device=algorithm.device)
        metadata_path=Path(checkpoint).parent/'workspace_supervised.json'
        metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        # Online observer supervision is present even without fixed replay.
        # Honor its independent budget for every bounded refinement run.
        separate_observer_budget=bool(metadata.get('separate_body_observer_gradient_budget',False))
        restrict_arm_reference=bool(metadata.get('restrict_arm_reference_to_trained_support',False))
        if metadata.get('base_reference_tracking_tolerances_m_s') is not None:
            tracking_tolerances=torch.tensor(metadata['base_reference_tracking_tolerances_m_s'],device=algorithm.device)
            if tracking_tolerances.shape!=(2,) or not torch.isfinite(tracking_tolerances).all() or not (tracking_tolerances>0.).all():
                raise ValueError('Body reference tracking tolerances must be two finite positive velocities')
        if metadata.get('base_reference_arm_joint_bounds_rad') is not None:
            workspace_bounds=torch.tensor(metadata['base_reference_arm_joint_bounds_rad'],device=algorithm.device)
            if workspace_bounds.shape!=(6,2) or not torch.isfinite(workspace_bounds).all() or not (workspace_bounds[:,0]<=workspace_bounds[:,1]).all():
                raise ValueError('Body reference requires finite ordered six-joint support bounds')
            arm=cfg['actions']['arm'];names=arm['joint_names']
            workspace_scale=torch.tensor([arm['scale'][name] for name in names],device=algorithm.device)
            workspace_offset=torch.tensor([arm['offset'][name] for name in names],device=algorithm.device)
        replay_path=metadata.get('base_reference_replay_file')
        if replay_path and base_weight>0.:
            fixed_replay_weight=float(metadata.get('base_reference_replay_weight',base_weight))
            if not math.isfinite(fixed_replay_weight) or not 0.<fixed_replay_weight<=50.:
                raise ValueError('Fixed body replay weight must be finite and in (0,50]')
            fixed_replay,fixed_replay_record=load_fixed_body_replay(replay_path,checkpoint,algorithm.device,bounds)
            if workspace_bounds is not None:
                fixed_replay=fixed_replay[reference_workspace_mask(fixed_replay,workspace_bounds,workspace_scale,workspace_offset)]
                if len(fixed_replay)<32:raise ValueError('Fixed replay has insufficient states in reference arm support')
            fixed_replay_record.update(retained_rows=len(fixed_replay),weight=fixed_replay_weight,
                retained_after_current_policy_tracking_failure=True)
    record={'checkpoint':str(Path(checkpoint).resolve()),'sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            'weight':weight,'base_weight':base_weight,'batch_size':batch_size,'optimizer_steps':0,'last_loss':None,
            'inference_reference':False}
    record['stationary_weight']=stationary_weight
    record['bounded_per_head_auxiliary_gradients']=bounded
    record['retain_reference_base_for_lateral_commands']=retain_lateral
    record['retain_reference_base_at_exact_rest']=retain_lateral if retain_rest is None else retain_rest
    record['training_only_stationary_velocity_feedback']=False
    record['stationary_feedback_version']='removed_after_25hz_instability'
    record['proprioceptive_velocity_supervision']=hasattr(getattr(policy.actor,'base',None),'estimate')
    record['body_reference_arm_joint_bounds_rad']=workspace_bounds.tolist() if workspace_bounds is not None else None
    record['arm_reference_restricted_to_trained_support']=restrict_arm_reference
    record['body_reference_tracking_tolerances_m_s']=tracking_tolerances.tolist() if tracking_tolerances is not None else None
    record['tracking_reference_uses_training_critic_only']=tracking_tolerances is not None
    record['fixed_body_replay']=fixed_replay_record
    record['static_base_replay']=static_record
    record['body_auxiliary_budget_separates_observer']=separate_observer_budget
    record['balanced_observer_domain_supervision']=observer_domain_weights is not None
    record['observer_domain_weights']=None if observer_domain_weights is None else [float(v) for v in torch.unique(observer_domain_weights)]
    def before_step(optimizer,args,kwargs):
        with torch.no_grad():
            rollout=policy.get_actor_obs(algorithm.storage.observations).flatten(0,1)
            ids=torch.randint(len(rollout),(min(batch_size,len(rollout)),),device=rollout.device)
            obs=rollout[ids]
            target=actor(normalizer(obs))
        predicted=policy.actor(policy.actor_obs_normalizer(obs))
        error=predicted-target
        commands=obs[:,219:228].reshape(-1,3,3)
        retained=base_retention_mask(commands,bounds,retain_lateral,retain_rest)
        workspace_supported=torch.ones(len(obs),device=obs.device,dtype=torch.bool)
        if workspace_bounds is not None:
            workspace_supported=reference_workspace_mask(obs,workspace_bounds,workspace_scale,workspace_offset)
            retained&=workspace_supported
        critic=None
        if tracking_tolerances is not None:
            critic=algorithm.storage.observations['critic'].flatten(0,1)[ids]
            tracking_supported=reference_tracking_mask(obs[:,225:228],critic[:,91:94]/2.,tracking_tolerances)
            retained&=tracking_supported
            record['reference_tracking_support_fraction']=float(tracking_supported.float().mean())
        record['reference_command_support_fraction']=float(retained.float().mean())
        # Balance legs, wheels, arm and gripper independently of group width.
        wheel_error=error[:,12:16].square().mean(-1)*base_weight*retained
        if stationary_weight:
            stopped=(obs[:,225:228].abs().amax(-1)<1e-6)&(obs[:,138:142].abs().amax(-1)<.1)
            wheel_error=torch.where(stopped,stationary_weight*predicted[:,12:16].square().mean(-1),wheel_error)
            record['stationary_sample_fraction']=float(stopped.float().mean())
        loss=base_weight*(error[:,:12].square().mean(-1)*retained).mean()+wheel_error.mean()
        if fixed_replay is not None:
            replay_ids=torch.randint(len(fixed_replay),(min(batch_size,len(fixed_replay)),),device=fixed_replay.device)
            replay_obs=fixed_replay[replay_ids]
            with torch.no_grad():replay_target=actor(normalizer(replay_obs))
            replay_error=policy.actor(policy.actor_obs_normalizer(replay_obs))-replay_target
            replay_loss=fixed_replay_weight*(replay_error[:,:12].square().mean()+replay_error[:,12:16].square().mean())
            loss=loss+replay_loss
            record['fixed_body_replay_loss']=float(replay_loss.detach())
        if static_data is not None:
            static_ids=torch.randint(len(static_data),(min(batch_size,len(static_data)),),device=static_data.device)
            static_obs=static_data[static_ids]
            with torch.no_grad():static_target=static_actor(static_normalizer(static_obs))
            static_error=policy.actor(policy.actor_obs_normalizer(static_obs))-static_target
            static_loss=20.*static_error[:,:12].square().mean()+5.*static_error[:,12:16].square().mean()
            loss=loss+static_loss
            record['static_base_replay_loss']=float(static_loss.detach())
        arm_error=error[:,16:22].square().mean(-1)
        if restrict_arm_reference:arm_error=arm_error*workspace_supported
        loss=loss+weight*(arm_error.mean()+error[:,22].square().mean())
        if record['proprioceptive_velocity_supervision']:
            if critic is None:critic=algorithm.storage.observations['critic'].flatten(0,1)[ids]
            estimate=policy.actor.base.estimate(policy.actor_obs_normalizer(obs))
            target=critic[:,91:94]/2.
            sample_weights=None
            if observer_domain_weights is not None:
                environment_count=algorithm.storage.observations['critic'].shape[1]
                if len(observer_domain_weights)!=environment_count:raise ValueError('Observer weights do not match rollout environment ordering')
                sample_weights=observer_domain_weights[ids%environment_count]
                record['last_observer_domain_objective_fractions']={f'weight_{float(v):g}':float(sample_weights[sample_weights==v].sum()/sample_weights.sum()) for v in torch.unique(observer_domain_weights)}
            velocity_loss=observer_velocity_loss(estimate,target,sample_weights)
            loss=loss+50*velocity_loss
            record['velocity_estimation_loss']=float(velocity_loss.detach())
        gradients=torch.autograd.grad(loss,parameters)
        if bounded:record['gradient_groups']=bounded_auxiliary_gradients(named_parameters,gradients,
            separate_observer=separate_observer_budget)
        else:
            for parameter,gradient in zip(parameters,gradients):
                if parameter.grad is None:parameter.grad=gradient
                else:parameter.grad.add_(gradient)
        if getattr(algorithm,'wf_headwise_updates',False):
            from wf_grouped_ppo import clip_head_gradients
            record['gradient_norms_after_auxiliary']=clip_head_gradients(policy,algorithm.max_grad_norm)
        else:torch.nn.utils.clip_grad_norm_(policy.parameters(),algorithm.max_grad_norm)
        if getattr(algorithm,'wf_frozen_actor_heads',None):
            # Optimizer hooks run after PPO's backward/guard. Auxiliary
            # gradients must respect the same frozen neural heads.
            from wf_grouped_ppo import freeze_actor_heads
            freeze_actor_heads(policy,algorithm.optimizer,algorithm.wf_frozen_actor_heads)
        record['optimizer_steps']+=1;record['last_loss']=float(loss.detach())
    handle=algorithm.optimizer.register_step_pre_hook(before_step)
    algorithm.workspace_rehearsal=(actor,normalizer,handle,record)
    return record
