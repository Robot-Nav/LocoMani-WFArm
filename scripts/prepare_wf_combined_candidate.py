"""Combine learned heads offline, preserving each version's observation contract."""
import argparse,copy,hashlib,json,shutil,sys,math
from pathlib import Path
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy


def merge_candidate(base,arm,output,initial_leg_std=None):
    base,arm,output=Path(base).resolve(),Path(arm).resolve(),Path(output).resolve()
    if output.exists():raise ValueError(f'Candidate directory already exists: {output}')
    teacher=(base.parent/'teacher_training.json').is_file()
    if initial_leg_std is not None and (not teacher or not 0<initial_leg_std<=.6):
        raise ValueError('One-time exploration initialization is restricted to teachers and std <= 0.6')
    base_actor=deploy.CheckpointActor(base,allow_privileged=teacher)
    arm_actor=deploy.CheckpointActor(arm,allow_privileged=teacher and (arm.parent/'teacher_training.json').is_file())
    if not all(hasattr(a.actor,'arm') for a in [base_actor,arm_actor]):raise ValueError('Both sources must use split neural actors')
    checkpoint=torch.load(base,map_location='cpu',weights_only=True)
    arm_checkpoint=torch.load(arm,map_location='cpu',weights_only=True)
    state=checkpoint['model_state_dict'];arm_state=arm_checkpoint['model_state_dict']
    for key in list(state):
        if key.startswith('actor.arm_'):del state[key]
    for key,value in arm_state.items():
        if key.startswith('actor.arm.') or key.startswith('actor.arm_'):state[key]=value.clone()
    state['actor.feature_indices']=arm_state['actor.feature_indices'].clone()
    indices=state['actor.feature_indices']
    scale=arm_state['actor.feature_scale'];old_std=arm_state['actor_obs_normalizer._std'][0,indices]+.01
    state['actor.feature_scale']=scale*(state['actor_obs_normalizer._std'][0,indices]+.01)/old_std
    state['actor.feature_bias']=arm_state['actor.feature_bias']+scale*(state['actor_obs_normalizer._mean'][0,indices]-arm_state['actor_obs_normalizer._mean'][0,indices])/old_std
    if 'actor.arm_input_scale' in state:
        joint=state['actor.arm_joint_indices'];input_scale=arm_state['actor.arm_input_scale']
        old_joint_std=arm_state['actor_obs_normalizer._std'][0,joint]+.01
        state['actor.arm_input_scale']=input_scale*(state['actor_obs_normalizer._std'][0,joint]+.01)/old_joint_std
        state['actor.arm_input_bias']=arm_state['actor.arm_input_bias']+input_scale*(state['actor_obs_normalizer._mean'][0,joint]-arm_state['actor_obs_normalizer._mean'][0,joint])/old_joint_std
    if 'actor.arm_pose_scale' in state:
        indices=state['actor.arm_pose_indices'];input_scale=arm_state['actor.arm_pose_scale']
        old_pose_std=arm_state['actor_obs_normalizer._std'][0,indices]+.01
        state['actor.arm_pose_scale']=input_scale*(state['actor_obs_normalizer._std'][0,indices]+.01)/old_pose_std
        state['actor.arm_pose_bias']=arm_state['actor.arm_pose_bias']+input_scale*(state['actor_obs_normalizer._mean'][0,indices]-arm_state['actor_obs_normalizer._mean'][0,indices])/old_pose_std
    if 'actor.arm_reference_input_scale' in state:
        indices=state['actor.arm_reference_indices'];input_scale=arm_state['actor.arm_reference_input_scale']
        old_ref_std=arm_state['actor_obs_normalizer._std'][0,indices]+.01
        state['actor.arm_reference_input_scale']=input_scale*(state['actor_obs_normalizer._std'][0,indices]+.01)/old_ref_std
        state['actor.arm_reference_input_bias']=arm_state['actor.arm_reference_input_bias']+input_scale*(state['actor_obs_normalizer._mean'][0,indices]-arm_state['actor_obs_normalizer._mean'][0,indices])/old_ref_std
    for key in ['std','log_std']:
        if key in state:state[key][16:23]=arm_state[key][16:23]
    if initial_leg_std is not None:
        if 'log_std' in state:state['log_std'][:12]=math.log(initial_leg_std)
        elif 'std' in state:state['std'][:12]=initial_leg_std
        else:raise ValueError('No learnable Gaussian variance in teacher')
    checkpoint['iter']=0;checkpoint['infos']=None
    cfg=copy.deepcopy(deploy.training_config(base));arm_cfg=deploy.training_config(arm)
    cfg['commands']['ee_pose']=copy.deepcopy(arm_cfg['commands']['ee_pose'])
    cfg['actions']['arm']=copy.deepcopy(arm_cfg['actions']['arm'])
    cfg['episode_length_s']=max(cfg['episode_length_s'],arm_cfg['episode_length_s'])
    output.mkdir(parents=True);shutil.copytree(base.parent/'params',output/'params')
    agent=yaml.safe_load((output/'params/agent.yaml').read_text())
    arm_agent=yaml.safe_load((arm.parent/'params/agent.yaml').read_text())
    agent['policy']['workspace_full_tcp']=arm_agent['policy'].get('workspace_full_tcp',False)
    agent['policy']['workspace_arm_residual']=arm_agent['policy'].get('workspace_arm_residual',False)
    agent['policy']['workspace_arm_feedback']=arm_agent['policy'].get('workspace_arm_feedback',False)
    joint_goal=arm_agent['policy'].get('workspace_arm_joint_goal',False)
    agent['policy']['workspace_arm_joint_goal']=joint_goal;cfg['wf_arm_joint_goal_observation']=joint_goal
    cfg['wf_arm_goal_solver']=arm_cfg.get('wf_arm_goal_solver','legacy_dls_v1') if joint_goal else 'legacy_dls_v1'
    for group in ['policy','critic']:cfg['observations'][group]['actions']=copy.deepcopy(arm_cfg['observations'][group]['actions'])
    (output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False))
    (output/'params/env.pkl').unlink(missing_ok=True)
    bank=Path(cfg['commands']['ee_pose']['workspace_file']).read_bytes()
    (output/'workspace_bank.json').write_bytes(bank)
    cfg['commands']['ee_pose']['workspace_file']=str(output/'workspace_bank.json')
    (output/'params/env.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    target=output/'model_0.pt';torch.save(checkpoint,target)
    if teacher:shutil.copy2(base.parent/'teacher_training.json',output/'teacher_training.json')
    combined=deploy.CheckpointActor(target,allow_privileged=teacher)
    generator=torch.Generator().manual_seed(91273);observations=torch.randn(256,base_actor.mean.shape[-1],generator=generator)
    with torch.inference_mode():
        result=combined(observations)
        base_error=float((result[:,:16]-base_actor(observations)[:,:16]).abs().max())
        arm_error=float((result[:,16:]-arm_actor(observations[:,:arm_actor.mean.shape[-1]])[:,16:]).abs().max())
    tolerance=1e-5  # Float32 affine-normalization rebasing roundoff.
    if max(base_error,arm_error)>tolerance:raise RuntimeError('Merged network changed learned head outputs')
    metadata={'status':'combined_initialization_only_not_approved','requires_joint_ppo_and_full_physical_acceptance':True,
        'base_checkpoint':str(base),'base_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),
        'arm_checkpoint':str(arm),'arm_sha256':hashlib.sha256(arm.read_bytes()).hexdigest(),
        'workspace_sha256':hashlib.sha256(bank).hexdigest(),
        'base_action_max_abs_error':base_error,'arm_action_max_abs_error':arm_error,
        'numerical_output_tolerance':tolerance,
        'runtime_gait_selector':False,'runtime_teacher_or_ik':False,'optimizer_must_reset':True}
    metadata['privileged_teacher_only']=teacher
    metadata['runtime_kinematic_joint_goal_planning']=joint_goal
    metadata['runtime_teacher_or_ik']=bool(joint_goal)
    metadata['runtime_actuator_teacher']=False
    metadata['leg_exploration_initial_std_once']=initial_leg_std
    metadata['leg_exploration_variance_floor']=0.
    (output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    deploy.training_config(target)
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--arm',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--initial-leg-std',type=float);args=p.parse_args()
    print(merge_candidate(args.base,args.arm,args.output,args.initial_leg_std))
