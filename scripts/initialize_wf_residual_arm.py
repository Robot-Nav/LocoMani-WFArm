"""Initialize a local neural arm servo; requires offline labels and physical validation."""
import argparse,copy,hashlib,json,shutil,sys
from pathlib import Path
import torch,yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
import wf_arm_tbot as deploy
from wf_actor import FeedbackWorkspaceActor,JointGoalWorkspaceActor


def initialize(source,output,joint_goal=False):
    source=Path(source).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('Use a new immutable initialization directory')
    old=deploy.CheckpointActor(source);cfg=deploy.training_config(source)
    if len(old.actor.feature_indices)!=132:raise ValueError('A complete TCP-feedback source is required')
    actor_type=JointGoalWorkspaceActor if joint_goal else FeedbackWorkspaceActor
    actor=actor_type(copy.deepcopy(old.actor.base))
    weights=old.actor.arm.state_dict();weights['0.weight']=torch.nn.functional.pad(weights['0.weight'],(0,18))
    actor.arm.load_state_dict(weights)
    actor.feature_scale.copy_(old.actor.feature_scale);actor.feature_bias.copy_(old.actor.feature_bias)
    indices=actor.arm_joint_indices;names=deploy.robot.ARM_JOINTS
    with torch.no_grad():
        actor.arm[-2].weight[:6].zero_();actor.arm[-2].bias[:6].zero_()
        actor.arm_input_scale.copy_(old.std[0,indices]+.01);actor.arm_input_bias.copy_(old.mean[0,indices])
        actor.arm_pose_scale.copy_(old.std[0,actor.arm_pose_indices]+.01);actor.arm_pose_bias.copy_(old.mean[0,actor.arm_pose_indices])
        actor.arm_action_scale.copy_(torch.tensor([cfg['actions']['arm']['scale'][n] for n in names]))
        actor.arm_action_offset.copy_(torch.tensor([cfg['actions']['arm']['offset'][n] for n in names]))
        if joint_goal:
            actor.arm_reference_input_scale.copy_(old.std[0,actor.arm_reference_indices]+.01)
            actor.arm_reference_input_bias.copy_(old.mean[0,actor.arm_reference_indices])
    checkpoint=torch.load(source,map_location='cpu',weights_only=True);state=checkpoint['model_state_dict']
    for key in list(state):
        if key.startswith('actor.'):del state[key]
    state.update({'actor.'+key:value for key,value in actor.state_dict().items()})
    checkpoint['iter']=0;checkpoint['infos']=None
    output.mkdir(parents=True);shutil.copytree(source.parent/'params',output/'params')
    agent=yaml.safe_load((output/'params/agent.yaml').read_text());agent['policy']['workspace_arm_residual']=True
    agent['policy']['workspace_arm_feedback']=True
    agent['policy']['workspace_arm_joint_goal']=joint_goal
    (output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False))
    if joint_goal:
        cfg['wf_arm_joint_goal_observation']=True
        for group in ['policy','critic']:
            cfg['observations'][group]['actions']['func']='LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot.mdp:arm_joint_goal_actions'
        (output/'params/env.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));(output/'params/env.pkl').unlink(missing_ok=True)
    target=output/'model_0.pt';torch.save(checkpoint,target)
    new=deploy.CheckpointActor(target);obs=torch.randn(63,273)
    with torch.inference_mode():difference=float((old(obs)[:,:16]-new(obs)[:,:16]).abs().max())
    if difference!=0:raise RuntimeError('Residual initialization changed the base network')
    bank=Path(cfg['commands']['ee_pose']['workspace_file']).read_bytes()
    metadata={'status':'untrained_neural_residual_arm_initialization_only','source_checkpoint':str(source),
        'workspace_sha256':hashlib.sha256(bank).hexdigest(),'requires_offline_pretraining_and_joint_ppo':True,
        'runtime_ik_or_teacher':False,'base_action_max_difference':difference,'arm_delta_bound_rad':.2,
        'action_contract':'unchanged 23 absolute affine motor targets; local correction is inside the neural actor',
        'optimizer_must_reset':True}
    metadata['kinematic_joint_goal_planning']=joint_goal
    metadata['runtime_ik_or_teacher']=joint_goal
    metadata['runtime_actuator_teacher']=False
    metadata['arm_delta_bound_rad']=float(actor.arm_delta_scale.max())
    (output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n');return target


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--joint-goal',action='store_true')
    args=p.parse_args();print(initialize(args.checkpoint,args.output,args.joint_goal))
