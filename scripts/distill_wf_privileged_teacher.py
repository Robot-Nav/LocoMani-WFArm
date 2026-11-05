"""Distill a diagnostic whole-body teacher into the deployable 273-input actor.

Teacher-only velocity, torque and contact channels never enter student inference.
The result is an initialization requiring joint PPO and both physical simulators.
"""
import argparse,copy,hashlib,json,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
import yaml
from wf_teacher_observation import latest_policy_columns

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy


def collapse_observable_teacher_inputs(state):
    """Fold the 91 duplicated critic channels into the student's latest frame.

The remaining 31 privileged inputs initially take their normalizer mean;
supervised rollouts subsequently teach the body network their observable effects.
"""
    result={key:value.clone() for key,value in state.items()}
    mean=state['actor_obs_normalizer._mean'][0];std=state['actor_obs_normalizer._std'][0]+.01
    columns=torch.tensor(latest_policy_columns(),device=mean.device)
    for prefix in ['actor.base.0','wheel_noise.encoder.0']:
        if prefix+'.weight' not in state:continue
        weight=state[prefix+'.weight'];bias=state[prefix+'.bias']
        if weight.shape[1]!=395:raise ValueError('Expected a 395-input privileged teacher')
        folded=weight[:,:273].clone();extra=weight[:,273:364]
        folded[:,columns]+=extra*(std[columns]/std[273:364])
        result[prefix+'.weight']=folded
        result[prefix+'.bias']=bias+extra@((mean[columns]-mean[273:364])/std[273:364])
    for key in ['actor_obs_normalizer._mean','actor_obs_normalizer._std','actor_obs_normalizer._var']:
        result[key]=state[key][:,:273].clone()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher',type=Path,required=True);p.add_argument('--replay',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--device',default='cuda:0');args=p.parse_args()
    if args.output.exists():raise ValueError('Use a new immutable student initialization directory')
    if not (args.teacher.parent/'teacher_training.json').exists():raise ValueError('Teacher provenance marker is required')
    torch.set_num_threads(4);torch.manual_seed(19073)
    training=[];validation=[];provenance=[]
    for path in args.replay:
        metadata=json.loads(path.with_suffix('.metadata.json').read_text())
        if metadata['checkpoint']!=str(args.teacher.resolve()) or not metadata.get('privileged_teacher'):
            raise ValueError('Every replay must come from this exact teacher checkpoint')
        raw=np.load(path);x=torch.tensor(raw['observations'],dtype=torch.float32)
        y=torch.tensor(raw['teacher_actions'],dtype=torch.float32)
        cut=len(x)-6*int(raw['episode_steps'])
        if x.shape[1]!=273 or y.shape[1]!=23 or cut<=0:raise ValueError('Teacher replay needs complete independent held-out cases')
        training.append((x[:cut],y[:cut]));validation.append((x[cut:],y[cut:]));provenance.append(metadata)
    train=tuple(torch.cat([entry[i] for entry in training]) for i in range(2))
    valid=tuple(torch.cat([entry[i] for entry in validation]) for i in range(2))
    args.output.mkdir(parents=True);shutil.copytree(args.teacher.parent/'params',args.output/'params')
    agent=yaml.safe_load((args.output/'params/agent.yaml').read_text());agent['obs_groups']['policy']=['policy']
    agent['policy']['temporal_exploration_alpha']=0.
    (args.output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False))
    cfg=deploy.training_config(args.teacher);bank=Path(cfg['commands']['ee_pose']['workspace_file']).read_bytes()
    (args.output/'workspace_bank.json').write_bytes(bank);cfg['commands']['ee_pose']['workspace_file']=str((args.output/'workspace_bank.json').resolve())
    (args.output/'params/env.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));(args.output/'params/env.pkl').unlink(missing_ok=True)
    checkpoint=torch.load(args.teacher,map_location='cpu',weights_only=True)
    checkpoint['model_state_dict']=collapse_observable_teacher_inputs(checkpoint['model_state_dict'])
    checkpoint['iter']=0;checkpoint['infos']=None;target=args.output/'model_0.pt';torch.save(checkpoint,target)
    student=deploy.CheckpointActor(target).to(args.device)
    for parameter in student.actor.arm.parameters():parameter.requires_grad_(False)
    optimizer=torch.optim.Adam(student.actor.base.parameters(),lr=1e-4)
    history=[];start=time.monotonic()
    for step in range(1,args.steps+1):
        ids=torch.randint(len(train[0]),(2048,));obs,actions=[item[ids].to(args.device) for item in train]
        prediction=student(obs);difference=prediction[:,:16]-actions[:,:16]
        loss=difference[:,:12].square().mean()+4*difference[:,12:16].square().mean()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(student.actor.base.parameters(),1.);optimizer.step()
        if step%200==0 or step==args.steps:
            with torch.inference_mode():
                ids=torch.randint(len(valid[0]),(4096,));x,y=[item[ids].to(args.device) for item in valid];error=student(x)-y
                metrics={'step':step,'training_loss':float(loss),'heldout_leg_action_rms':float(error[:,:12].square().mean().sqrt()),
                    'heldout_wheel_action_rms':float(error[:,12:16].square().mean().sqrt()),
                    'heldout_arm_max_abs_error':float(error[:,16:].abs().max())}
            history.append(metrics);print(json.dumps(metrics),flush=True)
    for key,value in student.actor.state_dict().items():checkpoint['model_state_dict']['actor.'+key]=value.detach().cpu()
    torch.save(checkpoint,target)
    planned=bool(agent['policy'].get('workspace_arm_joint_goal',False))
    metadata={'status':'distilled_student_initialization_only_not_approved','requires_joint_ppo_and_full_physical_acceptance':True,
        'teacher_checkpoint':str(args.teacher.resolve()),'teacher_sha256':hashlib.sha256(args.teacher.read_bytes()).hexdigest(),
        'workspace_sha256':hashlib.sha256(bank).hexdigest(),'optimizer_must_reset':True,
        'actor_observation_dim':273,'teacher_observation_dim':395,'action_dim':23,'runtime_teacher_or_ik':planned,
        'runtime_kinematic_joint_goal_planning':planned,'runtime_actuator_teacher':False,
        'arm_head_copied_exactly':True,'replay':provenance,'steps':args.steps,'history':history,'elapsed_s':time.monotonic()-start}
    (args.output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(target,flush=True)


if __name__=='__main__':main()
