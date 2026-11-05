"""Bounded supervised observer/braking repair; deployment remains a neural actor.

The only teacher labels are from independently recorded, physically successful
stopping trajectories. Arm/finger weights and observation normalization stay
byte-identical. No teacher or command-conditioned actuator override is exported.
"""
import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
import wf_arm_tbot as deploy
from wf_velocity_estimator import gripper_observation_indices,lock_gripper_independence


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_gripper(observations):
    result=observations.clone()
    for frame in range(3):
        result[:,36+20*frame:38+20*frame]=0
        result[:,100+24*frame:102+24*frame]=0
        result[:,172+23*frame]=-.2
        result[:,249+frame]=.04
    return result


def initialize_independence(student):
    """Preserve the canonical finger state before fitting new measured labels."""
    columns=gripper_observation_indices()
    canonical=canonical_gripper(torch.zeros(1,273))
    normalized=(canonical-student.mean)/(student.std+.01)
    body=student.actor.base
    local=[i for i,index in enumerate(body.proprio_indices.tolist()) if index in columns]
    with torch.no_grad():
        body.core[0].bias.add_((body.core[0].weight[:,columns]@normalized[0,columns]))
        body.estimator[0].bias.add_(body.estimator[0].weight[:,local]@normalized[0,body.proprio_indices[local]])
        if body.wheel_precision is not None:
            body.wheel_precision[0].bias.add_(body.wheel_precision[0].weight[:,columns]@normalized[0,columns])
    lock_gripper_independence(body)


def load_training(path,source,static,moving_only=True):
    metadata=json.loads(path.with_suffix('.metadata.json').read_text())
    expected='static_support_training_only_not_acceptance' if static else 'state_estimator_training_data_only_not_acceptance'
    if (metadata.get('status')!=expected or metadata.get('checkpoint_sha256')!=sha(source)
            or metadata.get('seed')==42 or metadata.get('backend') not in ['isaac','mujoco']):
        raise ValueError('Training data must match this checkpoint, engine and independent seed')
    if not static and (metadata.get('target_frame')!='root_com_linear_velocity_in_body_frame_m_s'
            or not metadata.get('stored_observations_match_actor_inputs')
            or not metadata.get('label_channels_are_not_policy_inputs')):
        raise ValueError('Velocity labels must describe the physical body COM, outside actor inputs')
    if static:
        report=json.loads(path.with_suffix('.json').read_text())
        if (metadata.get('replay_sha256')!=sha(path) or not report.get('passed')
                or report.get('acceptance_eligible') is not False
                or metadata.get('static_support_relaxation')!=.04
                or any(metadata.get(key) is not None for key in ['diagnostic_solver_type',
                    'diagnostic_solver_position_iterations','diagnostic_solver_velocity_iterations','diagnostic_physics_dt'])):
            raise ValueError('Stopping labels require successful unchanged-physics diagnostic rollouts')
    with np.load(path,allow_pickle=False) as data:
        x=data['observations'].copy();v=data['velocity_targets'].copy();env=data['environment_ids'].copy()
        y=data['targets'].copy() if static else None
    if (x.shape!=(len(x),273) or v.shape!=(len(x),3) or len(np.unique(env))<2
            or not np.isfinite(x).all() or not np.isfinite(v).all()
            or static and (y.shape!=(len(x),16) or not np.isfinite(y).all())):
        raise ValueError('Malformed deployable observations or physical supervision labels')
    keep=np.ones(len(x),dtype=bool) if static or not moving_only else np.max(np.abs(x[:,225:228]),axis=-1)>1e-6
    # Six cases share each initial-state seed. Hold out the final full seed
    # where possible; a single-seed collection holds one complete trajectory.
    last=int(env[keep].max())
    held=env>=6*(last//6) if last>=12 else env==last
    if not np.any(keep&held) or not np.any(keep&~held):raise ValueError('Every engine needs an independent held-out trajectory')
    record=dict(path=str(path.resolve()),sha256=sha(path),source_seed=metadata['seed'],
                backend=metadata['backend'],rows=int(keep.sum()),heldout_environments=np.unique(env[keep&held]).tolist())
    return x[keep],v[keep],None if y is None else y[keep],held[keep],record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--static',type=Path,action='append',required=True)
    p.add_argument('--moving',type=Path,action='append',required=True)
    p.add_argument('--body-replay',type=Path,required=True,help='Previously successful moving-arm states, without velocity labels')
    p.add_argument('--body-reference',type=Path,required=True,help='Exact collecting ancestor for replay provenance')
    p.add_argument('--arm-velocity-replay',type=Path,help='Optional real MuJoCo COM labels during arm motion; no legacy Isaac labels')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=73183)
    p.add_argument('--observer-steps',type=int,default=600);p.add_argument('--body-steps',type=int,default=2000)
    args=p.parse_args()
    if args.output.exists() or args.seed==42 or not 1<=args.observer_steps<=1000 or not 1<=args.body_steps<=2500:
        p.error('Use a new output, independent training seed, <=1000 observer and <=2500 body updates')
    torch.set_num_threads(4);torch.manual_seed(args.seed)
    source=args.checkpoint.resolve();student=deploy.CheckpointActor(source);reference=copy.deepcopy(student)
    initialize_independence(student)
    for parameter in student.parameters():parameter.requires_grad_(False)
    student.to(args.device);reference.to(args.device)
    datasets=[];records=[]
    for static,paths in [(True,args.static),(False,args.moving)]:
        engines=[]
        for path in paths:
            x,v,y,held,record=load_training(path,source,static);records.append(record);engines.append(record['backend'])
            x=torch.as_tensor(x,device=args.device);v=torch.as_tensor(v,device=args.device)
            if not static:
                with torch.inference_mode():
                    y=torch.cat([reference(canonical_gripper(chunk))[:,:16] for chunk in x.split(2048)])
            else:y=torch.as_tensor(y,device=args.device)
            held=torch.as_tensor(held,device=args.device)
            datasets.append(dict(x=x,v=v,y=y,held=held,train=torch.where(~held)[0],static=static,record=record))
        if sorted(engines)!=['isaac','mujoco']:raise ValueError('Require exactly one static/moving collection from each engine')
    from wf_rehearsal import load_fixed_body_replay
    replay,replay_record=load_fixed_body_replay(args.body_replay,args.body_reference,args.device)
    # Legacy PhysX velocities are not new observer labels. These raw states
    # protect only the inherited moving-arm motor map during body fitting.
    with torch.inference_mode():
        retained_targets=torch.cat([reference(canonical_gripper(chunk))[:,:16] for chunk in replay.split(2048)])
    arm_data=None
    if args.arm_velocity_replay:
        x,v,_,held,record=load_training(args.arm_velocity_replay,args.body_reference,False,moving_only=False)
        if record['backend']!='mujoco':raise ValueError('Legacy PhysX integration cannot supervise the corrected observer')
        ancestor=deploy.CheckpointActor(args.body_reference)
        if not torch.equal(ancestor.mean.cpu(),student.mean.cpu()) or not torch.equal(ancestor.std.cpu(),student.std.cpu()):
            raise ValueError('Arm replay must retain the same raw-observation normalization')
        held=torch.as_tensor(held,device=args.device)
        arm_data=dict(x=torch.as_tensor(x,device=args.device),v=torch.as_tensor(v,device=args.device),
            held=held,train=torch.where(~held)[0],record=record)
    output=args.output;output.mkdir(parents=True)
    history=[]
    def batch(data,n=128):
        ids=data['train'];return ids[torch.randint(len(ids),(n,),device=args.device)]
    def estimate(x):return student.actor.base.estimate((x-student.mean)/(student.std+.01))
    def report(stage,step,loss):
        rows=[]
        with torch.inference_mode():
            for data in datasets:
                h=data['held'];x=data['x'][h];pred=student(x)[:,:16];err=pred-data['y'][h]
                rows.append(dict(backend=data['record']['backend'],static=data['static'],
                    observer_rms_m_s=(estimate(x)-data['v'][h]).square().mean(0).sqrt().tolist(),
                    leg_label_error_rad=float(err[:,:12].square().mean().sqrt()*.25),
                    wheel_label_error_rad_s=float(err[:,12:].square().mean().sqrt()*12)))
            predicted=torch.cat([student(chunk)[:,:16] for chunk in replay.split(2048)])
            retained_error=predicted-retained_targets
        row=dict(stage=stage,step=step,loss=float(loss),heldout=rows)
        row['moving_arm_retention']=dict(leg_action_rms_change=float(retained_error[:,:12].square().mean().sqrt()),
            wheel_target_rms_change_rad_s=float(retained_error[:,12:].square().mean().sqrt()*12))
        if arm_data is not None:
            with torch.inference_mode():
                h=arm_data['held'];row['moving_arm_observer_rms_m_s']=(estimate(arm_data['x'][h])-arm_data['v'][h]).square().mean(0).sqrt().tolist()
        history.append(row);print(json.dumps(row),flush=True)
        (output/'fit_history.json').write_text(json.dumps(history,indent=2)+'\n')
    # Refine real state feedback first. Each engine and static/moving class has
    # the same sampling weight; commands and ground truth never enter inference.
    observer=student.actor.base.estimator
    for parameter in observer.parameters():parameter.requires_grad_(True)
    optimizer=torch.optim.Adam(observer.parameters(),lr=3e-4)
    for step in range(1,args.observer_steps+1):
        loss=0
        for data in datasets:
            ids=batch(data);error=(estimate(data['x'][ids])-data['v'][ids])/.05
            loss=loss+error.square().mean()*(4 if data['static'] else 1)
        if arm_data is not None:
            ids=batch(arm_data);loss=loss+.5*((estimate(arm_data['x'][ids])-arm_data['v'][ids])/.05).square().mean()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(observer.parameters(),1.);optimizer.step()
        if step%200==0 or step==args.observer_steps:report('observer',step,loss)
    for parameter in observer.parameters():parameter.requires_grad_(False)
    core=student.actor.base.core
    for parameter in core.parameters():parameter.requires_grad_(True)
    optimizer=torch.optim.Adam(core.parameters(),lr=1e-4)
    for step in range(1,args.body_steps+1):
        loss=0
        for data in datasets:
            ids=batch(data);error=student(data['x'][ids])[:,:16]-data['y'][ids]
            if data['static']:
                loss=loss+1000*error[:,:12].square().mean()+4000*error[:,12:].square().mean()
            else:
                loss=loss+100*error[:,:12].square().mean()+1000*error[:,12:].square().mean()
        ids=torch.randint(len(replay),(256,),device=args.device)
        retained_error=student(replay[ids])[:,:16]-retained_targets[ids]
        loss=loss+100*retained_error[:,:12].square().mean()+1000*retained_error[:,12:].square().mean()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(core.parameters(),1.);optimizer.step()
        if step%200==0 or step==args.body_steps:report('body',step,loss)
    lock_gripper_independence(student.actor.base,validate=True)
    student.cpu();reference.cpu()
    raw=torch.load(source,map_location='cpu',weights_only=True);state=raw['model_state_dict'];changed=[]
    for key,value in student.actor.state_dict().items():
        name='actor.'+key
        if not torch.equal(value,state[name]):
            if not name.startswith(('actor.base.core.','actor.base.estimator.')):
                raise RuntimeError('Unexpected change outside base and observer')
            changed.append(name)
        state[name]=value.detach().cpu()
    raw.pop('optimizer_state_dict',None);raw.update(iter=0,infos=None)
    checkpoint=output/'model_0.pt';torch.save(raw,checkpoint)
    shutil.copytree(source.parent/'params',output/'params')
    for name in ['env.pkl','agent.pkl']:(output/'params'/name).unlink(missing_ok=True)
    agent=output/'params/agent.yaml';cfg=yaml.safe_load(agent.read_text());cfg['policy']['workspace_gripper_independent']=True
    agent.write_text(yaml.safe_dump(cfg,sort_keys=False))
    metadata=dict(status='supervised_braking_feedback_candidate_requires_physics_not_approved',
        source_checkpoint=str(source),source_sha256=sha(source),checkpoint_sha256=sha(checkpoint),
        optimizer_must_reset=True,automatic_deployment=False,arm_and_normalization_unchanged=True,
        runtime_action_overrides=False,gripper_base_input_independence=True,seed=args.seed,
        observer_steps=args.observer_steps,body_steps=args.body_steps,training_sources=records,changed_tensors=changed,
        moving_arm_retention=replay_record,legacy_velocity_labels_used=False)
    metadata['arm_velocity_labels']=None if arm_data is None else arm_data['record']
    metadata['legacy_physx_velocity_labels_used']=False
    metadata.pop('legacy_velocity_labels_used')
    (output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    restored=deploy.CheckpointActor(checkpoint)
    probe=torch.randn(32,273)
    with torch.inference_mode():
        torch.testing.assert_close(restored(probe),student(probe),rtol=0,atol=0)
        torch.testing.assert_close(student(probe)[:,16:],reference(probe)[:,16:],rtol=0,atol=0)
    code=output/'code';code.mkdir()
    for path in [Path(__file__),ROOT/'scripts/rsl_rl/wf_velocity_estimator.py']:shutil.copy2(path,code/path.name)
    print(json.dumps(metadata),flush=True)


if __name__=='__main__':main()
