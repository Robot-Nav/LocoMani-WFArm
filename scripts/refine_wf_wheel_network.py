"""Train an optional wheel-only neural correction from independent training states."""
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from refine_wf_wheel_rows import deploy, sha, metrics


def wheel_training_reference(actor,observations):
    """Return fixed motion targets and logits before any existing correction."""
    with torch.no_grad():
        reference=torch.cat([actor(x) for x in observations.split(2048)])
        previous=actor.actor.base.wheel_precision
        actor.actor.base.wheel_precision=None
        try:bare=torch.cat([actor(x) for x in observations.split(2048)])
        finally:actor.actor.base.wheel_precision=previous
    return reference,torch.atanh(bare[:,12:16].clamp(-1+1e-7,1-1e-7))


def measured_stationary_targets(reference,observations,trajectory_ids,wheel_scales,velocity_scale,window=11):
    """Fit slow load compensation from measured speed error, in motor coordinates."""
    if window<1 or window%2!=1 or velocity_scale<=0:
        raise ValueError('Expected an odd smoothing window and positive observation scale')
    scales=torch.as_tensor(wheel_scales,dtype=observations.dtype)
    if scales.shape!=(4,) or (scales==0).any():raise ValueError('Four nonzero signed wheel scales are required')
    result=reference[:,12:16].clone()
    stopped=observations[:,225:228].abs().amax(-1)<1e-6
    speed=observations[:,138:142]/velocity_scale
    kernel=torch.ones(4,1,window,dtype=speed.dtype)/window
    for trajectory in trajectory_ids.unique():
        ids=torch.where(trajectory_ids==trajectory)[0]
        sequence=speed[ids].T[None]
        smooth=F.conv1d(F.pad(sequence,(window//2,window//2),mode='replicate'),kernel,groups=4)[0].T
        chosen=stopped[ids]
        result[ids[chosen]]=(result[ids[chosen]]-smooth[chosen]/scales).clamp(-1.,1.)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--replay',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--stationary-target',choices=['zero','measured_velocity_cancellation'],default='zero')
    p.add_argument('--pose-only-correction',action='store_true',help='Exclude joint velocity and past action inputs from the new branch')
    args=p.parse_args()
    if args.output.exists():raise ValueError('Use an immutable new candidate directory')
    args.output.mkdir(parents=True)
    torch.set_num_threads(4);torch.manual_seed(49159)
    source=args.checkpoint.resolve();actor=deploy.CheckpointActor(source)
    source_hash=sha(source);allowed_hashes={source_hash}
    ancestor=source.parent/'diagnostic.json'
    if ancestor.is_file():
        prior=json.loads(ancestor.read_text())
        if prior.get('target_checkpoint_sha256')!=source_hash:
            raise ValueError('Candidate ancestry must identify the exact current checkpoint')
        allowed_hashes.add(prior['source_sha256'])
        allowed_hashes.update(prior.get('allowed_calibration_checkpoint_sha256',[]))
    data=[];groups=[];provenance=[];trajectories=[]
    for f in args.replay:
        meta=json.loads(f.with_suffix('.metadata.json').read_text())
        if meta.get('checkpoint_sha256') not in allowed_hashes or meta.get('seed')==42 or meta.get('external_observation_dim')!=273:
            raise ValueError(f'Expected independent states from this actor or its recorded ancestors: {f}')
        with np.load(f) as raw:
            x=torch.as_tensor(raw['observations'].copy(),dtype=torch.float32)
            ids=torch.as_tensor(raw['environment_ids'].copy(),dtype=torch.int64)
        if x.ndim!=2 or x.shape[1]!=273 or not torch.isfinite(x).all():raise ValueError('Invalid deployable observations')
        train=ids<int(ids.max())-5;zero=x[:,225:228].abs().amax(-1)<1e-6
        offset=sum(len(t) for t in data)
        for selected in (train&zero,train&~zero):
            indices=torch.where(selected)[0]+offset
            if not len(indices):raise ValueError('Every collection must contain static and moving training cases')
            groups.append(indices)
        data.append(x)
        trajectories.append(ids+(len(trajectories)*100000))
        provenance.append(dict(path=str(f.resolve()),sha256=sha(f),seed=meta['seed'],backend=meta['backend'],
                               collecting_checkpoint_sha256=meta['checkpoint_sha256'],
                               heldout_indices=(torch.where(~train)[0]+offset).tolist()))
    obs=torch.cat(data);zero=obs[:,225:228].abs().amax(-1)<1e-6
    trajectory_ids=torch.cat(trajectories)
    held=torch.cat([torch.tensor(m.pop('heldout_indices'),dtype=torch.long) for m in provenance])
    old,old_logits=wheel_training_reference(actor,obs)
    with torch.no_grad():normal=(obs-actor.mean)/(actor.std+.01)
    previous_head=actor.actor.base.wheel_precision
    targets=old[:,12:16].clone();targets[zero]=0.
    if args.stationary_target=='measured_velocity_cancellation':
        cfg=deploy.training_config(source);wheel=cfg['actions']['wheels'];names=wheel['joint_names']
        velocity=cfg['observations']['policy']['joint_vel']
        if velocity['params']['asset_cfg']['joint_names'][12:16]!=names:
            raise ValueError('Measured wheel velocity columns do not match action motor order')
        targets=measured_stationary_targets(old,obs,trajectory_ids,[wheel['scale'][name] for name in names],float(velocity['scale']))
    actor.actor.base.enable_wheel_precision()
    for value in actor.parameters():value.requires_grad_(False)
    head=actor.actor.base.wheel_precision
    for value in head.parameters():value.requires_grad_(True)
    if args.pose_only_correction:
        if previous_head is not None and head[0].weight[:,78:219].abs().max()>0:
            raise ValueError('Pose-only refinement must start fresh or preserve an already pose-only head')
        with torch.no_grad():head[0].weight[:,78:219]=0.
        mask=torch.ones_like(head[0].weight);mask[:,78:219]=0.
        head[0].weight.register_hook(lambda gradient:gradient*mask)
    optimizer=torch.optim.Adam(head.parameters(),lr=3e-4)
    def fit_metrics(prediction):
        m=metrics(prediction,old[held,12:16],zero[held])
        m['stationary_fit_error_rms_rad_s']=float(((prediction[zero[held]]-targets[held][zero[held]])*12).square().mean().sqrt())
        return m
    with torch.no_grad():initial=torch.tanh(old_logits[held]+head(normal[held]))
    best_metrics=fit_metrics(initial)
    best_metrics.update(step=0,selection_score=best_metrics['stationary_fit_error_rms_rad_s']+100.*best_metrics['moving_wheel_target_rms_change_rad_s'])
    history=[];best_score=best_metrics['selection_score'];best_state=copy.deepcopy(head.state_dict())
    for step in range(1,args.steps+1):
        # Equal collection/physics weight; static data never dominate the minibatch.
        selected=torch.cat([g[torch.randint(len(g),(128,))] for g in groups])
        z=zero[selected];correction=head(normal[selected]);prediction=torch.tanh(old_logits[selected]+correction)
        loss=(prediction[z]-targets[selected[z]]).square().mean()+100.*(prediction[~z]-old[selected[~z],12:16]).square().mean()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);optimizer.step()
        if step%250==0 or step==args.steps:
            with torch.no_grad():
                prediction=torch.tanh(old_logits[held]+torch.cat([head(x) for x in normal[held].split(2048)]))
                m=fit_metrics(prediction)
            score=m['stationary_fit_error_rms_rad_s']+100.*m['moving_wheel_target_rms_change_rad_s']
            m.update(step=step,loss=float(loss.detach()),selection_score=score)
            if score<best_score:best_score=score;best_state=copy.deepcopy(head.state_dict());best_metrics=m.copy()
            history.append(m);print(json.dumps(m),flush=True)
            (args.output/'progress.json').write_text(json.dumps(dict(status='offline_training_not_approved',step=step,history=history),indent=2)+'\n')
    head.load_state_dict(best_state)
    with torch.no_grad():after=torch.cat([actor(x) for x in obs.split(2048)])
    untouched=torch.cat((after[:,:12]-old[:,:12],after[:,16:]-old[:,16:]),-1)
    if untouched.abs().max()!=0:raise RuntimeError('Wheel training changed leg or arm outputs')
    checkpoint=torch.load(source,map_location='cpu',weights_only=True)
    for key,value in actor.actor.state_dict().items():
        full='actor.'+key
        if full in checkpoint['model_state_dict'] and not full.startswith('actor.base.wheel_precision.') and not torch.equal(checkpoint['model_state_dict'][full],value.detach()):
            raise RuntimeError(f'An inherited checkpoint tensor changed: {full}')
        checkpoint['model_state_dict'][full]=value.detach().cpu()
    checkpoint.update(iter=0,infos=None)
    shutil.copytree(source.parent/'params',args.output/'params')
    config=yaml.safe_load((args.output/'params/agent.yaml').read_text());config['policy']['workspace_wheel_precision']=True
    (args.output/'params/agent.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    (args.output/'params/agent.pkl').unlink(missing_ok=True);(args.output/'params/env.pkl').unlink(missing_ok=True)
    torch.save(checkpoint,args.output/'model_0.pt')
    code=args.output/'code';code.mkdir()
    for file in [Path(__file__),Path(__file__).with_name('refine_wf_wheel_rows.py'),
                 Path(__file__).parent/'rsl_rl/wf_velocity_estimator.py',
                 Path(__file__).parent/'rsl_rl/wf_policy.py']:
        shutil.copy2(file,code/file.name)
    restored=deploy.CheckpointActor(args.output/'model_0.pt')
    with torch.no_grad():
        if not torch.equal(restored(obs[:2048]),after[:2048]):raise RuntimeError('Saved actor differs from the fitted actor')
    result=dict(status='wheel_network_initialization_requires_physics_not_approved',source_checkpoint=str(source),
                source_sha256=source_hash,provenance=provenance,history=history,chosen=best_metrics,
                allowed_calibration_checkpoint_sha256=sorted(allowed_hashes),
                target_checkpoint_sha256=sha(args.output/'model_0.pt'),
                exact_inherited_tensor_preservation=previous_head is None,
                all_original_non_precision_tensors_preserved=True,exact_leg_and_arm_max_abs_change=0.,
                supervision_uses_privileged_state=False,actor_input_dim=273,runtime_motor_override=False,
                static_command_logic_in_inference=False,automatic_deployment=False,optimizer_must_reset=True)
    result.update(stationary_supervision=args.stationary_target,pose_only_correction=args.pose_only_correction,
                  supervision_uses_observed_wheel_velocity=args.stationary_target=='measured_velocity_cancellation',
                  velocity_label_smoothing_window_steps=11 if args.stationary_target!='zero' else None)
    (args.output/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result|{'history':'saved in diagnostic.json'}),flush=True)


if __name__=='__main__':main()
