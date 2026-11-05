"""Fit a deployable proprioceptive observer while preserving every motor mean."""
import argparse,copy,hashlib,json,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
import wf_arm_tbot as deploy
from wf_velocity_estimator import VelocityBody


def main():
    p=argparse.ArgumentParser();p.add_argument('--collection',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=5000);p.add_argument('--device',default='cuda:0')
    p.add_argument('--feature-scale',type=float,default=1.);args=p.parse_args()
    if not 0.<args.feature_scale<=100.:raise ValueError('Velocity feature scale must be in (0,100]')
    if args.output.exists():raise ValueError('Use an immutable new candidate directory')
    state=json.loads((args.collection/'status.json').read_text())
    if state['status']!='data_ready':raise ValueError('Complete the bounded two-engine collection first')
    torch.manual_seed(8173);torch.set_num_threads(4)
    training=[];validation=[];external=[];provenance=[];validation_sets=[]
    for name,item in state['datasets'].items():
        raw=np.load(item['path']);x=torch.from_numpy(raw['observations'].astype(np.float32));y=torch.from_numpy(raw['velocity_targets'].astype(np.float32));ids=raw['environment_ids']
        metadata=json.loads(Path(item['path']).with_suffix('.metadata.json').read_text());provenance.append(metadata|{'split':item['split']})
        if item['split'].startswith('validation'):
            external.append((x,y));validation_sets.append((name,x,y));continue
        held=ids>=max(ids)-5
        training.append((x[~held],y[~held]));validation.append((x[held],y[held]))
        validation_sets.append((name+'_heldout_environments',x[held],y[held]))
    if not training or not external:raise ValueError('Both training and independent validation datasets are required')
    train=tuple(torch.cat([row[i] for row in training]) for i in range(2));valid=tuple(torch.cat([row[i] for row in validation+external]) for i in range(2))
    reference=deploy.CheckpointActor(args.checkpoint).to(args.device).eval();candidate=copy.deepcopy(reference)
    if hasattr(candidate.actor.base,'estimate'):raise ValueError('Initialization must be an unchanged legacy actor')
    candidate.actor.base=VelocityBody(candidate.actor.base).to(args.device)
    candidate.actor.base.velocity_feature_scale=args.feature_scale
    with torch.no_grad():
        candidate.actor.base.command_scale.copy_(candidate.std[0,225:227]+.01)
        candidate.actor.base.command_bias.copy_(candidate.mean[0,225:227])
    for parameter in candidate.parameters():parameter.requires_grad_(False)
    for parameter in candidate.actor.base.estimator.parameters():parameter.requires_grad_(True)
    optimizer=torch.optim.Adam(candidate.actor.base.estimator.parameters(),lr=3e-4)
    noise=torch.zeros(273,device=args.device);noise[:9]=.025;noise[9:18]=.02;noise[18:78]=.01;noise[78:150]=.025
    scales=torch.tensor([1.,.1,.2],device=args.device);history=[];start=time.monotonic()
    def estimate(x):return candidate.actor.base.estimate((x-candidate.mean)/(candidate.std+.01))
    for step in range(1,args.steps+1):
        ids=torch.randint(len(train[0]),(2048,));x,y=[value[ids].to(args.device) for value in train]
        # Include clean and corrupted states; labels remain simulator truth.
        x=x+(2*torch.rand_like(x)-1)*noise*(torch.rand(len(x),1,device=args.device)<.5)
        loss=((estimate(x)-y)/scales).square().mean();optimizer.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.actor.base.estimator.parameters(),1.);optimizer.step()
        if step%250==0 or step==args.steps:
            with torch.no_grad():
                ids=torch.randint(len(valid[0]),(min(8192,len(valid[0])),));vx,vy=[value[ids].to(args.device) for value in valid]
                error=estimate(vx)-vy
                stopped=(vx[:,226].abs()>.05)&(vy[:,1].abs()<.03)
                noisy_error=estimate(vx+(2*torch.rand_like(vx)-1)*noise)-vy
                row={'step':step,'loss':float(loss),'heldout_clean_rms_m_s':error.square().mean(0).sqrt().tolist(),
                    'heldout_noisy_rms_m_s':noisy_error.square().mean(0).sqrt().tolist(),
                    'stalled_lateral_samples':int(stopped.sum()),
                    'stalled_lateral_estimate_abs_mean_m_s':float(estimate(vx)[stopped,1].abs().mean()) if stopped.any() else None}
                history.append(row);print(json.dumps(row),flush=True)
    with torch.no_grad():
        sample=valid[0][:1024].to(args.device);max_change=float((candidate(sample)-reference(sample)).abs().max())
        validation_by_dataset={}
        for name,x,y in validation_sets:
            prediction=torch.cat([estimate(chunk.to(args.device)).cpu() for chunk in x.split(4096)])
            error=prediction-y
            rest=x[:,225:228].abs().amax(-1)<1e-6
            lateral=x[:,226].abs()>.05
            stalled=lateral&(y[:,1].abs()<.03)
            validation_by_dataset[name]={
                'samples':len(x),'rms_m_s':error.square().mean(0).sqrt().tolist(),
                'bias_m_s':error.mean(0).tolist(),
                'stationary_samples':int(rest.sum()),
                'stationary_estimated_xy_rms_m_s':prediction[rest,:2].square().mean(0).sqrt().tolist() if rest.any() else None,
                'lateral_samples':int(lateral.sum()),
                'lateral_y_rms_m_s':float(error[lateral,1].square().mean().sqrt()) if lateral.any() else None,
                'stalled_lateral_samples':int(stalled.sum()),
                'stalled_lateral_y_rms_m_s':float(error[stalled,1].square().mean().sqrt()) if stalled.any() else None,
            }
    if max_change>1e-5:raise RuntimeError(f'Observer pretraining changed inherited actions: {max_change}')
    args.output.mkdir(parents=True);shutil.copytree(args.checkpoint.parent/'params',args.output/'params')
    agent=yaml.safe_load((args.output/'params/agent.yaml').read_text());agent['policy']['workspace_body_velocity']=True
    agent['policy']['workspace_velocity_feature_scale']=args.feature_scale
    (args.output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False));(args.output/'params/env.pkl').unlink(missing_ok=True)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True);model=checkpoint['model_state_dict']
    for key in list(model):
        if key.startswith('actor.'):del model[key]
    model.update({'actor.'+key:value.detach().cpu() for key,value in candidate.actor.state_dict().items()})
    checkpoint['iter']=0;checkpoint['infos']=None;torch.save(checkpoint,args.output/'model_0.pt')
    report={'status':'velocity_observer_initialization_only_not_approved','source_checkpoint':str(args.checkpoint.resolve()),
        'source_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'workspace_sha256':hashlib.sha256((ROOT/'data/wf_arm_workspace_piper_x_v2.json').read_bytes()).hexdigest(),
        'external_observation_dim':273,'action_dim':23,'simulator_truth_used_as_labels_only':True,
        'velocity_commands_excluded_from_observer':True,'optimizer_must_reset':True,
        'velocity_feature_scale':args.feature_scale,
        'mean_action_preservation_max_abs':max_change,'requires_joint_ppo_and_all_physical_gates':True,
        'steps':args.steps,'elapsed_s':time.monotonic()-start,'datasets':provenance,'history':history,
        'validation_by_dataset':validation_by_dataset}
    (args.output/'workspace_supervised.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'candidate':str(args.output),'mean_change':max_change}),flush=True)


if __name__=='__main__':main()
