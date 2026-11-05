"""Offline zero-command correction with moving-policy retention; no runtime override."""
import argparse,copy,json,shutil,sys,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--device',default='cuda:0');args=p.parse_args()
    if args.output.exists():raise ValueError('Use a new immutable candidate directory')
    torch.set_num_threads(4);torch.manual_seed(17231)
    raw=np.load(args.replay);obs=torch.as_tensor(raw['observations'],device=args.device)
    if obs.shape[1]!=273:raise ValueError('Only deployable 273-input student actors are supported')
    cut=len(obs)-6*int(raw['episode_steps'] if 'episode_steps' in raw.files else 1000)
    if cut<=0:raise ValueError('Replay must contain a held-out six-case group')
    stopped=obs[:,225:228].abs().amax(-1)<1e-6
    train_ids=torch.arange(cut,device=args.device)
    zero=train_ids[stopped[:cut]];moving=train_ids[~stopped[:cut]]
    if not len(zero) or not len(moving):raise ValueError('Both stopped and moving training samples are required')
    student=deploy.CheckpointActor(args.checkpoint).to(args.device)
    reference=copy.deepcopy(student).eval()
    for parameter in reference.parameters():parameter.requires_grad_(False)
    for parameter in student.parameters():parameter.requires_grad_(False)
    for parameter in student.actor.base.parameters():parameter.requires_grad_(True)
    optimizer=torch.optim.Adam(student.actor.base.parameters(),lr=3e-5)
    history=[];start=time.monotonic()
    for step in range(1,args.steps+1):
        ids=torch.cat((zero[torch.randint(len(zero),(1024,),device=args.device)],
                       moving[torch.randint(len(moving),(1024,),device=args.device)]))
        x=obs[ids]
        with torch.no_grad():target=reference(x)[:,:16]
        target[:1024,12:16]=0.
        prediction=student(x)[:,:16];error=prediction-target
        loss=error[:,:12].square().mean()+error[1024:,12:16].square().mean()*10+error[:1024,12:16].square().mean()*20
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(student.actor.base.parameters(),1.);optimizer.step()
        if step%200==0 or step==args.steps:
            with torch.no_grad():
                validation=obs[cut:];pred=student(validation);old=reference(validation)
                z=stopped[cut:]
                metrics={'step':step,'loss':float(loss),'heldout_zero_wheel_target_rms_rad_s':float((pred[z,12:16]*12).square().mean().sqrt()),
                    'heldout_moving_wheel_action_rms_change':float((pred[~z,12:16]-old[~z,12:16]).square().mean().sqrt()),
                    'heldout_leg_action_rms_change':float((pred[:,:12]-old[:,:12]).square().mean().sqrt()),
                    'heldout_arm_action_max_change':float((pred[:,16:]-old[:,16:]).abs().max())}
            history.append(metrics);print(json.dumps(metrics),flush=True)
    args.output.mkdir(parents=True);shutil.copytree(args.checkpoint.parent/'params',args.output/'params')
    cfg=deploy.training_config(args.checkpoint);bank=Path(cfg['commands']['ee_pose']['workspace_file']).read_bytes()
    (args.output/'workspace_bank.json').write_bytes(bank);cfg['commands']['ee_pose']['workspace_file']=str((args.output/'workspace_bank.json').resolve())
    (args.output/'params/env.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));(args.output/'params/env.pkl').unlink(missing_ok=True)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    for key,value in student.actor.state_dict().items():checkpoint['model_state_dict']['actor.'+key]=value.detach().cpu()
    checkpoint['iter']=0;checkpoint['infos']=None
    torch.save(checkpoint,args.output/'model_0.pt')
    metadata=json.loads((args.checkpoint.parent/'workspace_supervised.json').read_text())
    metadata.update(status='offline_stationary_initialization_only_not_approved',optimizer_must_reset=True,
        stationary_refinement={'source':str(args.checkpoint.resolve()),'replay':str(args.replay.resolve()),
            'history':history,'steps':args.steps,'elapsed_s':time.monotonic()-start,'runtime_action_override':False,
            'arm_network_changed':False,'finished_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()})
    (args.output/'workspace_supervised.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(args.output/'model_0.pt',flush=True)


if __name__=='__main__':main()
