"""Fit local feedback labels to the deployable neural actor; never deploy the label controller."""
import argparse,copy,hashlib,json,math,os,shutil,sys,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch,yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy
import build_model as build
from wf_arm_differential import DifferentialArmLabels


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--replay',type=Path,nargs='+',required=True);p.add_argument('--steps',type=int,default=16000)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=2048)
    p.add_argument('--progress-root',type=Path,default=ROOT/'logs/wf_residual_arm');args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(29273)
    cfg=deploy.training_config(args.checkpoint);actor=deploy.CheckpointActor(args.checkpoint).to(args.device)
    if not hasattr(actor.actor,'arm_pose_indices'):raise ValueError('Initialize the feedback residual actor first')
    for parameter in actor.actor.base.parameters():parameter.requires_grad_(False)
    labels=DifferentialArmLabels(build,cfg,args.device)
    bank=Path(cfg['commands']['ee_pose']['workspace_file']).read_bytes();cfg['commands']['ee_pose']['workspace_fraction']=1.
    output=ROOT/'logs/rsl_rl/wf_arm_tbot_arm_feedback_bootstrap'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
    output.mkdir(parents=True);start=time.monotonic()
    state={'status':'running','activity':'loading_real_replays','workflow_pid':os.getpid(),'directory':str(output),
        'current_log':str((ROOT/'logs/wf_residual_arm.log').resolve()),'supervised_steps':0,
        'runtime_ik_or_teacher':False,'stages':[]}
    def progress(**fields):
        state.update(fields,updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'))
        args.progress_root.mkdir(parents=True,exist_ok=True);path=args.progress_root/'latest_status.json';tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(path)
    progress();training=[];validation=[]
    for path in args.replay:
        raw=np.load(path);width=int(raw['episode_steps']) if 'episode_steps' in raw.files else 1000
        entries=tuple(torch.tensor(raw[key],dtype=torch.float32) for key in ['observations','reference_height','reference_vertical'])
        cut=len(entries[0])-6*width
        if cut<=0:raise ValueError('Need a complete held-out initial-state group')
        valid=(entries[2][:,2]>.85)&(torch.arange(len(entries[0]))%width>=5)&torch.isfinite(entries[0]).all(-1)
        training.append(tuple(item[:cut][valid[:cut]] for item in entries));validation.append(tuple(item[cut:][valid[cut:]] for item in entries))
        print('Loaded',path,len(training[-1][0]),len(validation[-1][0]),flush=True)
    optimizer=torch.optim.Adam(actor.actor.arm.parameters(),lr=3e-4)
    def sample(replays,count,augment):
        batches=[]
        for i,replay in enumerate(replays):
            n=count//len(replays)+int(i<count%len(replays));ids=torch.randint(len(replay[0]),(n,))
            batches.append(tuple(item[ids].to(args.device) for item in replay))
        obs,height,vertical=[torch.cat([part[i] for part in batches]) for i in range(3)]
        if augment:obs=labels.augment(obs,height,vertical)
        target,velocity=labels.label(obs,height,vertical)
        return obs,target,velocity
    history=[]
    metadata={'status':'neural_feedback_pretraining_not_acceptance','source_checkpoint':str(args.checkpoint.resolve()),
        'workspace_sha256':hashlib.sha256(bank).hexdigest(),'replays':[str(p.resolve()) for p in args.replay],
        'method':'Local DLS velocity labels with gravity/damping; neural measured-joint residual and Cartesian-error histories',
        'label_reference':'https://isaac-sim.github.io/IsaacLab/main/source/how-to/run_diff_ik.html',
        'actor_observation_dim':273,'action_dim':23,'runtime_ik_or_teacher':False,'joint_velocity_cap_rad_s':.8,
        'arm_delta_bound_rad':.2,'base_network_frozen_during_pretraining':True,'requires_joint_ppo_and_full_physical_acceptance':True,
        'optimizer_must_reset':True,'history':history}
    def save(step):
        folder=output/f'step_{step:06d}';folder.mkdir();shutil.copytree(args.checkpoint.parent/'params',folder/'params')
        config=copy.deepcopy(cfg);(folder/'workspace_bank.json').write_bytes(bank)
        config['commands']['ee_pose']['workspace_file']=str(folder/'workspace_bank.json')
        (folder/'params/env.yaml').write_text(yaml.safe_dump(config,sort_keys=False));(folder/'params/env.pkl').unlink(missing_ok=True)
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        for name,value in actor.actor.state_dict().items():checkpoint['model_state_dict']['actor.'+name]=value.detach().cpu().clone()
        checkpoint['model_state_dict']['log_std'][16:23]=math.log(.005)
        checkpoint['iter']=0;checkpoint['infos']=None;target=folder/'model_0.pt';torch.save(checkpoint,target)
        (folder/'workspace_supervised.json').write_text(json.dumps(metadata|{'supervised_steps_completed':step},indent=2)+'\n')
        script=torch.jit.script(copy.deepcopy(actor).cpu());script.save(str(folder/'policy.pt'))
        (folder/'policy.pt.contract.json').write_text(json.dumps(config,indent=2)+'\n')
        for name in ['wf_arm_differential.py','pretrain_wf_residual_arm.py']:
            shutil.copy2(ROOT/'scripts'/name,folder/name)
        shutil.copy2(ROOT/'scripts/rsl_rl/wf_actor.py',folder/'wf_actor_source.py')
        (args.progress_root/'supervised_candidate.json').write_text(json.dumps({'checkpoint':str(target),'status':'not_approved'},indent=2)+'\n')
        print('Saved',target,flush=True)
    progress(activity='supervised_feedback_training')
    for step in range(1,args.steps+1):
        obs,target,velocity=sample(training,args.batch_size,True)
        predicted=actor(obs)[:,16:];error=(predicted[:,:6]-target[:,:6])*labels.scale/.2
        loss=error.square().mean()+.5*(predicted[:,6]-target[:,6]).square().mean()
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(actor.actor.arm.parameters(),5.);optimizer.step()
        if step%200==0:
            with torch.no_grad():
                x,y,_=sample(validation,4096,False);err=actor(x)[:,16:]-y
                metrics={'step':step,'loss':float(loss),'heldout_joint_target_rms_rad':float((err[:,:6]*labels.scale).square().mean().sqrt()),
                    'heldout_gripper_target_rms_m':float(err[:,6].square().mean().sqrt()*.05),'elapsed_s':time.monotonic()-start}
            history.append(metrics);print(json.dumps(metrics),flush=True);progress(supervised_steps=step,metrics=metrics)
        if step%max(1,args.steps//4)==0:save(step)
    progress(status='checkpoint_ready',activity='awaiting_physical_checks',supervised_steps=args.steps)
    (output/'supervised_training.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':main()
