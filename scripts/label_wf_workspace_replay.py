"""Label candidate Isaac states offline; IK/teacher never controls this rollout."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import build_model as build
import wf_arm_tbot as deploy
from wf_arm_supervision import ArmGravity


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--max-position-residual',type=float,default=.005)
    parser.add_argument('--max-orientation-residual',type=float,default=.03)
    args=parser.parse_args()
    if not 0<args.max_position_residual<.03 or not 0<args.max_orientation_residual<.15:
        parser.error('Label tolerances must remain stricter than physical workspace acceptance')
    torch.set_num_threads(4)
    raw=np.load(args.replay);arrays={key:torch.tensor(raw[key],device=args.device,dtype=torch.float32) for key in raw.files}
    print(json.dumps({'activity':'labelling','samples':len(arrays['observations']),'device':args.device}),flush=True)
    source=Path(json.loads((ROOT/'logs/wf_training_sequence/approved_wbc.json').read_text())['checkpoint'])
    base=deploy.CheckpointActor(source).to(args.device)
    r=build.robot;kin=build.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
    gravity=ArmGravity(build);limits=torch.tensor(kin.limits,device=args.device)
    offset=limits.mean(-1);scale=(limits[:,1]-limits[:,0])/2
    operating=torch.deg2rad(torch.tensor(json.loads((ROOT/'wf-arm-tbot/config/piper_x_operating_limits.json').read_text())['joint_limits_deg'],device=args.device,dtype=torch.float32))
    operating[:,0]=torch.maximum(operating[:,0],limits[:,0]);operating[:,1]=torch.minimum(operating[:,1],limits[:,1])
    columns=[]
    for start,width,indices in [(18,20,range(12,18)),(78,24,range(16,22)),(150,23,range(16,22)),(228,7,range(7)),(252,7,range(7))]:
        columns += [start+frame*width+i for frame in range(3) for i in indices]
    actions=[];joints=[];residuals=[]
    with torch.no_grad():
        for start in range(0,len(arrays['observations']),2048):
            obs=arrays['observations'][start:start+2048];height=arrays['reference_height'][start:start+2048]
            vertical=arrays['reference_vertical'][start:start+2048];seed=arrays['reference_joints'][start:start+2048]
            target=obs[:,242:249].clone()
            target[:,2]=(target[:,2]-height-(target[:,:2]*vertical[:,:2]).sum(-1))/vertical[:,2].clamp_min(.5)
            current=obs[:,70:76]
            home=seed.abs().amax(-1)<1e-6
            initial=torch.where(home[:,None],seed,current)
            q,position,orientation=kin.inverse(target,initial,iterations=32,limits=operating)
            fallback=(position>.005)|(orientation>.03)
            if fallback.any():
                alt,pe,oe=kin.inverse(target[fallback],seed[fallback],iterations=32,limits=operating)
                q[fallback]=alt;position[fallback]=pe;orientation[fallback]=oe
            torque,grip=gravity.torque(q,vertical,obs[:,251],include_opening=True)
            canonical=obs.clone();canonical[:,columns]=base.mean[:,columns]
            label=base(canonical)
            previous=obs[:,235:242].clone()
            previous[:,2]=(previous[:,2]-height-(previous[:,:2]*vertical[:,:2]).sum(-1))/vertical[:,2].clamp_min(.5)
            previous_q,_,_=kin.inverse(previous,q,limits=operating)
            desired_velocity=((q-previous_q)/.02).clamp(-.8,.8)
            servo=q+(torque+5.*desired_velocity)/80
            servo=servo.maximum(operating[:,0]).minimum(operating[:,1])
            label[:,16:22]=((servo-offset)/scale).clamp(-1,1)
            label[:,22]=(obs[:,251]+2*grip/200).clamp(0,.1)/.05-1
            actions.append(label.cpu().numpy());joints.append(q.cpu().numpy())
            residuals.append(torch.stack((position,orientation),dim=-1).cpu().numpy())
            if start%32768==0:print(json.dumps({'labelled_samples':min(start+2048,len(arrays['observations']))}),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result={key:raw[key] for key in ['observations','reference_height','reference_vertical']}
    result.update(actions=np.concatenate(actions),joint_reference=np.concatenate(joints),ik_residuals=np.concatenate(residuals))
    for key in ['episode_steps','environments']:
        if key in raw.files:result[key]=raw[key]
    residuals=result['ik_residuals']
    episode_steps=int(raw['episode_steps']) if 'episode_steps' in raw.files else 1000
    result['valid_labels']=(residuals[:,0]<=args.max_position_residual)&(residuals[:,1]<=args.max_orientation_residual)&(np.arange(len(residuals))%episode_steps>=5)
    np.savez_compressed(args.output,**result)
    metadata={'status':'offline_training_labels_not_acceptance','state_replay':str(args.replay.resolve()),
        'base_checkpoint':str(source),'samples':len(result['actions']),
        'max_position_residual_m':float(result['ik_residuals'][:,0].max()),
        'max_orientation_residual_rad':float(result['ik_residuals'][:,1].max()),
        'valid_training_samples':int(result['valid_labels'].sum()),
        'label_tolerances':{'position_m':args.max_position_residual,'orientation_rad':args.max_orientation_residual},
        'excluded_samples':'Stale reset commands and IK residuals outside the recorded label tolerances; retain complete case ordering for validation splits',
        'runtime_teacher':False,'method':'Observed-joint seeded bounded IK with Piper-X operating limits, gravity and damping; reference seed only for home or failed local solves',
        'hidden_reference_branch_is_not_required':True}
    args.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata),flush=True)


if __name__=='__main__':main()
