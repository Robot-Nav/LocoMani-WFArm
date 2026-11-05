"""Collect learner states under random Cartesian requests for offline correction.

The checkpoint alone drives actuators. IK validates task goals and seeds later
offline labels; this is training data collection, never an acceptance result.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch,mujoco

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy
from gamepad import multiply_quaternions


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int,default=18)
    p.add_argument('--seed',type=int,default=6391);args=p.parse_args();torch.set_num_threads(1)
    rng=np.random.default_rng(args.seed);cfg=deploy.training_config(args.checkpoint);actor=deploy.CheckpointActor(args.checkpoint)
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(args.output.with_suffix('.scene.xml'))))
    dt=model.opt.timestep;decimation=deploy.policy_decimation(model);records=[]
    for episode in range(args.episodes):
        data=mujoco.MjData(model);io=deploy.RobotIO(model,'wbc',cfg);io.reset(data)
        yaw=rng.uniform(-np.pi,np.pi);data.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        data.qpos[io.qadr[:12]]+=rng.uniform(-.005,.005,12);mujoco.mj_forward(model,data)
        commands=deploy.Commands(io,data,[0.,0.,0.],None,.04,args.seed+episode)
        origin=None;old=None;target=None;segment=-1;started=False;rows=[]
        with torch.inference_mode():
            for step in range(round(20./dt)):
                t=step*dt
                if step%decimation==0:
                    mujoco.mj_forward(model,data)
                    if t>=.5 and not started:commands.ready_requested=True;started=True
                    command=commands.snapshot()
                    if t>=8.:
                        if origin is None:origin=command[3:10].copy();target=origin.copy()
                        index=int((t-8.)//3.)
                        if index!=segment:
                            segment=index;old=target.copy()
                            delta=rng.uniform(-1.,1.,6)*np.array([.03,.03,.03,.15,.15,.15])
                            for attempt in range(5):
                                target=origin.copy();target[:3]+=delta[:3]
                                angle=np.linalg.norm(delta[3:]);q=np.r_[np.cos(angle/2),delta[3:]*np.sin(angle/2)/max(angle,1e-12)]
                                target[3:]=multiply_quaternions(q,origin[3:])
                                if commands.workspace.project(data,target):break
                                delta*=.5
                            else:target=old.copy()
                        s=np.clip((t-8.-3*segment)/2.,0,1);s=s*s*(3-2*s)
                        pose=old*(1-s)+target*s;pose[3:]/=np.linalg.norm(pose[3:])
                        commands.value[3:10]=pose;commands.arm_home=False;commands.trusted_workspace_path=False
                        command=commands.snapshot()
                    obs=io.observe(data,command)
                    output=actor(torch.from_numpy(obs)[None])[0].numpy();io.apply_action(data,output,hold_arm_home=t<.5)
                    rows.append({'observations':obs.copy(),'reference_height':float(data.xpos[io.reference_id,2]),
                        'reference_vertical':data.xmat[io.reference_id].reshape(3,3)[2].copy(),
                        'reference_joints':commands.workspace.seed.copy()})
                mujoco.mj_step(model,data)
                if not np.isfinite(data.qpos).all() or data.xpos[io.base_id,2]<.2 or data.xmat[io.base_id,8]<np.cos(.9):
                    raise RuntimeError(f'Learner fell while collecting episode {episode}; do not publish incomplete data')
        records.extend(rows);print(json.dumps({'episode':episode+1,'samples':len(records)}),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**{key:np.asarray([r[key] for r in records]) for key in records[0]})
    args.output.with_suffix('.json').write_text(json.dumps({'status':'training_states_only_not_acceptance',
        'checkpoint':str(args.checkpoint.resolve()),'seed':args.seed,'episodes':args.episodes,'episode_steps':1000,
        'samples':len(records),'actuator_source':'learner policy','task':'random simultaneous XYZ and rotation increments',
        'offline_labels_required':True,'heldout_tail_samples':6000},indent=2)+'\n')


if __name__=='__main__':main()
