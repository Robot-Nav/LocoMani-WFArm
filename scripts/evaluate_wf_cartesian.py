"""Measure learned Cartesian responses in +/-X,Y,Z,Roll,Pitch,Yaw."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
import mujoco

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy
from gamepad import multiply_quaternions


def rotation_vector(q):
    q=q/np.linalg.norm(q)
    if q[0]<0:q=-q
    length=np.linalg.norm(q[1:]);return q[1:]*(2*np.arctan2(length,q[0])/max(length,1e-12))


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--acceptance-profile',choices=['strict_v1','practical_v1'],default='strict_v1')
    args=p.parse_args();torch.set_num_threads(1)
    cfg=deploy.training_config(args.checkpoint);actor=deploy.CheckpointActor(args.checkpoint)
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(args.report.with_suffix('.scene.xml'))));dt=model.opt.timestep;decimation=deploy.policy_decimation(model)
    results=[]
    for axis,sign in [(-1,0.)]+[(axis,sign) for axis in range(6) for sign in [-1.,1.]]:
        data=mujoco.MjData(model);io=deploy.RobotIO(model,'wbc',cfg);io.reset(data)
        commands=deploy.Commands(io,data,[0.,0.,0.],None,.04,8123)
        started=False;goal=None;initial=None;accepted=True;amplitude=0.;trace=[];failed=False
        with torch.inference_mode():
            for step in range(round(15./dt)):
                t=step*dt
                if step%decimation==0:
                    mujoco.mj_forward(model,data)
                    if t>=.5 and not started:commands.ready_requested=True;started=True
                    command=commands.snapshot()
                    if t>=8. and goal is None:
                        goal=command[3:10].copy();initial=io.tcp_pose(data).copy()
                        amplitude=0. if axis<0 else (.02 if axis<3 else .1)
                        if axis>=0:
                            for attempt in range(4):
                                requested=goal.copy()
                                if axis<3:requested[axis]+=sign*amplitude
                                else:
                                    angle=sign*amplitude;delta=np.r_[np.cos(angle/2),np.eye(3)[axis-3]*np.sin(angle/2)]
                                    requested[3:]=multiply_quaternions(delta,goal[3:])
                                if commands.workspace.project(data,requested):break
                                amplitude*=.5
                            else:accepted=False
                    if goal is not None:
                        progress=np.clip((t-8.)/2.,0,1);progress=progress*progress*(3.-2.*progress)
                        requested=goal.copy()
                        if axis>=0 and accepted:
                            if axis<3:requested[axis]+=sign*amplitude*progress
                            else:
                                angle=sign*amplitude*progress;delta=np.r_[np.cos(angle/2),np.eye(3)[axis-3]*np.sin(angle/2)]
                                requested[3:]=multiply_quaternions(delta,goal[3:])
                        commands.value[3:10]=requested;commands.arm_home=False
                        command=commands.snapshot()
                    output=actor(torch.from_numpy(io.observe(data,command))[None])[0].numpy()
                    io.apply_action(data,output,hold_arm_home=commands.arm_home)
                    if t>=13.:
                        actual=io.tcp_pose(data)
                        relative=multiply_quaternions(actual[3:],initial[3:]*[1,-1,-1,-1])
                        error=multiply_quaternions(actual[3:],command[6:10]*[1,-1,-1,-1])
                        trace.append(np.r_[actual[:3]-initial[:3],rotation_vector(relative),
                            np.linalg.norm(actual[:3]-command[3:6]),np.linalg.norm(rotation_vector(error))])
                mujoco.mj_step(model,data)
                if not np.isfinite(data.qpos).all() or data.xpos[io.base_id,2]<.2 or data.xmat[io.base_id,8]<np.cos(.9):failed=True;break
        measured=np.asarray(trace)
        result={'axis':'hold' if axis<0 else ['X','Y','Z','Roll','Pitch','Yaw'][axis],'sign':sign,
            'requested_amplitude':amplitude,'reachable_goal':accepted,'failed':failed,
            'mean_response':measured[:,:6].mean(0).tolist() if len(measured) else None,
            'final_position_error_m':float(np.sqrt(np.mean(measured[:,6]**2))) if len(measured) else None,
            'final_orientation_error_rad':float(np.sqrt(np.mean(measured[:,7]**2))) if len(measured) else None,
            'goal_rejections':commands.rejected_goals,'ready_goal_index':commands.workspace.ready_index}
        results.append(result);print(result,flush=True)
    baseline=np.asarray(results[0]['mean_response']) if results[0]['mean_response'] is not None else np.zeros(6)
    for i,result in enumerate(results[1:]):
        axis=i//2
        result['axis_response_ratio']=float((np.asarray(result['mean_response'])[axis]-baseline[axis])/(result['sign']*result['requested_amplitude'])) if result['mean_response'] is not None else 0.
    gates={'all_axes_reachable':all(r['reachable_goal'] for r in results),
        'six_axis_response':all(.5<=r['axis_response_ratio']<=1.5 for r in results[1:]),
        'position_precision':all(r['final_position_error_m'] is not None and r['final_position_error_m']<=.015 for r in results),
        'orientation_precision':all(r['final_orientation_error_rad'] is not None and r['final_orientation_error_rad']<=.05 for r in results),
        'stable':not any(r['failed'] for r in results)}
    planned=bool(cfg.get('wf_arm_joint_goal_observation',False))
    report={'evaluation_protocol':'wf_cartesian_6dof_planned_v2' if planned else 'wf_cartesian_6dof_v1','checkpoint':str(args.checkpoint.resolve()),
        'policy_only_cartesian_motion':not planned,'kinematic_joint_goal_planning':planned,'policy_driven_motor_targets':True,
        'arm_goal_solver':cfg.get('wf_arm_goal_solver','legacy_dls_v1'),
        'initial_home_servo_hold_s':0. if planned else .5,'initial_home_goal_hold_s':.5,
        'cases':results,'gates':gates,'passed':all(gates.values())}
    from wf_physics import evaluation_fingerprint
    report['evaluation_fingerprint']=evaluation_fingerprint(args.checkpoint,cfg['scene']['robot']['spawn'].get('asset_path'))
    report['physics']=dict(engine='MuJoCo',physics_dt_s=float(model.opt.timestep),policy_dt_s=.02)
    from wf_acceptance import apply_acceptance_profile
    apply_acceptance_profile(report,args.acceptance_profile)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
