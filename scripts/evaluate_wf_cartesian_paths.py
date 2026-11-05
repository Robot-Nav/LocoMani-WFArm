"""Diagnostic of simultaneous six-axis requests through the deployment frontend.

This complements the independent-axis acceptance test. It does not certify
whole-body locomotion and cannot authorize deployment by itself.
"""
import argparse,json,sys
from pathlib import Path
import mujoco
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import wf_arm_tbot as deploy
from gamepad import multiply_quaternions


def quaternion_from_vector(vector):
    angle=np.linalg.norm(vector)
    return np.r_[np.cos(angle/2),vector*np.sin(angle/2)/max(angle,1.e-12)]


def quaternion_error(actual,target):
    return 2*np.arccos(np.clip(abs(np.dot(actual,target)),0.,1.))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();args.report.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    cfg=deploy.training_config(args.checkpoint);actor=deploy.CheckpointActor(args.checkpoint)
    if not cfg.get('wf_arm_joint_goal_observation',False):
        raise ValueError('This no-override diagnostic requires a planned joint-goal policy')
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(args.report.with_suffix('.scene.xml'))))
    dt=model.opt.timestep;decimation=deploy.policy_decimation(model);cases=[]
    with torch.inference_mode():
        for index,(name,velocity) in enumerate([('stand',[0.,0.,0.]),('forward',[.3,0.,0.]),('reverse',[-.3,0.,0.]),('turn',[0.,0.,.1])]):
            data=mujoco.MjData(model);io=deploy.RobotIO(model,'wbc',cfg);io.reset(data)
            commands=deploy.Commands(io,data,velocity,None,.04,11003+index)
            anchor=None;trace=[];home=[];requested=[];failed=False;max_collision_force=0.;sent=0
            for step in range(round(34./dt)):
                t=step*dt
                if step%decimation==0:
                    mujoco.mj_forward(model,data)
                    if .5<=t<.5+.02:commands.ready_requested=True
                    command=commands.snapshot()
                    if t>=8. and anchor is None:anchor=command[3:10].copy()
                    if 8.<=t<24.:
                        age=t-8.;ramp=np.clip(age,0.,1.);ramp=ramp*ramp*(3.-2.*ramp)
                        offsets=ramp*np.array([.025,.035,.03,.12,.12,.15])*np.sin(age*np.array([.91,1.07,1.23,.87,1.11,1.31]))
                        target=anchor.copy();target[:3]+=offsets[:3]
                        target[3:]=multiply_quaternions(quaternion_from_vector(offsets[3:]),anchor[3:])
                        commands.value[3:10]=target;commands.arm_home=False;sent+=1
                        command=commands.snapshot();requested.append(offsets)
                    elif t>=24.:
                        commands.arm_home=True;command=commands.snapshot()
                    output=actor(torch.from_numpy(io.observe(data,command))[None])[0].numpy()
                    io.apply_action(data,output,hold_arm_home=commands.arm_home)
                    if 10.<=t<24.:
                        actual=io.tcp_pose(data)
                        trace.append([np.linalg.norm(actual[:3]-command[3:6]),quaternion_error(actual[3:],command[6:10])])
                    if t>=31.:home.append(data.qpos[io.qadr[16:22]].copy())
                    for contact_index,c in enumerate(data.contact):
                        if any(model.body(model.geom_bodyid[g]).name.startswith('piper_') for g in [c.geom1,c.geom2]):
                            force=np.zeros(6);mujoco.mj_contactForce(model,data,contact_index,force)
                            max_collision_force=max(max_collision_force,float(np.linalg.norm(force[:3])))
                mujoco.mj_step(model,data)
                if not np.isfinite(data.qpos).all() or data.xpos[io.base_id,2]<.2 or data.xmat[io.base_id,8]<np.cos(.9):failed=True;break
            trace=np.asarray(trace);home=np.asarray(home);requested=np.asarray(requested)
            case={'case':name,'stable':not failed,'requested_frames':sent,'rejected_frames':commands.rejected_goals,
                'requested_axis_peak_to_peak':np.ptp(requested,axis=0).tolist() if len(requested) else [],
                'position_rms_m':float(np.sqrt(np.mean(trace[:,0]**2))) if len(trace) else None,
                'orientation_rms_rad':float(np.sqrt(np.mean(trace[:,1]**2))) if len(trace) else None,
                'home_max_joint_rms_rad':float(np.sqrt(np.mean(home**2,axis=0)).max()) if len(home) else None,
                'max_arm_contact_force_n':max_collision_force}
            cases.append(case);print(json.dumps(case),flush=True)
    gates={'stable':all(c['stable'] for c in cases),
        'six_axes_requested':all(len(c['requested_axis_peak_to_peak'])==6 and min(c['requested_axis_peak_to_peak'])>.02 for c in cases),
        'reachable_commands':all(c['requested_frames']>0 and c['rejected_frames']/c['requested_frames']<=.05 for c in cases),
        'position':all(c['position_rms_m'] is not None and c['position_rms_m']<=.03 for c in cases),
        'orientation':all(c['orientation_rms_rad'] is not None and c['orientation_rms_rad']<=.15 for c in cases),
        'return_home':all(c['home_max_joint_rms_rad'] is not None and c['home_max_joint_rms_rad']<=.08 for c in cases),
        'arm_collision':all(c['max_arm_contact_force_n']<=10. for c in cases)}
    result={'evaluation_protocol':'wf_cartesian_simultaneous_paths_diagnostic_v1','diagnostic_only':True,
        'checkpoint':str(args.checkpoint.resolve()),'kinematic_joint_goal_planning':bool(cfg.get('wf_arm_joint_goal_observation',False)),
        'policy_driven_motor_targets':True,'deployment_command_projection':True,'initial_home_motor_override':False,
        'cases':cases,'gates':gates,'passed':all(gates.values())}
    args.report.write_text(json.dumps(result,indent=2)+'\n');return 0 if result['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
