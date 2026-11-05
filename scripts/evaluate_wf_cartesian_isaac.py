"""Repeat the exact MuJoCo Cartesian targets in independent Isaac initial states."""
import argparse,json,sys,inspect
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--acceptance-profile',choices=['strict_v1','practical_v1'],default='strict_v1')
    p.add_argument('--reference-report',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--seeds',type=int,default=3);p.add_argument('--seed',type=int,default=56107)
    args=p.parse_args();reference=json.loads(args.reference_report.read_text())
    if reference.get('acceptance_profile','strict_v1')!=args.acceptance_profile:p.error('Matched Cartesian reports require the same acceptance profile')
    if (not reference.get('passed') or reference.get('evaluation_protocol') not in ['wf_cartesian_6dof_v1','wf_cartesian_6dof_planned_v2']
            or reference.get('checkpoint')!=str(args.checkpoint.resolve())):p.error('Require a passed MuJoCo Cartesian report for this exact checkpoint')
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device=args.device).app
    try:
        import torch,gymnasium as gym
        from rsl_rl.runners import OnPolicyRunner
        from isaaclab_tasks.utils import parse_env_cfg,load_cfg_from_registry
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        sys.path.insert(0,str(ROOT/'source/LocoMani-WFArm'));sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
        import LeggedManip_Lab.tasks,cli_args
        from wf_training import configure_play_ranges,validate_checkpoint_frame
        from wf_policy import configure_policy
        from wf_eval_history import sync_command_history
        from LeggedManip_Lab.assets.wf_arm_tbot import robot_spec as r
        from LeggedManip_Lab.assets.wf_arm_tbot.arm_kinematics import ArmKinematics,multiply
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp
        task='WF-ARM-TBOT-WBC-Play';count=13*args.seeds
        cfg=parse_env_cfg(task,device=args.device,num_envs=count);configure_play_ranges(cfg,args.checkpoint)
        validate_checkpoint_frame(cfg,args.checkpoint);cfg.seed=args.seed;cfg.episode_length_s=16.
        cfg.commands.ee_pose.class_type=mdp.TcpPoseCommand;cfg.commands.ee_pose.debug_vis=False;cfg.rewards.arm_reference=None
        for name in ['base_velocity','ee_pose','gripper_opening']:getattr(cfg.commands,name).resampling_time_range=(1e6,1e6)
        cfg.events.reset_joints.params['position_range']=(-.005,.005)
        env=RslRlVecEnvWrapper(gym.make(task,cfg=cfg),clip_actions=1.);core=env.unwrapped;device=core.device
        agent=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
        import importlib.metadata
        agent=cli_args.prepare_rsl_rl_cfg(agent,importlib.metadata.version('rsl-rl-lib'));configure_policy(agent,checkpoint=args.checkpoint)
        agent.device=args.device;runner=OnPolicyRunner(env,agent.to_dict(),log_dir=None,device=args.device)
        options={'load_optimizer':False}
        if 'map_location' in inspect.signature(runner.load).parameters:options['map_location']=args.device
        runner.load(str(args.checkpoint),**options);actor=runner.get_inference_policy(device=args.device)
        robot=core.scene['robot'];ref_ids,_=robot.find_bodies(r.ARM_BASE_BODY)
        kin=ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
        bank=json.loads(Path(cfg.commands.ee_pose.workspace_file).read_text())
        index=reference['cases'][0]['ready_goal_index']
        q=torch.tensor(bank['joint_goals'][index],device=device,dtype=torch.float32)*cfg.commands.ee_pose.workspace_fraction
        q=q.expand(count,6);duration=float(cfg.commands.ee_pose.path_duration_s)
        obs=env.get_observations();tcp=core.command_manager.get_term('ee_pose');velocity=core.command_manager.get_term('base_velocity')
        grip=core.command_manager.get_term('gripper_opening');anchor=None;origin=None;initial=None;trace=[]
        failed=torch.zeros(count,device=device,dtype=torch.bool)
        cases=reference['cases']*args.seeds
        amplitude=torch.tensor([c['requested_amplitude']*c['sign'] for c in cases],device=device)
        xyz=torch.zeros(count,3,device=device);angles=xyz.clone()
        for i,case in enumerate(cases):
            if case['axis'] in ['X','Y','Z']:xyz[i,['X','Y','Z'].index(case['axis'])]=amplitude[i]
            elif case['axis'] in ['Roll','Pitch','Yaw']:angles[i,['Roll','Pitch','Yaw'].index(case['axis'])]=amplitude[i]
        smooth=lambda x:float(np.clip(x,0,1)**2*(3-2*np.clip(x,0,1)))
        def rotation_vector(quaternion):
            quaternion=torch.where(quaternion[:,:1]<0,-quaternion,quaternion)
            length=quaternion[:,1:].norm(dim=-1,keepdim=True)
            return quaternion[:,1:]*(2*torch.atan2(length,quaternion[:,:1].clamp_min(0))/length.clamp_min(1e-12))
        with torch.inference_mode():
            for step in range(750):
                t=step*.02;current=tcp.current_pose()
                if t>=.5 and anchor is None:anchor=robot.data.body_link_pos_w[:,ref_ids[0],2]-core.scene.env_origins[:,2]
                ready=q*smooth((t-.5)/duration);goal=kin.forward(ready)
                z=robot.data.body_link_pos_w[:,ref_ids[0],2]-core.scene.env_origins[:,2]
                active=goal[:,2]+(anchor if anchor is not None else z)
                folded=z+mdp.quat_rotate(robot.data.body_link_quat_w[:,ref_ids[0]],goal[:,:3])[:,2]
                weight=(ready.abs().amax(-1)/.15).clamp(0,1);weight=weight.square()*(3-2*weight)
                goal[:,2]=folded*(1-weight)+active*weight
                if t>=8.:
                    if origin is None:origin=goal.clone();initial=current.clone()
                    s=smooth((t-8.)/2.);goal=origin.clone();goal[:,:3]+=xyz*s
                    angle=(angles*s).norm(dim=-1,keepdim=True)
                    delta=torch.cat(((angle/2).cos(),angles*s*(angle/2).sin()/angle.clamp_min(1e-12)),dim=-1)
                    goal[:,3:]=multiply(delta,origin[:,3:])
                velocity.command[:]=0.;velocity.time_left[:]=1e6
                tcp.command[:]=goal;tcp.time_left[:]=1e6;grip.command[:]=.04;grip.time_left[:]=1e6
                packet={'velocity_commands':velocity.command,'pose_commands':tcp.command,'gripper_commands':grip.command}
                if getattr(core.cfg,'wf_arm_joint_goal_observation',False):
                    core._wf_external_arm_reference=ready
                    core._wf_joint_goal_step=-1;packet['actions']=mdp.arm_joint_goal_actions(core)
                sync_command_history(obs['policy'],core.observation_manager._group_obs_term_history_buffer['policy'],packet,initialize=step==0)
                if t>=13.:
                    relative=multiply(current[:,3:],torch.cat((initial[:,3:4],-initial[:,4:]),dim=-1))
                    error=multiply(current[:,3:],torch.cat((goal[:,3:4],-goal[:,4:]),dim=-1))
                    trace.append(torch.cat((current[:,:3]-initial[:,:3],rotation_vector(relative),
                        (current[:,:3]-goal[:,:3]).norm(dim=-1,keepdim=True),rotation_vector(error).norm(dim=-1,keepdim=True)),dim=-1).cpu().numpy())
                actions=actor(obs)
                if t<.5 and not getattr(core.cfg,'wf_arm_joint_goal_observation',False):
                    actions=actions.clone();offset=cfg.actions.arm.offset;scale=cfg.actions.arm.scale
                    actions[:,16:22]=actions.new_tensor([-offset[n]/scale[n] for n in r.ARM_JOINTS])
                obs,_,_,_=env.step(actions);failed|=core.termination_manager.terminated
        measured=np.stack(trace);results=[]
        for i,case in enumerate(cases):
            mean=measured[:,i,:6].mean(0);baseline=measured[:,i//13*13,:6].mean(0)
            result={'axis':case['axis'],'sign':case['sign'],'initial_state':i//13,'requested_amplitude':case['requested_amplitude'],
                'reachable_goal':case['reachable_goal'],'failed':bool(failed[i]),'mean_response':mean.tolist(),
                'final_position_error_m':float(np.sqrt(np.mean(measured[:,i,6]**2))),
                'final_orientation_error_rad':float(np.sqrt(np.mean(measured[:,i,7]**2)))}
            if i%13:
                axis=(i%13-1)//2;result['axis_response_ratio']=float((mean[axis]-baseline[axis])/(case['sign']*case['requested_amplitude']))
            results.append(result)
        gates={'all_axes_reachable':all(r['reachable_goal'] for r in results),
            'six_axis_response':all(.5<=r['axis_response_ratio']<=1.5 for r in results if r['axis']!='hold'),
            'position_precision':all(r['final_position_error_m']<=.015 for r in results),
            'orientation_precision':all(r['final_orientation_error_rad']<=.05 for r in results),
            'stable':not any(r['failed'] for r in results)}
        planned=bool(getattr(core.cfg,'wf_arm_joint_goal_observation',False))
        report={'evaluation_protocol':'wf_cartesian_6dof_isaac_planned_v2' if planned else 'wf_cartesian_6dof_isaac_v1','checkpoint':str(args.checkpoint.resolve()),
            'reference_mujoco_report':str(args.reference_report.resolve()),'backend':'isaac','device':str(device),
            'seed':args.seed,'seeds':args.seeds,'cases':results,'gates':gates,'passed':all(gates.values()),
            'policy_only_cartesian_motion':not planned,'kinematic_joint_goal_planning':planned,'policy_driven_motor_targets':True,
            'arm_goal_solver':getattr(core.cfg,'wf_arm_goal_solver','legacy_dls_v1'),
            'initial_home_servo_hold_s':0. if planned else .5,'initial_home_goal_hold_s':.5}
        from wf_physics import evaluation_fingerprint
        report['evaluation_fingerprint']=evaluation_fingerprint(args.checkpoint,cfg.scene.robot.spawn.asset_path)
        report['physics']=dict(engine='PhysX',physics_dt_s=cfg.sim.dt,policy_dt_s=core.step_dt,
            solver=('PGS','TGS')[cfg.sim.physx.solver_type],
            position_iterations=cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count,
            velocity_iterations=cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count)
        from wf_acceptance import apply_acceptance_profile
        apply_acceptance_profile(report,args.acceptance_profile)
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True);env.close();return 0 if report['passed'] else 2
    finally:app.close()


if __name__=='__main__':raise SystemExit(main())
