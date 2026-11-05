"""Evaluate physical policy quality independently of training reward totals."""

import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mujoco/deploy/deploy_mujoco/wf_arm_tbot"))
from wf_quality import QualityReport, SUPPORT_FORCE_WINDOW_S, case_commands


def rollout_commands(args, time_s):
    if getattr(args,'static_reference_probe',False):
        import numpy as np
        n=6*args.seeds
        return np.zeros((n,3)),np.zeros((n,3)),np.full(n,.04)
    if getattr(args,'lateral_speed',0.):
        from wf_locomotion import commands
        return commands(args,time_s)
    if getattr(args,'stationary_audit',False):
        from wf_standstill import commands
        return commands(args,time_s)
    yaw = -args.yaw if getattr(args, "mirror_yaw", False) else args.yaw
    return case_commands(args.speed, yaw, args.mode, time_s, args.seeds)


def rollout_pose(args,time_s):
    import numpy as np
    if getattr(args,'stationary_audit',False):
        from wf_standstill import references
        return references(args,time_s)
    if getattr(args,'folded_workspace',False):
        from wf_workspace import references
        _,pose=references(args,time_s)
        return pose
    import wf_arm_tbot as deploy
    _,position,_=rollout_commands(args,time_s)
    return np.c_[position,np.tile(deploy.robot.DEFAULT_TCP_QUAT,(len(position),1))]


def save_result(args, result):
    import yaml
    agent_path=args.checkpoint.parent/'params/agent.yaml'
    planned=agent_path.exists() and yaml.safe_load(agent_path.read_text()).get('policy',{}).get('workspace_arm_joint_goal',False)
    result['kinematic_joint_goal_planning']=bool(planned)
    from wf_workspace import ConfigLoader
    saved_config=yaml.load((args.checkpoint.parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
    from wf_physics import evaluation_fingerprint
    result['evaluation_fingerprint']=evaluation_fingerprint(args.checkpoint,saved_config['scene']['robot']['spawn'].get('asset_path'))
    result['isaac_physics_profile']=saved_config.get('wf_isaac_physics_profile')
    result['arm_goal_solver']=saved_config.get('wf_arm_goal_solver','legacy_dls_v1')
    result['base_velocity_reference']='root_com_in_body_frame'
    if getattr(args,'diagnostic_sensor_noise_scale',0.):
        result.update(diagnostic_only=True,
            diagnostic_sensor_noise_scale=args.diagnostic_sensor_noise_scale,
            diagnostic_sensor_noise_history='three_consistent_frames',
            diagnostic_sensor_noise_channels=['gyro','gravity','joint_position','joint_velocity'])
    result.update(backend=args.backend, checkpoint=str(args.checkpoint.resolve()), mode=args.mode,
                  speed_limit_m_s=args.speed, yaw_limit_rad_s=args.yaw, seed=args.seed, seeds=args.seeds,
                  yaw_direction=-1 if getattr(args, "mirror_yaw", False) else 1,
                  lateral_speed_m_s=getattr(args,'lateral_speed',0.),free_contacts=getattr(args,'free_contacts',False),
                  mild_terrain=getattr(args,'mild_terrain',False),
                  deterministic_inference_yaw_assistance=0.)
    terrain=getattr(args,'terrain_export',None) if args.backend=='isaac' else getattr(args,'terrain_heightfield',None)
    if terrain and terrain.is_file():
        import hashlib
        result.update(evaluation_protocol='wf_quality_v9_shared_mild_terrain',
            terrain_heightfield=str(terrain.resolve()),terrain_sha256=hashlib.sha256(terrain.read_bytes()).hexdigest(),
            rough_sim2sim_validated=False)
    if getattr(args,'workspace_coverage',False):
        result.update(evaluation_protocol='workspace_coverage_training_collection_only',diagnostic_only=True,
            coverage_goal_count=len({tuple(row) for row in args._workspace_goals.cpu().tolist()}) if hasattr(args,'_workspace_goals') else None)
    if getattr(args,'privileged_teacher',False):
        result.update(evaluation_protocol='privileged_whole_body_teacher_diagnostic_only',diagnostic_only=True,
            deployment_requires_student_distillation=True)
        if args.backend=='mujoco':result['privileged_contact_window_s']=.005
    if getattr(args,'diagnostic_restart_push',False):
        result.update(diagnostic_only=True,evaluation_protocol='wf_diagnostic_restart_push_v1',
            diagnostic_external_body_push_m_s=[0.,.1,0.],diagnostic_push_time_s=14.)
    if getattr(args,'diagnostic_leg_reset_range',0.):
        result.update(diagnostic_only=True,evaluation_protocol='wf_diagnostic_leg_restart_v1',
            diagnostic_leg_reset_range_rad=args.diagnostic_leg_reset_range,
            diagnostic_arm_reset_unchanged=True)
    if getattr(args,'collect_velocity_replay',None):
        result.update(diagnostic_only=True,evaluation_protocol='wf_velocity_estimator_collection_v1')
    if getattr(args,'base_home_only',False):
        result.update(diagnostic_only=True,evaluation_protocol='wf_base_home_only_v1',
            base_home_only=True,arm_motor_override=False,physical_arm_constrained=False,
            full_workspace_validated=False)
    if getattr(args,'collect_static_support',None):
        from wf_static_training import save_support_training
        result.update(diagnostic_only=True,evaluation_protocol='wf_static_support_training_collection_v1',
            static_support_training_data=save_support_training(args),acceptance_eligible=False)
    if (getattr(args,'diagnostic_isaac_velocity_iterations',None) is not None
            or getattr(args,'diagnostic_isaac_position_iterations',None) is not None
            or getattr(args,'diagnostic_isaac_solver_type',None) is not None
            or getattr(args,'diagnostic_isaac_physics_dt',None) is not None):
        result.update(diagnostic_only=True,acceptance_eligible=False,
            evaluation_protocol='wf_isaac_solver_diagnostic_v1',
            diagnostic_isaac_velocity_iterations=args.diagnostic_isaac_velocity_iterations,
            diagnostic_isaac_position_iterations=args.diagnostic_isaac_position_iterations,
            diagnostic_isaac_solver_type=args.diagnostic_isaac_solver_type,
            diagnostic_isaac_physics_dt=args.diagnostic_isaac_physics_dt,
            static_reference_probe=getattr(args,'static_reference_probe',False))
    from wf_acceptance import apply_acceptance_profile
    apply_acceptance_profile(result,getattr(args,'acceptance_profile','strict_v1'))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def evaluate_mujoco(args):
    import mujoco
    import numpy as np
    import torch
    import wf_arm_tbot as deploy
    from wf_teacher_observation import mujoco_base_velocity_b

    torch.set_num_threads(1)
    saved = deploy.training_config(args.checkpoint)
    if saved["commands"]["ee_pose"]["world_height"] != (args.mode == "wbc"):
        raise ValueError("Checkpoint and evaluation TCP frames differ")
    scene=args.report.with_suffix('.scene.xml')
    model = mujoco.MjModel.from_xml_path(str(deploy.build_model(scene,getattr(args,'terrain_heightfield',None))))
    physics_dt = float(model.opt.timestep)
    control_steps = deploy.policy_decimation(model)
    privileged=bool(getattr(args,'privileged_teacher',False))
    actor = deploy.CheckpointActor(args.checkpoint,allow_privileged=privileged)
    if privileged:
        from wf_teacher_observation import teacher_observation,mujoco_wheel_forces
    ground = model.geom("ground").id
    wheel_bodies = [model.body(name).id for name in deploy.robot.WHEEL_BODIES]
    tire_geoms = [model.geom(name + "_collision_0").id for name in deploy.robot.WHEEL_BODIES]

    def step_normal_force(data):
        force_z = np.zeros(4)
        for ci in range(data.ncon):
            contact = data.contact[ci]
            if ground not in (contact.geom1, contact.geom2):
                continue
            other = contact.geom2 if contact.geom1 == ground else contact.geom1
            body = int(model.geom_bodyid[other])
            if body in wheel_bodies:
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, ci, force)
                force_z[wheel_bodies.index(body)] += force[0]
        return force_z

    force_samples = round(SUPPORT_FORCE_WINDOW_S / model.opt.timestep)
    if abs(force_samples * physics_dt - SUPPORT_FORCE_WINDOW_S) > 1e-9:
        raise ValueError("MuJoCo force samples must cover exactly one 20ms control cycle")
    records = []
    velocity_replay=[]
    terminations = 0
    nominal={name:getattr(model,name).copy() for name in ('body_mass','body_inertia','geom_friction','actuator_gainprm','actuator_biasprm')}
    for case in range(6 * args.seeds):
        rng = np.random.default_rng(args.seed + case // 6)
        if getattr(args,'robustness',False):
            for name,value in nominal.items():getattr(model,name)[:]=value
            base=model.body(deploy.robot.BASE_BODY).id
            added=rng.uniform(-.5,1.);ratio=(nominal['body_mass'][base]+added)/nominal['body_mass'][base]
            model.body_mass[base]*=ratio;model.body_inertia[base]*=ratio
            model.geom_friction[tire_geoms,0]=rng.uniform(.7,1.2,4)
            gains=rng.uniform(.9,1.1,(model.nu,2))
            model.actuator_gainprm[:,0]*=gains[:,0]
            model.actuator_biasprm[:,1]*=gains[:,0];model.actuator_biasprm[:,2]*=gains[:,1]
            # Velocity actuators encode damping in both gain and bias.
            for name in deploy.robot.WHEEL_JOINTS:
                index=model.actuator(name).id
                model.actuator_gainprm[index,0]=nominal['actuator_gainprm'][index,0]*gains[index,1]
            mujoco.mj_setConst(model,mujoco.MjData(model))
        data = mujoco.MjData(model)
        io = deploy.RobotIO(model, args.mode, saved)
        io.reset(data)
        if getattr(args,'folded_workspace',False):
            args._initial_arm_max=max(getattr(args,'_initial_arm_max',0.),float(np.abs(data.qpos[io.qadr[16:22]]).max()))
        leg_range=getattr(args,'diagnostic_leg_reset_range',0.) or .005
        data.qpos[io.qadr[:12]] += rng.uniform(-leg_range,leg_range,12)
        yaw = rng.uniform(-np.pi, np.pi)
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(model, data)
        previous_target = np.zeros(4)
        samples = []
        sensor_noise=None
        if getattr(args,'diagnostic_sensor_noise_scale',0.):
            from wf_sensor_noise import SensorNoise
            sensor_noise=SensorNoise(1,args.diagnostic_sensor_noise_scale,args.seed+100003+case)
        force_history = []
        privileged_force_history=[]
        height_origin=0.
        with torch.inference_mode():
            for step in range(round(args.duration / physics_dt)):
                if step % control_steps == 0:
                    mujoco.mj_forward(model, data)
                    t = step * physics_dt
                    if getattr(args,'diagnostic_restart_push',False) and abs(t-14.)<physics_dt*.5:
                        # A physics perturbation for diagnosing a stalled gait;
                        # never an actuator override or acceptance evidence.
                        data.qvel[:3]+=data.xmat[io.base_id].reshape(3,3)@np.array([0.,.1,0.])
                    if getattr(args,'robustness',False):
                        from wf_robustness import push_velocity
                        data.qvel[:3]+=data.xmat[io.base_id].reshape(3,3)@push_velocity(t,6*args.seeds)[case]
                    velocity, position, opening = rollout_commands(args, t)
                    goal=rollout_pose(args,t)[case].copy()
                    if getattr(args,'folded_workspace',False) and args.mode=='wbc':
                        if t<=1.:height_origin=float(data.xpos[io.reference_id,2])
                        active_z=goal[2]+height_origin
                        if getattr(args,'_workspace_home_follow',False):
                            folded_z=float(data.xpos[io.reference_id,2]+(data.xmat[io.reference_id].reshape(3,3)@goal[:3])[2])
                            weight=np.clip(np.abs(args._workspace_joint_reference[case]).max()/.15,0,1)
                            weight=weight*weight*(3-2*weight)
                            goal[2]=folded_z*(1-weight)+active_z*weight
                        else:goal[2]=active_z
                    command = np.r_[velocity[case], goal, opening[case]]
                    if io.use_arm_joint_goal:io.arm_reference=np.asarray(args._workspace_joint_reference[case]).copy()
                    pose = io.tcp_pose(data)
                    rotation = data.xmat[io.base_id].reshape(3, 3)
                    instantaneous_force_z = step_normal_force(data)
                    # Completed physics-step impulses cover the same 20ms
                    # window as the Isaac ContactSensor history below.
                    force_z = np.mean(force_history, axis=0) if force_history else instantaneous_force_z
                    clearance, slip, camber = [], [], []
                    for index, (body, geom) in enumerate(zip(wheel_bodies, tire_geoms)):
                        axis_z = data.geom_xmat[geom].reshape(3, 3)[2, 2]
                        camber.append(np.arcsin(np.clip(abs(axis_z), 0., 1.)))
                        radius, half_width = model.geom_size[geom, :2]
                        extent = radius * np.sqrt(max(0, 1 - axis_z**2)) + half_width * abs(axis_z)
                        surface_z=0.
                        if getattr(args,'terrain_heightfield',None):
                            start=data.geom_xpos[geom].copy();start[2]+=1.
                            distance=mujoco.mj_ray(model,data,start,np.array([0.,0.,-1.]),
                                np.array([1,0,0,0,0,0],dtype=np.uint8),1,-1,np.zeros(1,dtype=np.int32))
                            if distance<0:raise RuntimeError('Robot left the shared terrain height field')
                            surface_z=start[2]-distance
                        clearance.append(data.geom_xpos[geom, 2] - extent-surface_z)
                        jp = np.zeros((3, model.nv)); jr = jp.copy()
                        mujoco.mj_jacBody(model, data, jp, jr, body)
                        body_rotation = data.xmat[body].reshape(3, 3)
                        axle = body_rotation[:, 1]
                        down = np.array([0., 0., -1.]); radial = down - np.dot(down, axle) * axle
                        radial /= max(np.linalg.norm(radial), 1e-9)
                        center = body_rotation @ np.array([0, (-.016, .016, -.016, .016)[index], 0])
                        slip.append((jp @ data.qvel + np.cross(jr @ data.qvel, center + .093 * radial))[:2])
                    observation=io.observe(data,command)
                    measured_velocity=mujoco_base_velocity_b(model,data,io.base_id)
                    if sensor_noise is not None:observation=observation+sensor_noise.sample()[0]
                    if getattr(args,'collect_velocity_replay',None):
                        velocity_replay.append({'observations':observation[None].copy(),
                            'velocity_targets':measured_velocity.astype(np.float32)[None],
                            'environment_ids':np.array([case],dtype=np.int32)})
                    if privileged:
                        forces=np.mean(privileged_force_history,axis=0) if privileged_force_history else mujoco_wheel_forces(model,data,wheel_bodies)
                        observation=teacher_observation(observation,measured_velocity,data.actuator_force[io.actuator_ids],forces)
                    action = actor(torch.from_numpy(observation)[None])[0].numpy()
                    if getattr(args,'collect_static_support',None):
                        from wf_static_training import support_training_actions
                        action=support_training_actions(args,observation[None],action[None],
                            command[None,:3],np.array([case],dtype=np.int32),measured_velocity=measured_velocity[None])[0]
                    if getattr(args,'stationary_teacher',False) and np.abs(command[:3]).max()<1e-6 and np.abs(data.qvel[io.vadr[12:16]]).max()<1.:
                        action[12:16]=0.
                    io.apply_action(data, action)
                    target = data.ctrl[io.actuator_ids[12:16]].copy()
                    samples.append(dict(
                        time=t, force_z=force_z, instantaneous_force_z=instantaneous_force_z,
                        base_position_xy=data.xpos[io.base_id,:2].copy(),base_yaw=np.arctan2(rotation[1,0],rotation[0,0]),
                        base_up_z=rotation[2,2],base_height=data.xpos[io.base_id,2],
                        leg_velocity=data.qvel[io.vadr[:12]].copy(),leg_acceleration=data.qacc[io.vadr[:12]].copy(),
                        leg_joint_position=data.qpos[io.qadr[:12]].copy(),wheel_joint_position=data.qpos[io.qadr[12:16]].copy(),
                        leg_target=data.ctrl[io.actuator_ids[:12]].copy(),
                        clearance=clearance, slip_xy=slip, wheel_camber=camber,
                        wheel_speed=data.qvel[io.vadr[12:16]].copy(), wheel_acc=data.qacc[io.vadr[12:16]].copy(),
                        wheel_target_rate=(target - previous_target) / .02,
                        base_velocity_xy_yaw=np.r_[measured_velocity[:2], data.qvel[5]],
                        linear_error=np.linalg.norm(measured_velocity[:2] - command[:2]),
                        yaw_error=abs(data.qvel[5] - command[2]), tcp_error=np.linalg.norm(pose[:3] - command[3:6]),
                        orientation_error=2 * np.arccos(np.clip(abs(np.dot(pose[3:], command[6:10])), 0, 1)),
                        gripper_error=abs(data.qpos[io.qadr[22]] - data.qpos[io.qadr[23]] - command[10]),
                    ))
                    if getattr(args,'folded_workspace',False):
                        arm_force=0.
                        for ci in range(data.ncon):
                            contact=data.contact[ci]
                            names=[model.body(model.geom_bodyid[g]).name for g in [contact.geom1,contact.geom2]]
                            if any(n.startswith('piper_') for n in names):
                                force=np.zeros(6);mujoco.mj_contactForce(model,data,ci,force);arm_force=max(arm_force,abs(float(force[0])))
                        samples[-1].update(arm_joint_position=data.qpos[io.qadr[16:22]].copy(),
                            arm_target=data.ctrl[io.actuator_ids[16:22]].copy(),arm_contact_force=arm_force)
                    if io.robust_arm_ik:
                        samples[-1].update(arm_joint_reference=io.arm_reference.copy(),
                            arm_goal_local_pose=io.arm_goal_local_pose.copy(),arm_goal_seed=io.arm_goal_seed.copy(),
                            arm_reference_position_residual=io.arm_goal_position_residual,
                            arm_reference_orientation_residual=io.arm_goal_orientation_residual)
                    previous_target = target
                mujoco.mj_step(model, data)
                force_history.append(step_normal_force(data))
                force_history = force_history[-force_samples:]
                if privileged:
                    privileged_force_history.append(mujoco_wheel_forces(model,data,wheel_bodies))
                    privileged_force_history=privileged_force_history[-round(.005/physics_dt):]
                if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                        or data.xpos[io.base_id, 2] < .2 or data.xmat[io.base_id].reshape(3, 3)[2, 2] < np.cos(.9)):
                    terminations += 1
                    break
        records.append(samples)
        print(json.dumps({'backend':'mujoco','completed_cases':case+1,'total_cases':6*args.seeds}),flush=True)
    if velocity_replay:
        from wf_velocity_replay import save_velocity_replay
        save_velocity_replay(args,velocity_replay)
    if terminations:
        # A falling candidate is a valid rejection, not an evaluator crash.
        # Never feed its shortened trace into full-cycle return-home metrics.
        protocol='wf_quality_v7_free_contacts_flat' if getattr(args,'free_contacts',False) else 'wf_quality_v5_folded_workspace_both_yaw'
        if getattr(args,'robustness',False):protocol='wf_quality_v10_perturbations'
        return {'passed':False,'evaluation_protocol':protocol,'gates':{'no_termination':False},
            'metrics':None,'terminations':terminations,'truncated_rollout':True,
            'rejection_reason':'Policy fell or generated a non-finite state; full-cycle metrics are unavailable'}
    quality = QualityReport(force_window_s=SUPPORT_FORCE_WINDOW_S,switch_period_s=None if getattr(args,'folded_workspace',False) else 4.,
        surface_contacts=bool(getattr(args,'terrain_heightfield',None)))
    quality.terminations = terminations
    for step in range(min(map(len, records))):
        batch = {key: np.asarray([record[step][key] for record in records]) for key in records[0][step]}
        batch["time"] = records[0][step]["time"]
        quality.add(**batch)
    quality.save_trace(args.trace)
    full_quality=quality
    if getattr(args,'robustness',False):
        from wf_robustness import steady_quality
        quality=steady_quality(quality)
    result = quality.summarize()
    if getattr(args,'stationary_audit',False):
        from wf_standstill import finish
        result=finish(args,result,quality)
    elif getattr(args,'folded_workspace',False):
        from wf_workspace import finish
        result=finish(args,result,quality)
    if getattr(args,'free_contacts',False):
        from wf_locomotion import finish
        result=finish(args,result,quality)
    if getattr(args,'robustness',False):
        from wf_robustness import finish
        result=finish(args,result,full_quality)
    result["physics"] = dict(engine="MuJoCo", version=mujoco.__version__, physics_dt_s=float(model.opt.timestep),
                             policy_dt_s=.02, integrator=mujoco.mjtIntegrator(model.opt.integrator).name,
                             friction_cone=mujoco.mjtCone(model.opt.cone).name)
    return result


def evaluate_isaac(args):
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device=args.device).app
    try:
        import inspect
        import gymnasium as gym
        import numpy as np
        import torch
        from rsl_rl.runners import OnPolicyRunner
        from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

        sys.path.insert(0, str(ROOT / "source/LocoMani-WFArm"))
        sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
        import LeggedManip_Lab.tasks
        import cli_args
        from LeggedManip_Lab.assets.wf_arm_tbot import robot_spec as robot_spec
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp

        task = f"WF-ARM-TBOT-{'WBC' if args.mode == 'wbc' else 'Flat'}-Play"
        cfg = parse_env_cfg(task, device=args.device, num_envs=6 * args.seeds)
        from wf_training import validate_checkpoint_frame,configure_play_ranges
        if getattr(args,'folded_workspace',False):configure_play_ranges(cfg,args.checkpoint)
        if getattr(args,'diagnostic_isaac_velocity_iterations',None) is not None:
            cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count=args.diagnostic_isaac_velocity_iterations
        if getattr(args,'diagnostic_isaac_position_iterations',None) is not None:
            cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count=args.diagnostic_isaac_position_iterations
        if getattr(args,'diagnostic_isaac_solver_type',None) is not None:
            cfg.sim.physx.solver_type=args.diagnostic_isaac_solver_type
        if getattr(args,'diagnostic_isaac_physics_dt',None) is not None:
            cfg.sim.dt=args.diagnostic_isaac_physics_dt
            cfg.decimation=round(.02/cfg.sim.dt)
            cfg.sim.render_interval=cfg.decimation
            cfg.scene.contact_forces.update_period=cfg.sim.dt
        if getattr(args,'mild_terrain',False):
            from wf_training import configure_mild_terrain
            configure_mild_terrain(cfg)
            cfg.scene.terrain.terrain_generator.num_rows=1
            cfg.scene.terrain.terrain_generator.difficulty_range=(1.,1.)
            cfg.curriculum.terrain_levels=None
            if getattr(args,'terrain_export',None):
                generator=cfg.scene.terrain.terrain_generator
                name='gentle_rough' if args.terrain_case=='rough' else 'gentle_slope'
                rough=generator.sub_terrains[name]
                rough.proportion=1.;rough.export_heightfield_path=str(args.terrain_export.resolve())
                generator.sub_terrains={name:rough}
                generator.num_cols=1;generator.size=(16.,16.)
                generator.seed=args.seed+4000
        validate_checkpoint_frame(cfg, args.checkpoint)
        if getattr(args,'folded_workspace',False):
            # The independent evaluation below supplies its own complete path.
            cfg.commands.ee_pose.class_type=mdp.TcpPoseCommand
            cfg.rewards.arm_reference=None
            cfg.episode_length_s=max(cfg.episode_length_s,args.duration+1.)
        cfg.seed = args.seed
        cfg.scene.contact_forces.history_length = round(SUPPORT_FORCE_WINDOW_S / cfg.sim.dt)
        cfg.commands.ee_pose.debug_vis = False
        for name in ("base_velocity", "ee_pose", "gripper_opening"):
            getattr(cfg.commands, name).resampling_time_range = (1e6, 1e6)
        cfg.commands.base_velocity.rel_standing_envs = 0
        cfg.commands.base_velocity.ranges.lin_vel_x = (-args.speed, args.speed)
        cfg.commands.base_velocity.ranges.ang_vel_z = (-args.yaw, args.yaw)
        cfg.events.reset_joints.params["position_range"] = (-.005, .005)
        if getattr(args,'robustness',False):
            from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot.env_cfg import WFArmTbotEventsCfg
            events=WFArmTbotEventsCfg()
            for name in ['actuator_gains','physics_material','payload']:setattr(cfg.events,name,getattr(events,name))
            cfg.events.actuator_gains.params.update(stiffness_distribution_params=(.9,1.1),damping_distribution_params=(.9,1.1))
            cfg.events.physics_material.params.update(dynamic_friction_range=(.7,1.2),restitution_range=(0.,0.))
        env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=1.0)
        core = env.unwrapped
        agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        import importlib.metadata
        agent = cli_args.prepare_rsl_rl_cfg(agent, importlib.metadata.version("rsl-rl-lib"))
        from wf_policy import configure_policy
        configure_policy(agent, checkpoint=args.checkpoint)
        if getattr(args,'privileged_teacher',False):agent.obs_groups['policy']=['policy','critic']
        agent.device = args.device
        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=args.device)
        options = {"load_optimizer": False}
        if "map_location" in inspect.signature(runner.load).parameters:
            options["map_location"] = args.device
        runner.load(str(args.checkpoint), **options)
        actor = runner.get_inference_policy(device=args.device)
        robot = core.scene["robot"]
        joint_ids, _ = robot.find_joints(robot_spec.WHEEL_JOINTS, preserve_order=True)
        leg_ids,_=robot.find_joints(robot_spec.LEG_JOINTS,preserve_order=True)
        body_ids, _ = robot.find_bodies(robot_spec.WHEEL_BODIES, preserve_order=True)
        sensor = core.scene.sensors["contact_forces"]
        sensor_ids = [sensor.body_names.index(name) for name in robot_spec.WHEEL_BODIES]
        base_ids, _ = robot.find_bodies(robot_spec.BASE_BODY)
        arm_ids,_=robot.find_joints(robot_spec.ARM_JOINTS,preserve_order=True)
        arm_sensor_ids=[i for i,n in enumerate(sensor.body_names) if n.startswith('piper_')]
        reference_ids,_=robot.find_bodies(robot_spec.ARM_BASE_BODY)
        if getattr(args,'folded_workspace',False):args._initial_arm_max=float(robot.data.joint_pos[:,arm_ids].abs().max())
        device = core.device
        offset = torch.tensor([[0, -.016, 0], [0, .016, 0]] * 2, device=device)
        obs = env.get_observations()
        previous_target = torch.zeros(core.num_envs, 4, device=device)
        quality = QualityReport(force_window_s=SUPPORT_FORCE_WINDOW_S,switch_period_s=None if getattr(args,'folded_workspace',False) else 4.,
            surface_contacts=getattr(args,'mild_terrain',False))
        height_origin=torch.zeros(core.num_envs,device=device)
        replay=[];velocity_replay=[]
        sensor_noise=None
        if getattr(args,'diagnostic_sensor_noise_scale',0.):
            from wf_sensor_noise import SensorNoise
            sensor_noise=SensorNoise(core.num_envs,args.diagnostic_sensor_noise_scale,args.seed+100003)
        with torch.inference_mode():
            for step in range(round(args.duration / .02)):
                t = step * .02
                if getattr(args,'robustness',False):
                    from wf_robustness import push_velocity
                    delta=torch.tensor(push_velocity(t,core.num_envs),device=device,dtype=robot.data.root_vel_w.dtype)
                    if delta.any():
                        velocity=robot.data.root_vel_w.clone()
                        velocity[:,:3]+=mdp.quat_rotate(robot.data.root_link_quat_w,delta)
                        robot.write_root_velocity_to_sim(velocity)
                velocity, position, opening = rollout_commands(args, t)
                vterm = core.command_manager.get_term("base_velocity")
                vterm.command[:] = torch.tensor(velocity, device=device)
                vterm.is_standing_env[:] = False
                vterm.time_left[:] = 1e6
                tcp = core.command_manager.get_term("ee_pose")
                goal=torch.tensor(rollout_pose(args,t),device=device,dtype=tcp.command.dtype)
                if getattr(args,'folded_workspace',False) and args.mode=='wbc':
                    if t<=1.:height_origin=robot.data.body_link_pos_w[:,reference_ids[0],2]-core.scene.env_origins[:,2]
                    active_z=goal[:,2]+height_origin
                    if getattr(args,'_workspace_home_follow',False):
                        ref_z=robot.data.body_link_pos_w[:,reference_ids[0],2]-core.scene.env_origins[:,2]
                        folded_z=ref_z+mdp.quat_rotate(robot.data.body_link_quat_w[:,reference_ids[0]],goal[:,:3])[:,2]
                        weight=torch.tensor(np.abs(args._workspace_joint_reference).max(-1)/.15,device=device,dtype=goal.dtype).clamp(0,1)
                        weight=weight.square()*(3-2*weight)
                        goal[:,2]=folded_z*(1-weight)+active_z*weight
                    else:goal[:,2]=active_z
                tcp.command[:]=goal
                tcp.time_left[:] = 1e6
                grip = core.command_manager.get_term("gripper_opening")
                grip.command[:, 0] = torch.tensor(opening, device=device)
                grip.time_left[:] = 1e6
                if getattr(args,'strict_standstill',False) or getattr(args,'stationary_audit',False) or getattr(args,'free_contacts',False):
                    from wf_eval_history import sync_command_history
                    packet={'velocity_commands':vterm.command,'pose_commands':tcp.command,'gripper_commands':grip.command}
                    if getattr(core.cfg,'wf_arm_joint_goal_observation',False):
                        core._wf_external_arm_reference=torch.tensor(args._workspace_joint_reference,device=device,dtype=tcp.command.dtype)
                        core._wf_joint_goal_step=-1;packet['actions']=mdp.arm_joint_goal_actions(core)
                        if getattr(args,'privileged_teacher',False):obs['critic'][:,50:73]=packet['actions']
                    sync_command_history(obs['policy'],core.observation_manager._group_obs_term_history_buffer['policy'],packet,initialize=step==0)
                    if getattr(args,'privileged_teacher',False):
                        obs['critic'][:,73:76]=vterm.command;obs['critic'][:,76:83]=tcp.command;obs['critic'][:,83:84]=grip.command
                if getattr(args,'collect_policy_replay',None):
                    policy=runner.alg.policy
                    up=torch.tensor([0.,0.,1.],device=device).expand(core.num_envs,3)
                    replay.append({
                        'observations':(obs['policy'] if getattr(args,'privileged_teacher',False) else policy.get_actor_obs(obs)).cpu().numpy().copy(),
                        'reference_height':(robot.data.body_link_pos_w[:,reference_ids[0],2]-core.scene.env_origins[:,2]).cpu().numpy().copy(),
                        'reference_vertical':mdp.quat_rotate(mdp.quat_conjugate(robot.data.body_link_quat_w[:,reference_ids[0]]),up).cpu().numpy().copy(),
                        'reference_joints':np.asarray(args._workspace_joint_reference).copy()})
                policy_input=obs
                held_plan=None
                if getattr(core.cfg,'wf_arm_goal_solver','legacy_dls_v1') in ('bounded_dls_v2','bounded_dls_v3_directional'):
                    held_plan=tuple(value.clone() for value in (core._wf_joint_goal_previous,
                        core._wf_joint_goal_position_residual,core._wf_joint_goal_orientation_residual))
                if sensor_noise is not None:
                    policy_input=obs.clone()
                    policy_input['policy']=obs['policy']+torch.as_tensor(sensor_noise.sample(),device=device)
                if getattr(args,'collect_velocity_replay',None):
                    velocity_replay.append({'observations':policy_input['policy'].cpu().numpy().copy(),
                        'velocity_targets':robot.data.root_lin_vel_b.cpu().numpy().copy(),
                        'environment_ids':np.arange(core.num_envs,dtype=np.int32)})
                actions=actor(policy_input)
                if getattr(args,'collect_static_support',None):
                    from wf_static_training import support_training_actions
                    actions=torch.as_tensor(support_training_actions(args,policy_input['policy'].cpu().numpy(),
                        actions.cpu().numpy(),vterm.command.cpu().numpy(),
                        measured_velocity=robot.data.root_lin_vel_b.cpu().numpy()),device=device)
                if replay and getattr(args,'privileged_teacher',False):replay[-1]['teacher_actions']=actions.cpu().numpy().copy()
                if getattr(args,'stationary_teacher',False):
                    stop=(vterm.command.abs().amax(-1)<1e-6)&(robot.data.joint_vel[:,joint_ids].abs().amax(-1)<1.)
                    actions=actions.clone();actions[stop,12:16]=0.
                obs, _, dones, info = env.step(actions)
                quality.terminations += int(core.termination_manager.terminated.sum())
                quat = robot.data.body_link_quat_w[:, body_ids]
                clearance = mdp.wheel_ground_clearance(robot.data.body_link_pos_w[:, body_ids], quat,
                                                       offset, .093, .02, core.scene.env_origins[:, 2])
                axle = quat.new_tensor([0, 1, 0]).expand(core.num_envs, 4, 3)
                axle_w = mdp.quat_rotate(quat, axle)
                slip = mdp.wheel_contact_velocity(
                    robot.data.body_link_lin_vel_w[:, body_ids], robot.data.body_link_ang_vel_w[:, body_ids], .093,
                    center_offset_w=mdp.quat_rotate(quat, offset), axle_w=axle_w,
                )
                pose = tcp.current_pose()
                target = robot.data.joint_vel_target[:, joint_ids].clone()
                to_np = lambda value: value.detach().cpu().numpy()
                quality.add(
                    time=t, force_z=to_np(sensor.data.net_forces_w_history[:, :, sensor_ids, 2].mean(dim=1)),
                    base_position_xy=to_np(robot.data.root_pos_w[:,:2]-core.scene.env_origins[:,:2]),
                    base_height=to_np(robot.data.root_link_pos_w[:,2]-core.scene.env_origins[:,2]),
                    base_yaw=to_np(torch.atan2(2*(robot.data.root_quat_w[:,0]*robot.data.root_quat_w[:,3]+robot.data.root_quat_w[:,1]*robot.data.root_quat_w[:,2]),1-2*(robot.data.root_quat_w[:,2].square()+robot.data.root_quat_w[:,3].square()))),
                    instantaneous_force_z=to_np(sensor.data.net_forces_w[:, sensor_ids, 2]), clearance=to_np(clearance),
                    wheel_camber=to_np(torch.asin(axle_w[..., 2].abs().clamp(0., 1.))),
                    slip_xy=to_np(slip[..., :2]), wheel_speed=to_np(robot.data.joint_vel[:, joint_ids]),
                    wheel_acc=to_np(robot.data.joint_acc[:, joint_ids]), wheel_target_rate=to_np((target - previous_target) / .02),
                    base_velocity_xy_yaw=to_np(torch.cat((robot.data.root_lin_vel_b[:, :2], robot.data.root_ang_vel_b[:, 2:3]), dim=-1)),
                    base_up_z=to_np(1.-2.*(robot.data.root_link_quat_w[:,1].square()+robot.data.root_link_quat_w[:,2].square())),
                    leg_velocity=to_np(robot.data.joint_vel[:,leg_ids]),leg_acceleration=to_np(robot.data.joint_acc[:,leg_ids]),
                    leg_joint_position=to_np(robot.data.joint_pos[:,leg_ids]),wheel_joint_position=to_np(robot.data.joint_pos[:,joint_ids]),
                    leg_target=to_np(robot.data.joint_pos_target[:,leg_ids]),
                    linear_error=to_np((robot.data.root_lin_vel_b[:, :2] - vterm.command[:, :2]).norm(dim=-1)),
                    yaw_error=to_np((robot.data.root_ang_vel_b[:, 2] - vterm.command[:, 2]).abs()),
                    tcp_error=to_np((pose[:, :3] - tcp.command[:, :3]).norm(dim=-1)),
                    orientation_error=to_np(mdp.quat_error_magnitude(pose[:, 3:], tcp.command[:, 3:])),
                    gripper_error=to_np((grip.current_opening() - grip.command[:, 0]).abs()),
                )
                if getattr(args,'folded_workspace',False):
                    quality.samples[-1].update(arm_joint_position=to_np(robot.data.joint_pos[:,arm_ids]),
                        arm_target=to_np(robot.data.joint_pos_target[:,arm_ids]),
                        arm_contact_force=to_np(sensor.data.net_forces_w[:,arm_sensor_ids].norm(dim=-1).max(dim=-1).values))
                if held_plan is not None:
                    quality.samples[-1].update(arm_joint_reference=to_np(held_plan[0]),
                        arm_reference_position_residual=to_np(held_plan[1]),
                        arm_reference_orientation_residual=to_np(held_plan[2]))
                previous_target = target
                if step%200==0:print(json.dumps({'backend':'isaac','completed_policy_steps':step,'total_policy_steps':round(args.duration/.02)}),flush=True)
        quality.save_trace(args.trace)
        if velocity_replay:
            from wf_velocity_replay import save_velocity_replay
            save_velocity_replay(args,velocity_replay)
        if replay:
            path=Path(args.collect_policy_replay);path.parent.mkdir(parents=True,exist_ok=True)
            # Match the collector's case-major convention; hold out complete
            # environments/initial states, never adjacent frames at random.
            arrays={key:np.stack([entry[key] for entry in replay]).swapaxes(0,1) for key in replay[0]}
            arrays={key:value.reshape((-1,)+value.shape[2:]) for key,value in arrays.items()}
            np.savez_compressed(path,**arrays,episode_steps=round(args.duration/.02),environments=core.num_envs)
            path.with_suffix('.metadata.json').write_text(json.dumps({'checkpoint':str(args.checkpoint.resolve()),
                'privileged_teacher':bool(getattr(args,'privileged_teacher',False)),'seed':args.seed,
                'episode_steps':round(args.duration/.02),'environments':core.num_envs,
                'status':'training_data_only_not_acceptance'},indent=2)+'\n')
        full_quality=quality
        if getattr(args,'robustness',False):
            from wf_robustness import steady_quality
            quality=steady_quality(quality)
        result = quality.summarize()
        if getattr(args,'stationary_audit',False):
            from wf_standstill import finish
            result=finish(args,result,quality)
        elif getattr(args,'folded_workspace',False):
            from wf_workspace import finish
            result=finish(args,result,quality)
        if getattr(args,'free_contacts',False):
            from wf_locomotion import finish
            result=finish(args,result,quality)
        if getattr(args,'mild_terrain',False):
            result['evaluation_protocol']='wf_quality_v8_mild_terrain_pilot_isaac'
            result['terrain_types_by_env']=to_np(core.scene.terrain.terrain_types).tolist()
            result['rough_sim2sim_validated']=False
        if getattr(args,'robustness',False):
            from wf_robustness import finish
            result=finish(args,result,full_quality)
        result["physics"] = dict(engine="PhysX", device=str(core.device), physics_dt_s=cfg.sim.dt, policy_dt_s=core.step_dt,
                                 solver=("PGS", "TGS")[cfg.sim.physx.solver_type],
                                 position_iterations=cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count,
                                 velocity_iterations=cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count)
        result['external_command_latency_steps']=0 if getattr(args,'strict_standstill',False) or getattr(args,'stationary_audit',False) or getattr(args,'free_contacts',False) else 1
        result = save_result(args, result)
        env.close()
        return result
    except BaseException as error:
        # Kit fast shutdown can terminate Python in close(); persist failures
        # and their traceback before entering native cleanup.
        traceback.print_exc()
        save_result(args, dict(passed=False, fatal_error=str(error)))
        raise
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("isaac", "mujoco"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("flat", "wbc"), default="flat")
    parser.add_argument("--speed", type=float, default=.2)
    parser.add_argument("--yaw", type=float, default=.2)
    parser.add_argument("--mirror-yaw", action="store_true", help="Evaluate negative turns and combined motion")
    parser.add_argument("--duration", type=float, default=12)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument('--acceptance-profile',choices=['strict_v1','practical_v1'],default='strict_v1')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Optional raw metric samples as a compressed NumPy file")
    parser.add_argument('--folded-workspace',action='store_true')
    parser.add_argument('--base-home-only',action='store_true',help='Component audit: command folded arm home through its normal neural controller; never full workspace acceptance')
    parser.add_argument('--collect-static-support',type=Path,help='Training collection only: inverse-load base targets on stopped states; always excluded from policy acceptance')
    parser.add_argument('--static-support-reference',type=Path,help='Physical static geometry/load feasibility JSON for training labels')
    parser.add_argument('--static-support-relaxation',type=float,default=1.,help='Training collection only: blend toward feasible support targets each 20ms, in (0,1]')
    parser.add_argument('--diagnostic-isaac-velocity-iterations',type=int,help='Isolated solver test only (0..32); never nominal policy acceptance')
    parser.add_argument('--diagnostic-isaac-position-iterations',type=int,help='Isolated convergence test only (8..128); never nominal policy acceptance')
    parser.add_argument('--diagnostic-isaac-solver-type',type=int,choices=[0,1],help='Isolated numerical solver comparison (0 PGS, 1 TGS); never nominal acceptance')
    parser.add_argument('--diagnostic-isaac-physics-dt',type=float,help='Convergence test only: physics substep in [.0005,.005], retaining 50Hz control')
    parser.add_argument('--static-reference-probe',action='store_true',help='Static teacher convergence collection only: all goals home, all commands zero; excludes moving-task acceptance')
    parser.add_argument('--stationary-audit',action='store_true')
    parser.add_argument('--stationary-teacher',action='store_true',help='Diagnostic only: zero wheel targets near rest, never candidate acceptance')
    parser.add_argument('--strict-standstill',action='store_true')
    parser.add_argument('--free-contacts',action='store_true',help='Judge support/balance without prescribing four contacts or a gait')
    parser.add_argument('--lateral-speed',type=float,default=0.,help='Additional left/right and diagonal commands for free-contact evaluation')
    parser.add_argument('--mild-terrain',action='store_true',help='Isaac-only mild mixed terrain audit; separate from flat sim2sim acceptance')
    parser.add_argument('--terrain-export',type=Path,help='Export a single actual Isaac mild terrain for matched MuJoCo evaluation')
    parser.add_argument('--terrain-case',choices=['rough','slope'],default='rough')
    parser.add_argument('--terrain-heightfield',type=Path,help='MuJoCo surface exported by --terrain-export')
    parser.add_argument('--robustness',action='store_true',help='Randomized friction/mass/gains and two bounded velocity pushes; distinct recovery protocol')
    parser.add_argument('--collect-policy-replay',type=Path,help='Isaac folded policy states for offline training; actions remain unchanged')
    parser.add_argument('--workspace-coverage',action='store_true',help='Training-data collection over the complete target bank; never acceptance evidence')
    parser.add_argument('--privileged-teacher',action='store_true',help='Diagnostic of a training teacher using simulator-only state; never deployment acceptance')
    parser.add_argument('--diagnostic-restart-push',action='store_true',help='MuJoCo diagnostic only: 0.1 m/s lateral body perturbation at 14 s; never acceptance')
    parser.add_argument('--diagnostic-sensor-noise-scale',type=float,default=0.,help='Additional sensor-noise stress test in (0,1]; consistent history, never nominal acceptance')
    parser.add_argument('--diagnostic-leg-reset-range',type=float,default=0.,help='MuJoCo diagnostic only: perturb initial leg angles by this many radians; arm remains at folded home')
    parser.add_argument('--collect-velocity-replay',type=Path,help='Record proprioceptive observations and simulator velocity labels; training data only')
    args = parser.parse_args()
    if not 0<args.static_support_relaxation<=1 or args.static_support_relaxation!=1. and not args.collect_static_support:
        parser.error('Support target relaxation is restricted to explicit training collection')
    if args.diagnostic_isaac_velocity_iterations is not None and (args.backend!='isaac' or not 0<=args.diagnostic_isaac_velocity_iterations<=32):
        parser.error('Solver diagnostic requires Isaac and 0..32 velocity iterations')
    if args.diagnostic_isaac_position_iterations is not None and (args.backend!='isaac' or not 8<=args.diagnostic_isaac_position_iterations<=128):
        parser.error('Solver convergence diagnostic requires Isaac and 8..128 position iterations')
    if args.diagnostic_isaac_solver_type is not None and args.backend!='isaac':parser.error('Solver type comparison requires Isaac')
    if args.diagnostic_isaac_physics_dt is not None and (args.backend!='isaac' or not .0005<=args.diagnostic_isaac_physics_dt<=.005 or abs(round(.02/args.diagnostic_isaac_physics_dt)*args.diagnostic_isaac_physics_dt-.02)>1e-9):
        parser.error('Physics convergence requires Isaac and a substep dividing the unchanged 20ms control cycle')
    if args.static_reference_probe and not (args.collect_static_support and args.base_home_only):
        parser.error('Static reference probe requires explicit diagnostic support collection and home-only goals')
    if args.base_home_only and (not args.folded_workspace or args.privileged_teacher or args.stationary_teacher):
        parser.error('Base component audit requires folded workspace and unmodified deployable neural actions')
    if bool(args.collect_static_support)!=bool(args.static_support_reference) or args.collect_static_support and (not args.base_home_only or args.seed==42 or args.collect_policy_replay or args.collect_velocity_replay):
        parser.error('Static support collection requires base-home-only, a reference, independent training seed and separate data output')
    if not 0.<=args.diagnostic_sensor_noise_scale<=1.:parser.error('Sensor-noise diagnostic scale must be in [0,1]')
    if args.diagnostic_sensor_noise_scale and args.privileged_teacher:parser.error('Sensor-noise diagnosis requires the deployable actor')
    if args.diagnostic_restart_push and args.backend!='mujoco':parser.error('Restart-push diagnosis currently supports MuJoCo only')
    if args.diagnostic_leg_reset_range and (args.backend!='mujoco' or not args.folded_workspace or not 0.<args.diagnostic_leg_reset_range<=.25):
        parser.error('Leg restart diagnosis requires MuJoCo folded workspace and a range in (0,.25] rad')
    if args.collect_velocity_replay and (not args.folded_workspace or args.privileged_teacher):
        parser.error('State-estimation collection requires deployable folded workspace observations')
    if args.free_contacts and not args.folded_workspace:parser.error('Free-contact evaluation requires folded workspace')
    if args.lateral_speed and (not args.free_contacts or not 0.<args.lateral_speed<=.3):parser.error('Lateral speed requires free contacts and a limit in (0,.3]')
    if args.lateral_speed and args.stationary_audit:parser.error('Run lateral tracking and stationary audit separately')
    if args.mild_terrain and (args.backend!='isaac' or not args.free_contacts):parser.error('Mild terrain pilot evaluation currently requires Isaac and free contacts; MuJoCo rough transfer remains unvalidated')
    if args.terrain_export and not (args.mild_terrain and args.backend=='isaac'):parser.error('Terrain export requires Isaac mild terrain')
    if args.terrain_heightfield and (args.backend!='mujoco' or not args.free_contacts):parser.error('Shared height field requires MuJoCo free contacts')
    if args.robustness and (not args.free_contacts or args.duration<20 or args.mild_terrain or args.terrain_heightfield):parser.error('Perturbation audit requires free contacts, flat ground and duration >=20s')
    if args.stationary_audit and (not args.folded_workspace or args.duration<60):parser.error('Stationary audit requires folded workspace and duration >=60')
    if args.stationary_teacher and not args.stationary_audit:parser.error('Teacher is diagnostic-only stationary audit')
    if args.collect_policy_replay and (args.backend!='isaac' or not args.folded_workspace):
        parser.error('Policy replay collection currently requires Isaac folded workspace evaluation')
    if args.workspace_coverage and not args.collect_policy_replay:parser.error('Workspace coverage is training-data collection only')
    if args.duration < 4 or args.seeds < 1 or not 0 < args.speed <= 1 or not 0 < args.yaw <= .6:
        parser.error("Require duration>=4, seeds>=1, speed in (0,1], yaw in (0,.6]")
    result = evaluate_isaac(args) if args.backend == "isaac" else evaluate_mujoco(args)
    save_result(args, result)
    # A rejected checkpoint is a valid evaluation result, distinguished from a crash.
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
