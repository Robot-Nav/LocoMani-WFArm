"""Explicit WF training profiles used by the quality-gated sequence."""

from pathlib import Path
import hashlib
import json
import shutil
import math

import yaml


class ConfigLoader(yaml.SafeLoader):
    pass


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
ConfigLoader.add_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice",
                             lambda loader, node: loader.construct_sequence(node))


def configure_robustness_refinement(env_cfg,leg_reset_range=None,sensor_noise_scale=None):
    """Vary training-state coverage and precision while preserving folded home."""
    import copy
    if leg_reset_range is not None and not 0.<leg_reset_range<=.25:
        raise ValueError('Leg reset range must be in (0,.25] rad')
    if sensor_noise_scale is not None and not .05<=sensor_noise_scale<=1.:
        raise ValueError('Sensor noise scale must be in [.05,1]')
    reset=env_cfg.events.reset_joints.params
    if tuple(reset.get('arm_home',()))!=(0.,)*6:
        raise ValueError('Refinement must preserve the fixed zero-joint arm start')
    record={'leg_reset_range_rad':leg_reset_range,'sensor_noise_scale':sensor_noise_scale,
        'arm_home_joint_rad':[0.]*6,'reward_weights_changed':False,'policy_sensor_noise':{}}
    if leg_reset_range is not None:reset['position_range']=(-leg_reset_range,leg_reset_range)
    for name in ('base_ang_vel','projected_gravity','joint_pos','joint_vel'):
        term=getattr(env_cfg.observations.policy,name)
        if sensor_noise_scale is not None:
            # Policy and critic configuration objects may inherit shared noise
            # defaults. Never mutate the critic's clean supervision definition.
            term.noise=copy.deepcopy(term.noise)
            term.noise.n_min*=sensor_noise_scale;term.noise.n_max*=sensor_noise_scale
        record['policy_sensor_noise'][name]=[term.noise.n_min,term.noise.n_max]
    return record


def configure_play_ranges(env_cfg, checkpoint):
    """Evaluate at saved training limits and reject a different TCP Z frame."""
    with (Path(checkpoint).parent / "params/env.yaml").open() as file:
        full = yaml.load(file, Loader=ConfigLoader)
        saved = full["commands"]
    if 'sim' in full and 'decimation' in full:
        import sys
        scripts=str(Path(__file__).resolve().parents[1])
        if scripts not in sys.path:sys.path.insert(0,scripts)
        from wf_physics import restore_saved_isaac_physics
        restore_saved_isaac_physics(env_cfg,full)
    if 'FoldedArmAction' in str(full.get('actions',{}).get('arm',{}).get('class_type','')):
        configure_folded_workspace(env_cfg,saved['ee_pose']['workspace_fraction'],saved['ee_pose']['workspace_file'],
            full['actions']['arm'].get('mapping','clipped_zero_v1'),saved['ee_pose'].get('home_follow_base',False))
        env_cfg.actions.arm.operating_limits=full['actions']['arm'].get('operating_limits',{})
    if saved["ee_pose"]["world_height"] != env_cfg.commands.ee_pose.world_height:
        raise ValueError("WF checkpoint and Play task use different TCP height frames")
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        setattr(env_cfg.commands.base_velocity.ranges, key, tuple(saved["base_velocity"]["ranges"][key]))
    configure_observation_profile(env_cfg,checkpoint)


def configure_observation_profile(env_cfg,checkpoint):
    path=Path(checkpoint).parent/'params/agent.yaml'
    if not path.exists():return
    agent=yaml.safe_load(path.read_text())
    if not agent.get('policy',{}).get('workspace_arm_joint_goal',False):return
    saved=yaml.load((Path(checkpoint).parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
    solver=saved.get('wf_arm_goal_solver','legacy_dls_v1')
    if solver not in ('legacy_dls_v1','bounded_dls_v2','bounded_dls_v3_directional'):raise ValueError('Unsupported arm goal solver version')
    env_cfg.wf_arm_goal_solver=solver
    from isaaclab.managers import RewardTermCfg
    from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp
    env_cfg.wf_arm_joint_goal_observation=True
    env_cfg.observations.policy.actions.func=mdp.arm_joint_goal_actions
    env_cfg.observations.critic.actions.func=mdp.arm_joint_goal_actions
    env_cfg.rewards.arm_joint_goal=RewardTermCfg(func=mdp.arm_joint_goal_error,weight=-.2)


def validate_checkpoint_frame(env_cfg, checkpoint):
    """Do not resume Flat normalization/state into WBC, or the reverse."""
    with (Path(checkpoint).parent / "params/env.yaml").open() as file:
        full = yaml.load(file, Loader=ConfigLoader)
        saved = full["commands"]["ee_pose"]
    if saved["world_height"] != env_cfg.commands.ee_pose.world_height:
        raise ValueError("WF initialization checkpoint and task use different TCP height frames")
    folded='FoldedArmAction' in str(full.get('actions',{}).get('arm',{}).get('class_type',''))
    if folded != ('FoldedArmAction' in type(getattr(getattr(env_cfg,'actions',None),'arm',None)).__name__):
        raise ValueError('WF folded workspace and legacy action contracts require an explicit base-only initialization')
    if folded and full['actions']['arm'].get('mapping','clipped_zero_v1')!=env_cfg.actions.arm.mapping:
        raise ValueError('Workspace action mappings differ; do not resume incompatible arm outputs')
    if folded and saved.get('home_follow_base',False)!=getattr(env_cfg.commands.ee_pose,'home_follow_base',False):
        raise ValueError('Workspace home command semantics differ; prepare an explicit initialization candidate')


def configure_folded_workspace(env_cfg,fraction,workspace_file=None,action_mapping='joint_limits_affine_v2',home_follow_base=True):
    """A versioned, independently trained workspace; legacy asset defaults stay intact."""
    if not 0.<fraction<=1.:raise ValueError('Workspace fraction must be in (0,1]')
    from isaaclab.managers import RewardTermCfg
    from dataclasses import fields
    from copy import deepcopy
    from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import ARM_JOINTS,ARM_BASE_BODY,END_EFFECTOR_BODY,TCP_OFFSET,URDF_PATH,ASSET_DIR
    from LeggedManip_Lab.assets.wf_arm_tbot.arm_kinematics import ArmKinematics
    from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp
    path=Path(workspace_file) if workspace_file else Path(__file__).resolve().parents[2]/'data/wf_arm_workspace_v1.json'
    bank=json.loads(path.read_text())
    kin=ArmKinematics(URDF_PATH,ARM_BASE_BODY,END_EFFECTOR_BODY,ARM_JOINTS,TCP_OFFSET)
    env_cfg.scene.robot.init_state.joint_pos=dict(env_cfg.scene.robot.init_state.joint_pos)
    env_cfg.scene.robot.init_state.joint_pos.update({n:0. for n in ARM_JOINTS})
    env_cfg.scene.robot.soft_joint_pos_limit_factor=1.
    if action_mapping not in ['joint_limits_affine_v2','clipped_zero_v1']:raise ValueError('Unknown arm action mapping')
    scales=[(b-a)/2 for a,b in kin.limits] if action_mapping=='joint_limits_affine_v2' else kin.scales
    offsets=[(a+b)/2 for a,b in kin.limits] if action_mapping=='joint_limits_affine_v2' else [0.]*6
    env_cfg.actions.arm=mdp.FoldedArmActionCfg(asset_name='robot',joint_names=list(ARM_JOINTS),
        scale=dict(zip(ARM_JOINTS,scales)),offset=dict(zip(ARM_JOINTS,offsets)),mapping=action_mapping,max_velocity=.8)
    import math
    bounds=json.loads((ASSET_DIR/'config/piper_x_operating_limits.json').read_text())['joint_limits_deg']
    env_cfg.actions.arm.operating_limits={name:tuple(math.radians(v) for v in pair) for name,pair in zip(ARM_JOINTS,bounds)}
    previous=env_cfg.commands.ee_pose
    params={f.name:deepcopy(getattr(previous,f.name)) for f in fields(previous) if f.name!='class_type'}
    for key in ['workspace_file','workspace_fraction','home_hold_s','path_duration_s','home_fraction','home_follow_base','boundary_fraction']:params.pop(key,None)
    env_cfg.commands.ee_pose=mdp.FoldedWorkspaceCommandCfg(**params,workspace_file=str(path.resolve()),workspace_fraction=fraction,
        home_follow_base=home_follow_base)
    command=env_cfg.commands.ee_pose
    command.path_duration_s=float(bank.get('path_duration_s',5.))
    if command.path_duration_s>5.:
        env_cfg.episode_length_s=30.
    command.orientation=tuple(bank['home_pose'][3:]);command.resampling_time_range=(2*command.path_duration_s+2.,2*command.path_duration_s+4.)
    for i,axis in enumerate('xyz'):
        lo,hi=bank['position_lower_m'][i],bank['position_upper_m'][i]
        if axis=='z' and command.world_height:lo+=.56;hi+=.56
        setattr(command.ranges,'pos_'+axis,(lo,hi))
    env_cfg.events.reset_joints.params['arm_home']=(0.,)*6
    env_cfg.rewards.arm_reference=RewardTermCfg(func=mdp.arm_reference_error,weight=-4.)
    env_cfg.rewards.leg_posture.weight=-.8
    env_cfg.rewards.wheel_slip.weight=-5.
    env_cfg.rewards.tcp_position.params['std']=.12
    env_cfg.rewards.tcp_orientation.weight=-2.


def initialize_folded_base(policy,checkpoint):
    """Reuse the accepted locomotion features, resetting arm outputs and optimizer."""
    import torch
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)['model_state_dict']
    policy.load_state_dict({k:v for k,v in state.items() if k.startswith(('actor.','actor_obs_normalizer.')) or k in ('std','log_std')},strict=False)
    # Arm/pose values span a new distribution. Preserve the base at its former
    # mean arm context and allow new arm dependence to be learned through PPO.
    columns=[]
    for start,width,indices in [(18,20,range(12,18)),(78,24,range(16,22)),(150,23,range(16,22)),
                                 (228,7,range(7)),(252,7,range(7))]:
        columns += [start+frame*width+i for frame in range(3) for i in indices]
    with torch.no_grad():
        policy.actor[0].weight[:,columns]=0
        output=next(layer for layer in reversed(policy.actor) if isinstance(layer,torch.nn.Linear))
        output.weight[16:22]=0;output.bias[16:22]=0
        output.bias[17]=torch.atanh(output.bias.new_tensor(-.8))
        output.bias[18]=torch.atanh(output.bias.new_tensor(.8))
        if hasattr(policy,'log_std'):policy.log_std[16:22]=torch.log(policy.log_std.new_tensor(.25))
        else:policy.std[16:22]=.25
        normalizer=policy.actor_obs_normalizer
        normalizer._mean[:,columns]=0
        normalizer._std[:,columns]=1
        normalizer._var[:,columns]=1
        normalizer.count.fill_(1000000)
    return {'source_checkpoint':str(Path(checkpoint).resolve()),'source_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            'arm_outputs_reset':True,'arm_pose_input_columns_reset':sorted(set(columns)),
            'optimizer_reset':True,'status':'initialization_only_not_approved'}


def configure_standstill_refinement(env_cfg):
    from isaaclab.managers import RewardTermCfg
    from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp
    env_cfg.rewards.stationary_base_motion=RewardTermCfg(func=mdp.stationary_base_motion_l2,weight=-100.)
    env_cfg.rewards.wheel_standstill.weight=-.2
    env_cfg.rewards.wheel_standstill.params.update(linear_threshold=1e-6,yaw_threshold=1e-6,max_cost=.5)


def configure_base_home_training(env_cfg):
    """A component curriculum changes arm goals, never the physical actuator."""
    command=env_cfg.commands.ee_pose
    if not getattr(command,'workspace_file',None) or not 0.<command.workspace_fraction<=1.:
        raise ValueError('Base qualification requires a configured folded workspace')
    command.home_fraction=1.
    command.boundary_fraction=0.
    env_cfg.wf_base_home_training=True


def configure_continuous_refinement(env_cfg,agent_cfg):
    """Keep the trained controller; use the repository's standard PPO settings.

    The arm remains physically free and tracks independently sampled goals.
    This profile changes neither reward weights nor actuator targets.
    """
    command=env_cfg.commands.ee_pose
    if not getattr(command,'workspace_file',None) or not 0.<command.workspace_fraction<=1. or command.home_fraction>=1.:
        raise ValueError('Continuous coordination refinement needs real moving-arm goals')
    algorithm=agent_cfg.algorithm
    algorithm.learning_rate=3e-4
    algorithm.schedule='adaptive'
    algorithm.entropy_coef=.005
    algorithm.num_learning_epochs=5
    algorithm.num_mini_batches=4
    agent_cfg.save_interval=500
    env_cfg.wf_continuous_refinement=True


def configure_unified_locomotion(env_cfg,lateral_limit):
    """Train one policy: rewards specify outcomes, never a gait or contact schedule."""
    if not 0.<lateral_limit<=.3:raise ValueError('Initial lateral curriculum requires a limit in (0,.3] m/s')
    from isaaclab.managers import RewardTermCfg,SceneEntityCfg
    from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import WHEEL_BODIES,LEG_JOINTS
    from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp
    env_cfg.commands.base_velocity.ranges.lin_vel_y=(-lateral_limit,lateral_limit)
    # These legacy Flat objectives specify a wheel-only solution. In this
    # training profile the network is free to discover rolling and stepping.
    for name in ('wheel_contact','wheel_load_margin','wheel_clearance','wheel_rolling'):
        setattr(env_cfg.rewards,name,None)
    env_cfg.rewards.total_support=RewardTermCfg(func=mdp.total_support_deficit,weight=-2.,params={
        'sensor_cfg':SceneEntityCfg('contact_forces',body_names=WHEEL_BODIES,preserve_order=True),
        'required_force':.6*44.5985*9.81})
    env_cfg.rewards.track_lin_vel_xy_exp=RewardTermCfg(func=mdp.track_velocity_xy_exp,weight=3.,params={
        'command_name':'base_velocity','std_x':min(.5,max(.15,.5*max(abs(v) for v in env_cfg.commands.base_velocity.ranges.lin_vel_x))),
        'std_y':max(.05,lateral_limit)})
    env_cfg.rewards.leg_posture.weight=-.05
    env_cfg.rewards.wheel_camber.weight=-.5
    env_cfg.rewards.leg_acceleration=RewardTermCfg(func=mdp.joint_acceleration_clipped_l2,weight=-1e-7,
        params={'asset_cfg':SceneEntityCfg('robot',joint_names=LEG_JOINTS,preserve_order=True),'limit':300.})
    env_cfg.rewards.leg_action_rate=RewardTermCfg(func=mdp.leg_action_rate_l2,weight=-.05)
    env_cfg.rewards.leg_action_curvature=RewardTermCfg(func=mdp.leg_action_curvature,weight=-.05)
    configure_standstill_refinement(env_cfg)


def configure_mild_terrain(env_cfg):
    """Gentle geometry curriculum; preserve the existing actor/action contract."""
    from isaaclab.managers import RewardTermCfg,CurriculumTermCfg,SceneEntityCfg
    from isaaclab.sensors import RayCasterCfg,patterns
    from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import BASE_BODY
    from LeggedManip_Lab.assets.wf_arm_tbot.mild_terrain import mild_terrain_generator
    from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp
    env_cfg.scene.terrain.terrain_type='generator'
    env_cfg.scene.terrain.terrain_generator=mild_terrain_generator()
    env_cfg.scene.terrain.max_init_terrain_level=0
    env_cfg.scene.height_scanner=RayCasterCfg(prim_path='{ENV_REGEX_NS}/Robot/'+BASE_BODY,
        offset=RayCasterCfg.OffsetCfg(pos=(0.,0.,10.)),ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=.1,size=(.4,.3)),mesh_prim_paths=['/World/ground'],
        update_period=.02,debug_vis=False)
    env_cfg.rewards.base_height=RewardTermCfg(func=mdp.terrain_relative_base_height_l2,weight=-20.,
        params={'sensor_cfg':SceneEntityCfg('height_scanner'),'target_height':.5})
    env_cfg.curriculum.terrain_levels=CurriculumTermCfg(func=mdp.mild_terrain_levels)


def initialize_lateral_inputs(policy,lateral_limit=.1):
    """Enable a previously unused input without disturbing the learned zero-vy map."""
    import torch
    columns=[220,223,226]
    actor=policy.actor.base if hasattr(policy.actor,'base') else policy.actor
    if hasattr(actor,'core'):actor=actor.core
    with torch.no_grad():
        actor[0].weight[:,columns]=0.
        normalizer=policy.actor_obs_normalizer
        normalizer._mean[:,columns]=0.
        sigma=max(.01,lateral_limit/math.sqrt(3.))
        normalizer._std[:,columns]=sigma
        normalizer._var[:,columns]=sigma*sigma
        if hasattr(policy,'critic_obs_normalizer'):
            critic_norm=policy.critic_obs_normalizer
            critic_norm._mean[:,74]=0.;critic_norm._std[:,74]=sigma;critic_norm._var[:,74]=sigma*sigma
            policy.critic[0].weight[:,74]=0.
    return {'command_columns_reset':columns,'gait_schedule':None,'runtime_action_override':False}


def configure_transfer_profile(env_cfg, task, stage):
    """Preserve a validated base controller while learning WBC height coupling."""
    if "-WBC" not in task or stage != "wbc":
        raise ValueError("The WF transfer profile requires the WBC task and stage")
    env_cfg.rewards.leg_posture.weight = -.8
    env_cfg.rewards.wheel_slip.weight = -5.


def configure_support_reserve(env_cfg, minimum_force):
    if not 5. < minimum_force <= 100.:
        raise ValueError("WF wheel load reserve must be in (5, 100] N")
    env_cfg.rewards.wheel_load_margin.params["minimum_force"] = float(minimum_force)


def save_source_snapshot(log_dir):
    """Keep the exact reward/controller source beside each new WF checkpoint."""
    root = Path(__file__).resolve().parents[2]
    output = Path(log_dir) / "code"
    patterns = [
        "source/LocoMani-WFArm/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/wf_arm_tbot/**/*.py",
        "source/LocoMani-WFArm/LeggedManip_Lab/assets/wf_arm_tbot/*.py",
        "scripts/rsl_rl/*.py", "scripts/wf_quality.py", "scripts/evaluate_wf.py", "scripts/train_wf_sequence.py",
        "scripts/wf_physics.py", "scripts/wf_velocity_consistency.py",
        "mujoco/deploy/deploy_mujoco/wf_arm_tbot/*.py", "wf-arm-tbot/config/*.json",
        "data/wf_arm_workspace*.json", "scripts/build_wf_arm_workspace.py",
        "scripts/train_wf_workspace.py", "scripts/evaluate_wf_workspace.py", "scripts/wf_workspace.py",
        "scripts/pretrain_wf_arm_workspace.py", "scripts/wf_arm_supervision.py", "scripts/rsl_rl/wf_rehearsal.py",
        "scripts/prepare_wf_workspace_candidate.py",
        "scripts/collect_wf_workspace_labels.py",
        "scripts/label_wf_workspace_replay.py",
        "scripts/initialize_wf_split_actor.py",
        "scripts/initialize_wf_privileged_teacher.py",
        "scripts/initialize_wf_residual_arm.py",
        "scripts/wf_arm_differential.py", "scripts/pretrain_wf_residual_arm.py",
        "scripts/distill_wf_privileged_teacher.py",
        "scripts/wf_teacher_observation.py",
        "scripts/continue_wf_teacher_student.py",
        "scripts/continue_wf_supervised.py",
        "scripts/refine_wf_stationary_actor.py", "scripts/run_wf_temporal_pilot.py",
        "scripts/upgrade_wf_cartesian_actor.py",
        "scripts/collect_wf_cartesian_states.py",
        "scripts/wf_velocity_replay.py", "scripts/collect_wf_velocity_replay.py",
        "scripts/pretrain_wf_velocity_estimator.py", "scripts/run_wf_velocity_candidate.py",
        "scripts/audit_wf_checkpoint.py",
        "scripts/wf_sensor_noise.py", "scripts/calibrate_wf_wheel_bias.py",
        "scripts/wf_mujoco_training.py", "scripts/train_wf_mujoco.py",
        "scripts/train_wf_td3_mujoco.py",
        "scripts/run_wf_td3_candidate.py",
        "scripts/wf_mixed_training.py",
        "scripts/wf_standstill.py", "scripts/wf_eval_history.py",
        "scripts/wf_locomotion.py",
        "scripts/wf_robustness.py", "scripts/evaluate_wf_cartesian.py",
        "scripts/evaluate_wf_cartesian_isaac.py",
        "scripts/evaluate_wf_cartesian_paths.py",
        "scripts/prepare_wf_combined_candidate.py", "scripts/continue_wf_whole_robot.py",
        "wf-arm-tbot/urdf/wf-arm-tbot_isaaclab.urdf", "wf-arm-tbot/provenance/manifest.json",
    ]
    hashes = {}
    for pattern in patterns:
        for source in root.glob(pattern):
            relative = source.relative_to(root)
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            hashes[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    (output / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")


def configure_stage(env_cfg, task, stage, speed_limit, yaw_limit=None):
    if not task.startswith("WF-ARM-TBOT-"):
        raise ValueError("WF training profiles require a WF-ARM-TBOT task")
    if stage == "wbc" and "-WBC" not in task:
        raise ValueError("The WBC profile requires the WBC task")
    if stage in ("stable", "speed") and "-Flat" not in task:
        raise ValueError("The Flat profiles require the Flat task")
    if not 0 < speed_limit <= 1.0:
        raise ValueError("This sequence validates speeds in (0, 1.0] m/s")
    if stage == "stable" and speed_limit != 0.2:
        raise ValueError("Stable Flat uses a fixed 0.2 m/s limit before the speed curriculum")
    if yaw_limit is None:
        yaw_limit = min(0.6, 0.2 + 0.5 * (speed_limit - 0.2))
    if not 0. < yaw_limit <= .6:
        raise ValueError("WF yaw limit must be in (0, 0.6] rad/s")
    velocity = env_cfg.commands.base_velocity
    velocity.ranges.lin_vel_x = (-speed_limit, speed_limit)
    velocity.ranges.lin_vel_y = (0.0, 0.0)
    velocity.ranges.ang_vel_z = (-yaw_limit, yaw_limit)
    velocity.rel_standing_envs = 0.3
    # A 0.5 m/s tracking kernel is too broad for a +/-0.2 m/s first stage:
    # standing still would retain most of the tracking reward. Keep a useful
    # gradient at low speed, and widen the tolerance with the command range.
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = min(.5, max(.15, .5 * speed_limit))
    env_cfg.rewards.track_ang_vel_z_exp.params["std"] = min(.4, max(.15, .5 * yaw_limit))
    env_cfg.rewards.track_ang_vel_z_exp.weight = 3.0
    env_cfg.rewards.tcp_position.params["std"] = .10
    env_cfg.rewards.tcp_orientation.weight = -2.
    env_cfg.rewards.gripper_opening.params["std"] = .01
    if "-Flat" in task:
        # Large learned leg offsets can preserve PhysX contact yet unload a
        # tire during MuJoCo skid turns. Prefer the verified home stance;
        # keep residual leg motion available for load and arm compensation.
        env_cfg.rewards.leg_posture.weight = -.8
    # The external sequence advances only after independent rollout acceptance.
    # It restarts the environment at each approved limit and records this range
    # in params/env.yaml; no reward-only timer can silently unlock a new speed.
    return yaw_limit
