"""Shared folded-home rollout commands and additional physical acceptance gates."""
import json,sys
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import build_model

PROTOCOL='wf_quality_v5_folded_workspace_both_yaw'

class ConfigLoader(yaml.SafeLoader):pass
ConfigLoader.add_constructor('tag:yaml.org,2002:python/tuple',lambda loader,node:loader.construct_sequence(node))
ConfigLoader.add_constructor('tag:yaml.org,2002:python/object/apply:builtins.slice',lambda loader,node:loader.construct_sequence(node))


def references(args,time_s):
    if not hasattr(args,'_workspace_goals'):
        cfg=yaml.load((Path(args.checkpoint).parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
        command=cfg['commands']['ee_pose']
        bank=json.loads(Path(command['workspace_file']).read_text());goals=np.asarray(bank['joint_goals'])
        poses=np.asarray(bank['goal_poses']);extremes=[]
        for i in range(3):extremes.extend([int(poses[:,i].argmin()),int(poses[:,i].argmax())])
        chosen=[];rng=np.random.default_rng(args.seed)
        for seed in range(args.seeds):
            chosen.append(0)
            chosen.extend(extremes[(seed*5+c)%6] if seed<2 else int(rng.integers(1,len(goals))) for c in range(5))
        if getattr(args,'workspace_coverage',False):
            order=rng.permutation(len(goals))
            chosen=np.resize(order,6*args.seeds).tolist()
        args._workspace_goals=torch.tensor(goals[chosen]*command['workspace_fraction'],dtype=torch.float64)
        if getattr(args,'base_home_only',False):
            # Component qualification only: normal neural arm control and mass,
            # but no moving-arm task before the free base has qualified.
            args._workspace_goals.zero_()
        r=build_model.robot
        args._workspace_kinematics=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
        args._workspace_fraction=command['workspace_fraction']
        args._workspace_action_mapping=cfg['actions']['arm'].get('mapping','clipped_zero_v1')
        args._workspace_home_follow=command.get('home_follow_base',False)
        args._workspace_path_duration=float(command.get('path_duration_s',5.))
        if getattr(args,'static_reference_probe',False):args._workspace_path_duration=1.
        args._workspace_cycle_s=4*args._workspace_path_duration
        args._workspace_file=str(Path(command['workspace_file']).resolve())
        args._workspace_sha256=__import__('hashlib').sha256(Path(command['workspace_file']).read_bytes()).hexdigest()
    duration=args._workspace_path_duration
    outward=np.clip((time_s-1)/duration,0,1);outward=outward*outward*(3-2*outward)
    inward=np.clip((time_s-2*duration)/duration,0,1);inward=inward*inward*(3-2*inward)
    q=args._workspace_goals*(outward*(1-inward))
    args._workspace_joint_reference=q.numpy()
    return q.numpy(),args._workspace_kinematics.forward(q).numpy()


def finish(args,result,quality):
    samples=quality.samples;times=np.array([float(s['time']) for s in samples])
    joints=np.stack([s['arm_joint_position'] for s in samples])
    targets=np.stack([s['arm_target'] for s in samples])
    if 'arm_reference_position_residual' in samples[0]:
        keep=times>=2.
        position=np.stack([s['arm_reference_position_residual'] for s in samples])[keep]
        orientation=np.stack([s['arm_reference_orientation_residual'] for s in samples])[keep]
        result['planning_diagnostics']={
            'max_environment_position_rms_m':float(np.sqrt(np.mean(position**2,axis=0)).max()),
            'position_p99_m':float(np.quantile(position,.99)),
            'position_max_m':float(position.max()),
            'max_environment_orientation_rms_rad':float(np.sqrt(np.mean(orientation**2,axis=0)).max()),
            'position_above_1cm_fraction':float(np.mean(position>.01)),
            'changes_physical_acceptance_gates':False}
        if 'base_height' in samples[0]:
            height=np.stack([s['base_height'] for s in samples])[keep]
            worst=int(np.argmax(np.mean(position**2,axis=0)))
            result['planning_diagnostics'].update(worst_position_environment_index=worst,
                worst_position_environment_base_height_p01_p50_p99_m=np.quantile(height[:,worst],[.01,.5,.99]).tolist())
    duration=getattr(args,'_workspace_path_duration',5.)
    final=times>=3*duration+2.
    if not final.any():raise ValueError('Folded workspace validation requires the full return-home hold (duration >=20s)')
    home_rms=float(np.sqrt(np.mean(joints[final]**2,axis=0)).max())
    startup=(times>=.2)&(times<=1.)
    startup_rms=float(np.sqrt(np.mean(joints[startup]**2,axis=0)).max())
    elapsed=np.diff(times)[:,None,None]
    maxrate=float(np.max(np.abs(np.diff(targets,axis=0))/elapsed))
    collisions=np.stack([s['arm_contact_force'] for s in samples])
    maxforce=float(collisions[times>=.3].max())
    initial=float(getattr(args,'_initial_arm_max',float('inf')))
    gates={'folded_initialization':initial<=1e-6,'startup_folded_hold':startup_rms<=.08,'return_to_folded_joint_rms':home_rms<=.08,
           'arm_target_rate_limit':maxrate<=.80001,'no_arm_collision':maxforce<=10.}
    result['folded_metrics']={'initial_arm_max_abs_rad':initial,'return_home_joint_rms_rad':home_rms,
        'startup_hold_joint_rms_rad':startup_rms,
        'return_home_joint_rms_by_environment_rad':np.sqrt(np.mean(joints[final]**2,axis=0)).tolist(),
        'max_arm_target_rate_rad_s':maxrate,'max_arm_contact_force_n':maxforce}
    result['folded_gates']=gates;result['gates'].update(gates)
    result['passed']=result['passed'] and all(gates.values())
    result['evaluation_protocol']=PROTOCOL if getattr(args,'_workspace_home_follow',False) else 'wf_quality_v4_folded_workspace_both_yaw'
    result['home_command_follows_base']=getattr(args,'_workspace_home_follow',False)
    result['workspace_fraction']=args._workspace_fraction
    result['workspace_file']=getattr(args,'_workspace_file',None)
    result['workspace_sha256']=getattr(args,'_workspace_sha256',None)
    result['arm_action_mapping']=args._workspace_action_mapping
    result['notes']=f'Folded reset; hold 1s; outward over {duration}s; return starts at {2*duration}s and ends at {3*duration}s. Final folded hold required. Track every sample after 2s; include all transitions. Six tasks, both yaw signs required.'
    if getattr(args,'strict_standstill',False):
        from wf_standstill import strict_short
        result=strict_short(result,quality)
    return result
