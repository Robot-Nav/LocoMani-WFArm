"""Versioned numerical integration settings; physical robot gains stay fixed."""
import math
import hashlib
from pathlib import Path

PROFILES={
    'pgs_1ms_v1':dict(physics_dt_s=.001,decimation=20,solver_type=0,position_iterations=64,velocity_iterations=4),
    'pgs_half_ms_v1':dict(physics_dt_s=.0005,decimation=40,solver_type=0,position_iterations=64,velocity_iterations=4),
}


def apply_isaac_physics_profile(cfg,name):
    """Explicit opt-in. Policy commands and observations remain at 50 Hz."""
    if name not in PROFILES:raise ValueError('Unknown WF numerical physics profile')
    profile=PROFILES[name]
    cfg.wf_isaac_physics_profile=name
    cfg.sim.dt=profile['physics_dt_s'];cfg.decimation=profile['decimation']
    cfg.sim.render_interval=cfg.decimation
    cfg.sim.physx.solver_type=profile['solver_type']
    props=cfg.scene.robot.spawn.articulation_props
    props.solver_position_iteration_count=profile['position_iterations']
    props.solver_velocity_iteration_count=profile['velocity_iterations']
    cfg.scene.contact_forces.update_period=cfg.sim.dt
    cfg.scene.contact_forces.history_length=cfg.decimation


def validate_saved_physics(saved):
    """Refuse implicit changes to old checkpoints or unversioned substeps."""
    dt=float(saved['sim']['dt']);decimation=int(saved['decimation'])
    if not math.isclose(dt*decimation,.02,rel_tol=0,abs_tol=1e-9):
        raise ValueError('WF policy/control history must remain at 50Hz')
    name=saved.get('wf_isaac_physics_profile')
    if name is None:
        if dt!=.005 or decimation!=4:raise ValueError('Nonlegacy physics substeps require a versioned WF profile')
        return None
    if name not in PROFILES:raise ValueError('Unknown saved WF numerical physics profile')
    expected=PROFILES[name]
    props=saved['scene']['robot']['spawn']['articulation_props']
    sensor=saved['scene']['contact_forces']
    if (dt!=expected['physics_dt_s'] or decimation!=expected['decimation']
            or saved['sim']['physx']['solver_type']!=expected['solver_type']
            or props['solver_position_iteration_count']!=expected['position_iterations']
            or props['solver_velocity_iteration_count']!=expected['velocity_iterations']
            or sensor['history_length']!=decimation
            or not math.isclose(float(sensor['update_period']),dt,rel_tol=0,abs_tol=1e-12)):
        raise ValueError('Saved WF physics profile differs from its integration/contact contract')
    return name


def restore_saved_isaac_physics(cfg,saved):
    """Play/evaluation restores the exact saved solver, including legacy runs."""
    name=validate_saved_physics(saved)
    if name is not None:
        apply_isaac_physics_profile(cfg,name)
        return
    if hasattr(cfg,'wf_isaac_physics_profile'):delattr(cfg,'wf_isaac_physics_profile')
    cfg.sim.dt=float(saved['sim']['dt']);cfg.decimation=int(saved['decimation'])
    cfg.sim.render_interval=cfg.decimation
    cfg.scene.contact_forces.update_period=cfg.sim.dt
    cfg.scene.contact_forces.history_length=cfg.decimation
    physics=saved['sim'].get('physx',{})
    if 'solver_type' in physics:cfg.sim.physx.solver_type=physics['solver_type']
    props=saved.get('scene',{}).get('robot',{}).get('spawn',{}).get('articulation_props',{}) or {}
    for key in ['solver_position_iteration_count','solver_velocity_iteration_count']:
        if props.get(key) is not None:setattr(cfg.scene.robot.spawn.articulation_props,key,props[key])


def evaluation_fingerprint(checkpoint,asset_path=None):
    checkpoint=Path(checkpoint)
    sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    result=dict(checkpoint_sha256=sha(checkpoint),
        configuration_sha256={name:sha(checkpoint.parent/'params'/name) for name in ['env.yaml','agent.yaml']})
    if asset_path is not None:result['robot_asset_sha256']=sha(asset_path)
    return result


def validate_evaluation_physics(saved,report,checkpoint,backend):
    """New profiles cannot be approved using stale or different solver evidence."""
    name=validate_saved_physics(saved)
    if name is None:return
    asset=saved.get('scene',{}).get('robot',{}).get('spawn',{}).get('asset_path')
    current=evaluation_fingerprint(checkpoint,asset)
    expected=report.get('evaluation_fingerprint')
    if expected!=current and not _path_relocation_equivalent(expected,current,checkpoint):
        raise ValueError('Physical evidence does not identify the current weights, configuration and robot asset')
    physics=report.get('physics') or {}
    if not math.isclose(float(physics.get('policy_dt_s',-1)),.02,rel_tol=0,abs_tol=1e-9):
        raise ValueError('Physical evidence uses a different control period')
    if backend=='isaac':
        expected=PROFILES[name]
        if (physics.get('engine')!='PhysX' or physics.get('solver')!='PGS'
                or physics.get('position_iterations')!=expected['position_iterations']
                or physics.get('velocity_iterations')!=expected['velocity_iterations']
                or not math.isclose(float(physics.get('physics_dt_s',-1)),expected['physics_dt_s'],rel_tol=0,abs_tol=1e-12)):
            raise ValueError('Isaac evidence does not use the exact saved numerical integration profile')
    elif backend=='mujoco':
        if physics.get('engine')!='MuJoCo' or not math.isclose(float(physics.get('physics_dt_s',-1)),.005,rel_tol=0,abs_tol=1e-12):
            raise ValueError('MuJoCo evidence differs from the canonical independent model timestep')
    else:raise ValueError('Unknown physical evidence backend')


def _path_relocation_equivalent(expected,current,checkpoint):
    """Recognize recorded path-only config edits without rewriting old evidence.

    Model, robot asset and all other fingerprint fields must still match.
    This does not approve parameter changes or claim a new physical evaluation.
    """
    if not isinstance(expected,dict):return False
    old=dict(expected);new=dict(current)
    old_config=old.pop('configuration_sha256',{})
    new_config=new.pop('configuration_sha256',{})
    if old!=new or old_config.keys()!=new_config.keys():return False
    import json
    root=Path(__file__).resolve().parents[1]
    receipt=root/'docs/maintenance/path_migration_2026-11-03.json'
    if not receipt.is_file():return False
    records=json.loads(receipt.read_text()).get('path_only_files',{})
    for name,digest in old_config.items():
        if digest==new_config[name]:continue
        try:relative=str((Path(checkpoint).parent/'params'/name).resolve().relative_to(root))
        except ValueError:return False
        entry=records.get(relative,{})
        if entry.get('before_sha256')!=digest or entry.get('after_sha256')!=new_config[name]:return False
    return True
