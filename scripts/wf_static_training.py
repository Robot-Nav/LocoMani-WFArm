"""Static inverse-load labels for training collection, never policy inference."""
import hashlib
import json
from pathlib import Path

import numpy as np


def support_training_actions(args, observations, actions, velocity, environment_ids=None,measured_velocity=None):
    if not getattr(args, 'collect_static_support', None):
        raise ValueError('Static support labels require an explicit training collection')
    if not hasattr(args, '_static_support_target'):
        document = json.loads(Path(args.static_support_reference).read_text())
        stance = next(row for row in document['results'] if row['root_height_m'] == .5)
        if not stance['geometrically_feasible'] or not stance['static_load_check']['within_existing_leg_target_range']:
            raise ValueError('Static reference must respect the physical leg limits')
        args._static_support_target = np.r_[stance['static_load_check']['required_leg_target_normalized'], np.zeros(4)].astype(np.float32)
        args._static_support_records = []
    observations, actions, velocity = map(np.asarray, (observations, actions, velocity))
    if observations.shape != (len(actions), 273) or actions.shape[1:] != (23,):
        raise ValueError('Expected deployable observations and 23 neural actions')
    ids = np.arange(len(actions), dtype=np.int32) if environment_ids is None else np.asarray(environment_ids)
    stopped = np.abs(velocity).max(-1) < 1e-6
    result = actions.copy()
    if stopped.any():
        target = np.tile(args._static_support_target, (int(stopped.sum()), 1))
        alpha=float(getattr(args,'static_support_relaxation',1.))
        target=(1-alpha)*observations[stopped,196:212]+alpha*target
        row=dict(observations=observations[stopped].copy(),targets=target,
            environment_ids=ids[stopped].copy())
        if measured_velocity is not None:row['velocity_targets']=np.asarray(measured_velocity)[stopped].copy()
        args._static_support_records.append(row)
        result[stopped, :16] = target
    return result


def save_support_training(args):
    records = getattr(args, '_static_support_records', [])
    if not records:
        raise ValueError('Static training collection produced no stopped states')
    arrays = {key: np.concatenate([row[key] for row in records]) for key in records[0]}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Non-finite static training labels')
    path = Path(args.collect_static_support)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    metadata = dict(status='static_support_training_only_not_acceptance', backend=args.backend,
        seed=args.seed, checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        reference=str(args.static_support_reference.resolve()),
        reference_sha256=hashlib.sha256(args.static_support_reference.read_bytes()).hexdigest(),
        replay_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=len(arrays['observations']),
        actor_input_dim=273, arm_motor_override=False, physical_arm_constrained=False,
        static_base_motor_override_for_training_collection=True, runtime_override=False)
    metadata['diagnostic_solver_velocity_iterations']=getattr(args,'diagnostic_isaac_velocity_iterations',None)
    metadata['diagnostic_solver_position_iterations']=getattr(args,'diagnostic_isaac_position_iterations',None)
    metadata['diagnostic_solver_type']=getattr(args,'diagnostic_isaac_solver_type',None)
    metadata['diagnostic_physics_dt']=getattr(args,'diagnostic_isaac_physics_dt',None)
    metadata['static_reference_probe']=getattr(args,'static_reference_probe',False)
    metadata['static_support_relaxation']=float(getattr(args,'static_support_relaxation',1.))
    path.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata
