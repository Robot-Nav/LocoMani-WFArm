"""Persist physical state-estimation labels without changing rollout actions."""
import hashlib,json
from pathlib import Path
import numpy as np


def save_velocity_replay(args,records):
    if not records:return
    arrays={key:np.concatenate([entry[key] for entry in records],axis=0) for key in records[0]}
    if arrays['observations'].shape[1]!=273 or arrays['velocity_targets'].shape[1]!=3:
        raise ValueError('Velocity replay must contain 273 proprioceptive policy values and three body-COM velocities')
    if not all(np.isfinite(value).all() for value in arrays.values()):raise ValueError('Non-finite state-estimation replay')
    path=Path(args.collect_velocity_replay);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**arrays)
    metadata={'status':'state_estimator_training_data_only_not_acceptance','backend':args.backend,
        'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'seed':args.seed,'rows':len(arrays['observations']),'environment_count':int(len(np.unique(arrays['environment_ids']))),
        'target_frame':'root_com_linear_velocity_in_body_frame_m_s','external_observation_dim':273,
        'diagnostic_sensor_noise_scale':float(getattr(args,'diagnostic_sensor_noise_scale',0.)),
        'stored_observations_match_actor_inputs':True,
        'label_channels_are_not_policy_inputs':True,'workspace_sha256':getattr(args,'_workspace_sha256',None)}
    path.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'velocity_dataset':str(path),'rows':metadata['rows']}),flush=True)
