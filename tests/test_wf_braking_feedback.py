"""Training labels cannot be substituted for independent policy acceptance."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from refine_wf_braking_feedback import load_training


def test_failed_or_changed_physics_teacher_cannot_supply_braking_labels(tmp_path):
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'bounded-test-checkpoint')
    path=tmp_path/'labels.npz'
    np.savez(path,observations=np.zeros((40,273),np.float32),targets=np.zeros((40,16),np.float32),
        velocity_targets=np.zeros((40,3),np.float32),environment_ids=np.repeat([0,1],20))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    metadata=dict(status='static_support_training_only_not_acceptance',checkpoint_sha256=sha(checkpoint),
        seed=73171,backend='mujoco',replay_sha256=sha(path),static_support_relaxation=.04)
    metadata_path=path.with_suffix('.metadata.json');metadata_path.write_text(json.dumps(metadata))
    report_path=path.with_suffix('.json');report_path.write_text(json.dumps(dict(passed=True,acceptance_eligible=False)))
    x,v,y,held,record=load_training(path,checkpoint,True)
    assert x.shape==(40,273) and held.sum()==20 and record['source_seed']!=42
    report_path.write_text(json.dumps(dict(passed=False,acceptance_eligible=False)))
    with pytest.raises(ValueError,match='successful'):load_training(path,checkpoint,True)
    report_path.write_text(json.dumps(dict(passed=True,acceptance_eligible=False)))
    metadata['diagnostic_physics_dt']=.0005;metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='unchanged-physics'):load_training(path,checkpoint,True)
    metadata.pop('diagnostic_physics_dt');metadata['seed']=42;metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='independent seed'):load_training(path,checkpoint,True)


def test_velocity_labels_require_body_com_frame_and_remain_outside_inputs(tmp_path):
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'bounded-test-checkpoint')
    path=tmp_path/'velocity.npz';observations=np.zeros((40,273),np.float32);observations[:,225]=.2
    np.savez(path,observations=observations,velocity_targets=np.ones((40,3),np.float32),environment_ids=np.repeat([0,1],20))
    metadata=dict(status='state_estimator_training_data_only_not_acceptance',
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),seed=73181,backend='mujoco',
        target_frame='root_com_linear_velocity_in_body_frame_m_s',stored_observations_match_actor_inputs=True,
        label_channels_are_not_policy_inputs=True)
    metadata_path=path.with_suffix('.metadata.json');metadata_path.write_text(json.dumps(metadata))
    x,v,y,held,record=load_training(path,checkpoint,False)
    assert x.shape[1]==273 and v.shape[1]==3 and y is None
    metadata['target_frame']='world_linear_velocity';metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='physical body COM'):load_training(path,checkpoint,False)
