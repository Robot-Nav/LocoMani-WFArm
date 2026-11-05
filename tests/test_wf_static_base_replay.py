"""Static retention excludes moving commands, stale references and eval data."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
from build_wf_static_base_replay import select_static_states
from wf_rehearsal import load_static_base_replay


def replay(tmp_path,observations=None,seeds=(73157,)):
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'fixed neural reference')
    params=tmp_path/'params';params.mkdir(exist_ok=True)
    for name in ['env.yaml','agent.yaml']:(params/name).write_text('immutable configuration')
    path=tmp_path/'observations.npz'
    np.savez_compressed(path,observations=np.zeros((64,273),np.float32) if observations is None else observations)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    metadata=dict(status='fixed_static_base_replay_training_only',selection_protocol='wf_measured_static_base_states_v1',
        split='training',label_channels_are_not_policy_inputs=True,checkpoint_sha256=sha(checkpoint),
        replay_sha256=sha(path),source_seeds=list(seeds),rows=64,
        reference_configuration_sha256={name:sha(params/name) for name in ['env.yaml','agent.yaml']})
    path.with_suffix('.metadata.json').write_text(json.dumps(metadata))
    return checkpoint,path


def test_static_replay_preserves_only_deployable_inputs_and_releases_braking_states(tmp_path):
    checkpoint,path=replay(tmp_path)
    obs,record=load_static_base_replay(path,checkpoint,'cpu')
    assert obs.shape==(64,273) and not record['inference_reference']
    assert record['unqualified_braking_states_released']
    assert record['leg_weight']<=50 and record['wheel_weight']<=50


@pytest.mark.parametrize('kind',['moving','arm_extended','evaluation_seed','stale_configuration'])
def test_bad_static_retention_context_is_rejected(tmp_path,kind):
    obs=np.zeros((64,273),np.float32)
    if kind=='moving':obs[:,225]=.2
    if kind=='arm_extended':obs[:,70]=.1
    checkpoint,path=replay(tmp_path,obs,seeds=(42,) if kind=='evaluation_seed' else (73157,))
    if kind=='stale_configuration':(tmp_path/'params/env.yaml').write_text('a different physics step')
    with pytest.raises(ValueError):load_static_base_replay(path,checkpoint,'cpu')


def test_static_selection_aligns_before_action_observations_with_completed_physics():
    steps=120;ids=np.tile(np.arange(6),steps)
    obs=np.zeros((steps*6,273),np.float32)
    data=dict(observations=obs,velocity_targets=np.zeros((len(obs),3)),environment_ids=ids)
    trace=dict(time=np.arange(steps)*.02,force_z=np.full((steps,6,4),125.),base_up_z=np.ones((steps,6)))
    trace['force_z'][99,0]=0.
    assert select_static_states(data,trace,'mujoco').sum()==120
    assert select_static_states(data,trace,'isaac').sum()==119
    data['observations'][606,225]=.2
    assert select_static_states(data,trace,'mujoco').sum()==119
    assert select_static_states(data,trace,'isaac').sum()==118
