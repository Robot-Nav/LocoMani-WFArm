"""Numerical convergence profiles preserve control timing and old checkpoints."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wf_physics import PROFILES,apply_isaac_physics_profile,restore_saved_isaac_physics,validate_saved_physics,evaluation_fingerprint,validate_evaluation_physics


def configuration():
    return NS(sim=NS(dt=.005,render_interval=4,physx=NS(solver_type=1)),decimation=4,
        scene=NS(robot=NS(spawn=NS(articulation_props=NS(solver_position_iteration_count=8,solver_velocity_iteration_count=4))),
                 contact_forces=NS(update_period=.005,history_length=4)))


def saved(name):
    p=PROFILES[name]
    return dict(wf_isaac_physics_profile=name,decimation=p['decimation'],
        sim=dict(dt=p['physics_dt_s'],physx=dict(solver_type=p['solver_type'])),
        scene=dict(robot=dict(spawn=dict(articulation_props=dict(solver_position_iteration_count=p['position_iterations'],solver_velocity_iteration_count=p['velocity_iterations']))),
                   contact_forces=dict(update_period=p['physics_dt_s'],history_length=p['decimation'])))


@pytest.mark.parametrize('name',list(PROFILES))
def test_profile_keeps_sensor_window_and_policy_timing_and_restores_exactly(name):
    cfg=configuration();apply_isaac_physics_profile(cfg,name)
    assert cfg.sim.dt*cfg.decimation==pytest.approx(.02)
    assert cfg.scene.contact_forces.history_length*cfg.scene.contact_forces.update_period==pytest.approx(.02)
    assert cfg.sim.physx.solver_type==0
    restored=configuration();restore_saved_isaac_physics(restored,saved(name))
    assert vars(restored.sim)==vars(cfg.sim)
    assert restored.decimation==cfg.decimation
    assert vars(restored.scene.robot.spawn.articulation_props)==vars(cfg.scene.robot.spawn.articulation_props)


def test_legacy_solver_is_restored_after_new_profile_without_reinterpreting_weights():
    cfg=configuration();apply_isaac_physics_profile(cfg,'pgs_half_ms_v1')
    restore_saved_isaac_physics(cfg,dict(sim=dict(dt=.005,physx=dict(solver_type=1)),decimation=4,
        scene=dict(robot=dict(spawn=dict(articulation_props=dict(solver_position_iteration_count=8,solver_velocity_iteration_count=4))))))
    assert (cfg.sim.dt,cfg.decimation,cfg.sim.physx.solver_type)==(.005,4,1)
    assert cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count==8
    assert not hasattr(cfg,'wf_isaac_physics_profile')


def test_partial_unversioned_or_corrupt_contracts_are_rejected():
    with pytest.raises(ValueError,match='versioned'):validate_saved_physics(dict(sim=dict(dt=.001),decimation=20))
    bad=saved('pgs_half_ms_v1');bad['decimation']=4
    with pytest.raises(ValueError,match='50Hz'):validate_saved_physics(bad)
    bad=saved('pgs_half_ms_v1');bad['scene']['contact_forces']['history_length']=4
    with pytest.raises(ValueError,match='integration/contact'):validate_saved_physics(bad)


def test_new_profile_evidence_requires_exact_weights_config_and_actual_timestep(tmp_path):
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'weights')
    params=tmp_path/'params';params.mkdir()
    for name in ['env.yaml','agent.yaml']:(params/name).write_text('frozen config')
    cfg=saved('pgs_1ms_v1')
    physics=dict(engine='PhysX',solver='PGS',physics_dt_s=.001,policy_dt_s=.02,position_iterations=64,velocity_iterations=4)
    report=dict(physics=physics,evaluation_fingerprint=evaluation_fingerprint(checkpoint))
    validate_evaluation_physics(cfg,report,checkpoint,'isaac')
    wrong=copy.deepcopy(report);wrong['physics']['physics_dt_s']=.005
    with pytest.raises(ValueError,match='integration profile'):validate_evaluation_physics(cfg,wrong,checkpoint,'isaac')
    wrong=copy.deepcopy(report);wrong['physics']['policy_dt_s']=.01
    with pytest.raises(ValueError,match='control period'):validate_evaluation_physics(cfg,wrong,checkpoint,'isaac')
    checkpoint.write_bytes(b'different weights at the same filename')
    with pytest.raises(ValueError,match='current weights'):validate_evaluation_physics(cfg,report,checkpoint,'isaac')
    bad=saved('pgs_half_ms_v1');bad['sim']['physx']['solver_type']=1
    with pytest.raises(ValueError,match='integration/contact'):validate_saved_physics(bad)
