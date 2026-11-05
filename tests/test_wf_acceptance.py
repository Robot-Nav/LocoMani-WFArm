"""Relax declared tolerances without changing measurements or safety failures."""
import copy
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wf_acceptance import apply_acceptance_profile


def evidence():
    return dict(passed=False,diagnostic_only=True,base_home_only=True,
        evaluation_protocol='wf_base_home_only_v1',
        metrics=dict(max_case_tcp_error_rms_m=.04,max_case_linear_error_rms_m_s=.12,contact_slip_rms_m_s=.045),
        gates=dict(tcp=False,velocity=False,slip=False,stationary_position=False,
            stationary_wheels=True,stationary_velocity=True,no_termination=True),
        stationary_cases=[dict(case='folded_hold',net_xy_drift_m=.043,max_xy_excursion_m=.06)],
        stationary_gates=dict(stationary_position=False,stationary_wheels=True,stationary_velocity=True))


def test_explicit_profile_keeps_metrics_strict_verdict_and_component_status():
    original=evidence();raw=copy.deepcopy(original)
    reviewed=apply_acceptance_profile(original,'practical_v1')
    assert reviewed['passed'] and not reviewed['strict_passed']
    assert reviewed['metrics']==raw['metrics'] and reviewed['stationary_cases']==raw['stationary_cases']
    assert reviewed['strict_gates']==raw['gates'] and reviewed['diagnostic_only'] and reviewed['base_home_only']
    assert not reviewed['acceptance_basis']['physics_and_collision_constraints_relaxed']
    with pytest.raises(ValueError,match='original strict'):apply_acceptance_profile(reviewed,'practical_v1')


@pytest.mark.parametrize('change',[{'no_termination':False},{'stationary_wheels':False},{'stationary_velocity':False}])
def test_falls_and_obvious_creeping_still_fail(change):
    d=evidence();d['gates'].update(change)
    assert not apply_acceptance_profile(d,'practical_v1')['passed']


def test_large_coordination_error_and_invalid_measurements_fail():
    d=evidence();d['metrics']['max_case_linear_error_rms_m_s']=.759
    assert not apply_acceptance_profile(d,'practical_v1')['passed']
    d=evidence();d['stationary_cases'][0]['net_xy_drift_m']=float('nan')
    assert not apply_acceptance_profile(d,'practical_v1')['passed']
    d=evidence();before=copy.deepcopy(d);apply_acceptance_profile(d,'strict_v1')
    assert d['gates']==before['gates'] and d['passed']==before['passed']


def test_cartesian_tolerances_keep_all_six_directions_and_stability():
    d=dict(passed=False,evaluation_protocol='wf_cartesian_6dof_planned_v2',
        cases=[dict(final_position_error_m=.025,final_orientation_error_rad=.08)],
        gates=dict(position_precision=False,orientation_precision=False,six_axis_response=False,stable=True))
    apply_acceptance_profile(d,'practical_v1')
    assert d['gates']['position_precision'] and d['gates']['orientation_precision']
    assert not d['passed'] and not d['gates']['six_axis_response']
