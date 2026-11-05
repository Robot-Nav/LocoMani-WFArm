"""Detect speed bias independently without mistaking angle wrapping for spin."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wf_velocity_consistency import joint_velocity_consistency


def trace(angular_speed=0.,reported_bias=0.):
    t=np.arange(0,5,.02)
    q=(t[:,None,None]*np.full((1,6,4),angular_speed)+np.pi)%(2*np.pi)-np.pi
    v=np.full_like(q,angular_speed+reported_bias)
    return dict(time=t,wheel_joint_position=q,wheel_speed=v,
                leg_joint_position=q,leg_velocity=v)


def test_wrapped_rotation_agrees_with_its_measured_speed():
    report=joint_velocity_consistency(trace(7.3),after_s=1.)
    assert report['wheel']['max_rms_disagreement_rad_s']<1e-11
    np.testing.assert_allclose(report['wheel']['position_difference_rms_max_by_joint_rad_s'],7.3)


def test_static_encoder_detects_nonzero_reported_velocity_without_changing_acceptance():
    report=joint_velocity_consistency(trace(reported_bias=.12),after_s=1.)
    assert report['leg']['max_rms_disagreement_rad_s']==pytest.approx(.12)
    assert max(report['wheel']['position_difference_rms_max_by_joint_rad_s'])==0.
    assert not report['changes_acceptance_thresholds']


def test_consistency_rejects_nonmonotonic_or_uncovered_trace():
    broken=trace();broken['time'][5]=broken['time'][4]
    with pytest.raises(ValueError,match='monotonically'):joint_velocity_consistency(broken,after_s=1.)
    with pytest.raises(ValueError,match='settled interval'):joint_velocity_consistency(trace(),after_s=10.)
