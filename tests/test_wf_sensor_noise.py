"""Noise stress tests preserve targets and the physical history convention."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wf_sensor_noise import SensorNoise


def test_sensor_noise_preserves_history_and_leaves_commands_and_actions_clean():
    noise=SensorNoise(2,1.,42)
    first=noise.sample();second=noise.sample()
    for start,width,amplitude in noise.blocks:
        a=first[:,start:start+3*width].reshape(2,3,width)
        b=second[:,start:start+3*width].reshape(2,3,width)
        np.testing.assert_array_equal(a[:,1:],b[:,:2])
        assert np.abs(b).max()<=amplitude
    assert not second[:,150:].any()
    assert first.shape==(2,273)


def test_noise_is_seeded_and_scale_does_not_change_the_draws():
    a=SensorNoise(3,1.,123);b=SensorNoise(3,.2,123)
    for _ in range(5):np.testing.assert_allclose(b.sample(),a.sample()*.2,atol=1e-9)


@pytest.mark.parametrize('count,scale',[(0,1.),(2,0.),(2,1.01)])
def test_invalid_noise_profile_is_rejected(count,scale):
    with pytest.raises(ValueError):SensorNoise(count,scale,1)
