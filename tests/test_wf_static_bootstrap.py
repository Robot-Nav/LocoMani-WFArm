"""Static training must preserve the deployed arm and velocity observer."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from bootstrap_wf_static_support import fit_static_controller


class TestActor(nn.Module):
    __test__ = False

    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(1, 273))
        self.register_buffer('std', torch.ones(1, 273))
        self.actor = nn.Module()
        self.actor.base = nn.Module()
        self.actor.base.estimator = nn.Linear(273, 3)
        self.actor.base.core = nn.Sequential(nn.Linear(276, 16), nn.Tanh())
        self.actor.arm = nn.Linear(273, 7)

    def forward(self, x):
        x = (x-self.mean)/(self.std+.01)
        base = self.actor.base
        return torch.cat([base.core(torch.cat([x, base.estimator(x)], -1)), self.actor.arm(x)], -1)


def test_static_fitting_preserves_arm_observer_and_normalization():
    torch.manual_seed(17)
    reference = TestActor().eval()
    student = copy.deepcopy(reference)
    before = copy.deepcopy(student.state_dict())
    rng = np.random.default_rng(17)
    static = rng.normal(size=(16, 273)).astype(np.float32)
    moving = rng.normal(size=(16, 273)).astype(np.float32)
    static[:, 225:228] = 0
    moving[:, 225] = .2
    history = fit_static_controller(student, reference, static, np.zeros((16, 16), dtype=np.float32),
                                    np.repeat([0, 1], 8), moving, 3, 'cpu', 17)
    after = student.state_dict()
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    assert changed and all(name.startswith('actor.base.core.') for name in changed)
    assert history[-1]['arm_output_max_abs_change'] == 0
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_base_component_audit_keeps_home_goals_without_claiming_full_workspace(tmp_path):
    import yaml
    from wf_workspace import references
    params = tmp_path/'params'
    params.mkdir()
    (params/'env.yaml').write_text(yaml.safe_dump({
        'commands': {'ee_pose': {'workspace_file': str(ROOT/'data/wf_arm_workspace_piper_x_v2.json'),
                                'workspace_fraction': .75}},
        'actions': {'arm': {'mapping': 'joint_limits_affine_v2'}}}))
    args = SimpleNamespace(checkpoint=tmp_path/'model.pt', seed=42, seeds=2, base_home_only=True)
    for t in [0., 1., 5., 11., 18., 23.]:
        q, pose = references(args, t)
        np.testing.assert_array_equal(q, np.zeros((12, 6)))
        assert pose.shape == (12, 7)
    assert args._workspace_fraction == .75
    ordinary = SimpleNamespace(checkpoint=tmp_path/'model.pt', seed=42, seeds=2)
    q, _ = references(ordinary, 6.)
    assert np.abs(q).max() > .1


def test_static_fitting_refuses_a_dataset_without_heldout_trajectory():
    reference = TestActor().eval()
    with pytest.raises(ValueError, match='held-out trajectories'):
        fit_static_controller(copy.deepcopy(reference), reference,
                              np.zeros((4, 273), np.float32), np.zeros((4, 16), np.float32),
                              np.zeros(4, dtype=int), np.ones((4, 273), np.float32), 1, 'cpu', 17)


def test_component_training_changes_only_goal_sampling_and_preserves_actuation():
    sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
    from wf_training import configure_base_home_training
    command=SimpleNamespace(workspace_file='bank.json',workspace_fraction=.75,home_fraction=.2,boundary_fraction=.25)
    actuators=object()
    cfg=SimpleNamespace(commands=SimpleNamespace(ee_pose=command),actuators=actuators)
    configure_base_home_training(cfg)
    assert command.home_fraction==1. and command.boundary_fraction==0.
    assert command.workspace_fraction==.75 and cfg.actuators is actuators
    assert cfg.wf_base_home_training


def test_static_teacher_collection_never_changes_moving_or_arm_channels(tmp_path):
    from wf_static_training import support_training_actions
    target=np.arange(12)/20
    reference=tmp_path/'reference.json'
    import json
    reference.write_text(json.dumps({'results':[{'root_height_m':.5,'geometrically_feasible':True,
        'static_load_check':{'within_existing_leg_target_range':True,'required_leg_target_normalized':target.tolist()}}]}))
    args=SimpleNamespace(collect_static_support=tmp_path/'training.npz',static_support_reference=reference)
    original=np.ones((3,23),dtype=np.float32)*.2
    actions=support_training_actions(args,np.zeros((3,273),np.float32),original,
        np.array([[0,0,0],[.2,0,0],[0,.1,0]]))
    np.testing.assert_array_equal(actions[1:],original[1:])
    np.testing.assert_array_equal(actions[:,16:],original[:,16:])
    np.testing.assert_allclose(actions[0,:12],target)
    assert len(args._static_support_records[0]['targets'])==1
    np.testing.assert_array_equal(original,np.ones((3,23),dtype=np.float32)*.2)


@pytest.mark.parametrize('logarithmic',[False,True])
def test_precision_noise_initialization_preserves_means_other_motors_and_state_adaptation(logarithmic):
    sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
    from wf_policy import scale_initial_leg_exploration
    from wf_wheel_noise import WheelStateNoise
    actor=nn.Linear(273,23);noise=WheelStateNoise(273,16)
    std=torch.linspace(.03,.25,23)
    policy=SimpleNamespace(actor=actor,leg_min_std=0.,wheel_noise=noise)
    setattr(policy,'log_std' if logarithmic else 'std',nn.Parameter(std.log() if logarithmic else std.clone()))
    before=copy.deepcopy(actor.state_dict());previous=copy.deepcopy(noise.state_dict())
    x=torch.randn(8,273);expected=noise(x,std.expand(8,-1)).detach()
    record=scale_initial_leg_exploration(policy,.25)
    after=policy.log_std.exp() if logarithmic else policy.std
    measured=noise(x,after.expand(8,-1))
    torch.testing.assert_close(measured[:,:12],expected[:,:12]*.25)
    torch.testing.assert_close(measured[:,12:],expected[:,12:])
    for key,value in before.items():torch.testing.assert_close(actor.state_dict()[key],value,rtol=0,atol=0)
    for key,value in previous.items():torch.testing.assert_close(noise.state_dict()[key],value,rtol=0,atol=0)
    assert not record['runtime_floor_added'] and record['state_dependent_adaptation_preserved']
    policy.leg_min_std=.01
    with pytest.raises(ValueError,match='no leg exploration floor'):scale_initial_leg_exploration(policy,.25)
