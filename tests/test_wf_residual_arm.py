import sys
from pathlib import Path
import torch
from torch import nn
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
from wf_actor import ResidualWorkspaceActor,FeedbackWorkspaceActor,JointGoalWorkspaceActor


def test_residual_actor_uses_measured_joints_and_preserves_the_base_and_export():
    base=nn.Sequential(nn.Linear(273,23),nn.Tanh());actor=ResidualWorkspaceActor(base)
    with torch.no_grad():
        actor.arm[-2].weight[:6].zero_();actor.arm[-2].bias[:6].zero_()
        actor.arm_action_scale.fill_(3.);actor.arm_input_scale.fill_(2.);actor.arm_input_bias.fill_(.3)
    obs=torch.randn(7,273);obs[:,70:76]=.1
    result=actor(obs)
    torch.testing.assert_close(result[:,:16],base(obs)[:,:16],rtol=0,atol=0)
    torch.testing.assert_close(result[:,16:22]*3,torch.full((7,6),.5))
    torch.testing.assert_close(torch.jit.script(actor)(obs),result,rtol=0,atol=0)


def test_residual_neural_correction_is_bounded_in_physical_joint_units():
    actor=ResidualWorkspaceActor(nn.Sequential(nn.Linear(273,23),nn.Tanh()))
    obs=torch.randn(13,273);obs[:,70:76]=0.
    result=actor(obs)
    assert result[:,16:22].abs().max()<=.2
    assert result.shape==(13,23)


def test_feedback_arm_is_invariant_to_quaternion_double_cover_and_exports():
    actor=FeedbackWorkspaceActor(nn.Sequential(nn.Linear(273,23),nn.Tanh()))
    obs=torch.randn(9,273);flipped=obs.clone()
    for start in [228,235,242,252,259,266]:flipped[:,start+3:start+7]*=-1
    torch.testing.assert_close(actor(obs)[:,16:],actor(flipped)[:,16:],rtol=0,atol=0)
    torch.testing.assert_close(torch.jit.script(actor)(obs),actor(obs),rtol=0,atol=0)


def test_joint_goal_actor_returns_to_commanded_branch_instead_of_holding_measured_joints():
    actor=JointGoalWorkspaceActor(nn.Sequential(nn.Linear(273,23),nn.Tanh()))
    with torch.no_grad():actor.arm[-2].weight[:6].zero_();actor.arm[-2].bias[:6].zero_()
    obs=torch.randn(7,273);obs[:,212:218]=.1;obs[:,70:76]=2.
    torch.testing.assert_close(actor(obs)[:,16:22],torch.full((7,6),.1),rtol=0,atol=0)
    torch.testing.assert_close(torch.jit.script(actor)(obs),actor(obs),rtol=0,atol=0)


def test_joint_goal_history_preserves_base_gripper_and_episode_boundaries():
    from wf_arm_supervision import joint_goal_history
    obs=torch.randn(10,273);before=obs.clone();joint=torch.arange(10)[:,None].repeat(1,6)*.1
    joint_goal_history(obs,joint,torch.ones(6),torch.zeros(6),5)
    for frame,age in enumerate([2,1,0]):
        start=150+frame*23
        torch.testing.assert_close(obs[:,start:start+16],before[:,start:start+16],rtol=0,atol=0)
        torch.testing.assert_close(obs[:,start+22],before[:,start+22],rtol=0,atol=0)
        assert obs[5,start+16]==.5
        assert obs[4,start+16]==joint[max(0,4-age),0]


def test_offline_local_labels_descend_all_six_cartesian_errors_with_bounded_speed():
    import build_model as build
    from wf_arm_differential import DifferentialArmLabels,rotation_error
    root=Path(__file__).resolve().parents[1]
    bounds=torch.deg2rad(torch.tensor(json.loads((root/'wf-arm-tbot/config/piper_x_operating_limits.json').read_text())['joint_limits_deg']))
    cfg={'actions':{'arm':{'operating_limits':dict(zip(build.robot.ARM_JOINTS,bounds.tolist()))}}}
    teacher=DifferentialArmLabels(build,cfg,'cpu');obs=torch.zeros(12,273)
    q=torch.tensor([.2,.8,-1.2,.2,.5,.1]).repeat(12,1);height=torch.full((12,),.56)
    for frame in range(3):
        obs[:,9+3*frame:12+3*frame]=torch.tensor([0.,0.,-1.])
        obs[:,30+frame*20:36+frame*20]=q;obs[:,249+frame]=.04
    vertical=teacher.vertical(obs,2);actual=teacher.kin.forward(q)
    axes=torch.eye(6).repeat_interleave(2,dim=0)*torch.tensor([-1.,1.]).repeat(6)[:,None]
    target=actual.clone();target[:,:3]+=axes[:,:3]*.001
    angle=axes[:,3:]*.01;length=angle.norm(dim=-1,keepdim=True)
    delta=torch.cat((torch.cos(length/2),angle*torch.sin(length/2)/length.clamp_min(1e-9)),dim=-1)
    target[:,3:]=teacher.math.multiply(delta,target[:,3:])
    for frame in range(3):
        pose=actual.clone();pose[:,2]=height+(actual[:,:3]*vertical).sum(-1)
        goal=target.clone();goal[:,2]=height+(target[:,:3]*vertical).sum(-1)
        obs[:,252+frame*7:259+frame*7]=pose;obs[:,228+frame*7:235+frame*7]=goal
    action,velocity=teacher.label(obs,height,vertical)
    next_pose=teacher.kin.forward(q+.02*velocity)
    before=torch.cat((target[:,:3]-actual[:,:3],.2*rotation_error(teacher.math,target[:,3:],actual[:,3:])),dim=-1).norm(dim=-1)
    after=torch.cat((target[:,:3]-next_pose[:,:3],.2*rotation_error(teacher.math,target[:,3:],next_pose[:,3:])),dim=-1).norm(dim=-1)
    assert (after<before).all() and velocity.abs().max()<=.80001
    assert torch.isfinite(action).all() and action.abs().max()<=1.
