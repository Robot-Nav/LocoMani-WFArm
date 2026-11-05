"""Six-axis Cartesian input, reachability feedback and independent gradient budgets."""
import sys,json,threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mujoco

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
import wf_arm_tbot as deploy
import build_model
from gamepad import PadState,GamepadCommands,relative_rpy


def test_arm_focus_maps_all_six_axes_without_driving_base():
    default=np.array([0.,0.,0.,.4,0.,.7,1.,0.,0.,0.,.04])
    commands=SimpleNamespace(default=default,value=default.copy(),lock=threading.Lock(),velocity_limits=(1.,.2),
        workspace=SimpleNamespace(),arm_home=True,position_bounds=(np.array([0.,-1.,0.]),np.array([1.,1.,2.])))
    mapper=GamepadCommands(commands)
    mapper.update(PadState(arm_focus=True),.02)
    assert commands.arm_focus
    mapper.update(PadState(enable=True,arm_focus=True,left_y=-1.,left_x=-1.,right_x=1.,right_y=-1.,dpad_y=-1.,dpad_x=-1.),.02)
    assert commands.arm_focus  # held Y does not toggle repeatedly
    np.testing.assert_allclose(commands.value[:3],0.)
    np.testing.assert_allclose(commands.value[3:6]-default[3:6],[.001,.001,.001])
    np.testing.assert_allclose(relative_rpy(default[6:10],commands.value[6:10]),[.0016]*3,atol=1e-9)
    before=commands.value.copy();mapper.update(PadState(),.02)
    np.testing.assert_array_equal(commands.value[3:],before[3:])
    mapper.update(PadState(arm_focus=True),.02);assert not commands.arm_focus


def test_auxiliary_arm_gradients_cannot_suppress_base_learning():
    from wf_rehearsal import bounded_auxiliary_gradients
    base=torch.nn.Parameter(torch.ones(1));arm=torch.nn.Parameter(torch.ones(1))
    base.grad=torch.tensor([1.]);arm.grad=torch.tensor([2.])
    record=bounded_auxiliary_gradients([('base.0.weight',base),('arm.0.weight',arm)],
        [torch.tensor([1000.]),torch.tensor([-1000000.])],ratio=.5,floor=0.)
    torch.testing.assert_close(base.grad,torch.tensor([1.5]))
    torch.testing.assert_close(arm.grad,torch.tensor([1.]))
    assert record['arm']['auxiliary_scale']<1e-5


def test_retention_does_not_pull_new_lateral_commands_back_to_old_behavior(tmp_path):
    from wf_rehearsal import install_rehearsal
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.actor=torch.nn.Linear(273,23,bias=False)
            torch.nn.init.zeros_(self.actor.weight);self.actor_obs_normalizer=torch.nn.Identity()
        def get_actor_obs(self,obs):return obs
    policy=Policy();checkpoint=tmp_path/'reference.pt';torch.save({'model_state_dict':policy.state_dict()},checkpoint)
    with torch.no_grad():policy.actor.weight[:16,226]=.1
    observations=torch.zeros(2,8,273);observations[:,:,[220,223,226]]=.1
    algorithm=SimpleNamespace(policy=policy,device='cpu',max_grad_norm=1.,
        storage=SimpleNamespace(observations=observations),optimizer=torch.optim.SGD(policy.parameters(),lr=.1))
    initial=policy.actor.weight.detach().clone()
    record=install_rehearsal(algorithm,checkpoint,weight=0.,base_weight=50.,retain_lateral=False)
    algorithm.optimizer.step()
    torch.testing.assert_close(policy.actor.weight,initial,rtol=0,atol=0)
    assert record['reference_command_support_fraction']==0.


def workspace_fixture(tmp_path):
    r=deploy.robot;k=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
    limits=np.array(k.limits);cfg={'scene':{'robot':{'init_state':{'joint_pos':dict(r.DEFAULT_JOINT_POS)|{n:0. for n in r.ARM_JOINTS}}}},
        'actions':{'arm':{'class_type':'FoldedArmAction','mapping':'joint_limits_affine_v2','scale':dict(zip(r.ARM_JOINTS,(limits[:,1]-limits[:,0])/2)),
            'offset':dict(zip(r.ARM_JOINTS,limits.mean(-1)))}},
        'commands':{'ee_pose':{'workspace_file':str(ROOT/'data/wf_arm_workspace_v1.json'),'workspace_fraction':1.,'home_follow_base':True}}}
    model=mujoco.MjModel.from_xml_path(str(deploy.build_model(tmp_path/'scene.xml')));data=mujoco.MjData(model)
    io=deploy.RobotIO(model,'wbc',cfg);io.reset(data);commands=deploy.Commands(io,data,[0.,0.,0.],None,.04,42)
    return io,data,commands


def test_working_pose_only_changes_task_goals_and_accepts_six_directions(tmp_path):
    io,data,commands=workspace_fixture(tmp_path);workspace=commands.workspace;before=data.ctrl.copy()
    commands.ready_requested=True;commands.snapshot();data.time=workspace.duration+1.
    target=commands.snapshot();np.testing.assert_array_equal(data.ctrl,before)
    assert workspace.project(data,target[3:10])
    for axis in range(6):
        for sign in [-1.,1.]:
            pose=target[3:10].copy()
            if axis<3:pose[axis]+=sign*.006
            else:
                from gamepad import multiply_quaternions
                angle=.04*sign;delta=np.r_[np.cos(angle/2),np.eye(3)[axis-3]*np.sin(angle/2)]
                pose[3:]=multiply_quaternions(delta,pose[3:])
            assert workspace.project(data,pose),(axis,sign,workspace.last_rejection_reason)
    pose=target[3:10].copy();pose[0]=10.
    assert not workspace.project(data,pose)
    assert workspace.last_rejection_reason
