"""Constrained arm references must improve near the Piper shoulder limit."""
import json
from pathlib import Path
import sys
import torch
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
import build_model


def chain():
    r=build_model.robot
    kin=build_model.arm_kinematics.ArmKinematics(r.URDF_PATH,r.ARM_BASE_BODY,r.END_EFFECTOR_BODY,r.ARM_JOINTS,r.TCP_OFFSET)
    limits=torch.deg2rad(torch.tensor(json.loads((ROOT/'wf-arm-tbot/config/piper_x_operating_limits.json').read_text())['joint_limits_deg'],dtype=torch.float64))
    return kin,limits


def test_bounded_refinement_recovers_measured_limit_clipping_failure_without_ascent():
    kin,limits=chain()
    seed=torch.tensor([[0.,0.,-2.19441048,-.185582703,0.,0.]],dtype=torch.float64)
    pose=torch.tensor([[-.778032184,0.,.299270543,.827950537,0.,-.560801089,0.]],dtype=seed.dtype)
    pose[:,3:]/=pose[:,3:].norm(dim=-1,keepdim=True)
    error=build_model.arm_kinematics.weighted_pose_error
    initial=float(error(pose,kin.forward(seed)).square().sum())
    q=seed.clone()
    for _ in range(8):
        q,pe,oe=kin.refine_bounded(pose,q,iterations=1,limits=limits)
        current=float(error(pose,kin.forward(q)).square().sum())
        assert current<=initial+1e-12
        assert (q>=limits[:,0]-1e-12).all() and (q<=limits[:,1]+1e-12).all()
        initial=current
    assert pe.item()<.009 and oe.item()<.02
    # Simple clipping had left a 0.236m reference error at this state.
    assert (kin.forward(seed)[:,:3]-pose[:,:3]).norm().item()>.23


def test_accurate_reference_is_bitwise_preserved_and_bad_reference_is_isolated():
    kin,limits=chain()
    good=torch.tensor([[.2,.7,-1.4,.1,.3,-.2]],dtype=torch.float64)
    bad=torch.tensor([[0.,0.,-2.19441048,-.185582703,0.,0.]],dtype=good.dtype)
    goal=torch.tensor([[-.778032184,0.,.299270543,.827950537,0.,-.560801089,0.]],dtype=good.dtype)
    goal[:,3:]/=goal[:,3:].norm(dim=-1,keepdim=True)
    q=torch.cat([good,bad]);pose=torch.cat([kin.forward(good),goal])
    actual=kin.forward(q);pe=(actual[:,:3]-pose[:,:3]).norm(dim=-1)
    oe=2*torch.acos((actual[:,3:]*pose[:,3:]).sum(-1).abs().clamp(max=1))
    result,position,_=kin.refine_failed(pose,q,pe,oe,limits=limits)
    assert torch.equal(result[0],good[0])
    assert position[1]<.009


@pytest.mark.parametrize('directional',[False,True])
def test_batched_refinement_handles_multiple_bounds_without_worsening_task_error(directional):
    kin,limits=chain();generator=torch.Generator().manual_seed(772)
    goals=limits[:,0]+torch.rand(48,6,generator=generator,dtype=torch.float64)*(limits[:,1]-limits[:,0])
    seed=(goals+.4*torch.randn(48,6,generator=generator,dtype=goals.dtype)).maximum(limits[:,0]).minimum(limits[:,1])
    pose=kin.forward(goals);error=build_model.arm_kinematics.weighted_pose_error
    before=error(pose,kin.forward(seed)).square().sum(-1)
    q,_,_=kin.refine_bounded(pose,seed,limits=limits,preserve_direction=directional)
    after=error(pose,kin.forward(q)).square().sum(-1)
    assert (after<=before+1e-12).all()
    # A local constrained solver does not guarantee recovery from every random
    # branch. Require useful typical progress as well as non-ascent for all.
    assert after.median()<before.median()*.1
    assert torch.isfinite(q).all()


def test_directional_trust_region_releases_measured_clipping_fixed_point():
    kin,limits=chain()
    pose=torch.tensor([[-.6240708872219419,1.4112268966143498e-8,.6665650856880602,
        .9450578147125486,-2.0233636321975726e-8,-.3269032377489424,-1.0987711629439902e-8]],dtype=torch.float64)
    seed=torch.tensor([[5.201990951577505e-9,.48,-2.629754153739653,.2325612937758066,
        -2.544871443197903e-9,-3.7600384616008575e-9]],dtype=torch.float64)
    old,pe,_=kin.refine_bounded(pose,seed,iterations=32,limits=limits)
    torch.testing.assert_close(old,seed,rtol=0,atol=1e-12)
    assert pe.item()>.11
    new,pe,oe=kin.refine_bounded(pose,seed,iterations=8,limits=limits,preserve_direction=True)
    assert pe.item()<.022 and oe.item()<.032
    assert (new>=limits[:,0]).all() and (new<=limits[:,1]).all()
