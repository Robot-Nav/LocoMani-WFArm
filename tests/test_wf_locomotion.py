"""Behavioral checks for free contact choice and narrowly bounded rest correction."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
spec=importlib.util.spec_from_file_location('wf_locomotion_math',ROOT/'source/LocoMani-WFArm/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/wf_arm_tbot/math_utils.py')
geometry=importlib.util.module_from_spec(spec);spec.loader.exec_module(geometry)


def test_support_objective_allows_load_transfer_without_prescribing_contacts():
    forces=torch.tensor([[110.,110.,110.,110.],[220.,0.,0.,220.],[440.,0.,0.,0.],[0.,0.,0.,0.]])
    cost=geometry.support_force_deficit(forces,260.)
    torch.testing.assert_close(cost,torch.tensor([0.,0.,0.,1.]))
    # Balance remains a separate upright/height objective; this term neither
    # rewards four contacts nor prescribes which legs support the body.


def test_rest_cost_is_bounded_and_does_not_penalize_small_driving_commands():
    commands=torch.zeros(5,3);commands[1,0]=.001;commands[2,1]=-.001;commands[3,2]=.001
    velocity=torch.full((5,2),.04);yaw=torch.zeros(5)
    velocity[4]=10.
    cost=geometry.zero_command_motion_cost(commands,velocity,yaw)
    torch.testing.assert_close(cost,torch.tensor([.0025,0.,0.,0.,.0025]))
    assert geometry.zero_command_motion_cost(torch.zeros(1,3),torch.zeros(1,2),torch.zeros(1)).item()==0.


def test_rest_precision_improves_small_drift_without_increasing_cap_or_moving_cost():
    command=torch.zeros(5,3);command[-1,0]=.001
    velocity=torch.tensor([[0.,0.],[.005,0.],[.02,0.],[10.,0.],[10.,0.]])
    cost=geometry.zero_command_motion_cost(command,velocity,torch.zeros(5),precision_scale=.005)
    assert cost[0]==0 and cost[-1]==0
    assert 0<cost[1]<cost[2]<cost[3]<=.0025
    assert float(cost[1])>.001


def test_progress_rewards_requested_direction_without_rewarding_rest_or_overspeed():
    command=torch.tensor([[0.,0.,0.],[.1,0.,0.],[0.,-.1,0.],[.1,0.,0.],[.1,0.,0.],[.1,0.,0.]])
    velocity=torch.tensor([[10.,10.],[.05,0.],[0.,-.05],[-.05,0.],[0.,1.],[1.,0.]])
    reward=geometry.velocity_command_progress(command,velocity)
    assert reward[0]==0 and reward[4]==0 and reward[5]==1
    assert 0<reward[1]<1 and reward[2]==reward[1] and reward[3]==-reward[1]


def test_multiscale_rest_cost_resolves_current_creep_with_the_same_budget():
    # A fine scale alone is almost saturated around the observed 0.04 m/s
    # creep. Improving that error must produce a meaningful reward change.
    speed=torch.tensor([.005,.02,.04,.08,1.e5],requires_grad=True)
    error=speed.square()
    old=geometry.bounded_precision_cost(error,.0025,.005)
    new=geometry.bounded_precision_cost(error,.0025,.005,.05)
    old_gradient=torch.autograd.grad(old.sum(),speed,retain_graph=True)[0]
    new_gradient=torch.autograd.grad(new.sum(),speed)[0]
    assert new_gradient[2]>4*old_gradient[2]
    assert (new_gradient[:4]>0).all() and (new<=.0025).all()
    assert new_gradient[0]>.45*old_gradient[0]
    command=torch.zeros(5,3);command[-1,0]=.001
    cost=geometry.zero_command_motion_cost(command,torch.stack((speed.detach(),torch.zeros(5)),-1),torch.zeros(5),precision_scale=.005,coarse_scale=.05)
    assert cost[-1]==0
    torch.testing.assert_close(cost[:-1],new.detach()[:-1])


def test_leg_curvature_allows_smooth_motion_and_penalizes_repeated_reversal():
    ramp=torch.full((2,12),.05)
    torch.testing.assert_close(geometry.action_curvature_cost(ramp,ramp),torch.zeros(2))
    assert geometry.action_curvature_cost(ramp,-ramp).min()>0.
    assert geometry.action_curvature_cost(ramp*10,-ramp*10).min()>geometry.action_curvature_cost(ramp,-ramp).max()*99


def test_lateral_command_sampling_covers_both_axes_without_changing_input():
    velocity=torch.tensor([[.2,.08,.1],[-.2,-.08,-.1],[.2,.08,.1],[.2,.08,.1]])
    saved=velocity.clone()
    sampled,_=geometry.stratify_velocity_commands(velocity,torch.tensor([.72,.72,.4,.9]),
        torch.ones_like(velocity,dtype=torch.bool),torch.tensor([-1.,-.1,-.2]),torch.tensor([1.,.1,.2]))
    torch.testing.assert_close(sampled,torch.tensor([[0.,.1,0.],[0.,-.1,0.],[1.,0.,0.],[1.,.1,.2]]))
    torch.testing.assert_close(velocity,saved)


def test_mixed_command_sampling_covers_diagonal_arc_and_three_axis_motion():
    velocity=torch.tensor([[.5,.05,.1],[-.5,-.05,-.1],[.7,.03,.1],[.2,.04,.1],[.2,.04,.1],[.2,.04,.1]])
    saved=velocity.clone()
    # All three mixed subgroups, standing, straight and pure lateral.
    selector=.25+.75*torch.tensor([.82,.90,.98,-.1,.1,.6])
    sampled,standing=geometry.stratify_velocity_commands(velocity,selector,torch.zeros_like(velocity,dtype=torch.bool),
        torch.tensor([-1.,-.1,-.2]),torch.tensor([1.,.1,.2]),.25,(.25,.15,.4,.2),(1/3,1/3,1/3))
    torch.testing.assert_close(sampled,torch.tensor([[.5,.05,0.],[-.5,0.,-.1],[.7,.03,.1],[0.,0.,0.],[.2,0.,0.],[0.,.04,0.]]))
    assert standing.tolist()==[False,False,False,True,False,False]
    torch.testing.assert_close(velocity,saved)


def test_enabling_vy_preserves_old_zero_vy_policy_outputs():
    from wf_training import initialize_lateral_inputs
    actor=torch.nn.Sequential(torch.nn.Linear(273,32),torch.nn.Tanh(),torch.nn.Linear(32,23))
    normalizer=SimpleNamespace(_mean=torch.zeros(1,273),_std=torch.ones(1,273),_var=torch.ones(1,273))
    critic_norm=SimpleNamespace(_mean=torch.zeros(1,122),_std=torch.ones(1,122),_var=torch.ones(1,122))
    policy=SimpleNamespace(actor=actor,actor_obs_normalizer=normalizer,log_std=torch.full((23,),np.log(.07)))
    policy.critic_obs_normalizer=critic_norm;policy.critic=torch.nn.Sequential(torch.nn.Linear(122,1))
    critic_obs=torch.randn(7,122);critic_obs[:,74]=0.;critic_before=policy.critic(critic_obs).detach().clone()
    obs=torch.randn(7,273);obs[:,[220,223,226]]=0.
    before=actor(obs).detach().clone();initialize_lateral_inputs(policy)
    torch.testing.assert_close(actor(obs),before)
    torch.testing.assert_close(policy.critic(critic_obs),critic_before)
    torch.testing.assert_close(policy.log_std.exp(),torch.full((23,),.07))


def test_default_exploration_keeps_learned_leg_and_arm_noise():
    from wf_policy import wheel_exploration_std
    std=torch.full((23,),.03)
    actual=wheel_exploration_std(std,.1)
    torch.testing.assert_close(actual[:12],std[:12])
    torch.testing.assert_close(actual[12:16],torch.full((4,),.1))
    torch.testing.assert_close(actual[16:],std[16:])


def test_command_history_replacement_has_no_extra_temporal_advance():
    from wf_eval_history import sync_command_history
    obs=torch.full((2,273),-1.)
    definitions=[('velocity_commands',219,3),('pose_commands',228,7),('gripper_commands',249,1)]
    histories={name:SimpleNamespace(_buffer=torch.zeros(3,2,width),_pointer=1) for name,_,width in definitions}
    commands={name:torch.full((2,width),float(i+1)) for i,(name,_,width) in enumerate(definitions)}
    sync_command_history(obs,histories,commands)
    for name,start,width in definitions:
        torch.testing.assert_close(obs[:,start+2*width:start+3*width],commands[name])
        assert (obs[:,start:start+2*width]==-1).all()
        assert histories[name]._pointer==1
        assert (histories[name]._buffer[0]==0).all()
    assert (obs[:,:219]==-1).all()
    sync_command_history(obs,histories,commands,initialize=True)
    for name,start,width in definitions:
        for frame in range(3):torch.testing.assert_close(obs[:,start+frame*width:start+(frame+1)*width],commands[name])


def test_planned_joint_goal_history_replacement_preserves_older_frames():
    from wf_eval_history import sync_command_history
    definitions=[('velocity_commands',219,3),('pose_commands',228,7),('gripper_commands',249,1),('actions',150,23)]
    obs=torch.full((2,273),-1.)
    histories={name:SimpleNamespace(_buffer=torch.zeros(3,2,width),_pointer=2) for name,_,width in definitions}
    commands={name:torch.full((2,width),float(i+1)) for i,(name,_,width) in enumerate(definitions)}
    sync_command_history(obs,histories,commands)
    torch.testing.assert_close(obs[:,196:219],commands['actions'])
    assert (obs[:,150:196]==-1.).all() and (histories['actions']._buffer[:2]==0.).all()
    assert histories['actions']._pointer==2
    sync_command_history(obs,histories,commands,initialize=True)
    for frame in range(3):torch.testing.assert_close(obs[:,150+frame*23:173+frame*23],commands['actions'])


def test_stationary_gate_catches_creep_during_arm_motion():
    from wf_standstill import strict_short
    samples=[]
    for t in [2.,3.,4.]:
        velocity=np.zeros((6,3));velocity[5,0]=-.04
        wheel=np.zeros((6,4));wheel[5]=.4
        samples.append(dict(time=t,wheel_speed=wheel,base_velocity_xy_yaw=velocity))
    result=strict_short({'metrics':{'max_env_airborne_spin_time_rms_rad_s':0.},'gates':{}},SimpleNamespace(samples=samples))
    assert not result['passed']
    assert not result['gates']['stationary_wheels'] and not result['gates']['stationary_velocity']


def test_long_stationary_audit_catches_small_speed_accumulated_drift():
    from wf_standstill import finish
    samples=[]
    for t in np.arange(0.,60.,.1):
        samples.append(dict(time=t,wheel_speed=np.zeros((6,4)),base_velocity_xy_yaw=np.tile([.001,0.,0.],(6,1)),
            base_position_xy=np.tile([t*.001,0.],(6,1)),base_yaw=np.zeros(6)))
    report=finish(SimpleNamespace(stationary_teacher=False),{'gates':{}},SimpleNamespace(samples=samples))
    assert report['stationary_gates']['stationary_velocity']
    assert not report['stationary_gates']['stationary_position']
    assert not report['passed']


def test_free_contact_acceptance_allows_alternating_support():
    from wf_locomotion import finish
    samples=[]
    for i,t in enumerate([2.,2.02,2.04,2.06]):
        force=np.zeros((6,4));force[:,[0,3] if i%2 else [1,2]]=220.
        samples.append(dict(time=t,wheel_speed=np.zeros((6,4)),base_velocity_xy_yaw=np.zeros((6,3)),
            force_z=force,base_up_z=np.ones(6),leg_velocity=np.zeros((6,12)),leg_acceleration=np.zeros((6,12)),leg_target=np.zeros((6,12))))
    report={'passed':False,'metrics':{'max_env_airborne_spin_time_rms_rad_s':0.,'contact_slip_rms_m_s':0.},
        'gates':{'contacts':False,'four_wheels':False,'no_persistent_lift':False,'no_termination':True}}
    result=finish(SimpleNamespace(lateral_speed=0.,stationary_audit=False),report,SimpleNamespace(samples=samples))
    assert result['passed']
    assert not any(k in result['gates'] for k in ['contacts','four_wheels','no_persistent_lift'])
    assert np.max(result['per_wheel_contact_fraction'])==.5
    __import__('json').dumps(result)
    samples[2]['leg_target'][:]=1.
    result=finish(SimpleNamespace(lateral_speed=0.,stationary_audit=False),report,SimpleNamespace(samples=samples))
    assert not result['gates']['leg_smoothness']


def test_gamepad_rejected_orientation_does_not_accumulate_hidden_rotation():
    import threading
    sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
    from gamepad import GamepadCommands,PadState
    default=np.array([0.,0.,0.,.4,0.,.7,1.,0.,0.,0.,.04])
    commands=SimpleNamespace(default=default,value=default.copy(),lock=threading.Lock(),velocity_limits=(1.,.2),
        lateral_limit=.1,position_bounds=(np.array([0.,-1.,0.]),np.array([1.,1.,2.])))
    mapper=GamepadCommands(commands)
    state=PadState(enable=True,orientation=True,right_x=1.)
    mapper.update(state,.02);first=commands.value[6:10].copy()
    commands.value[6:10]=default[6:10]  # The Cartesian projector rejected it.
    mapper.update(state,.02)
    np.testing.assert_allclose(commands.value[6:10],first)
    mapper.update(PadState(enable=True,lateral=True,left_x=-1.),.02)
    np.testing.assert_allclose(commands.value[:3],[0.,.1,0.])


def test_expanded_arm_bank_keeps_home_and_a_feasible_reference_speed(tmp_path):
    import json,yaml
    from wf_workspace import references
    bank=ROOT/'data/wf_arm_workspace_piper_x_v2.json'
    params=tmp_path/'params';params.mkdir()
    cfg={'commands':{'ee_pose':{'workspace_file':str(bank),'workspace_fraction':1.,'home_follow_base':True,'path_duration_s':6.}},
        'actions':{'arm':{'mapping':'joint_limits_affine_v2'}}}
    (params/'env.yaml').write_text(yaml.safe_dump(cfg))
    args=SimpleNamespace(checkpoint=tmp_path/'model.pt',seed=42,seeds=2)
    q0,_=references(args,0.);np.testing.assert_array_equal(q0,np.zeros((12,6)))
    values=np.stack([references(args,t)[0] for t in np.arange(0.,24.,.02)])
    assert np.abs(np.diff(values,axis=0)).max()/.02<.8
    np.testing.assert_allclose(values[-1],0.,atol=1e-12)
    source=json.loads(bank.read_text());goals=np.asarray(source['joint_goals'])
    assert goals[:,0].min()<np.deg2rad(-140.) and goals[:,0].max()>np.deg2rad(140.)
