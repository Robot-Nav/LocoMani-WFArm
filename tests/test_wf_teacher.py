"""Privileged teacher initialization and deployment isolation."""
import sys
from pathlib import Path
import torch,yaml,pytest
import json
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
from wf_actor import WorkspaceActor
from initialize_wf_privileged_teacher import initialize
from distill_wf_privileged_teacher import collapse_observable_teacher_inputs,latest_policy_columns


def test_mujoco_teacher_observation_repeats_only_latest_frames_and_scales_privilege():
    import numpy as np
    from wf_teacher_observation import teacher_observation
    policy=np.arange(273,dtype=np.float32)
    velocity=np.array([.2,-.1,.03]);torques=np.arange(24,dtype=float)
    forces=np.array([[3.,4.,0.],[0.,0.,600.],[0.,0.,0.],[0.,0.,100.]])
    result=teacher_observation(policy,velocity,torques,forces)
    assert result.shape==(395,)
    np.testing.assert_array_equal(result[:273],policy)
    np.testing.assert_array_equal(result[273:364],policy[latest_policy_columns()])
    np.testing.assert_allclose(result[364:367],2*velocity)
    np.testing.assert_allclose(result[367:391],torques*.01)
    np.testing.assert_allclose(result[391:],[.05,5.,0.,1.])
from continue_wf_teacher_student import validate_nominal_candidate
from run_wf_temporal_pilot import cycle_directory
import wf_arm_tbot as deploy


def test_teacher_preserves_student_actions_and_cannot_be_deployed_directly(tmp_path):
    folder=tmp_path/'student';(folder/'params').mkdir(parents=True)
    config={'clip_actions':1.,'obs_groups':{'policy':['policy'],'critic':['critic']},'policy':{
        'class_name':'WFActorCritic','activation':'elu','actor_hidden_dims':[16],
        'actor_obs_normalization':True,'workspace_split':True,'workspace_full_tcp':True}}
    (folder/'params/agent.yaml').write_text(yaml.safe_dump(config));(folder/'params/env.yaml').write_text('{}')
    actor=WorkspaceActor(nn.Sequential(nn.Linear(273,16),nn.ELU(),nn.Linear(16,23),nn.Tanh()),full_tcp=True)
    state={'actor.'+k:v for k,v in actor.state_dict().items()}
    for name,width in [('actor',273),('critic',122)]:
        state[name+'_obs_normalizer._mean']=torch.zeros(1,width)
        state[name+'_obs_normalizer._std']=torch.ones(1,width)
        state[name+'_obs_normalizer._var']=torch.ones(1,width)
    source=folder/'model_0.pt';torch.save({'model_state_dict':state,'iter':0},source)
    teacher_path=initialize(source,tmp_path/'teacher')
    with pytest.raises(ValueError,match='distillation before deployment'):deploy.CheckpointActor(teacher_path)
    student=deploy.CheckpointActor(source);teacher=deploy.CheckpointActor(teacher_path,allow_privileged=True)
    observation=torch.randn(64,273);privileged=torch.randn(64,122)
    with torch.inference_mode():
        expected=student(observation);actual=teacher(torch.cat((observation,privileged),dim=-1))
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(teacher(torch.cat((observation,privileged*10),dim=-1))[:,16:],expected[:,16:],atol=1e-6,rtol=1e-5)


def test_distillation_folds_duplicated_observations_with_exact_normalization():
    torch.manual_seed(623)
    mean=torch.randn(1,395,dtype=torch.float64);std=torch.rand(1,395,dtype=torch.float64)+.1
    weight=torch.randn(11,395,dtype=torch.float64);bias=torch.randn(11,dtype=torch.float64)
    state={'actor.base.0.weight':weight,'actor.base.0.bias':bias,
        'actor_obs_normalizer._mean':mean,'actor_obs_normalizer._std':std,'actor_obs_normalizer._var':std.square()}
    folded=collapse_observable_teacher_inputs(state)
    student=torch.randn(31,273,dtype=torch.float64)
    teacher=mean.expand(31,-1).clone();teacher[:,:273]=student;teacher[:,273:364]=student[:,latest_policy_columns()]
    expected=((teacher-mean)/(std+.01))@weight.T+bias
    actual=((student-mean[:,:273])/(std[:,:273]+.01))@folded['actor.base.0.weight'].T+folded['actor.base.0.bias']
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    assert weight.shape[1]==395 and folded['actor.base.0.weight'].shape[1]==273


def test_teacher_nominal_evidence_never_counts_as_student_acceptance(tmp_path):
    checkpoint=tmp_path/'model_999.pt';checkpoint.touch()
    reports={};gates=dict.fromkeys(['total_support','body_balance','leg_smoothness','stationary_wheels',
        'stationary_velocity','tcp','orientation','no_termination','no_air_spin_each_env','folded_initialization',
        'startup_folded_hold','return_to_folded_joint_rms','arm_target_rate_limit','no_arm_collision','lateral_tracking'],True)
    for variant in ['positive','negative','lateral']:
        path=tmp_path/f'{variant}.json';path.write_text(json.dumps({'checkpoint':str(checkpoint),'passed':True,
            'gates':gates,'evaluation_protocol':'privileged_whole_body_teacher_diagnostic_only','diagnostic_only':True,
            'mode':'wbc','speed_limit_m_s':1.,'seeds':6,'lateral_speed_m_s':.1 if variant=='lateral' else 0.}))
        reports['isaac_'+variant]=str(path)
    state={'checkpoint':str(checkpoint),'passed_nominal':True,'reports':reports}
    assert validate_nominal_candidate(state,True)==checkpoint
    with pytest.raises(ValueError,match='Incomplete'):validate_nominal_candidate(state,False)
    for name,path in list(reports.items()):reports[name.replace('isaac','mujoco')]=path
    with pytest.raises(ValueError,match='Incompatible'):validate_nominal_candidate(state,False)


def test_resumed_teacher_preserves_interrupted_cycle_logs(tmp_path):
    original=cycle_directory(tmp_path,2);(original/'train.log').write_text('completed updates before interruption')
    resumed=cycle_directory(tmp_path,2);assert resumed!=original
    assert (original/'train.log').read_text()=='completed updates before interruption'
    assert cycle_directory(tmp_path,2) not in [original,resumed]


def test_useful_lateral_teacher_is_only_an_initialization_and_still_requires_balance(tmp_path):
    from continue_wf_teacher_student import validate_teacher_initialization
    checkpoint=tmp_path/'model.pt';checkpoint.touch()
    gates=dict.fromkeys(['total_support','body_balance','leg_smoothness','tcp','orientation','gripper','no_termination',
        'folded_initialization','startup_folded_hold','return_to_folded_joint_rms','arm_target_rate_limit',
        'no_arm_collision','lateral_tracking'],True)
    gates.update(stationary_wheels=False,stationary_velocity=False,slip=False,tcp=False)
    reports={}
    for variant in ['positive','negative','lateral']:
        path=tmp_path/f'{variant}.json';path.write_text(json.dumps({'checkpoint':str(checkpoint),'passed':False,
            'gates':gates,'metrics':{'max_case_linear_error_rms_m_s':.15,'max_case_yaw_error_rms_rad_s':.1,'max_case_tcp_error_rms_m':.035},
            'evaluation_protocol':'privileged_whole_body_teacher_diagnostic_only','diagnostic_only':True,
            'mode':'wbc','speed_limit_m_s':1.,'seeds':6,'lateral_speed_m_s':.1 if variant=='lateral' else 0.}))
        reports['isaac_'+variant]=str(path)
    state={'checkpoint':str(checkpoint),'passed_nominal':False,'reports':reports}
    assert validate_teacher_initialization(state)==checkpoint
    with pytest.raises(ValueError,match='have not passed'):validate_nominal_candidate(state,True)
    with pytest.raises(ValueError,match='have not passed'):validate_nominal_candidate(state,False)
    with pytest.raises(ValueError,match='Incompatible'):validate_nominal_candidate(state|{'passed_nominal':True},True)
    p=Path(reports['isaac_lateral']);d=json.loads(p.read_text());d['gates']['body_balance']=False;p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='not yet suitable'):validate_teacher_initialization(state)
