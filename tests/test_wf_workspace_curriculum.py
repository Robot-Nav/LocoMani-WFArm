"""Workspace training may progress while final acceptance stays strict."""
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_wf_workspace import WorkspaceSequence,workspace_curriculum_ready,FREE_PROTOCOL


def reports(tmp_path):
    checkpoint=tmp_path/'model.pt';checkpoint.touch()
    gates=dict.fromkeys(['no_termination','folded_initialization','startup_folded_hold',
        'return_to_folded_joint_rms','arm_target_rate_limit','no_arm_collision','orientation',
        'gripper','body_balance','leg_smoothness'],True)
    gates['stationary_wheels']=False
    metrics={'max_case_tcp_error_rms_m':.035,'max_case_linear_error_rms_m_s':.15,
        'max_case_yaw_error_rms_rad_s':.1,'max_no_support_s':.04,
        'max_env_airborne_spin_time_rms_rad_s':.7,'min_total_support_fraction':.97,
        'min_achieved_lateral_speed_m_s':.09,'max_lateral_error_rms_m_s':.035}
    paths={}
    for name in ['isaac','mujoco','isaac_negative_yaw','mujoco_negative_yaw','isaac_lateral','mujoco_lateral']:
        path=tmp_path/f'{name}.json';paths[name]=str(path)
        path.write_text(json.dumps(dict(checkpoint=str(checkpoint),passed=False,gates=gates,metrics=metrics,
            evaluation_protocol=FREE_PROTOCOL,workspace_fraction=.5,seeds=6,sample_count=1200,
            folded_metrics={'initial_arm_max_abs_rad':0.},workspace_sha256='same_bank')))
    return checkpoint,paths


def test_training_progress_is_explicitly_not_approval(tmp_path):
    checkpoint,paths=reports(tmp_path)
    assert workspace_curriculum_ready(checkpoint,paths,.5,500)
    workflow=WorkspaceSequence.__new__(WorkspaceSequence)
    workflow.state={'progressive_workspace_curriculum':True}
    workflow.update=lambda **fields:workflow.state.update(fields)
    record={'iterations':500}
    assert workflow.advance_training_curriculum(record,checkpoint,.5,paths)
    assert record['status']=='curriculum_ready_pending_final_acceptance'
    assert record['curriculum_readiness']['is_approval'] is False
    assert 'approved_checkpoint' not in workflow.state
    assert not workspace_curriculum_ready(checkpoint,paths,1.,5000)
    assert not workspace_curriculum_ready(checkpoint,paths,.5,499)


@pytest.mark.parametrize('change',[
    {'diagnostic_only':True},{'checkpoint':'other.pt'},{'seeds':2},{'sample_count':400},
    {'workspace_fraction':.75},{'workspace_sha256':'different_bank'},
    {'folded_metrics':{'initial_arm_max_abs_rad':.1}},
    {'metrics':{'max_case_tcp_error_rms_m':float('nan')}},
    {'gates':{'no_arm_collision':False}},
])
def test_incomplete_unsafe_or_mismatched_evidence_cannot_advance_training(tmp_path,change):
    checkpoint,paths=reports(tmp_path)
    path=Path(paths['mujoco_lateral']);report=json.loads(path.read_text());report.update(change)
    path.write_text(json.dumps(report))
    assert not workspace_curriculum_ready(checkpoint,paths,.5,500)


def test_fresh_initialization_requires_another_complete_training_block(tmp_path):
    checkpoint,paths=reports(tmp_path)
    workflow=WorkspaceSequence.__new__(WorkspaceSequence)
    workflow.state={'progressive_workspace_curriculum':True};workflow.update=lambda **_:None
    record={'iterations':15000,'initializations':[{'after_stage_iterations':14900}]}
    assert not workflow.advance_training_curriculum(record,checkpoint,.5,paths)
    assert 'status' not in record
