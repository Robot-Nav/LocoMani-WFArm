"""Continuous recovery cannot publish partial evidence or claim a dead job lives."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import continue_wf_supervised as supervised
from run_wf_temporal_pilot import candidate_rank
from train_wf_workspace import recovery_due


def test_partial_training_blocks_do_not_disable_periodic_recovery():
    record={'iterations':8251,'initializations':[{'after_stage_iterations':4751}]}
    assert not recovery_due(record)
    record['iterations']=8751
    assert recovery_due(record)
    record['recoveries']=[{'iterations':8751}]
    assert not recovery_due(record)
    record['iterations']=12751
    assert recovery_due(record)
    record['initializations'].append({'after_stage_iterations':12000})
    assert not recovery_due(record)


def make_controller(tmp_path,monkeypatch):
    monkeypatch.setattr(supervised,'ROOT',tmp_path)
    return supervised.ContinuousTraining(SimpleNamespace(joint_workflow=tmp_path/'joint'))


def test_legacy_or_checksum_mismatched_approval_does_not_finish_training(tmp_path,monkeypatch):
    controller=make_controller(tmp_path,monkeypatch);approval=tmp_path/'approval.json'
    approval.write_text(json.dumps({'evaluation_protocol':'old_nominal_protocol','status':'approved'}))
    whole={'status':'complete','approval':str(approval)}
    assert not controller.final_accepted(whole)
    checkpoint=tmp_path/'model.pt';checkpoint.write_bytes(b'weights')
    approval.write_text(json.dumps({'evaluation_protocol':'wf_whole_robot_v1','checkpoint':str(checkpoint),
        'checkpoint_sha256':'different_weights'}))
    assert not controller.final_accepted(whole)
    assert controller.state['status']=='running' and 'approved_checkpoint' not in controller.state


def test_recovery_keeps_checkpoint_and_uses_backoff(tmp_path,monkeypatch):
    controller=make_controller(tmp_path,monkeypatch);clock=[100.]
    monkeypatch.setattr(supervised.time,'monotonic',lambda:clock[0])
    status={'error':'native simulator exited','checkpoint':'retained_model.pt'}
    assert not controller.schedule_recovery('whole',status)
    assert controller.next_start['whole']==130.
    assert controller.state['recoveries'][0]['retained_checkpoint']=='retained_model.pt'
    clock[0]=131.;assert controller.schedule_recovery('whole',status)
    assert len(controller.state['recoveries'])==1
    controller.next_start.pop('whole');assert not controller.schedule_recovery('whole',status)
    assert controller.next_start['whole']==191.


def test_reading_a_missing_or_directory_status_is_safe(tmp_path):
    assert supervised.read_status(tmp_path/'missing.json')=={}
    assert supervised.read_status(tmp_path)=={}


def test_direct_ppo_monitor_adopts_main_without_launching_auxiliary_jobs(tmp_path,monkeypatch):
    controller=make_controller(tmp_path,monkeypatch);controller.args.direct_ppo_only=True
    monkeypatch.setattr(supervised,'read_status',lambda path:{'workflow_pid':123,'status':'running'})
    monkeypatch.setattr(supervised,'owned_process',lambda pid,script:SimpleNamespace(pid=123) if script==controller.names['whole'] else None)
    monkeypatch.setattr(controller,'spawn',lambda *args:pytest.fail('Direct PPO monitor launched another route'))
    class EndPoll(Exception):pass
    monkeypatch.setattr(supervised.time,'sleep',lambda seconds:(_ for _ in ()).throw(EndPoll()))
    with pytest.raises(EndPoll):controller.run()
    assert set(controller.state['roles'])=={'whole'}


def test_a_safer_lateral_policy_is_kept_over_lower_loss_failures(tmp_path):
    gates=dict.fromkeys(['no_termination','total_support','body_balance','leg_smoothness','no_arm_collision',
        'tcp','orientation','gripper','folded_initialization','startup_folded_hold','return_to_folded_joint_rms',
        'arm_target_rate_limit','lateral_tracking'],True)
    def candidate(name,loss,changes=None):
        reports={}
        for variant in ['positive','negative','lateral']:
            path=tmp_path/f'{name}_{variant}.json';path.write_text(json.dumps({'gates':gates|(changes or {})}))
            reports['isaac_'+variant]=str(path)
        return {'reports':reports,'validation_loss':loss}
    stable=candidate('stable',80.)
    falling=candidate('falling',10.,{'no_termination':False})
    lost_lateral=candidate('lost_lateral',20.,{'lateral_tracking':False})
    assert candidate_rank(stable)<candidate_rank(falling)
    assert candidate_rank(stable)<candidate_rank(lost_lateral)
    assert candidate_rank(stable)<candidate_rank({'reports':{},'validation_loss':0.})
