"""Cached physical failures can be reused, stale or diagnostic evidence cannot."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_wf_checkpoint import Audit
from wf_locomotion import PROTOCOL


def fixture(tmp_path,passed=False):
    audit=Audit.__new__(Audit);audit.args=SimpleNamespace(checkpoint=tmp_path/'model.pt')
    audit.cfg={}
    audit.fraction=.5;audit.bank_sha='same_bank';audit.samples=1200
    data={'passed':passed,'gates':{'stationary_wheels':passed},'metrics':{'wheel_rms':.1},
        'checkpoint':str(audit.args.checkpoint),'evaluation_protocol':PROTOCOL,'backend':'isaac',
        'seeds':6,'speed_limit_m_s':1.,'yaw_limit_rad_s':.2,'yaw_direction':1,'lateral_speed_m_s':0.,
        'workspace_fraction':.5,'workspace_sha256':'same_bank','sample_count':1200,'physics':{'device':'cuda:0'}}
    path=tmp_path/'report.json';path.write_text(json.dumps(data))
    return audit,path,data


@pytest.mark.parametrize('passed',[True,False])
def test_complete_same_checkpoint_passes_and_failures_are_reusable(tmp_path,passed):
    audit,path,data=fixture(tmp_path,passed)
    assert audit.reusable(path,'isaac',False,False)==data


@pytest.mark.parametrize('change',[{'checkpoint':'older.pt'},{'diagnostic_only':True},
    {'workspace_sha256':'other_bank'},{'seeds':1},{'sample_count':600},{'arm_goal_solver':'bounded_dls_v2'}])
def test_partial_or_incompatible_reports_require_new_physical_audit(tmp_path,change):
    audit,path,data=fixture(tmp_path);data.update(change);path.write_text(json.dumps(data))
    assert audit.reusable(path,'isaac',False,False) is None


def test_old_mujoco_link_velocity_reports_are_not_reused_as_com_velocity(tmp_path):
    audit,path,data=fixture(tmp_path);data['backend']='mujoco';path.write_text(json.dumps(data))
    assert audit.reusable(path,'mujoco',False,False) is None
    data['base_velocity_reference']='root_com_in_body_frame';path.write_text(json.dumps(data))
    assert audit.reusable(path,'mujoco',False,False)==data
