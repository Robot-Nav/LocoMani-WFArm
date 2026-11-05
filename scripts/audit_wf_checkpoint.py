"""Complete six nominal audits of an immutable checkpoint without deployment."""
import argparse
import hashlib
import json
import os
import signal
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from train_wf_sequence import Sequence, stamp, write_json
from wf_locomotion import PROTOCOL, acceptance_loss
from wf_workspace import ConfigLoader

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [('isaac','isaac',False,False),('mujoco','mujoco',False,False),
            ('isaac_negative_yaw','isaac',True,False),('mujoco_negative_yaw','mujoco',True,False),
            ('isaac_lateral','isaac',False,True),('mujoco_lateral','mujoco',False,True)]


class Audit(Sequence):
    def __init__(self,args):
        self.args,self.child=args,None
        self.directory=ROOT/'logs/wf_checkpoint_audits'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
        self.directory.mkdir(parents=True)
        self.cfg=yaml.load((args.checkpoint.parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
        if not self.cfg['commands']['ee_pose']['world_height']:
            raise ValueError('This audit expects the folded WBC profile')
        self.fraction=self.cfg['commands']['ee_pose']['workspace_fraction']
        self.bank_sha=hashlib.sha256(Path(self.cfg['commands']['ee_pose']['workspace_file']).read_bytes()).hexdigest()
        self.samples=round(4*self.cfg['commands']['ee_pose'].get('path_duration_s',5.)/.02)
        self.state={'status':'running','workflow_pid':os.getpid(),'started_at':stamp(),
            'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'reports':{},'reused_reports':{},'automatic_deployment':False,'whole_robot_accepted':False}
        self.update()

    def update(self,**fields):
        self.state.update(fields,updated_at=stamp())
        write_json(self.directory/'status.json',self.state)
        write_json(self.directory.parent/'latest_status.json',self.state|{'directory':str(self.directory)})

    def reusable(self,path,backend,negative,lateral):
        try:report=json.loads(path.read_text())
        except (OSError,json.JSONDecodeError):return None
        valid=(not report.get('diagnostic_only') and not report.get('fatal_error') and not report.get('truncated_rollout')
            and report.get('checkpoint')==str(self.args.checkpoint.resolve())
            and report.get('evaluation_protocol')==PROTOCOL and report.get('backend')==backend
            and report.get('seeds')==6 and report.get('speed_limit_m_s')==1.
            and report.get('yaw_limit_rad_s')==.2 and report.get('yaw_direction')==(-1 if negative else 1)
            and report.get('lateral_speed_m_s')==(.1 if lateral else 0.)
            and report.get('workspace_fraction')==self.fraction and report.get('workspace_sha256')==self.bank_sha
            and report.get('arm_goal_solver','legacy_dls_v1')==self.cfg.get('wf_arm_goal_solver','legacy_dls_v1')
            and report.get('sample_count')==self.samples and bool(report.get('gates')) and bool(report.get('metrics'))
            and (backend!='mujoco' or report.get('base_velocity_reference')=='root_com_in_body_frame')
            and (backend!='isaac' or report.get('physics',{}).get('device')=='cuda:0'))
        return report if valid else None

    def run(self):
        loss,passed=0.,True
        for key,backend,negative,lateral in VARIANTS:
            path=self.directory/f'{key}.json';result=None
            if self.args.reuse_workflow:
                prior=self.args.reuse_workflow/f'{self.args.reuse_label}_{key}.json'
                result=self.reusable(prior,backend,negative,lateral)
                if result is not None:
                    write_json(path,result);self.state['reused_reports'][key]=str(prior.resolve())
            if result is None:
                command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend',backend,
                    '--checkpoint',str(self.args.checkpoint.resolve()),'--mode','wbc','--speed','1.0',
                    '--yaw','.2','--seeds','6','--free-contacts','--report',str(path),
                    '--device','cuda:0' if backend=='isaac' else 'cpu']
                if negative:command.append('--mirror-yaw')
                if lateral:command+=['--lateral-speed','.1']
                self.update(activity='evaluating',evaluation_kind=key)
                for retry in range(4):
                    code=self.execute(command,self.directory/f'{key}_try{retry}.log',isaac=backend=='isaac')
                    if code!=70:break
                if code not in [0,2] or not path.exists():raise RuntimeError(f'Incomplete audit: {key}, code {code}')
                result=json.loads(path.read_text())
            if result.get('fatal_error') or result.get('diagnostic_only'):
                raise RuntimeError(f'Invalid nominal evidence: {key}')
            self.state['reports'][key]=str(path)
            loss+=acceptance_loss(result,.1);passed=passed and bool(result['passed'])
            self.update(validation_loss=loss,last_failed_gates=[k for k,v in result['gates'].items() if not v])
        self.update(status='nominal_passed_pending_whole_robot' if passed else 'candidate_needs_refinement',
                    activity='audits_finished',nominal_passed=passed,finished_at=stamp())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--reuse-workflow',type=Path)
    parser.add_argument('--reuse-label')
    parser.add_argument('--train-python',default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    parser.add_argument('--mujoco-python',default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    args=parser.parse_args()
    if args.reuse_workflow and not args.reuse_label:parser.error('A source report label is required')
    audit=Audit(args)
    def stop(sig,frame):
        if audit.child is not None and audit.child.poll() is None:
            try:os.killpg(audit.child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        audit.update(status='interrupted');raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:audit.run()
    except Exception as error:
        audit.update(status='failed',error=str(error));traceback.print_exc();return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
