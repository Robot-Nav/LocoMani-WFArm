"""Wait for a capable teacher, distill, physically refine the student, then resume joint acceptance."""
import argparse,json,os,signal,subprocess,sys,time,traceback
import math
import yaml
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from train_wf_sequence import Sequence,write_json,stamp
from prepare_wf_combined_candidate import merge_candidate

ROOT=Path(__file__).resolve().parents[1]


def validate_nominal_candidate(state,privileged):
    if not state.get('passed_nominal'):raise ValueError('Nominal physical gates have not passed')
    expected={f'{backend}_{variant}' for backend in (['isaac'] if privileged else ['isaac','mujoco']) for variant in ['positive','negative','lateral']}
    if set(state.get('reports',{}))!=expected:raise ValueError('Incomplete nominal evidence')
    checkpoint=Path(state['checkpoint']).resolve()
    required={'total_support','body_balance','leg_smoothness','stationary_wheels','stationary_velocity','tcp','orientation',
        'no_termination','no_air_spin_each_env','folded_initialization','startup_folded_hold','return_to_folded_joint_rms',
        'arm_target_rate_limit','no_arm_collision'}
    for name,path in state['reports'].items():
        report=json.loads(Path(path).read_text())
        protocol='privileged_whole_body_teacher_diagnostic_only' if privileged else 'wf_quality_v7_free_contacts_flat'
        if (not report.get('passed') or not report.get('gates') or not all(report['gates'].values())
                or report.get('checkpoint')!=str(checkpoint) or report.get('evaluation_protocol')!=protocol
                or bool(report.get('diagnostic_only'))!=privileged or not required.issubset(report.get('gates',{}))
                or report.get('mode')!='wbc' or report.get('speed_limit_m_s')!=1. or report.get('seeds',0)<6
                or (name.endswith('lateral') and (not report['gates'].get('lateral_tracking') or report.get('lateral_speed_m_s')!=.1))):
            raise ValueError('Incompatible nominal evidence; teacher diagnostics are never student acceptance')
    return checkpoint


def validate_teacher_initialization(state):
    """A useful, stable training reference need not already pass deployment.

    This deliberately returns no acceptance. The distilled student still has
    to pass the unchanged six nominal groups and the full whole-robot suite.
    """
    expected={'isaac_'+variant for variant in ['positive','negative','lateral']}
    if set(state.get('reports',{}))!=expected:raise ValueError('Incomplete teacher initialization evidence')
    checkpoint=Path(state['checkpoint']).resolve()
    required={'total_support','body_balance','leg_smoothness','orientation','gripper','no_termination',
        'folded_initialization','startup_folded_hold','return_to_folded_joint_rms','arm_target_rate_limit','no_arm_collision'}
    # These are training-reference bounds, not acceptance gates. Small task
    # errors remain for student PPO to correct; final TCP stays at 3 cm and
    # every final nominal gate must still pass validate_nominal_candidate.
    limits={'max_case_linear_error_rms_m_s':.3,'max_case_yaw_error_rms_rad_s':.25,'max_case_tcp_error_rms_m':.04}
    for name,path in state['reports'].items():
        report=json.loads(Path(path).read_text());gates=report.get('gates',{});metrics=report.get('metrics') or {}
        if (report.get('checkpoint')!=str(checkpoint) or report.get('evaluation_protocol')!='privileged_whole_body_teacher_diagnostic_only'
                or not report.get('diagnostic_only') or report.get('mode')!='wbc' or report.get('speed_limit_m_s')!=1.
                or report.get('seeds',0)<6 or report.get('fatal_error') or report.get('truncated_rollout')
                or not all(gates.get(k,False) for k in required)
                or any(not math.isfinite(metrics.get(k,float('inf'))) or metrics.get(k,float('inf'))>v for k,v in limits.items())
                or (name.endswith('lateral') and (not gates.get('lateral_tracking') or report.get('lateral_speed_m_s')!=.1))):
            raise ValueError('Teacher is not yet suitable as an unapproved training initialization')
    return checkpoint


def planned_arm(checkpoint):
    return bool(yaml.safe_load((Path(checkpoint).parent/'params/agent.yaml').read_text()).get('policy',{}).get('workspace_arm_joint_goal',False))


class TeacherStudent(Sequence):
    def __init__(self,args):
        self.args=args;self.child=None
        self.directory=ROOT/'logs/wf_distillation'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
        self.directory.mkdir(parents=True)
        self.state={'status':'running','workflow_pid':os.getpid(),'started_at':stamp(),
            'teacher_workflow':str(args.teacher_workflow.resolve()),'joint_workflow':str(args.joint_workflow.resolve()),
            'automatic_deployment':False,'requires_whole_robot_final_acceptance':True}
        self.update()
    def update(self,**fields):
        self.state.update(fields,updated_at=stamp());write_json(self.directory/'status.json',self.state)
        write_json(self.directory.parent/'latest_status.json',self.state|{'directory':str(self.directory)})
    def execute_checked(self,command,label,isaac=False):
        for retry in range(4):
            log=self.directory/f'{label}_try{retry}.log';code=self.execute(command,log,isaac=isaac)
            if code!=70:break
        if code not in [0,2]:raise RuntimeError(f'Child failed ({code}): {log}')
    def run(self):
        self.update(activity='waiting_for_useful_teacher_initialization')
        checkpoint=None
        while True:
            teacher=json.loads((self.args.teacher_workflow/'status.json').read_text())
            joint=json.loads((self.args.joint_workflow/'status.json').read_text())
            if joint.get('status')=='complete' or any(s['status']=='approved' for s in joint.get('stages',[])):
                self.update(status='superseded',activity='main_policy_already_advanced');return
            if teacher.get('status')=='candidate_passed_nominal_pending_joint':
                checkpoint=validate_nominal_candidate(teacher,True);break
            current_planned=planned_arm(teacher['source_checkpoint'])
            candidates=teacher.get('cycles',[])+([teacher['initial_evaluation']] if teacher.get('initial_evaluation') else [])
            for cycle in sorted(candidates,key=lambda item:item.get('validation_loss',float('inf'))):
                try:
                    if planned_arm(cycle['checkpoint'])!=current_planned:continue
                    checkpoint=validate_teacher_initialization(cycle)
                except (ValueError,FileNotFoundError):continue
                self.update(teacher_initialization_only=True,teacher_nominal_passed=bool(cycle['passed_nominal']),
                    teacher_initialization_reports=cycle['reports']);break
            if checkpoint is not None:break
            if teacher.get('status') in ['failed','interrupted','pilot_rejected_needs_refinement']:
                raise RuntimeError(f'Teacher workflow needs attention: {teacher.get("error") or teacher["status"]}')
            self.update(teacher_iteration=teacher.get('training_iteration'),teacher_cycle=teacher.get('cycle'),
                current_log=teacher.get('current_log'));time.sleep(20)
        self.update(activity='collecting_teacher_rollouts',teacher_checkpoint=str(checkpoint))
        replays=[]
        for i,variant in enumerate(['positive','negative','lateral']):
            replay=self.directory/f'teacher_{variant}.npz';report=self.directory/f'teacher_{variant}_collection.json'
            command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend','isaac','--checkpoint',str(checkpoint),
                '--mode','wbc','--speed','1.0','--yaw','.2','--seeds','12','--seed',str(19417+7919*i),
                '--free-contacts','--privileged-teacher','--collect-policy-replay',str(replay),
                '--report',str(report),'--device','cuda:0']
            if variant=='negative':command.append('--mirror-yaw')
            if variant=='lateral':command+=['--lateral-speed','.1']
            self.execute_checked(command,f'collect_{variant}',isaac=True)
            if not replay.exists():raise RuntimeError('Teacher rollout did not produce a dataset')
            replays.append(replay)
        output=self.directory/'student_initialization'
        self.update(activity='distilling_deployable_student')
        command=[str(ROOT/'scripts/distill_wf_privileged_teacher.py'),'--teacher',str(checkpoint),
            '--replay',*[str(p) for p in replays],'--output',str(output),'--steps','6000','--device','cuda:0']
        self.execute_checked(command,'distill')
        marker=output/'workspace_supervised.json';metadata=json.loads(marker.read_text())
        metadata['preserve_lateral_training_reference']=True
        metadata['lateral_reference_basis']='Teacher lateral tracking and support validated for unapproved training initialization'
        marker.write_text(json.dumps(metadata,indent=2)+'\n')
        self.update(activity='student_joint_ppo_and_six_nominal_checks')
        initial=output/'model_0.pt'
        command=[str(ROOT/'scripts/run_wf_temporal_pilot.py'),'--checkpoint',str(initial),
            '--headwise-updates','--keep-training','--verify-initial','--iterations','500','--num-envs','1024']
        # The nested supervisor emits separate changing logs; avoid treating its
        # intentionally quiet launcher as a stalled simulator.
        with (self.directory/'student_supervisor.log').open('w') as log:
            self.child=subprocess.Popen([sys.executable,'-u',*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,start_new_session=True)
            self.update(child_pid=self.child.pid)
            while self.child.poll() is None:
                path=ROOT/'logs/wf_temporal_exploration/latest_status.json'
                if path.exists():
                    status=json.loads(path.read_text())
                    if status.get('workflow_pid')==self.child.pid:
                        self.update(current_log=status.get('current_log'),student_iteration=status.get('training_iteration'),student_cycle=status.get('cycle'))
                time.sleep(20)
        if self.child.returncode!=0:raise RuntimeError('Distilled student refinement did not finish')
        self.child=None
        student=json.loads((ROOT/'logs/wf_temporal_exploration/latest_status.json').read_text())
        if student.get('source_checkpoint')!=str(initial.resolve()):raise RuntimeError('Student workflow identity changed')
        final=validate_nominal_candidate(student,False)
        combined=merge_candidate(final,final,self.directory/'validated_student_joint_initialization')
        marker=combined.parent/'workspace_supervised.json';metadata=json.loads(marker.read_text())
        metadata['preserve_lateral_training_reference']=True
        metadata['lateral_reference_basis']='Student passed all six independent nominal groups'
        marker.write_text(json.dumps(metadata,indent=2)+'\n')
        self.update(activity='student_nominal_passed_waiting_for_joint_handoff',student_checkpoint=str(final))
        self.handoff(combined)
    def handoff(self,checkpoint):
        import psutil
        joint=json.loads((self.args.joint_workflow/'status.json').read_text())
        if joint.get('status')=='complete' or any(s['status']=='approved' for s in joint.get('stages',[])):
            self.update(status='superseded',activity='main_policy_already_advanced');return
        parent=None
        try:
            worker=psutil.Process(joint['workflow_pid']);parent=worker.parent()
        except psutil.NoSuchProcess:
            if joint.get('status')!='failed':raise RuntimeError('Main workflow was stopped outside automatic recovery')
        if parent is not None:
            if ('train_wf_workspace.py' not in ' '.join(worker.cmdline())
                    or 'continue_wf_whole_robot.py' not in ' '.join(parent.cmdline())):
                raise RuntimeError('Refusing to interrupt an unrelated training process')
            children=parent.children(recursive=True);parent.send_signal(signal.SIGTERM)
            _,alive=psutil.wait_procs([parent,*children],timeout=8)
            for process in alive:
                try:process.kill()
                except psutil.NoSuchProcess:pass
        self.update(activity='whole_robot_joint_acceptance',superseded_parent_pid=parent.pid if parent else None)
        command=[sys.executable,'-u',str(ROOT/'scripts/continue_wf_whole_robot.py'),
            '--locomotion-workflow',str(self.args.joint_workflow.resolve()),'--resume-joint-workflow',str(self.args.joint_workflow.resolve()),
            '--joint-initial-checkpoint',str(checkpoint),'--lateral-limit','.1','--headwise-updates']
        with (self.directory/'whole_robot_supervisor.log').open('w') as log:
            self.child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            self.update(child_pid=self.child.pid)
            while self.child.poll() is None:
                self.update();time.sleep(20)
        if self.child.returncode!=0:raise RuntimeError('Whole-robot acceptance workflow needs attention')
        self.child=None;self.update(status='complete',activity='whole_robot_accepted',finished_at=stamp())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--teacher-workflow',type=Path,required=True);p.add_argument('--joint-workflow',type=Path,required=True)
    p.add_argument('--train-python',default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    p.add_argument('--mujoco-python',default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable));args=p.parse_args()
    workflow=TeacherStudent(args)
    def stop(signum,frame):
        if workflow.child is not None:
            try:os.killpg(workflow.child.pid,signum)
            except ProcessLookupError:pass
        workflow.update(status='interrupted',activity='stopped');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:workflow.run()
    except Exception as error:workflow.update(status='failed',error=str(error));traceback.print_exc();raise SystemExit(1)
