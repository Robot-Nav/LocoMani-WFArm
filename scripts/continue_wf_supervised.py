"""Keep the authorized whole-robot workflows alive until final physical acceptance.

Simulator crashes are retried with preserved checkpoints and bounded backoff.
The training supervisors select recovery policies; this monitor never weakens
acceptance gates or publishes a policy itself. SIGINT/SIGTERM stops its jobs.
"""
import argparse,hashlib,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from train_wf_sequence import stamp,write_json
from continue_wf_whole_robot import validate_final_reports

ROOT=Path(__file__).resolve().parents[1]


def read_status(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,TypeError,json.JSONDecodeError):return {}


def owned_process(pid,script):
    if not pid:return None
    try:
        p=psutil.Process(pid)
        if p.status()==psutil.STATUS_ZOMBIE:return None
        if Path(p.cwd())==ROOT and any(Path(x).name==script for x in p.cmdline()):return p
    except (psutil.Error,OSError):pass
    return None


def stop_owned(pid,script):
    p=owned_process(pid,script)
    if p is None:return
    children=p.children(recursive=True);p.send_signal(signal.SIGTERM)
    _,alive=psutil.wait_procs([p,*children],timeout=10)
    for child in alive:
        try:
            if Path(child.cwd())==ROOT:child.kill()
        except psutil.Error:pass
    psutil.wait_procs(alive,timeout=3)


class ContinuousTraining:
    names={'whole':'continue_wf_whole_robot.py','teacher':'run_wf_temporal_pilot.py','student':'continue_wf_teacher_student.py'}
    def __init__(self,args):
        self.args=args;self.directory=ROOT/'logs/wf_supervised'/stamp().replace(':','-')
        self.directory.mkdir(parents=True)
        self.state={'status':'running','workflow_pid':os.getpid(),'started_at':stamp(),
            'activity':'checking_workflows','automatic_deployment':False,'final_acceptance_required':True,
            'joint_workflow':str(args.joint_workflow.resolve()),'roles':{},'recoveries':[]}
        self.state['training_route']='direct_ppo' if getattr(args,'direct_ppo_only',False) else 'ppo_with_optional_teacher_student'
        self.state['final_acceptance_requires_full_workspace_from_home']=True
        self.next_start={};self.failures={};self.teacher_folder=None
        self.update()
    def update(self,**fields):
        self.state.update(fields,updated_at=stamp());write_json(self.directory/'status.json',self.state)
        write_json(self.directory.parent/'latest_status.json',self.state|{'directory':str(self.directory)})
    def spawn(self,role,arguments):
        log=self.directory/f'{role}_launch_{len(self.state["recoveries"]):03d}.log'
        with log.open('w') as output:
            p=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/self.names[role]),*arguments],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True,
                env=os.environ|{'OMP_NUM_THREADS':'8'})
        self.state['roles'][role]={'pid':p.pid,'log':str(log),'started_at':stamp()}
        self.update();return p.pid
    def final_accepted(self,whole):
        if whole.get('status')!='complete':return False
        manifest=read_status(whole.get('approval',''))
        if manifest.get('evaluation_protocol')!='wf_whole_robot_v1':return False
        checkpoint=Path(manifest['checkpoint'])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=manifest.get('checkpoint_sha256'):return False
        validate_final_reports(checkpoint,manifest['reports'],manifest['stationary_audit_reports'],
            manifest['cartesian_report'],manifest['terrain_and_robustness_reports'])
        self.update(approved_checkpoint=str(checkpoint),approval=whole['approval']);return True
    def schedule_recovery(self,role,status):
        if role not in self.next_start:
            self.failures[role]=self.failures.get(role,0)+1
            delay=min(240,30*self.failures[role]);self.next_start[role]=time.monotonic()+delay
            self.state['recoveries'].append({'at':stamp(),'role':role,'error':status.get('error','Process exited unexpectedly'),
                'retained_checkpoint':status.get('checkpoint') or status.get('candidate_checkpoint'), 'backoff_s':delay})
            self.update(activity='recovering_'+role)
        return time.monotonic()>=self.next_start[role]
    def run(self):
        while True:
            whole=read_status(ROOT/'logs/wf_whole_robot/latest_status.json')
            if self.final_accepted(whole):
                self.stop_jobs();self.update(status='complete',activity='all_final_physical_gates_passed',finished_at=stamp());return
            main=owned_process(whole.get('workflow_pid'),self.names['whole'])
            bridge=read_status(ROOT/'logs/wf_distillation/latest_status.json')
            transition=not getattr(self.args,'direct_ppo_only',False) and bridge.get('status')=='running' and bridge.get('activity') in (
                'student_nominal_passed_waiting_for_joint_handoff','whole_robot_joint_acceptance')
            if main:
                self.state['roles']['whole']={'pid':main.pid,'directory':whole.get('directory')}
                self.next_start.pop('whole',None)
            elif whole.get('status')=='interrupted' and not transition:
                self.update(status='interrupted',activity='main_workflow_was_stopped');return
            elif not transition and self.schedule_recovery('whole',whole):
                self.spawn('whole',['--locomotion-workflow',str(self.args.joint_workflow.resolve()),
                    '--joint-initial-checkpoint',str(self.args.whole_initial_checkpoint.resolve()),
                    '--resume-joint-workflow',str(self.args.joint_workflow.resolve()),'--continue-joint-state',
                    '--lateral-limit','.1','--headwise-updates'])
                self.next_start['whole']=time.monotonic()+120

            if getattr(self.args,'direct_ppo_only',False):
                self.monitor_joint()
                time.sleep(20)
                continue

            teacher=read_status(ROOT/'logs/wf_privileged_teacher/latest_status.json')
            role=self.state['roles'].get('teacher')
            if role and teacher.get('workflow_pid')==role['pid']:
                self.teacher_folder=Path(teacher['directory']);role['directory']=str(self.teacher_folder)
                role['iteration']=teacher.get('training_iteration');role['activity']=teacher.get('activity')
            if role is None:
                self.spawn('teacher',['--checkpoint',str(self.args.teacher_initial_checkpoint.resolve()),
                    '--privileged-teacher','--headwise-updates','--keep-training','--verify-initial','--yield-qualified-reference',
                    '--iterations','500','--num-envs','1024'])
            elif not owned_process(role['pid'],self.names['teacher']) and teacher.get('status') not in ['candidate_passed_nominal_pending_joint','reference_ready_pending_student']:
                if teacher.get('status')=='interrupted':
                    self.update(status='interrupted',activity='teacher_workflow_was_stopped');return
                if self.schedule_recovery('teacher',teacher):
                    arguments=['--checkpoint',str(self.args.teacher_initial_checkpoint.resolve()),
                        '--privileged-teacher','--headwise-updates','--keep-training','--verify-initial','--yield-qualified-reference',
                        '--iterations','500','--num-envs','1024']
                    if self.teacher_folder:arguments+=['--resume-workflow',str(self.teacher_folder)]
                    self.spawn('teacher',arguments);self.next_start.pop('teacher',None)

            role=self.state['roles'].get('student')
            if role is None and self.teacher_folder:
                self.spawn('student',['--teacher-workflow',str(self.teacher_folder),
                    '--joint-workflow',str(self.args.joint_workflow.resolve())])
            elif role and not owned_process(role['pid'],self.names['student']):
                if bridge.get('workflow_pid')==role['pid'] and bridge.get('status') in ['complete','superseded']:
                    role['status']=bridge['status']
                elif self.schedule_recovery('student',bridge) and self.teacher_folder:
                    self.spawn('student',['--teacher-workflow',str(self.teacher_folder),
                        '--joint-workflow',str(self.args.joint_workflow.resolve())]);self.next_start.pop('student',None)
            self.monitor_joint()
            time.sleep(20)
    def monitor_joint(self):
        joint=read_status(self.args.joint_workflow/'status.json')
        self.update(activity='training_and_independent_checks',current_log=joint.get('current_log'),
            current_stage=joint.get('current_stage'),training_iteration=joint.get('training_iteration'))
    def stop_jobs(self):
        # Re-read the main PID because the student may have handed off to a new
        # parent since the last poll. Restrict every stop to this project/script.
        whole=read_status(ROOT/'logs/wf_whole_robot/latest_status.json')
        stop_owned(whole.get('workflow_pid'),self.names['whole'])
        for role in ['student','teacher']:
            stop_owned(self.state['roles'].get(role,{}).get('pid'),self.names[role])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--joint-workflow',type=Path,required=True)
    p.add_argument('--whole-initial-checkpoint',type=Path,required=True)
    p.add_argument('--teacher-initial-checkpoint',type=Path)
    p.add_argument('--direct-ppo-only',action='store_true',help='Monitor only the direct PPO route; do not launch or recover auxiliary teacher/student jobs')
    args=p.parse_args()
    if not args.direct_ppo_only and args.teacher_initial_checkpoint is None:p.error('Teacher initialization is required unless --direct-ppo-only is selected')
    workflow=ContinuousTraining(args)
    def stop(signum,frame):
        workflow.stop_jobs();workflow.update(status='interrupted',activity='stopped_by_user');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:workflow.run()
    except Exception as error:
        workflow.update(status='failed',error=str(error));traceback.print_exc();return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
