"""Isolated temporal-exploration trial; never publishes a deployment policy."""
import argparse,json,os,re,signal,subprocess,sys,traceback
import yaml
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from train_wf_sequence import Sequence,write_json,stamp
from wf_locomotion import acceptance_loss

ROOT=Path(__file__).resolve().parents[1]


def candidate_rank(candidate):
    """Preserve safety and learned task coverage before optimizing soft errors."""
    if len(candidate.get('reports',{}))<3:return 10**6,10**6,10**6,float('inf')
    safety={'no_termination','total_support','body_balance','leg_smoothness','no_arm_collision'}
    manipulation={'tcp','orientation','gripper','folded_initialization','startup_folded_hold','return_to_folded_joint_rms','arm_target_rate_limit'}
    unsafe=arm=lost_lateral=0
    for name,path in candidate['reports'].items():
        report=json.loads(Path(path).read_text());gates=report.get('gates',{})
        unsafe+=sum(not gates.get(k,False) for k in safety)
        arm+=sum(not gates.get(k,False) for k in manipulation)
        if name.endswith('lateral'):lost_lateral+=not gates.get('lateral_tracking',False)
    return unsafe,arm,lost_lateral,candidate['validation_loss']


def cycle_directory(directory,cycle):
    folder=directory/f'cycle_{cycle:03d}';attempt=0
    while folder.exists():
        attempt+=1;folder=directory/f'cycle_{cycle:03d}_restart{attempt:03d}'
    folder.mkdir();return folder


class Pilot(Sequence):
    def __init__(self,args):
        self.args=args;self.child=None
        folder='wf_privileged_teacher' if args.privileged_teacher else 'wf_temporal_exploration'
        self.directory=args.resume_workflow.resolve() if args.resume_workflow else ROOT/'logs'/folder/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
        self.directory.mkdir(parents=True,exist_ok=bool(args.resume_workflow))
        self.state={'status':'running','workflow_pid':os.getpid(),'started_at':stamp(),'automatic_deployment':False,
            'source_checkpoint':str(args.checkpoint.resolve()),'actor_observation_dim':395 if args.privileged_teacher else 273,'action_dim':23,
            'exploration':'Conditional Gaussian with replayed exogenous temporal context; variance is learned without a floor',
            'privileged_teacher':args.privileged_teacher,'headwise_updates':args.headwise_updates,
            'keep_training':args.keep_training,'mild_terrain_training':args.mild_terrain,
            'nominal_checks_are_not_whole_robot_acceptance':True}
        if args.resume_workflow:
            previous=json.loads((self.directory/'status.json').read_text())
            if bool(previous.get('privileged_teacher'))!=args.privileged_teacher:raise ValueError('Teacher/student workflow identity mismatch')
            self.state['cycles']=previous.get('cycles',[])
            self.state['partial_training_blocks']=previous.get('partial_training_blocks',[])
            if previous.get('initial_evaluation'):self.state['initial_evaluation']=previous['initial_evaluation']
            self.state['restarts']=previous.get('restarts',[])+[{'at':stamp(),'source_checkpoint':str(args.checkpoint.resolve()),'previous_pid':previous.get('workflow_pid')}]
        self.update()
    def update(self,**fields):
        self.state.update(fields,updated_at=stamp());write_json(self.directory/'status.json',self.state)
        write_json(self.directory.parent/'latest_status.json',self.state|{'directory':str(self.directory)})
    def run_cycle(self,source,cycle):
        label=f'temporal_{self.args.iterations}_cycle{cycle:03d}'
        experiment='wf_arm_tbot_privileged_teacher' if self.args.privileged_teacher else 'wf_arm_tbot_temporal_pilot'
        command=[str(ROOT/'scripts/rsl_rl/train.py'),'--task','WF-ARM-TBOT-WBC','--num_envs',str(self.args.num_envs),'--headless',
            '--max_iterations',str(self.args.iterations),'--wf_stage','wbc','--wf_speed_limit','1.0','--wf_yaw_limit','.2',
            '--wf_bounded_policy','--wf_transfer_profile','--wf_minimum_wheel_force','50','--wf_arm_workspace','.5',
            '--wf_workspace_file',str(ROOT/'data/wf_arm_workspace_piper_x_v2.json'),'--wf_lateral_limit','.1',
            '--wf_balanced_refinement','--wf_temporal_exploration','--wf_init_checkpoint',str(source.resolve()),
            '--wf_workspace_rehearsal',str(self.args.checkpoint.resolve()),'--experiment_name',experiment,
            '--run_name',label,'--seed',str(701+cycle*7919),'--device','cuda:0']
        if self.args.privileged_teacher:command.append('--wf_privileged_teacher')
        if self.args.headwise_updates:command.append('--wf_headwise_updates')
        if self.args.mild_terrain:command.append('--wf_mild_terrain')
        folder=cycle_directory(self.directory,cycle)
        log=folder/'train.log';self.update(activity='training',cycle=cycle,current_source_checkpoint=str(source))
        for retry in range(4):
            log=folder/f'train_try{retry}.log'
            code=self.execute(command,log,isaac=True)
            if code!=70:break
            self.state.setdefault('process_restarts',[]).append({'cycle':cycle,'log':str(log),'reason':self.state.get('last_process_error')})
            self.update(activity='restarting_training')
        if code!=0:raise RuntimeError(f'Temporal pilot training failed: {code}')
        match=re.search(r'Exact experiment name requested from command line: ([^\n]+)',log.read_text(errors='replace'))
        if not match:raise RuntimeError('No exact training run in pilot log')
        run=ROOT/'logs/rsl_rl'/experiment/f'{match.group(1).strip()}_{label}'
        checkpoint=max(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
        return self.evaluate_checkpoint(checkpoint,folder,cycle)

    def best_candidate(self):
        def planned(path):
            return bool(yaml.safe_load((Path(path).parent/'params/agent.yaml').read_text()).get('policy',{}).get('workspace_arm_joint_goal',False))
        profile=planned(self.args.checkpoint)
        candidates=self.state.get('cycles',[])+([self.state['initial_evaluation']] if self.state.get('initial_evaluation') else [])
        candidates=[item for item in candidates if Path(item['checkpoint']).is_file() and planned(item['checkpoint'])==profile]
        return min(candidates,key=candidate_rank)

    def evaluate_checkpoint(self,checkpoint,folder,cycle,initial=False):
        reports={};passed=True;loss=0.
        variants=[('isaac','positive'),('mujoco','positive'),('isaac','negative'),('mujoco','negative'),('isaac','lateral'),('mujoco','lateral')]
        if self.args.privileged_teacher:variants=[item for item in variants if item[0]=='isaac']
        for backend,variant in variants:
            key=f'{backend}_{variant}';path=folder/f'{key}.json'
            command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend',backend,'--checkpoint',str(checkpoint),
                '--mode','wbc','--speed','1.0','--yaw','.2','--seeds','6','--free-contacts','--report',str(path),'--device','cuda:0']
            if variant=='negative':command.append('--mirror-yaw')
            if variant=='lateral':command+=['--lateral-speed','.1']
            if self.args.privileged_teacher:command.append('--privileged-teacher')
            self.update(activity='evaluating',candidate_checkpoint=str(checkpoint),evaluation_kind=key)
            for retry in range(4):
                code=self.execute(command,path.with_name(path.stem+f'_try{retry}.log'),isaac=backend=='isaac')
                if code!=70:break
            if code not in [0,2] or not path.exists():raise RuntimeError(f'Temporal pilot audit failed: {key}')
            result=json.loads(path.read_text())
            if result.get('fatal_error'):raise RuntimeError(result['fatal_error'])
            passed=passed and bool(result.get('passed'));loss+=acceptance_loss(result,.1);reports[key]=str(path)
            self.update(reports=reports,last_evaluation=result)
        record={'cycle':cycle,'checkpoint':str(checkpoint),'passed_nominal':passed,'validation_loss':loss,'reports':reports}
        if initial:self.state['initial_evaluation']=record
        else:self.state.setdefault('cycles',[]).append(record)
        best=self.best_candidate()
        self.update(activity='cycle_checks_finished',checkpoint=str(checkpoint),passed_nominal=passed,
            validation_loss=loss,best_checkpoint=best['checkpoint'],best_validation_loss=best['validation_loss'])
        return checkpoint,passed

    def run(self):
        checkpoint=self.args.checkpoint.resolve();cycle=len(self.state.get('cycles',[]))
        if self.args.resume_workflow and self.state.get('cycles'):
            checkpoint=Path(self.best_candidate()['checkpoint'])
        if self.args.verify_initial and not self.state.get('initial_evaluation'):
            self.evaluate_checkpoint(checkpoint,cycle_directory(self.directory,0),0,initial=True)
        if self.args.yield_qualified_reference:
            references=self.state.get('cycles',[])+([self.state['initial_evaluation']] if self.state.get('initial_evaluation') else [])
            for record in sorted(references,key=candidate_rank):
                if self.yield_reference(record):return
        while True:
            cycle+=1;checkpoint,passed=self.run_cycle(checkpoint,cycle)
            if passed or not self.args.keep_training:break
            if self.args.yield_qualified_reference and self.yield_reference(self.state['cycles'][-1]):return
            best=self.best_candidate()
            if Path(best['checkpoint'])!=checkpoint:
                self.state.setdefault('recoveries',[]).append({'cycle':cycle,'rejected_checkpoint':str(checkpoint),
                    'restored_checkpoint':best['checkpoint'],'reason':'Restore best compatible safety/task coverage after independent physical checks'})
                checkpoint=Path(best['checkpoint']);self.update(activity='restoring_best_physical_candidate',next_training_checkpoint=str(checkpoint))
        self.update(status='candidate_passed_nominal_pending_joint' if passed else 'pilot_rejected_needs_refinement',
            activity='checks_finished',finished_at=stamp())

    def yield_reference(self,record):
        from continue_wf_teacher_student import validate_teacher_initialization
        try:checkpoint=validate_teacher_initialization(record)
        except ValueError:return False
        self.update(status='reference_ready_pending_student',activity='teacher_reference_ready',checkpoint=str(checkpoint),
            reference_reports=record['reports'],deployment_approved=False,finished_at=stamp())
        return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--privileged-teacher',action='store_true');p.add_argument('--iterations',type=int,default=500)
    p.add_argument('--num-envs',type=int,default=512)
    p.add_argument('--headwise-updates',action='store_true');p.add_argument('--keep-training',action='store_true')
    p.add_argument('--resume-workflow',type=Path)
    p.add_argument('--mild-terrain',action='store_true',help='Train on the existing gentle mixed terrain; nominal gates remain independent flat-ground checks')
    p.add_argument('--verify-initial',action='store_true',help='Measure the starting policy and preserve it as an immutable recovery reference')
    p.add_argument('--yield-qualified-reference',action='store_true',help='Release GPU compute once a safe useful teacher reference is available; student physical acceptance remains mandatory')
    p.add_argument('--train-python',default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    p.add_argument('--mujoco-python',default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable));args=p.parse_args()
    pilot=Pilot(args)
    def stop(signum,frame):
        if pilot.child is not None and pilot.child.poll() is None:
            try:os.killpg(pilot.child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:pilot.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:os.killpg(pilot.child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        pilot.update(status='interrupted',activity='stopped');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:pilot.run()
    except Exception as error:pilot.update(status='failed',error=str(error));traceback.print_exc();raise SystemExit(1)
