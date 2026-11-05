"""Continuous whole-robot refinement with independent acceptance before deployment."""
import argparse,hashlib,json,os,signal,subprocess,sys,time,traceback
import yaml
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from train_wf_sequence import Sequence,write_json,stamp
from prepare_wf_combined_candidate import merge_candidate

ROOT=Path(__file__).resolve().parents[1]
NOMINAL={'isaac','mujoco','isaac_negative_yaw','mujoco_negative_yaw','isaac_lateral','mujoco_lateral'}
ROUGH={f'{terrain}_{variant}_{backend}' for terrain in ['rough','slope'] for variant in ['positive','negative','lateral'] for backend in ['isaac','mujoco']}
ROBUST={f'robust_{variant}_{backend}' for variant in ['positive','negative','lateral'] for backend in ['isaac','mujoco']}
CARTESIAN_ISAAC={'cartesian_isaac'}


def continuation_training_options(checkpoint,previous=None):
    """Carry validated numerical/training settings into a new terrain workflow."""
    previous=previous or {}
    path=checkpoint.parent/'code/runtime_contract.json'
    if not path.exists():path=checkpoint.parent/'mujoco_training.json'
    contract=json.loads(path.read_text()) if path.exists() else {}
    grouped=contract.get('grouped_ppo') or {}
    robustness=contract.get('training_robustness_refinement') or {}
    configuration=checkpoint.parent/'params/env.yaml'
    cfg={}
    if configuration.exists():
        from wf_workspace import ConfigLoader
        cfg=yaml.load(configuration.read_text(),Loader=ConfigLoader)
    options=[]
    flags={
        'td3':previous.get('td3',cfg.get('wf_training_algorithm')=='wf_asymmetric_td3_v1'),
        'headwise-updates':previous.get('headwise_updates',grouped.get('headwise_gradient_clipping',False)),
        'adaptive-variance':previous.get('adaptive_variance',grouped.get('independent_variance_learning',False)),
        'transactional-updates':previous.get('transactional_updates',grouped.get('transactional_mean_updates',False)),
        'backtracking-updates':previous.get('backtracking_updates',grouped.get('backtracking_mean_updates',False)),
        'robust-arm-ik':previous.get('robust_arm_ik',cfg.get('wf_arm_goal_solver') in ('bounded_dls_v2','bounded_dls_v3_directional')),
        'directional-arm-ik':previous.get('directional_arm_ik',cfg.get('wf_arm_goal_solver')=='bounded_dls_v3_directional'),
        'balance-physics-domains':previous.get('balance_physics_domains',cfg.get('wf_balance_physics_domains',False)),
        'balance-observer-domains':previous.get('balance_observer_domains',cfg.get('wf_balance_observer_domains',False)),
        'progressive-workspace-curriculum':previous.get('progressive_workspace_curriculum',False),
        'desynchronize-rollouts':previous.get('desynchronize_rollouts',bool(contract.get('physical_episode_warmup'))),
    }
    # These variants require headwise optimization even for a new workflow.
    if flags['adaptive-variance'] or flags['transactional-updates'] or flags['td3']:flags['headwise-updates']=True
    if flags['backtracking-updates']:flags['headwise-updates']=True;flags['transactional-updates']=True
    options += ['--'+name for name,enabled in flags.items() if enabled]
    for key,option in [('leg_reset_range_rad','--leg-reset-range'),('sensor_noise_scale','--sensor-noise-scale')]:
        value=previous.get(key,robustness.get(key))
        if value is not None:options += [option,str(value)]
    boundary=previous.get('workspace_boundary_fraction',cfg.get('commands',{}).get('ee_pose',{}).get('boundary_fraction'))
    if boundary is not None:options += ['--workspace-boundary-fraction',str(boundary)]
    mixed_count=previous.get('mujoco_training_envs',cfg.get('wf_mujoco_training_envs',0))
    if mixed_count:
        options += ['--mujoco-training-envs',str(mixed_count),
            '--num-envs',str(previous.get('training_num_envs',cfg.get('scene',{}).get('num_envs',2048)))]
    height_weight=previous.get('base_height_reward_weight',
        (cfg.get('rewards',{}).get('base_height') or {}).get('weight'))
    if height_weight is not None and float(height_weight)!=-20.:
        options += ['--base-height-weight',str(height_weight)]
    tcp_std=previous.get('tcp_position_reward_std_m',
        (cfg.get('rewards',{}).get('tcp_position') or {}).get('params',{}).get('std'))
    if tcp_std is not None and float(tcp_std)!=.12:
        options += ['--tcp-position-std',str(tcp_std)]
    return options


def continuation_rehearsal_checkpoint(checkpoint,previous=None,mild=False):
    """Preserve a fixed replay's exact frozen actor in continued flat training."""
    if (previous or {}).get('rehearsal_checkpoint'):
        return Path(previous['rehearsal_checkpoint']).resolve()
    # Terrain refinement releases the old flat body objective and retains the
    # newly trained full-range arm, as before.
    if mild:return checkpoint.resolve()
    contract=checkpoint.parent/'code/runtime_contract.json'
    if not contract.exists():return checkpoint.resolve()
    rehearsal=json.loads(contract.read_text()).get('workspace_rehearsal') or {}
    if not rehearsal.get('fixed_body_replay'):return checkpoint.resolve()
    reference=Path(rehearsal['checkpoint']).resolve()
    if not reference.is_file() or hashlib.sha256(reference.read_bytes()).hexdigest()!=rehearsal.get('sha256'):
        raise ValueError('Fixed replay continuation requires the exact saved frozen reference')
    return reference


def validate_final_reports(checkpoint,nominal,stationary,cartesian,extra,acceptance_profile='strict_v1'):
    """Refuse partial, diagnostic, stale, or unmatched-surface evidence."""
    from wf_acceptance import PROFILES
    if acceptance_profile not in PROFILES:raise ValueError('Unknown final acceptance profile')
    if set(nominal)!=NOMINAL or set(stationary)!={'isaac','mujoco'} or set(extra)!=ROUGH|ROBUST|CARTESIAN_ISAAC:
        raise ValueError('Whole-robot acceptance requires every nominal, terrain and robustness group')
    agent=checkpoint.parent/'params/agent.yaml'
    planned=agent.exists() and yaml.safe_load(agent.read_text()).get('policy',{}).get('workspace_arm_joint_goal',False)
    solver='legacy_dls_v1'
    configuration=checkpoint.parent/'params/env.yaml'
    saved_physics={}
    if configuration.exists():
        from wf_workspace import ConfigLoader
        saved_physics=yaml.load(configuration.read_text(),Loader=ConfigLoader)
        solver=saved_physics.get('wf_arm_goal_solver','legacy_dls_v1')
    if solver not in ('legacy_dls_v1','bounded_dls_v2','bounded_dls_v3_directional') or solver!='legacy_dls_v1' and not planned:
        raise ValueError('Unknown arm goal solver or incompatible policy contract')
    for paths in [nominal,stationary,{'cartesian':cartesian},extra]:
        for name,path in paths.items():
            report=json.loads(Path(path).read_text())
            if report.get('acceptance_profile','strict_v1')!=acceptance_profile:
                raise ValueError('Final reports must use the explicitly selected acceptance profile')
            if (not report.get('passed') or not report.get('gates') or not all(report['gates'].values())
                    or report.get('checkpoint')!=str(checkpoint.resolve()) or report.get('diagnostic_only')
                    or report.get('stationary_teacher_override')):
                raise ValueError(f'Unacceptable physical evidence: {name}')
            if saved_physics.get('wf_isaac_physics_profile'):
                from wf_physics import validate_evaluation_physics
                validate_evaluation_physics(saved_physics,report,checkpoint,'isaac' if 'isaac' in name else 'mujoco')
            expected=(('wf_cartesian_6dof_planned_v2' if planned else 'wf_cartesian_6dof_v1') if name=='cartesian' else ('wf_cartesian_6dof_isaac_planned_v2' if planned else 'wf_cartesian_6dof_isaac_v1') if name=='cartesian_isaac' else 'wf_quality_v10_perturbations' if name.startswith('robust_')
                else 'wf_quality_v9_shared_mild_terrain' if name in ROUGH else 'wf_stationary_audit_v2_free_contacts' if paths is stationary
                else 'wf_quality_v7_free_contacts_flat')
            if report.get('evaluation_protocol')!=expected:raise ValueError(f'Wrong acceptance protocol: {name}')
            if report.get('arm_goal_solver','legacy_dls_v1')!=solver:
                raise ValueError('Final reports must use the exact saved arm goal solver')
            if 'mujoco' in name and report.get('base_velocity_reference')!='root_com_in_body_frame':
                raise ValueError('Final MuJoCo velocity evidence must use the same base COM as Isaac')
            if paths is nominal:
                folded={'folded_initialization','startup_folded_hold','return_to_folded_joint_rms','arm_target_rate_limit','no_arm_collision'}
                metrics=report.get('folded_metrics',{})
                if (report.get('workspace_fraction')!=1. or not folded.issubset(report.get('folded_gates',{}))
                        or not all(report['folded_gates'][key] for key in folded)
                        or not 0.<=metrics.get('initial_arm_max_abs_rad',float('inf'))<=1e-6):
                    raise ValueError('Final acceptance requires full workspace reached from the default folded start')
            if planned and name in ['cartesian','cartesian_isaac'] and (not report.get('kinematic_joint_goal_planning') or not report.get('policy_driven_motor_targets') or report.get('initial_home_servo_hold_s')!=0.):
                raise ValueError('Planned Cartesian evidence must identify the controller and avoid motor overrides')
    linked=json.loads(Path(extra['cartesian_isaac']).read_text())
    if linked.get('reference_mujoco_report')!=str(Path(cartesian).resolve()):
        raise ValueError('Isaac Cartesian targets must match the current MuJoCo audit')
    for terrain in ['rough','slope']:
        for variant in ['positive','negative','lateral']:
            pair=[json.loads(Path(extra[f'{terrain}_{variant}_{backend}']).read_text()) for backend in ['isaac','mujoco']]
            if not pair[0].get('terrain_sha256') or pair[0]['terrain_sha256']!=pair[1].get('terrain_sha256'):
                raise ValueError('Terrain transfer requires the identical exported surface')
    for variant in ['positive','negative','lateral']:
        for backend in ['isaac','mujoco']:
            report=json.loads(Path(extra[f'robust_{variant}_{backend}']).read_text())
            if len(report.get('recovery_windows',[]))!=2:raise ValueError('Both perturbation recoveries must be measured')


class WholeRobotSequence(Sequence):
    def __init__(self,args):
        self.args=args;self.child=None
        self.directory=ROOT/'logs/wf_whole_robot'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
        self.directory.mkdir(parents=True)
        self.state={'status':'running','workflow_pid':os.getpid(),'started_at':stamp(),
            'activity':'waiting_for_locomotion_acceptance','locomotion_workflow':str(args.locomotion_workflow.resolve()),
            'arm_progress_root':str(args.arm_progress_root.resolve()),'workspace_file':str(args.workspace_file.resolve()),
            'evaluation_protocol':'wf_whole_robot_v1','automatic_deployment_requires_all_physical_gates':True}
        self.update()

    def update(self,**fields):
        self.state.update(fields,updated_at=stamp());write_json(self.directory/'status.json',self.state)
        write_json(self.directory.parent/'latest_status.json',self.state|{'directory':str(self.directory)})

    def wait_dependency(self,path,done):
        while True:
            state=json.loads(path.read_text())
            if state.get('status') in done:return state
            if state.get('status') in ['failed','interrupted','superseded']:raise RuntimeError(f'Dependency needs attention: {path}: {state.get("error") or state["status"]}')
            self.update(dependency_activity=state.get('activity'),current_log=state.get('current_log'))
            time.sleep(20)

    def workspace(self,checkpoint,lateral,mild,label,resume=None):
        previous=json.loads((resume/'status.json').read_text()) if resume else {}
        reference=continuation_rehearsal_checkpoint(checkpoint,previous,mild=mild)
        command=[sys.executable,'-u',str(ROOT/'scripts/train_wf_workspace.py'),'--lateral-limit',str(lateral),
            '--workspace-file',str(self.args.workspace_file.resolve()),'--verify-initial','--balanced-refinement','--defer-approval',
            '--initial-checkpoint',str(checkpoint),'--rehearsal-checkpoint',str(reference),
            '--experiment-name','wf_arm_tbot_'+label,'--device','cuda:0']
        if mild:command+=['--mild-terrain','--target-refinement']
        command+=continuation_training_options(checkpoint,previous)
        if self.args.headwise_updates and '--headwise-updates' not in command:command.append('--headwise-updates')
        if resume:
            command.remove('--verify-initial')
            if previous.get('rehearsal_checkpoint'):
                command[command.index('--rehearsal-checkpoint')+1]=previous['rehearsal_checkpoint']
            stage=next(s for s in previous['stages'] if s['status'] not in ('approved','curriculum_ready_pending_final_acceptance'))
            command+=['--resume-workflow',str(resume.resolve())]
            if not getattr(self.args,'continue_joint_state',False):
                command+=['--stage-initialization',f'{stage["id"]}={checkpoint.resolve()}']
        log_path=self.directory/f'{label}_supervisor.log'
        with log_path.open('w') as log:
            self.child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
            self.update(activity='mild_terrain_joint_training' if mild else 'expanded_workspace_joint_training',
                child_pid=self.child.pid,current_log=str(log_path))
            while self.child.poll() is None:
                time.sleep(20)
                latest=json.loads((ROOT/'logs/wf_locomotion/latest_status.json').read_text())
                if latest.get('workflow_pid')==self.child.pid:self.update(joint_workflow=latest['directory'],
                    current_log=latest.get('current_log'),dependency_activity=latest.get('activity'))
        code=self.child.returncode;pid=self.child.pid;self.child=None
        if code!=0:raise RuntimeError(f'Joint training failed: {log_path}')
        state=json.loads((ROOT/'logs/wf_locomotion/latest_status.json').read_text())
        if state.get('workflow_pid')!=pid or state.get('status')!='complete':raise RuntimeError('Joint workflow did not complete acceptance')
        return state

    def extra_audits(self,checkpoint,lateral,cycle,cartesian):
        folder=self.directory/f'acceptance_{cycle:03d}';folder.mkdir()
        reports={};passed=True
        for terrain in ['rough','slope','robust']:
            for variant in ['positive','negative','lateral']:
                heightfield=folder/f'{terrain}_{variant}.npz'
                for backend in ['isaac','mujoco']:
                    key=f'{terrain}_{variant}_{backend}';report=folder/f'{key}.json'
                    command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend',backend,'--checkpoint',str(checkpoint),
                        '--mode','wbc','--speed','.3' if terrain!='robust' else '1.0','--yaw','.2','--seeds','6',
                        '--seed',str(7919+cycle*97+['rough','slope','robust'].index(terrain)*17+['positive','negative','lateral'].index(variant)),
                        '--free-contacts','--report',str(report),'--device','cuda:0']
                    if variant=='negative':command.append('--mirror-yaw')
                    if variant=='lateral':command+=['--lateral-speed',str(lateral)]
                    if terrain=='robust':command.append('--robustness')
                    elif backend=='isaac':command+=['--mild-terrain','--terrain-case',terrain,'--terrain-export',str(heightfield)]
                    else:command+=['--terrain-heightfield',str(heightfield)]
                    self.update(activity='independent_final_audits',evaluation_kind=key)
                    for retry in range(4):
                        code=self.execute(command,report.with_name(report.stem+f'_try{retry}.log'),isaac=backend=='isaac')
                        if code!=70:break
                    if code not in [0,2] or not report.exists():raise RuntimeError(f'Final audit did not complete: {key}')
                    result=json.loads(report.read_text())
                    if result.get('fatal_error'):raise RuntimeError(f'Final audit error: {key}: {result["fatal_error"]}')
                    passed=passed and bool(result.get('passed'));reports[key]=str(report)
                    self.update(extra_reports=reports,last_extra_evaluation=result)
        path=folder/'cartesian_isaac.json'
        self.update(activity='independent_final_audits',evaluation_kind='cartesian_isaac')
        command=[str(ROOT/'scripts/evaluate_wf_cartesian_isaac.py'),'--checkpoint',str(checkpoint),
            '--reference-report',str(cartesian),'--report',str(path),'--device','cuda:0','--seeds','3']
        code=self.execute(command,path.with_suffix('.log'),isaac=True)
        if code not in [0,2] or not path.exists():raise RuntimeError('Isaac Cartesian audit did not complete')
        result=json.loads(path.read_text());reports['cartesian_isaac']=str(path)
        passed=passed and bool(result.get('passed'));self.update(extra_reports=reports,last_extra_evaluation=result)
        return passed,reports

    def run(self):
        if self.args.joint_initial_checkpoint:
            candidate=self.args.joint_initial_checkpoint.resolve();lateral=self.args.lateral_limit
            self.update(activity='joint_initialization',initial_checkpoint=str(candidate),
                initialization_is_not_acceptance=True)
        else:
            first=self.wait_dependency(self.args.locomotion_workflow/'status.json',{'complete'})
            base=Path(first['stages'][-1]['checkpoint']);lateral=first['lateral_limit_m_s']
            self.update(activity='waiting_for_expanded_arm_initialization')
            self.wait_dependency(self.args.arm_progress_root/'latest_status.json',{'checkpoint_ready'})
            arm=Path(json.loads((self.args.arm_progress_root/'supervised_candidate.json').read_text())['checkpoint'])
            candidate=merge_candidate(base,arm,self.directory/'combined_initialization')
        combined=json.loads((candidate.parent/'workspace_supervised.json').read_text())
        bank_hash=hashlib.sha256(self.args.workspace_file.read_bytes()).hexdigest()
        if combined['workspace_sha256']!=bank_hash:raise RuntimeError('Arm candidate uses a different workspace bank')
        joint=self.workspace(candidate,lateral,False,'unified_cartesian_piper_x',resume=self.args.resume_joint_workflow)
        candidate=Path(joint['stages'][-1]['checkpoint'])
        cycle=0
        while True:
            cycle+=1
            joint=self.workspace(candidate,lateral,True,f'unified_mild_refinement_{cycle:03d}')
            candidate=Path(joint['stages'][-1]['checkpoint'])
            passed,reports=self.extra_audits(candidate,lateral,cycle,joint['cartesian_report'])
            self.update(acceptance_cycles=cycle,candidate_checkpoint=str(candidate))
            if not passed:continue
            nominal=joint['stages'][-1]['evaluations'][-1]['reports']
            validate_final_reports(candidate,nominal,joint['stationary_audit_reports'],joint['cartesian_report'],reports)
            planned=bool(yaml.safe_load((candidate.parent/'params/agent.yaml').read_text()).get('policy',{}).get('workspace_arm_joint_goal',False))
            manifest={'status':'approved','mode':'wbc','checkpoint':str(candidate.resolve()),
                'checkpoint_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest(),'approved_at':stamp(),
                'evaluation_protocol':'wf_whole_robot_v1','validation_device':'cuda:0',
                'speed_limit_m_s':1.,'lateral_limit_m_s':lateral,'yaw_limit_rad_s':.2,
                'mild_terrain_validated_speed_m_s':.3,'rough_sim2sim_validated':True,
                'max_peak_to_valley_roughness_m':.03,'max_slope_deg':3.,
                'workspace_file':str(self.args.workspace_file.resolve()),'workspace_sha256':bank_hash,
                'workspace_fraction':1.,'arm_start_joint_rad':[0.]*6,
                'kinematic_joint_goal_planning':planned,'policy_driven_motor_targets':True,
                'base_velocity_reference':'root_com_in_body_frame',
                'reports':nominal,'stationary_audit_reports':joint['stationary_audit_reports'],
                'cartesian_report':joint['cartesian_report'],'terrain_and_robustness_reports':reports,'workflow':str(self.directory)}
            current=ROOT/'logs/wf_training_sequence/approved_wbc.json'
            write_json(self.directory/'previous_deployment.json',json.loads(current.read_text()))
            write_json(self.directory/'approved_wbc.json',manifest);write_json(current,manifest)
            self.update(status='complete',activity='finished',finished_at=stamp(),approved_checkpoint=str(candidate),
                approval=str(self.directory/'approved_wbc.json'))
            return


def main():
    p=argparse.ArgumentParser();p.add_argument('--locomotion-workflow',type=Path,required=True)
    p.add_argument('--arm-progress-root',type=Path,default=ROOT/'logs/wf_piper_x_workspace_refined')
    p.add_argument('--workspace-file',type=Path,default=ROOT/'data/wf_arm_workspace_piper_x_v2.json')
    p.add_argument('--joint-initial-checkpoint',type=Path,help='Start joint training from an explicitly merged neural initialization; no acceptance is implied')
    p.add_argument('--resume-joint-workflow',type=Path,help='Resume recorded joint stages with the explicit improved initialization; completed training and audit history are preserved')
    p.add_argument('--lateral-limit',type=float,default=.1)
    p.add_argument('--headwise-updates',action='store_true')
    p.add_argument('--continue-joint-state',action='store_true',help='Resume the recorded pending candidate and reports without replacing the current stage initialization')
    p.add_argument('--train-python',default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    p.add_argument('--mujoco-python',default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    args=p.parse_args()
    if not 0<args.lateral_limit<=.3:p.error('Lateral limit must be in (0,.3]')
    if args.resume_joint_workflow and not args.joint_initial_checkpoint:p.error('Joint resume requires an explicit initialization checkpoint')
    if args.continue_joint_state and not args.resume_joint_workflow:p.error('Continuing joint state requires an existing joint workflow')
    workflow=WholeRobotSequence(args)
    def stop(signum,frame):
        if workflow.child is not None and workflow.child.poll() is None:
            try:os.killpg(workflow.child.pid,signum)
            except ProcessLookupError:pass
        workflow.update(status='interrupted',activity='stopped');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:workflow.run()
    except Exception as error:workflow.update(status='failed',error=str(error));traceback.print_exc();return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
