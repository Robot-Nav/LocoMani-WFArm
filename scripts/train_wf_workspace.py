"""Train folded-home WBC, expanding arm reach before increasing base speed."""
import argparse,json,math,os,re,signal,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from train_wf_sequence import Sequence,write_json,stamp
from wf_quality import acceptance_loss

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/wf_arm_workspace'
PROTOCOL='wf_quality_v5_folded_workspace_both_yaw'
STRICT_PROTOCOL='wf_quality_v6_folded_workspace_standstill'
FREE_PROTOCOL='wf_quality_v7_free_contacts_flat'


def recovery_due(record,interval=4000):
    """Count completed updates since initialization/recovery, including partial blocks."""
    anchors=[0]
    anchors.extend(item.get('after_stage_iterations',0) for item in record.get('initializations',[]))
    anchors.extend(item.get('iterations',0) for item in record.get('recoveries',[]))
    return record['iterations']-max(anchors)>=interval


def workspace_curriculum_ready(checkpoint,reports,fraction,updates_since_initialization):
    """Training readiness only; strict deployment acceptance is unchanged."""
    required={'isaac','mujoco','isaac_negative_yaw','mujoco_negative_yaw','isaac_lateral','mujoco_lateral'}
    if fraction>=1. or updates_since_initialization<500 or set(reports)!=required:return False
    safe={'no_termination','folded_initialization','startup_folded_hold','return_to_folded_joint_rms',
          'arm_target_rate_limit','no_arm_collision','orientation','gripper','body_balance','leg_smoothness'}
    bank=None
    for name,path in reports.items():
        report=json.loads(Path(path).read_text());metrics=report.get('metrics',{})
        if (report.get('diagnostic_only') or report.get('fatal_error')
                or report.get('checkpoint')!=str(Path(checkpoint).resolve())
                or report.get('evaluation_protocol')!=FREE_PROTOCOL
                or report.get('workspace_fraction')!=fraction
                or report.get('seeds',0)<6 or report.get('sample_count',0)<1200
                or not all(report.get('gates',{}).get(key) is True for key in safe)
                or report.get('folded_metrics',{}).get('initial_arm_max_abs_rad',1.)>1e-6):return False
        if not report.get('workspace_sha256'):return False
        if bank is None:bank=report['workspace_sha256']
        elif bank!=report['workspace_sha256']:return False
        limits={'max_case_tcp_error_rms_m':.04,'max_case_linear_error_rms_m_s':.2,
                'max_case_yaw_error_rms_rad_s':.15,'max_no_support_s':.12,
                'max_env_airborne_spin_time_rms_rad_s':1.}
        if any(not math.isfinite(metrics.get(key,float('inf'))) or metrics.get(key,float('inf'))>limit for key,limit in limits.items()):return False
        if not math.isfinite(metrics.get('min_total_support_fraction',float('nan'))) or metrics.get('min_total_support_fraction',0.)<.95:return False
        if name.endswith('_lateral') and (metrics.get('min_achieved_lateral_speed_m_s',0.)<.075
                or metrics.get('max_lateral_error_rms_m_s',1.)>.05):return False
    return True


class WorkspaceSequence(Sequence):
    def __init__(self,args):
        self.args=args;self.child=None
        if args.resume_workflow:
            self.directory=args.resume_workflow.resolve()
            self.state=json.loads((self.directory/'status.json').read_text())
            if self.state['status']=='complete':raise ValueError('Workspace workflow is already complete')
            if self.state.get('evaluation_protocol') not in [PROTOCOL,STRICT_PROTOCOL,FREE_PROTOCOL]:raise ValueError('Resume requires a supported folded-home command protocol')
            if args.initial_checkpoint is None and self.state.get('initial_checkpoint'):
                args.initial_checkpoint=Path(self.state['initial_checkpoint'])
            args.base_checkpoint=Path(self.state['source_base_checkpoint'])
            self.state.setdefault('restarts',[]).append({'at':stamp(),'previous_pid':self.state['workflow_pid'],'reason':self.state.get('error')})
            self.state.update(status='running',workflow_pid=os.getpid(),error=None)
            for key in ('finished_at','signal','child_pid','last_exit_code','last_process_error'):
                self.state.pop(key,None)
        else:
            self.directory=BASE/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
            self.directory.mkdir(parents=True)
            self.state={'status':'running','started_at':stamp(),'workflow_pid':os.getpid(),'mode':'wbc',
                    'evaluation_protocol':FREE_PROTOCOL if getattr(args,'lateral_limit',0.) else STRICT_PROTOCOL if getattr(args,'standstill_refinement',False) else PROTOCOL,'stages':[],'evaluation_seeds':args.evaluation_seeds,
                    'source_base_checkpoint':str(args.base_checkpoint),'target_speed_m_s':1.,'keep_training':True,
                    'arm_action_contract':'folded_workspace_v2','initial_checkpoint':str(args.initial_checkpoint) if args.initial_checkpoint else None}
        self.state.setdefault('experiment_name',args.experiment_name)
        self.state.setdefault('target_refinement',getattr(args,'target_refinement',False))
        self.state.setdefault('lateral_limit_m_s',getattr(args,'lateral_limit',0.))
        self.state.setdefault('balanced_refinement',getattr(args,'balanced_refinement',False))
        if getattr(args,'headwise_updates',False):self.state['headwise_updates']=True
        if getattr(args,'td3',False):self.state['td3']=True
        if getattr(args,'adaptive_variance',False):self.state['adaptive_variance']=True
        if getattr(args,'robust_arm_ik',False):self.state['robust_arm_ik']=True
        if getattr(args,'directional_arm_ik',False):self.state['directional_arm_ik']=True
        if getattr(args,'balance_physics_domains',False):self.state['balance_physics_domains']=True
        if getattr(args,'transactional_updates',False):self.state['transactional_updates']=True
        if getattr(args,'backtracking_updates',False):self.state['backtracking_updates']=True
        if getattr(args,'progressive_workspace_curriculum',False):self.state['progressive_workspace_curriculum']=True
        for argument,key in [('leg_reset_range','leg_reset_range_rad'),('sensor_noise_scale','sensor_noise_scale'),('workspace_boundary_fraction','workspace_boundary_fraction')]:
            value=getattr(args,argument,None)
            if value is not None:self.state[key]=value
        self.state.setdefault('freeze_arm',getattr(args,'freeze_arm',False))
        self.state.setdefault('mild_terrain',getattr(args,'mild_terrain',False))
        self.state.setdefault('defer_approval',getattr(args,'defer_approval',False))
        if getattr(args,'defer_approval',False):self.state['defer_approval']=True
        if getattr(args,'mild_terrain',False):self.state['mild_terrain']=True
        self.state.setdefault('workspace_file',str(args.workspace_file.resolve()) if getattr(args,'workspace_file',None) else None)
        if self.state.get('workspace_file'):
            self.state['workspace_sha256']=__import__('hashlib').sha256(Path(self.state['workspace_file']).read_bytes()).hexdigest()
        self.state.setdefault('training_device',args.device or 'cuda:0')
        self.state.setdefault('training_num_envs',args.num_envs)
        if getattr(args,'mujoco_training_envs',None) is not None:self.state['mujoco_training_envs']=args.mujoco_training_envs
        if getattr(args,'base_height_weight',None) is not None:self.state['base_height_reward_weight']=args.base_height_weight
        if getattr(args,'tcp_position_std',None) is not None:self.state['tcp_position_reward_std_m']=args.tcp_position_std
        if getattr(args,'desynchronize_rollouts',False):self.state['desynchronize_rollouts']=True
        if getattr(args,'balance_observer_domains',False):self.state['balance_observer_domains']=True
        if args.device is not None:self.state['training_device']=args.device
        self.state['rehearsal_checkpoint']=str(args.rehearsal_checkpoint) if args.rehearsal_checkpoint else self.state.get('rehearsal_checkpoint')
        if args.rehearsal_checkpoint is None and self.state.get('rehearsal_checkpoint'):
            args.rehearsal_checkpoint=Path(self.state['rehearsal_checkpoint'])
        self.state.setdefault('stage_initializations',{}).update(dict(value.split('=',1) for value in args.stage_initialization))
        self.update()

    def update(self,**changes):
        self.state.update(changes);self.state['updated_at']=stamp()
        write_json(self.directory/'status.json',self.state)
        write_json(BASE/'latest_status.json',self.state|{'directory':str(self.directory)})

    def advance_training_curriculum(self,record,checkpoint,fraction,reports):
        if not self.state.get('progressive_workspace_curriculum'):return False
        anchors=[0]+[item.get('after_stage_iterations',0) for item in record.get('initializations',[])]
        updates=record['iterations']-max(anchors)
        if not workspace_curriculum_ready(checkpoint,reports,fraction,updates):return False
        record.update(status='curriculum_ready_pending_final_acceptance',checkpoint=str(checkpoint),
            curriculum_readiness={'at':stamp(),'reports':reports,'is_approval':False,
                'requires_full_workspace_strict_acceptance':True,'updates_since_initialization':updates})
        self.update(activity='expanding_training_workspace_without_approval')
        return True

    def approve(self,record,checkpoint,fraction,speed,reports):
        if record.get('iterations',0)<500:raise RuntimeError('Initialization cannot be approved before 500 joint PPO updates')
        required={'isaac','mujoco','isaac_negative_yaw','mujoco_negative_yaw'}
        free=self.state.get('evaluation_protocol')==FREE_PROTOCOL
        if free:required.update({'isaac_lateral','mujoco_lateral'})
        folded={'folded_initialization','startup_folded_hold','return_to_folded_joint_rms','arm_target_rate_limit','no_arm_collision'}
        if set(reports)!=required:raise RuntimeError('Workspace approval requires all four physical groups')
        for key,path in reports.items():
            result=json.loads(Path(path).read_text())
            if result.get('acceptance_profile','strict_v1')!=self.state.get('acceptance_profile','strict_v1'):
                raise RuntimeError('Workspace reports use a different acceptance profile')
            if self.state.get('workspace_file') and result.get('workspace_sha256')!=self.state['workspace_sha256']:
                raise RuntimeError('Workspace acceptance must use the exact requested target bank')
            if free and key.endswith('_lateral') and result.get('lateral_speed_m_s')!=self.state['lateral_limit_m_s']:
                raise RuntimeError('Lateral reports must cover the trained lateral limit')
            if free and not {'total_support','body_balance','leg_smoothness'}.issubset(result.get('gates',{})):
                raise RuntimeError('Unified acceptance requires support, balance and leg smoothness measurements')
            if (not result.get('passed') or result.get('diagnostic_only') or result.get('fatal_error')
                    or result.get('evaluation_protocol')!=self.state.get('evaluation_protocol',PROTOCOL)
                    or result.get('checkpoint')!=str(checkpoint) or result.get('workspace_fraction')!=fraction
                    or result.get('arm_action_mapping')!='joint_limits_affine_v2'
                    or not folded.issubset(result.get('folded_gates',{})) or not all(result['gates'].values())):
                raise RuntimeError('Refusing incomplete or incompatible workspace acceptance')
        strict=self.state.get('evaluation_protocol') in [STRICT_PROTOCOL,FREE_PROTOCOL]
        if strict:
            audits=self.state.get('stationary_audit_reports',{})
            if set(audits)!={'isaac','mujoco'}:raise RuntimeError('Strict standstill approval requires both long stationary audits')
            for path in audits.values():
                result=json.loads(Path(path).read_text())
                expected='wf_stationary_audit_v2_free_contacts' if free else 'wf_stationary_audit_v1'
                if not result.get('passed') or result.get('checkpoint')!=str(checkpoint) or result.get('evaluation_protocol')!=expected or result.get('diagnostic_only'):
                    raise RuntimeError('Long stationary audits must pass without teacher overrides')
        if self.state.get('freeze_arm',False):
            self.state['freeze_arm']=False
            record['arm_unfreeze_after_iterations']=record['iterations']
            self.update(activity='joint_refinement_required',arm_unfreeze_checkpoint=str(checkpoint))
            return None
        if record.get('arm_unfreeze_after_iterations') is not None and record['iterations']-record['arm_unfreeze_after_iterations']<500:
            self.update(activity='joint_refinement_requires_500_updates')
            return None
        if self.state.get('balanced_refinement'):
            cartesian=json.loads(Path(self.state['cartesian_report']).read_text())
            if not cartesian.get('passed') or cartesian.get('checkpoint')!=str(checkpoint):
                raise RuntimeError('Cartesian six-direction precision must pass for this exact checkpoint')
        device=self.state.get('training_device','cuda:0')
        record.update(status='cpu_validated' if device=='cpu' else 'approved',checkpoint=str(checkpoint),finished_at=stamp());self.update()
        approval={'status':'approved','mode':'wbc','checkpoint':str(checkpoint),'speed_limit_m_s':speed,
            'yaw_limit_rad_s':.2,'workspace_fraction':fraction,'evaluation_protocol':self.state.get('evaluation_protocol',PROTOCOL),'evaluation_seeds':self.args.evaluation_seeds,
            'yaw_directions':[-1,1],'support_force_window_s':.02,'reports':reports,'workflow':str(self.directory),'approved_at':stamp(),
            'initial_arm_joint_pos':[0.]*6,'arm_workspace_version':self.state.get('arm_action_contract','folded_workspace_v1')}
        approval['validation_device']=device
        approval['lateral_limit_m_s']=self.state.get('lateral_limit_m_s',0.)
        approval['workspace_file']=self.state.get('workspace_file')
        approval['workspace_sha256']=self.state.get('workspace_sha256')
        approval['training_on_mild_terrain']=self.state.get('mild_terrain',False)
        approval['rough_sim2sim_validated']=False
        if self.state.get('cartesian_report'):approval['cartesian_report']=self.state['cartesian_report']
        if strict:approval['stationary_audit_reports']=self.state['stationary_audit_reports']
        if device=='cpu':
            approval['status']='cpu_validated_pending_gpu'
            write_json(BASE/'cpu_validated_wbc.json',approval)
            self.update(status='awaiting_gpu_validation',activity='cpu_checks_complete')
            return False
        write_json(self.directory/'stage_acceptance.json',approval)
        if not self.state.get('defer_approval') and not self.state.get('mild_terrain'):
            write_json(BASE/'approved_wbc.json',approval)
        if fraction==1. and speed==1. and not self.state.get('defer_approval') and not self.state.get('mild_terrain'):
            old=ROOT/'logs/wf_training_sequence/approved_wbc.json';backup=BASE/'legacy_approved_wbc_before_workspace.json'
            if not backup.exists():write_json(backup,json.loads(old.read_text()))
            write_json(old,approval)
        return True

    def evaluate(self,checkpoint,fraction,speed,label):
        reports={};passed=True;loss=0.
        free=self.state.get('evaluation_protocol')==FREE_PROTOCOL
        variants=[('isaac',1),('mujoco',1),('isaac',-1),('mujoco',-1)]
        if free:variants += [('isaac',0),('mujoco',0)]
        for backend,sign in variants:
            key=backend+('_lateral' if sign==0 else '_negative_yaw' if sign<0 else '')
            path=self.directory/f'{label}_{key}.json'
            command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend',backend,'--checkpoint',str(checkpoint),
                     '--mode','wbc','--speed',str(speed),'--yaw','.2','--seeds',str(self.args.evaluation_seeds),
                     '--report',str(path),'--device',self.state.get('training_device','cuda:0')]
            if sign<0:command.append('--mirror-yaw')
            if self.state['evaluation_protocol']==STRICT_PROTOCOL:command.append('--strict-standstill')
            if free:
                command.append('--free-contacts')
                if sign==0:command+=['--lateral-speed',str(self.state['lateral_limit_m_s'])]
            self.update(activity='evaluating',evaluation_backend=backend,evaluation_yaw_direction=sign)
            for retry in range(4):
                code=self.execute(command,path.with_name(path.stem+f'_try{retry}.log'),isaac=backend=='isaac')
                if code!=70:break
            if code not in (0,2) or not path.exists():raise RuntimeError(f'Workspace evaluation failed: {path}, exit {code}')
            result=json.loads(path.read_text());reports[key]=str(path)
            if result.get('fatal_error'):raise RuntimeError(f'Workspace evaluator error in {path}: {result["fatal_error"]}')
            ok=result.get('passed') and result.get('evaluation_protocol')==self.state['evaluation_protocol']
            passed=passed and bool(ok)
            if free:
                from wf_locomotion import acceptance_loss as free_loss
                loss+=free_loss(result,self.state['lateral_limit_m_s'])
            else:loss+=acceptance_loss(result)+sum(not g for g in result.get('folded_gates',{}).values())
            self.update(last_evaluation=result,evaluation_reports=reports)
        if passed and self.state['evaluation_protocol'] in [STRICT_PROTOCOL,FREE_PROTOCOL]:
            audits={}
            for backend in ['isaac','mujoco']:
                path=self.directory/f'{label}_stationary_{backend}_60s.json'
                command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend',backend,'--checkpoint',str(checkpoint),
                    '--mode','wbc','--speed',str(speed),'--yaw','.2','--seeds','3','--seed','1973','--duration','60',
                    '--stationary-audit','--report',str(path),'--device',self.state.get('training_device','cuda:0')]
                if free:command.append('--free-contacts')
                self.update(activity='evaluating',evaluation_backend=backend,evaluation_kind='stationary_60s')
                code=self.execute(command,path.with_suffix('.log'),isaac=backend=='isaac')
                if code not in [0,2] or not path.exists():raise RuntimeError(f'Stationary audit failed to run: {path}')
                result=json.loads(path.read_text());audits[backend]=str(path)
                passed=passed and bool(result.get('passed'));loss+=sum(not v for v in result.get('gates',{}).values())
                self.update(last_stationary_audit=result,stationary_audit_reports=audits)
        if passed and self.state.get('balanced_refinement') and not self.state.get('freeze_arm'):
            path=self.directory/f'{label}_cartesian.json'
            self.update(activity='evaluating',evaluation_backend='mujoco',evaluation_kind='cartesian_6dof')
            code=self.execute([str(ROOT/'scripts/evaluate_wf_cartesian.py'),'--checkpoint',str(checkpoint),'--report',str(path)],
                path.with_suffix('.log'))
            if code not in [0,2] or not path.exists():raise RuntimeError('Cartesian audit did not complete')
            result=json.loads(path.read_text());passed=bool(result.get('passed'))
            loss+=sum(not v for v in result['gates'].values())
            self.update(cartesian_report=str(path),last_cartesian_evaluation=result)
        return passed,reports,loss

    def run(self):
        if self.state.get('target_refinement') and 'initial_preflight' not in self.state:
            raise RuntimeError('Target refinement requires recorded full-workspace 1m/s preflight diagnostics')
        checkpoint=self.args.initial_checkpoint
        stages=self.stage_specs()
        for stage_index,(fraction,speed) in enumerate(stages):
            name=f'arm_{fraction:.2f}_speed_{speed:.1f}'
            pending=False
            if stage_index<len(self.state['stages']):
                record=self.state['stages'][stage_index]
                if record['id']!=name:
                    raise ValueError(f'Recorded workspace stage {record["id"]} does not match requested stage {name}; migrate the saved curriculum explicitly')
                if record['status'] in ('approved','curriculum_ready_pending_final_acceptance'):
                    checkpoint=Path(record['checkpoint']);continue
                if self.state.get('candidate_checkpoint') and record['iterations']>0:
                    checkpoint=Path(self.state['candidate_checkpoint'])
                    pending=not record['evaluations'] or record['evaluations'][-1]['iterations']<record['iterations']
                if record['status']=='cpu_validated':
                    checkpoint=Path(record['checkpoint']);pending=True
            else:
                record={'id':name,'workspace_fraction':fraction,'speed_m_s':speed,'status':'training','iterations':0,'evaluations':[]}
                self.state['stages'].append(record)
            initialization=self.state.get('stage_initializations',{}).get(name)
            if initialization and record.get('applied_stage_initialization')!=initialization:
                replacement=Path(initialization).resolve()
                if not replacement.is_file():raise ValueError(f'Missing stage initialization: {replacement}')
                record.setdefault('initializations',[]).append({'at':stamp(),'previous_checkpoint':str(checkpoint),
                    'checkpoint':str(replacement),'after_stage_iterations':record['iterations'],
                    'reason':'Explicit initialization; must complete a new PPO block and all physical gates'})
                record['applied_stage_initialization']=initialization
                record.pop('best_checkpoint',None);record.pop('best_validation_loss',None)
                checkpoint=replacement;pending=False
                self.update(candidate_checkpoint=str(checkpoint))
            best=checkpoint;best_loss=(self.state.get('initial_preflight',{}).get('loss',float('inf')) if stage_index==0 else float('inf'))
            improved_after=record.get('initializations',[{}])[-1].get('after_stage_iterations',-1)
            if improved_after>=0:best_loss=float('inf')
            for evaluation in record['evaluations']:
                if evaluation['iterations']<=improved_after:continue
                prior=Path(evaluation['checkpoint'])
                if prior.is_file() and evaluation.get('loss',float('inf'))<best_loss:
                    best,best_loss=prior,evaluation['loss']
            if not pending and record['evaluations']:
                latest=record['evaluations'][-1]
                if latest['checkpoint']==str(checkpoint) and self.advance_training_curriculum(
                        record,checkpoint,fraction,latest['reports']):continue
            while True:
                if self.state.get('freeze_arm') and record['iterations']>=1000:
                    self.state['freeze_arm']=False
                    record['arm_unfreeze_after_iterations']=record['iterations']
                    self.update(activity='joint_refinement_required',arm_unfreeze_checkpoint=str(checkpoint))
                if pending:
                    pending=False;label=f'{name}_{record["iterations"]}'
                    gpu_recheck=record['status']=='cpu_validated' and self.state.get('training_device','cuda:0')!='cpu'
                    if gpu_recheck:label+='_gpu_recheck'
                    passed,reports,loss=self.evaluate(checkpoint,fraction,speed,label)
                    record['evaluations'].append({'checkpoint':str(checkpoint),'iterations':record['iterations'],'passed':passed,'reports':reports,'loss':loss})
                    if gpu_recheck:
                        self.state['gpu_recheck']={'passed':passed,'reports':reports,'iterations':record['iterations']}
                        if not passed:record['status']='training'
                        self.update()
                    if loss<best_loss:best,best_loss=checkpoint,loss
                    if passed:
                        decision=self.approve(record,checkpoint,fraction,speed,reports)
                        if decision is None:continue
                        if not decision:return
                        break
                    if self.advance_training_curriculum(record,checkpoint,fraction,reports):break
                if recovery_due(record) and best is not None:
                    checkpoint=best
                    record.setdefault('recoveries',[]).append({'at':stamp(),'iterations':record['iterations'],
                        'checkpoint':str(best),'loss':best_loss})
                    self.update(candidate_checkpoint=str(checkpoint),activity='restoring_best_physical_candidate')
                label=f'{name}_{record["iterations"]+self.args.chunk_iterations}'
                command=[str(ROOT/'scripts/rsl_rl/train.py'),'--task','WF-ARM-TBOT-WBC','--num_envs',str(self.state.get('training_num_envs',self.args.num_envs)),
                         '--headless','--max_iterations',str(self.args.chunk_iterations),'--wf_stage','wbc','--wf_speed_limit',str(speed),
                         '--wf_yaw_limit','.2','--wf_bounded_policy','--wf_transfer_profile','--wf_minimum_wheel_force','50',
                         '--wf_arm_workspace',str(fraction),'--experiment_name',self.state['experiment_name'],'--run_name',label,
                         '--seed',str(431+stage_index*100+record['iterations']//self.args.chunk_iterations
                            +int(self.state.get('training_seed_offset',0)))]
                command+=['--device',self.state.get('training_device','cuda:0')]
                if self.state.get('evaluation_protocol',PROTOCOL)==STRICT_PROTOCOL:command.append('--wf_standstill_refinement')
                if self.state.get('balanced_refinement'):command.append('--wf_balanced_refinement')
                if self.state.get('headwise_updates'):command.append('--wf_headwise_updates')
                if self.state.get('td3'):command.append('--wf_td3')
                if self.state.get('adaptive_variance'):command.append('--wf_adaptive_variance')
                if self.state.get('robust_arm_ik'):command.append('--wf_robust_arm_ik')
                if self.state.get('directional_arm_ik'):command.append('--wf_directional_arm_ik')
                if self.state.get('mujoco_training_envs'):command+=['--wf_mujoco_envs',str(self.state['mujoco_training_envs'])]
                if self.state.get('balance_physics_domains'):command.append('--wf_balance_physics_domains')
                if self.state.get('balance_observer_domains'):command.append('--wf_balance_observer_domains')
                if self.state.get('base_height_reward_weight') is not None:command+=['--wf_base_height_weight',str(self.state['base_height_reward_weight'])]
                if self.state.get('tcp_position_reward_std_m') is not None:command+=['--wf_tcp_position_std',str(self.state['tcp_position_reward_std_m'])]
                if self.state.get('desynchronize_rollouts'):command.append('--wf_desynchronize_rollouts')
                if self.state.get('transactional_updates'):command.append('--wf_transactional_updates')
                if self.state.get('backtracking_updates'):command.append('--wf_backtracking_updates')
                for key,option in [('leg_reset_range_rad','--wf_leg_reset_range'),('sensor_noise_scale','--wf_sensor_noise_scale'),('workspace_boundary_fraction','--wf_workspace_boundary_fraction')]:
                    if self.state.get(key) is not None:command+=[option,str(self.state[key])]
                if self.state.get('mild_terrain'):command.append('--wf_mild_terrain')
                if self.state.get('freeze_arm'):command.append('--wf_freeze_arm')
                if self.state.get('lateral_limit_m_s',0.):
                    command+=['--wf_lateral_limit',str(self.state['lateral_limit_m_s'])]
                    if record['iterations']==0:
                        from wf_workspace import ConfigLoader
                        import yaml
                        saved=yaml.load((checkpoint.parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
                        if max(abs(v) for v in saved['commands']['base_velocity']['ranges']['lin_vel_y'])==0.:
                            command.append('--wf_lateral_initialize')
                if self.state.get('workspace_file'):command+=['--wf_workspace_file',self.state['workspace_file']]
                if checkpoint:command+=['--wf_init_checkpoint',str(checkpoint)]
                else:command+=['--wf_workspace_base_checkpoint',str(self.args.base_checkpoint)]
                if self.args.rehearsal_checkpoint:command+=['--wf_workspace_rehearsal',str(self.args.rehearsal_checkpoint)]
                self.update(current_stage=name,activity='training',workspace_fraction=fraction,speed_limit_m_s=speed)
                for retry in range(4):
                    log=self.directory/f'{label}_train_try{retry}.log';code=self.execute(command,log,isaac=True)
                    if code!=70:break
                if code!=0:raise RuntimeError(f'Training failed with exit {code}: {log}')
                match=re.search(r'Exact experiment name requested from command line: ([^\n]+)',log.read_text(errors='replace'))
                if not match:raise RuntimeError(f'Missing exact run directory in {log}')
                run=ROOT/'logs/rsl_rl'/self.state['experiment_name']/f'{match.group(1).strip()}_{label}'
                checkpoint=max(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
                record['iterations']+=self.args.chunk_iterations
                self.update(candidate_checkpoint=str(checkpoint))
                passed,reports,loss=self.evaluate(checkpoint,fraction,speed,label)
                record['evaluations'].append({'checkpoint':str(checkpoint),'iterations':record['iterations'],'passed':passed,'reports':reports,'loss':loss})
                # Freezing protects the old arm map during the initial base
                # adaptation. It must not prevent later whole-body coupling.
                if self.state.get('freeze_arm') and record['iterations']>=1000:
                    self.state['freeze_arm']=False
                    record['arm_unfreeze_after_iterations']=record['iterations']
                    self.update(activity='joint_refinement_required',arm_unfreeze_checkpoint=str(checkpoint))
                if loss<best_loss:
                    best,best_loss=checkpoint,loss
                    record.update(best_checkpoint=str(best),best_validation_loss=best_loss)
                if passed:
                    decision=self.approve(record,checkpoint,fraction,speed,reports)
                    if decision is None:continue
                    if not decision:return
                    break
                if self.advance_training_curriculum(record,checkpoint,fraction,reports):break
        self.update(status='complete',activity='finished',finished_at=stamp())

    def stage_specs(self):
        if self.state.get('target_refinement',False):return [(1.,1.)]
        if self.state.get('workspace_file') and self.state.get('lateral_limit_m_s',0.):
            return [(.5,1.),(.75,1.),(1.,1.)]
        if self.state.get('lateral_limit_m_s',0.):return [(1.,1.)]
        return [(.25,.2),(.5,.2),(.75,.2),(1.,.2),(1.,.4),(1.,.6),(1.,.8),(1.,1.)]


def main():
    global BASE
    p=argparse.ArgumentParser();p.add_argument('--num-envs',type=int,default=2048);p.add_argument('--chunk-iterations',type=int,default=500)
    p.add_argument('--evaluation-seeds',type=int,default=6)
    p.add_argument('--experiment-name',default='wf_arm_tbot_wbc_workspace_v2')
    p.add_argument('--device',choices=['cpu','cuda:0'],default=None,help='CPU validation never replaces GPU deployment approval')
    p.add_argument('--target-refinement',action='store_true',help='Refine full workspace at 1m/s after recording four preflight diagnostics; final approval still requires all gates and >=500 joint PPO updates')
    p.add_argument('--standstill-refinement',action='store_true',help='Strict zero-command wheel/velocity and 60s pose-drift acceptance')
    p.add_argument('--lateral-limit',type=float,default=0.,help='Unified learned locomotion on flat ground; start lateral curriculum in (0,.3] m/s')
    p.add_argument('--workspace-file',type=Path,help='New collision-checked arm workspace, recorded and checked in physical acceptance')
    p.add_argument('--workspace-boundary-fraction',type=float,default=None,help='Optional non-home sampling fraction for geometric workspace boundary targets')
    p.add_argument('--balanced-refinement',action='store_true',help='Bound auxiliary gradient influence and increase coverage of the newly trained lateral command axis')
    p.add_argument('--headwise-updates',action='store_true',help='Experimental independent gradient clipping for jointly trained body, arm and critic')
    p.add_argument('--td3',action='store_true',help='Continue the optional asymmetric TD3 backend; physical approval remains unchanged')
    p.add_argument('--adaptive-variance',action='store_true',help='Train exploration variance with its own KL-adaptive learning rate')
    p.add_argument('--robust-arm-ik',action='store_true',help='Bounded refinement of inaccurate arm joint-goal references, recorded in checkpoint configuration')
    p.add_argument('--directional-arm-ik',action='store_true',help='Direction-preserving bounded arm reference refinement, versioned in checkpoint configuration')
    p.add_argument('--mujoco-training-envs',type=int,default=None,help='Optional extra MuJoCo rollout environments using the same PPO policy')
    p.add_argument('--balance-physics-domains',action='store_true',help='Give both physics domains equal actor objective weight')
    p.add_argument('--base-height-weight',type=float,default=None,help='Optional negative base-height penalty weight; preserve its existing target')
    p.add_argument('--desynchronize-rollouts',action='store_true',help='Physically stagger home-started mixed rollouts before learning')
    p.add_argument('--tcp-position-std',type=float,default=None,help='TCP reward precision scale in metres')
    p.add_argument('--balance-observer-domains',action='store_true',help='Equal physical-domain weight for training-only velocity supervision')
    p.add_argument('--transactional-updates',action='store_true',help='Reject and restore oversized actor optimizer steps')
    p.add_argument('--backtracking-updates',action='store_true',help='Shrink oversized actor proposals within the same KL budget')
    p.add_argument('--progressive-workspace-curriculum',action='store_true',help='Advance partial training ranges after safe tracking readiness; only full strict acceptance can approve deployment')
    p.add_argument('--leg-reset-range',type=float,default=None,help='Optional leg initial-state perturbation in radians; folded arm start is fixed')
    p.add_argument('--sensor-noise-scale',type=float,default=None,help='Optional training observation-noise scale; acceptance remains independent')
    p.add_argument('--freeze-arm',action='store_true',help='Retain arm weights initially, then require >=500 unfrozen joint updates and full revalidation before approval')
    p.add_argument('--mild-terrain',action='store_true',help='Train on gentle mixed terrain; downstream terrain acceptance is still required')
    p.add_argument('--defer-approval',action='store_true',help='Record stage acceptance without replacing the default deployment checkpoint')
    p.add_argument('--train-python',default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    p.add_argument('--mujoco-python',default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    p.add_argument('--base-checkpoint',type=Path,default=None)
    p.add_argument('--resume-workflow',type=Path,default=None)
    p.add_argument('--initial-checkpoint',type=Path,default=None)
    p.add_argument('--rehearsal-checkpoint',type=Path,default=None)
    p.add_argument('--stage-initialization',action='append',default=[],metavar='STAGE=CHECKPOINT',
                   help='Explicit improved initialization for an unfinished stage, recorded before a fresh PPO block')
    p.add_argument('--verify-initial',action='store_true');args=p.parse_args()
    if args.lateral_limit:
        if not 0.<args.lateral_limit<=.3:p.error('Lateral limit must be in (0,.3] m/s')
        if not args.resume_workflow and not (args.initial_checkpoint and args.verify_initial):p.error('Unified locomotion requires a recorded initialization preflight')
    if args.lateral_limit or (args.resume_workflow and args.resume_workflow.parent.name=='wf_locomotion'):
        BASE=ROOT/'logs/wf_locomotion'
    if args.verify_initial and args.initial_checkpoint is None:p.error('--verify-initial requires --initial-checkpoint')
    if args.target_refinement and not args.resume_workflow and not (args.verify_initial and args.initial_checkpoint):
        p.error('Target refinement requires --initial-checkpoint and --verify-initial')
    if args.base_checkpoint is None:args.base_checkpoint=Path(json.loads((ROOT/'logs/wf_training_sequence/approved_wbc.json').read_text())['checkpoint'])
    BASE.mkdir(exist_ok=True);lock=BASE/'active.pid'
    if lock.exists():
        try:os.kill(int(lock.read_text()),0)
        except ProcessLookupError:lock.unlink()
        else:raise RuntimeError('A folded workspace workflow is already active')
    lock.write_text(str(os.getpid()));sequence=WorkspaceSequence(args)
    def stop(signum,frame):
        if sequence.child:
            try:os.killpg(sequence.child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:sequence.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:os.killpg(sequence.child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                sequence.child.wait()
        sequence.update(status='interrupted',activity='stopped',signal=signum)
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        if args.verify_initial:
            sequence.update(current_stage='supervised_initial_preflight',candidate_checkpoint=str(args.initial_checkpoint.resolve()))
            fraction,speed=sequence.stage_specs()[0]
            passed,reports,loss=sequence.evaluate(args.initial_checkpoint.resolve(),fraction,speed,'initial_preflight')
            sequence.state['initial_preflight']={'passed':passed,'reports':reports,'loss':loss,'checkpoint':str(args.initial_checkpoint.resolve()),
                'workspace_fraction':fraction,'speed_m_s':speed,
                'approval_eligible':False,'requires_at_least_500_joint_ppo_updates':True}
            sequence.update()
        sequence.run()
    except Exception as error:
        sequence.update(status='failed',error=str(error),finished_at=stamp());traceback.print_exc();return 1
    finally:lock.unlink(missing_ok=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
