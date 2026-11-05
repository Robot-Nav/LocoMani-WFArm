"""One bounded base-only PPO pilot; never auto-deploy or start joint training."""

import sys
import argparse
import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path

import torch

from train_wf_sequence import Sequence, stamp, write_json

ROOT=Path(__file__).resolve().parents[1]


def frozen_component_check(source, candidate):
    before=torch.load(source,map_location='cpu',weights_only=True)['model_state_dict']
    after=torch.load(candidate,map_location='cpu',weights_only=True)['model_state_dict']
    keys=[key for key in before if key.startswith(('actor.arm.','actor.base.estimator.','actor_obs_normalizer.'))]
    if not keys or any(key not in after or not torch.equal(before[key],after[key]) for key in keys):
        raise RuntimeError('Base pilot changed the frozen arm, observer or observation normalization')
    for key in ['log_std','std']:
        if key in before and not torch.equal(before[key][16:],after[key][16:]):
            raise RuntimeError('Base pilot changed frozen arm/gripper sampling variance')
    return dict(tensors_checked=len(keys),exactly_preserved=True)


class Pilot(Sequence):
    def __init__(self,args):
        self.args=args;self.child=None;self.started=time.monotonic()
        self.directory=args.output.resolve();self.directory.mkdir(parents=True,exist_ok=False)
        self.state=dict(status='running',started_at=stamp(),workflow_pid=os.getpid(),
            whole_robot_approved=False,automatic_deployment=False,automatic_continuation=False,
            initialization_checkpoint=str(args.checkpoint.resolve()),
            initialization_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            training_budget_updates=args.iterations,maximum_wall_time_s=args.wall_time,
            initial_leg_std_scale=args.initial_leg_std_scale,
            braking_curriculum=args.braking_curriculum,static_base_replay=str(args.static_base_replay.resolve()) if args.static_base_replay else None,
            arm_goals='home_only',physical_arm_constrained=False,arm_motor_override=False,
            arm_and_velocity_observer_frozen=True,reports={})
        self.update()

    def update(self,**fields):
        self.state.update(fields,updated_at=stamp());write_json(self.directory/'status.json',self.state)
        if self.child is not None and time.monotonic()-self.started>self.args.wall_time:
            os.killpg(self.child.pid,signal.SIGKILL)
            raise TimeoutError('Bounded base pilot reached its wall-time budget')

    def train(self,iterations,label):
        command=[str(ROOT/'scripts/rsl_rl/train.py'),'--task','WF-ARM-TBOT-WBC',
            '--num_envs','256','--headless','--max_iterations',str(iterations),
            '--wf_stage','wbc','--wf_speed_limit','1.0','--wf_yaw_limit','.2',
            '--wf_bounded_policy','--wf_transfer_profile','--wf_arm_workspace','.75',
            '--wf_workspace_file',str(ROOT/'data/wf_arm_workspace_piper_x_v2.json'),
            '--wf_lateral_limit','.1','--wf_standstill_refinement','--wf_balanced_refinement',
            '--wf_headwise_updates','--wf_adaptive_variance','--wf_transactional_updates',
            '--wf_backtracking_updates','--wf_directional_arm_ik','--wf_robust_arm_ik',
            '--wf_base_home_training','--wf_mujoco_envs','32','--wf_balance_physics_domains',
            '--wf_initial_wheel_std_scale','.25',
            '--wf_balance_observer_domains','--wf_leg_reset_range','.03','--wf_sensor_noise_scale','.05',
            '--wf_base_height_weight','-100','--wf_init_checkpoint',str(self.args.checkpoint.resolve()),
            '--wf_workspace_rehearsal',str(self.args.rehearsal_checkpoint.resolve()),
            '--experiment_name','wf_arm_tbot_base_qualification','--run_name',label,
            '--seed','73147','--device','cuda:0']
        if self.args.initial_leg_std_scale is not None:
            command+=['--wf_initial_leg_std_scale',str(self.args.initial_leg_std_scale)]
        if self.args.braking_curriculum:command.append('--wf_braking_curriculum')
        if self.args.static_base_replay:
            command+=['--wf_static_base_replay',str(self.args.static_base_replay.resolve()),
                '--wf_static_base_reference',str(self.args.static_base_reference.resolve())]
        self.update(activity='runtime_check' if iterations==8 else 'bounded_base_training')
        log=self.directory/f'{label}.log'
        code=self.execute(command,log,isaac=True)
        if code:raise RuntimeError(f'Base PPO process failed ({code}): {log}')
        match=re.search(r'Exact experiment name requested from command line: ([^\n]+)',log.read_text(errors='replace'))
        if not match:raise RuntimeError('Training did not identify its checkpoint directory')
        run=ROOT/'logs/rsl_rl/wf_arm_tbot_base_qualification'/f'{match.group(1).strip()}_{label}'
        contract=json.loads((run/'code/runtime_contract.json').read_text())
        if (not contract.get('base_home_training') or not contract.get('velocity_observer_frozen')
                or not contract.get('arm_network_frozen') or contract.get('training_arm_home_fraction')!=1.
                or contract.get('actor_observation_dim')!=273 or contract.get('action_count')!=23
                or not contract.get('mixed_physics_training') or not contract.get('grouped_ppo')):
            raise RuntimeError('Base component runtime contract is incomplete')
        leg_scaling=contract.get('initial_leg_exploration')
        if ((leg_scaling is None)!=(self.args.initial_leg_std_scale is None)
                or leg_scaling is not None and leg_scaling.get('scale')!=self.args.initial_leg_std_scale):
            raise RuntimeError('Actual initial leg sampling spread differs from the requested pilot')
        if contract.get('braking_command_curriculum',False)!=self.args.braking_curriculum:
            raise RuntimeError('Actual command task curriculum differs from the requested pilot')
        static_record=(contract.get('workspace_rehearsal') or {}).get('static_base_replay')
        if (bool(static_record)!=bool(self.args.static_base_replay)
                or static_record and static_record.get('path')!=str(self.args.static_base_replay.resolve())):
            raise RuntimeError('Static behavior retention does not match the requested measured replay')
        checkpoint=max(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
        record=frozen_component_check(self.args.checkpoint,checkpoint)
        self.update(**{('smoke_checkpoint' if iterations==8 else 'checkpoint'):str(checkpoint)},
            frozen_components=record,runtime_contract=str(run/'code/runtime_contract.json'))
        return checkpoint

    def run(self):
        # The eight-update runtime check is discarded; pilot starts from the
        # unchanged initialization with a fresh optimizer.
        self.train(8,'base_home_smoke8')
        checkpoint=self.train(self.args.iterations,f'base_home_bounded{self.args.iterations}')
        for backend in ['mujoco','isaac']:
            for variant in ['stationary','positive','negative','lateral']:
                report=self.directory/f'{backend}_{variant}.json'
                command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend',backend,
                    '--checkpoint',str(checkpoint),'--mode','wbc','--speed','1.0','--yaw','.2',
                    '--seeds','1','--base-home-only','--free-contacts','--report',str(report),
                    '--device','cuda:0' if backend=='isaac' else 'cpu']
                if variant=='stationary':command+=['--stationary-audit','--duration','60']
                if variant=='negative':command.append('--mirror-yaw')
                if variant=='lateral':command+=['--lateral-speed','.1']
                self.update(activity='base_component_validation',backend=backend,variant=variant)
                code=self.execute(command,self.directory/f'{backend}_{variant}.log',isaac=backend=='isaac')
                if code not in [0,2] or not report.exists():raise RuntimeError(f'Incomplete base audit: {report}')
                result=json.loads(report.read_text())
                self.state['reports'][f'{backend}_{variant}']=dict(path=str(report),passed=result.get('passed',False),
                    failed_gates=[k for k,v in result.get('gates',{}).items() if not v])
                self.update()
        passed=all(row['passed'] for row in self.state['reports'].values())
        self.update(status='component_passed_requires_larger_audit' if passed else 'component_failed_requires_review',
            activity='bounded_pilot_complete_no_automatic_restart',finished_at=stamp(),
            base_component_passed_single_seed=passed,whole_robot_approved=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--rehearsal-checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--wall-time',type=int,default=1800)
    p.add_argument('--initial-leg-std-scale',type=float)
    p.add_argument('--braking-curriculum',action='store_true')
    p.add_argument('--static-base-replay',type=Path)
    p.add_argument('--static-base-reference',type=Path)
    p.add_argument('--train-python',default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    p.add_argument('--mujoco-python',default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    args=p.parse_args()
    if not 1<=args.iterations<=250 or not 300<=args.wall_time<=3600:p.error('Pilot must have a bounded 1..250 updates and 300..3600 second budget')
    if args.initial_leg_std_scale is not None and not .01<=args.initial_leg_std_scale<=1.:p.error('Initial leg noise scale must be in [.01,1]')
    if bool(args.static_base_replay)!=bool(args.static_base_reference):p.error('Pair the static replay and its exact neural reference')
    workflow=Pilot(args)
    def stop(signum,frame):
        if workflow.child is not None and workflow.child.poll() is None:os.killpg(workflow.child.pid,signal.SIGKILL)
        workflow.update(status='interrupted',whole_robot_approved=False)
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:workflow.run()
    except BaseException as error:
        if workflow.child is not None and workflow.child.poll() is None:os.killpg(workflow.child.pid,signal.SIGKILL)
        workflow.child=None;workflow.update(status='failed',error=str(error),whole_robot_approved=False)
        raise


if __name__=='__main__':main()
