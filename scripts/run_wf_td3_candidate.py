"""Bounded deterministic-actor comparison with independent physical audits."""

import sys
import argparse
import json
import os
from pathlib import Path
import re
import signal
import traceback

from run_wf_velocity_candidate import Candidate,ROOT
from train_wf_sequence import stamp
from wf_locomotion import acceptance_loss


class TD3Candidate(Candidate):
    directory_name='wf_td3_candidate'
    def __init__(self,args):
        super().__init__(args)
        self.update(training_algorithm='wf_asymmetric_td3_v1',adaptive_variance=False,
            exploration_variance='frozen inherited state-dependent Gaussian; no new floor',
            critic_initialization='source value network with zero action/domain columns',
            algorithm_comparison_limit='Actor optimizer, off-policy replay and value estimator differ; complete physical audits decide usefulness')

    def train(self,iterations,num_envs,label):
        smoke=json.loads(self.args.verified_smoke.read_text())
        command=list(smoke['command'])
        mixed=min(self.args.mujoco_envs,max(1,num_envs//8)) if iterations==8 else self.args.mujoco_envs
        for option,value in [('--max_iterations',iterations),('--num_envs',num_envs),('--wf_mujoco_envs',mixed),
                ('--wf_init_checkpoint',self.args.checkpoint.resolve()),
                ('--wf_workspace_rehearsal',self.args.rehearsal_checkpoint.resolve()),
                ('--wf_arm_workspace',self.args.workspace_fraction),('--seed',self.args.seed),
                ('--experiment_name','wf_arm_tbot_td3'),('--run_name',label)]:
            command[command.index(option)+1]=str(value)
        self.update(activity='training',training_algorithm='wf_asymmetric_td3_v1')
        log=self.directory/f'{label}_try0.log'
        code=self.execute(command,log,isaac=True)
        if code:raise RuntimeError(f'TD3 training exited {code}: {log}')
        text=log.read_text(errors='replace')
        name=re.search(r'Exact experiment name requested from command line: ([^\n]+)',text).group(1).strip()
        run=ROOT/'logs/rsl_rl/wf_arm_tbot_td3'/f'{name}_{label}'
        runtime=json.loads((run/'code/runtime_contract.json').read_text())
        record=json.loads((run/'td3_training.json').read_text())
        domains=runtime['mixed_physics_training']
        if (record.get('version')!='wf_asymmetric_td3_v1' or record.get('completed_rollouts')!=iterations
                or record.get('actor_optimizer_steps',0)<=0 or record.get('initial_mean_action_max_abs_change',1)>1e-5
                or runtime.get('actor_observation_dim')!=273 or runtime.get('action_count')!=23
                or runtime.get('actor_uses_simulator_velocity') or domains['isaac_envs']!=num_envs
                or domains['mujoco_envs']!=mixed or domains.get('mujoco_objective_fraction')!=.5):
            raise RuntimeError('TD3 did not satisfy the requested numerical/sensor contract')
        checkpoint=Path(record['checkpoint'])
        self.update(**{('smoke_checkpoint' if iterations==8 else 'checkpoint'):str(checkpoint)},
            td3_training_record=str(run/'td3_training.json'),completed_rollouts=iterations,
            critic_optimizer_steps=record['critic_optimizer_steps'],actor_optimizer_steps=record['actor_optimizer_steps'])
        return checkpoint

    def run(self):
        smoke=json.loads(self.args.verified_smoke.read_text());command=smoke.get('command',[])
        def value(option):return command[command.index(option)+1] if option in command else None
        if (smoke.get('status')!='runtime_only_not_accepted' or smoke.get('completed_rollouts')!=8
                or smoke.get('training_algorithm')!='wf_asymmetric_td3_v1'
                or Path(value('--wf_init_checkpoint') or '/missing').resolve()!=self.args.checkpoint.resolve()
                or Path(value('--wf_workspace_rehearsal') or '/missing').resolve()!=self.args.rehearsal_checkpoint.resolve()
                or '--wf_td3' not in command):
            raise ValueError('TD3 runtime check does not match this initializer and frozen reference')
        self.update(reused_runtime_check=str(self.args.verified_smoke.resolve()))
        checkpoint=self.train(self.args.iterations,self.args.num_envs,self.args.run_name)
        loss=0.;passed=True
        for backend,variant in [('isaac','positive'),('mujoco','positive'),('isaac','negative'),
                ('mujoco','negative'),('isaac','lateral'),('mujoco','lateral')]:
            name=f'{backend}_{variant}';path=self.directory/f'{name}.json'
            command=[str(ROOT/'scripts/evaluate_wf_workspace.py'),'--backend',backend,'--checkpoint',str(checkpoint),
                '--mode','wbc','--speed','1.0','--yaw','.2','--seeds','6','--free-contacts',
                '--report',str(path),'--device','cuda:0' if backend=='isaac' else 'cpu']
            if variant=='negative':command.append('--mirror-yaw')
            if variant=='lateral':command+=['--lateral-speed','.1']
            self.update(activity='evaluating',evaluation_name=name)
            code=self.execute(command,self.directory/f'{name}_try0.log',isaac=backend=='isaac')
            if code not in (0,2) or not path.exists():raise RuntimeError(f'Incomplete physical audit: {name}')
            report=json.loads(path.read_text())
            if report.get('fatal_error') or report.get('diagnostic_only'):raise RuntimeError('Incomplete TD3 physical evidence')
            loss+=acceptance_loss(report);passed&=report['passed']
            self.state['reports'][name]=str(path);self.update()
        self.update(status='nominal_candidate_pending_full_workspace' if passed else 'candidate_needs_refinement',
            activity='bounded_comparison_finished',passed_nominal=passed,validation_loss=loss,finished_at=stamp())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--rehearsal-checkpoint',type=Path,required=True)
    parser.add_argument('--verified-smoke',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=500)
    parser.add_argument('--num-envs',type=int,default=512)
    parser.add_argument('--mujoco-envs',type=int,default=128)
    parser.add_argument('--seed',type=int,default=540)
    parser.add_argument('--workspace-fraction',type=float,default=.75)
    parser.add_argument('--run-name',default='asymmetric_joint_td3_trial')
    parser.add_argument('--train-python',default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    parser.add_argument('--mujoco-python',default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    args=parser.parse_args()
    if not 1<=args.iterations<=1000 or not 1<=args.mujoco_envs<=args.num_envs:parser.error('Use a bounded valid physics batch')
    for key,value in dict(leg_reset_range=.12,sensor_noise_scale=.2,adaptive_variance=True,
            transactional_updates=True,robust_arm_ik=True,directional_arm_ik=True,balance_physics_domains=True,
            workspace_boundary_fraction=.375,task_advantage_normalization=False,initial_wheel_std_scale=None).items():setattr(args,key,value)
    workflow=TD3Candidate(args)
    def stop(signum,frame):
        if workflow.child is not None and workflow.child.poll() is None:
            try:os.killpg(workflow.child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
        workflow.update(status='interrupted',signal=signum);raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:workflow.run()
    except Exception as error:workflow.update(status='failed',error=str(error),finished_at=stamp());traceback.print_exc();return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
