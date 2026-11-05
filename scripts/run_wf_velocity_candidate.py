"""One bounded PPO comparison of a deployable proprioceptive velocity observer."""

import sys
import argparse
import json
import os
import re
import signal
import subprocess
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from train_wf_sequence import Sequence, stamp, write_json
from wf_locomotion import acceptance_loss

ROOT = Path(__file__).resolve().parents[1]


class Candidate(Sequence):
    directory_name='wf_velocity_candidate'
    def __init__(self, args):
        self.args, self.child = args, None
        initialization = json.loads((args.checkpoint.parent / 'workspace_supervised.json').read_text())
        reference_metadata_path=args.rehearsal_checkpoint.parent/'workspace_supervised.json'
        reference_metadata=json.loads(reference_metadata_path.read_text()) if reference_metadata_path.exists() else {}
        if (initialization.get('status') not in {'velocity_observer_initialization_only_not_approved','joint_refinement_initialization_only_not_approved'}
                or initialization.get('mean_action_preservation_max_abs', 1.) > 1e-5
                or not initialization.get('simulator_truth_used_as_labels_only')):
            raise ValueError('Candidate must preserve the original motor means and exclude privileged inputs')
        self.directory = ROOT / 'logs' / self.directory_name / datetime.now(
            ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
        self.directory.mkdir(parents=True)
        self.state = dict(status='running', workflow_pid=os.getpid(), started_at=stamp(),
                          initialization_checkpoint=str(args.checkpoint.resolve()),
                          source_checkpoint=initialization['source_checkpoint'],
                          initialization_sampling_changes=initialization.get('wheel_sampling_reset'),
                          separate_body_observer_gradient_budget=bool(reference_metadata.get('separate_body_observer_gradient_budget',False)),
                          base_height_reward_weight=getattr(args,'base_height_weight',None),
                          tcp_position_reward_std_m=getattr(args,'tcp_position_std',None),
                          desynchronize_rollouts=getattr(args,'desynchronize_rollouts',False),
                          velocity_feature_scale=initialization.get('velocity_feature_scale',1.),
                          leg_reset_range_rad=args.leg_reset_range,sensor_noise_scale=args.sensor_noise_scale,
                          adaptive_variance=args.adaptive_variance,
                          transactional_updates=args.transactional_updates,robust_arm_ik=args.robust_arm_ik,
                          backtracking_updates=getattr(args,'backtracking_updates',False),
                          directional_arm_ik=args.directional_arm_ik,
                          mujoco_training_envs=args.mujoco_envs,
                          balance_physics_domains=args.balance_physics_domains,
                          balance_observer_domains=getattr(args,'balance_observer_domains',False),
                          workspace_boundary_fraction=args.workspace_boundary_fraction,
                          task_advantage_normalization=args.task_advantage_normalization,
                          initial_wheel_std_scale=args.initial_wheel_std_scale,
                          automatic_deployment=False, simulator_truth_as_actor_input=False,
                          optimizer_reset=True,
                          comparison_limit='Source, state randomization, sensor noise and optimizer configuration are recorded; independent complete physical audits are required',
                          seed=args.seed, iterations=args.iterations, reports={},
                          workspace_fraction=args.workspace_fraction, starts_from_folded_home=True)
        self.update()

    def update(self, **changes):
        self.state.update(changes, updated_at=stamp())
        write_json(self.directory / 'status.json', self.state)
        write_json(self.directory.parent / 'latest_status.json',
                   self.state | {'directory': str(self.directory)})

    def train(self, iterations, num_envs, label):
        experiment = 'wf_arm_tbot_velocity_observer'
        command = [str(ROOT / 'scripts/rsl_rl/train.py'), '--task', 'WF-ARM-TBOT-WBC',
                   '--num_envs', str(num_envs), '--headless', '--max_iterations', str(iterations),
                   '--wf_stage', 'wbc', '--wf_speed_limit', '1.0', '--wf_yaw_limit', '.2',
                   '--wf_bounded_policy', '--wf_transfer_profile', '--wf_minimum_wheel_force', '50',
                   '--wf_arm_workspace', str(self.args.workspace_fraction), '--wf_workspace_file',
                   str(ROOT / 'data/wf_arm_workspace_piper_x_v2.json'), '--wf_lateral_limit', '.1',
                   '--wf_standstill_refinement', '--wf_balanced_refinement', '--wf_headwise_updates',
                   '--wf_init_checkpoint', str(self.args.checkpoint.resolve()),
                   '--wf_workspace_rehearsal', str(self.args.rehearsal_checkpoint.resolve()),
                   '--experiment_name', experiment, '--run_name', label,
                   '--seed', str(self.args.seed), '--device', 'cuda:0']
        if self.args.leg_reset_range is not None:command+=['--wf_leg_reset_range',str(self.args.leg_reset_range)]
        if self.args.sensor_noise_scale is not None:command+=['--wf_sensor_noise_scale',str(self.args.sensor_noise_scale)]
        if getattr(self.args,'base_height_weight',None) is not None:command+=['--wf_base_height_weight',str(self.args.base_height_weight)]
        if getattr(self.args,'desynchronize_rollouts',False):command.append('--wf_desynchronize_rollouts')
        if getattr(self.args,'tcp_position_std',None) is not None:command+=['--wf_tcp_position_std',str(self.args.tcp_position_std)]
        if self.args.adaptive_variance:command.append('--wf_adaptive_variance')
        if self.args.transactional_updates:command.append('--wf_transactional_updates')
        if getattr(self.args,'backtracking_updates',False):command.append('--wf_backtracking_updates')
        if self.args.robust_arm_ik:command.append('--wf_robust_arm_ik')
        if self.args.directional_arm_ik:command.append('--wf_directional_arm_ik')
        if self.args.workspace_boundary_fraction is not None:command+=['--wf_workspace_boundary_fraction',str(self.args.workspace_boundary_fraction)]
        mixed_count=min(self.args.mujoco_envs,max(1,num_envs//4)) if self.args.mujoco_envs else 0
        if mixed_count:command+=['--wf_mujoco_envs',str(mixed_count)]
        if self.args.balance_physics_domains:command.append('--wf_balance_physics_domains')
        if getattr(self.args,'balance_observer_domains',False):command.append('--wf_balance_observer_domains')
        if self.args.task_advantage_normalization:command.append('--wf_task_advantage_normalization')
        if self.args.initial_wheel_std_scale is not None:command+=['--wf_initial_wheel_std_scale',str(self.args.initial_wheel_std_scale)]
        self.update(activity='runtime_smoke' if iterations == 8 else 'training')
        for retry in range(4):
            log = self.directory / f'{label}_try{retry}.log'
            code = self.execute(command, log, isaac=True)
            if code != 70:
                break
        if code:
            raise RuntimeError(f'Observer PPO failed with exit {code}: {log}')
        match = re.search(r'Exact experiment name requested from command line: ([^\n]+)', log.read_text(errors='replace'))
        if not match:
            raise RuntimeError('PPO did not identify its output directory')
        run = ROOT / 'logs/rsl_rl' / experiment / f'{match.group(1).strip()}_{label}'
        runtime = json.loads((run / 'code/runtime_contract.json').read_text())
        if runtime.get('balanced_velocity_observer_supervision',False)!=getattr(self.args,'balance_observer_domains',False):
            raise RuntimeError('Observer supervision domain weights differ from the requested candidate')
        if (not runtime.get('body_velocity_estimator') or runtime.get('actor_uses_simulator_velocity')
                or runtime.get('actor_observation_dim') != 273 or runtime.get('action_count') != 23
                or runtime.get('velocity_feature_scale',1.) != self.state['velocity_feature_scale']
                or runtime.get('workspace_rehearsal',{}).get('body_auxiliary_budget_separates_observer',False)!=self.state['separate_body_observer_gradient_budget']
                or getattr(self.args,'base_height_weight',None) is not None and runtime.get('base_height_reward_weight')!=self.args.base_height_weight
                or getattr(self.args,'tcp_position_std',None) is not None and runtime.get('tcp_position_reward_std_m')!=self.args.tcp_position_std
                or not runtime.get('workspace_rehearsal', {}).get('proprioceptive_velocity_supervision')):
            raise RuntimeError('Runtime observer contract was not satisfied')
        if (runtime.get('grouped_ppo',{}).get('transactional_mean_updates',False)!=self.args.transactional_updates
                or runtime.get('grouped_ppo',{}).get('backtracking_mean_updates',False)!=getattr(self.args,'backtracking_updates',False)
                or self.args.directional_arm_ik and runtime.get('arm_goal_solver')!='bounded_dls_v3_directional'
                or self.args.robust_arm_ik and not self.args.directional_arm_ik and runtime.get('arm_goal_solver')!='bounded_dls_v2'
                or self.args.workspace_boundary_fraction is not None and runtime.get('workspace_boundary_fraction')!=self.args.workspace_boundary_fraction):
            raise RuntimeError('Runtime candidate optimizer/goal-sampling contract differs from the requested comparison')
        warmup=runtime.get('physical_episode_warmup') or {}
        if (bool(warmup)!=getattr(self.args,'desynchronize_rollouts',False)
                or warmup and (warmup.get('status')!='physical_warmup_complete_no_learning'
                    or not warmup.get('policy_parameters_and_normalization_unchanged')
                    or not warmup.get('all_learning_episodes_physically_reset'))):
            raise RuntimeError('Physical episode warmup did not satisfy the home-reset/unchanged-policy contract')
        if mixed_count:
            domains=runtime.get('mixed_physics_training') or {}
            if domains.get('isaac_envs')!=num_envs or domains.get('mujoco_envs')!=mixed_count or domains.get('engine_identifier_in_actor') is not False:
                raise RuntimeError('Mixed physics did not use the requested shared-policy batches')
            if self.args.balance_physics_domains and domains.get('mujoco_objective_fraction')!=.5:
                raise RuntimeError('Mixed physics objective weights were not balanced')
        checkpoint = max(run.glob('model_*.pt'), key=lambda path: int(path.stem.split('_')[-1]))
        self.update(**{('smoke_checkpoint' if iterations == 8 else 'checkpoint'): str(checkpoint)})
        return checkpoint

    def run(self):
        # The short runtime check is discarded. The measured trial starts again
        # from the exact pretraining initialization, so there are 500 real updates.
        if self.args.verified_smoke:
            smoke=json.loads(self.args.verified_smoke.read_text());command=smoke.get('command',[])
            def value(option):return command[command.index(option)+1] if option in command else None
            if (smoke.get('status')!='runtime_only_not_accepted' or smoke.get('joint_policy_updates')!=8
                    or Path(value('--wf_init_checkpoint') or '/missing').resolve()!=self.args.checkpoint.resolve()
                    or Path(value('--wf_workspace_rehearsal') or '/missing').resolve()!=self.args.rehearsal_checkpoint.resolve()
                    or value('--seed')!=str(self.args.seed)
                    or float(value('--wf_arm_workspace') or -1.)!=self.args.workspace_fraction
                    or ('--wf_adaptive_variance' in command)!=self.args.adaptive_variance
                    or ('--wf_transactional_updates' in command)!=self.args.transactional_updates
                    or ('--wf_backtracking_updates' in command)!=getattr(self.args,'backtracking_updates',False)
                    or ('--wf_robust_arm_ik' in command)!=self.args.robust_arm_ik
                    or ('--wf_directional_arm_ik' in command)!=self.args.directional_arm_ik
                    or ('--wf_balance_physics_domains' in command)!=self.args.balance_physics_domains
                    or ('--wf_task_advantage_normalization' in command)!=self.args.task_advantage_normalization):
                raise ValueError('The existing runtime check does not match this candidate')
            if ('--wf_desynchronize_rollouts' in command)!=getattr(self.args,'desynchronize_rollouts',False):
                raise ValueError('Runtime check has a different physical episode warmup setting')
            actual_tcp=value('--wf_tcp_position_std');expected_tcp=getattr(self.args,'tcp_position_std',None)
            if (actual_tcp is None)!=(expected_tcp is None) or actual_tcp is not None and float(actual_tcp)!=expected_tcp:
                raise ValueError('Runtime check has a different TCP reward precision')
            for option,expected in [('--wf_leg_reset_range',self.args.leg_reset_range),('--wf_sensor_noise_scale',self.args.sensor_noise_scale),('--wf_initial_wheel_std_scale',self.args.initial_wheel_std_scale),('--wf_workspace_boundary_fraction',self.args.workspace_boundary_fraction),('--wf_base_height_weight',getattr(self.args,'base_height_weight',None))]:
                actual=value(option)
                if (actual is None)!=(expected is None) or actual is not None and float(actual)!=expected:
                    raise ValueError(f'Runtime check has different configuration: {option}')
            runtime=json.loads(Path(smoke['runtime_contract']).read_text())
            if (('--wf_balance_observer_domains' in command)!=getattr(self.args,'balance_observer_domains',False)
                    or runtime.get('balanced_velocity_observer_supervision',False)!=getattr(self.args,'balance_observer_domains',False)):
                raise ValueError('Runtime check has different observer domain weights')
            warmup=runtime.get('physical_episode_warmup') or {}
            if (bool(warmup)!=getattr(self.args,'desynchronize_rollouts',False)
                    or warmup and (warmup.get('status')!='physical_warmup_complete_no_learning'
                        or not warmup.get('policy_parameters_and_normalization_unchanged')
                        or not warmup.get('all_learning_episodes_physically_reset'))):
                raise ValueError('Invalid physical episode warmup runtime evidence')
            if self.args.mujoco_envs and not (runtime.get('mixed_physics_training') or {}).get('mujoco_envs'):
                raise ValueError('The supplied short check did not include MuJoCo physics')
            if (runtime.get('actor_uses_simulator_velocity') or runtime.get('actor_observation_dim')!=273
                    or runtime.get('action_count')!=23 or runtime.get('velocity_feature_scale',1.)!=self.state['velocity_feature_scale']
                    or runtime.get('workspace_rehearsal',{}).get('body_auxiliary_budget_separates_observer',False)!=self.state['separate_body_observer_gradient_budget']
                    or getattr(self.args,'base_height_weight',None) is not None and runtime.get('base_height_reward_weight')!=self.args.base_height_weight
                    or getattr(self.args,'tcp_position_std',None) is not None and runtime.get('tcp_position_reward_std_m')!=self.args.tcp_position_std
                    or runtime.get('grouped_ppo',{}).get('task_advantage_normalization',False)!=self.args.task_advantage_normalization):
                raise ValueError('Invalid existing runtime contract')
            self.update(reused_runtime_check=str(self.args.verified_smoke.resolve()))
        else:self.train(8, 64, 'observer_runtime_smoke')
        checkpoint = self.train(self.args.iterations, self.args.num_envs, self.args.run_name)
        loss, passed = 0., True
        for backend, variant in [('isaac', 'positive'), ('mujoco', 'positive'),
                                 ('isaac', 'negative'), ('mujoco', 'negative'),
                                 ('isaac', 'lateral'), ('mujoco', 'lateral')]:
            name = f'{backend}_{variant}'
            path = self.directory / f'{name}.json'
            command = [str(ROOT / 'scripts/evaluate_wf_workspace.py'), '--backend', backend,
                       '--checkpoint', str(checkpoint), '--mode', 'wbc', '--speed', '1.0',
                       '--yaw', '.2', '--seeds', '6', '--free-contacts', '--report', str(path),
                       '--device', 'cuda:0' if backend == 'isaac' else 'cpu']
            if variant == 'negative':
                command.append('--mirror-yaw')
            if variant == 'lateral':
                command += ['--lateral-speed', '.1']
            self.update(activity='evaluating', evaluation_kind=name)
            for retry in range(4):
                code = self.execute(command, self.directory / f'{name}_try{retry}.log', isaac=backend == 'isaac')
                if code != 70:
                    break
            if code not in [0, 2] or not path.exists():
                raise RuntimeError(f'Physical observer evaluation failed: {name}, code={code}')
            report = json.loads(path.read_text())
            if report.get('fatal_error') or report.get('diagnostic_only'):
                raise RuntimeError(f'Incomplete physical evidence: {name}')
            loss += acceptance_loss(report, .1)
            passed = passed and bool(report.get('passed'))
            self.state['reports'][name] = str(path)
            self.update(validation_loss=loss, last_failed_gates=[key for key, value in report['gates'].items() if not value])
        self.update(status='nominal_candidate_pending_full_workspace' if passed else 'candidate_needs_refinement',
                    activity='bounded_comparison_finished', nominal_passed=passed,
                    whole_robot_approved=False, finished_at=stamp())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--rehearsal-checkpoint', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=500)
    parser.add_argument('--num-envs', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=455)
    parser.add_argument('--run-name',default='observer_matched_ppo')
    parser.add_argument('--workspace-fraction',type=float,choices=[.5,.75,1.],default=.5)
    parser.add_argument('--leg-reset-range',type=float,default=None)
    parser.add_argument('--sensor-noise-scale',type=float,default=None)
    parser.add_argument('--base-height-weight',type=float,default=None)
    parser.add_argument('--desynchronize-rollouts',action='store_true')
    parser.add_argument('--tcp-position-std',type=float,default=None)
    parser.add_argument('--adaptive-variance',action='store_true')
    parser.add_argument('--transactional-updates',action='store_true')
    parser.add_argument('--backtracking-updates',action='store_true')
    parser.add_argument('--robust-arm-ik',action='store_true')
    parser.add_argument('--directional-arm-ik',action='store_true')
    parser.add_argument('--mujoco-envs',type=int,default=0,help='Optional extra MuJoCo environments sharing the exact same PPO policy')
    parser.add_argument('--balance-physics-domains',action='store_true')
    parser.add_argument('--balance-observer-domains',action='store_true')
    parser.add_argument('--workspace-boundary-fraction',type=float,default=None)
    parser.add_argument('--task-advantage-normalization',action='store_true')
    parser.add_argument('--initial-wheel-std-scale',type=float,default=None)
    parser.add_argument('--verified-smoke',type=Path,help='Reuse a completed eight-update check of the identical initialization and optional settings')
    parser.add_argument('--train-python', default=os.environ.get("WF_TRAIN_PYTHON", sys.executable))
    parser.add_argument('--mujoco-python', default=os.environ.get("WF_MUJOCO_PYTHON", sys.executable))
    workflow = Candidate(parser.parse_args())

    def stop(signum, frame):
        if workflow.child is not None and workflow.child.poll() is None:
            try:
                os.killpg(workflow.child.pid, signal.SIGTERM)
                workflow.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(workflow.child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        workflow.update(status='interrupted')
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        workflow.run()
    except Exception as error:
        workflow.update(status='failed', error=str(error))
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == '__main__':
    main()
