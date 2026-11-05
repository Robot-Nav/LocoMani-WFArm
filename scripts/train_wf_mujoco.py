"""Bounded direct MuJoCo PPO adaptation; never publishes a deployment policy."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from wf_mujoco_training import MujocoWholeRobotEnv
import torch
import yaml
from rsl_rl.runners import OnPolicyRunner

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
from wf_policy import register_bounded_actor
from wf_grouped_ppo import install_headwise_optimizer,install_grouped_ppo
from wf_rehearsal import install_rehearsal
from wf_training import save_source_snapshot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--rehearsal-checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--num-envs',type=int,default=8)
    parser.add_argument('--iterations',type=int,default=8)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=89117)
    parser.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    parser.add_argument('--initial-mean-lr',type=float,default=1e-6)
    parser.add_argument('--boundary-fraction',type=float,default=None)
    parser.add_argument('--backtracking-updates',action=argparse.BooleanOptionalAction,default=None)
    args=parser.parse_args()
    if args.backtracking_updates is None:
        runtime=args.checkpoint.parent/'code/runtime_contract.json'
        if not runtime.is_file():runtime=args.checkpoint.parent/'mujoco_training.json'
        previous=json.loads(runtime.read_text()) if runtime.is_file() else {}
        args.backtracking_updates=bool((previous.get('grouped_ppo') or {}).get('backtracking_mean_updates',False))
    if args.output.exists():raise ValueError('Use a new immutable adaptation directory')
    if not 1<=args.iterations<=1000:raise ValueError('Adaptation must be a bounded experiment')
    if not 1e-7<=args.initial_mean_lr<=1e-4:raise ValueError('Initial mean learning rate must be in [1e-7,1e-4]')
    torch.set_num_threads(min(4,args.workers));torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    shutil.copytree(args.checkpoint.parent/'params',args.output/'params')
    agent=yaml.safe_load((args.output/'params/agent.yaml').read_text())
    agent.update(device=args.device,seed=args.seed,logger='tensorboard',save_interval=min(250,args.iterations),max_iterations=args.iterations)
    agent['algorithm'].update(learning_rate=1e-4,schedule='fixed',entropy_coef=.001)
    (args.output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False))
    environment=MujocoWholeRobotEnv(args.checkpoint,args.num_envs,args.seed,args.workers,boundary_fraction=args.boundary_fraction)
    config=copy.deepcopy(environment.cfg);config['wf_training_backend']='mujoco_direct_ppo_v2_saved_rewards'
    (args.output/'params/env.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    (args.output/'params/env.pkl').unlink(missing_ok=True)
    try:
        register_bounded_actor()
        runner=OnPolicyRunner(environment,copy.deepcopy(agent),log_dir=str(args.output),device=args.device)
        install_headwise_optimizer(runner.alg,base_lr=1e-4,separate_critic=True,separate_variance=True)
        runner.load(str(args.checkpoint),load_optimizer=False,map_location=args.device)
        for group in runner.alg.optimizer.param_groups:
            if group.get('wf_group') in ('body','arm'):group['lr']=args.initial_mean_lr
        runner.alg.policy.actor_obs_normalizer.until=0
        grouped=install_grouped_ppo(runner.alg,headwise=True,variance_adaptive=True,transactional_updates=True,
            backtracking_updates=args.backtracking_updates)
        reference=install_rehearsal(runner.alg,args.rehearsal_checkpoint,base_weight=20.,weight=200.,
            bounded=True,retain_lateral=True,retain_rest=False)
        save_source_snapshot(args.output)
        metadata={'status':'running','backend':'mujoco_direct_ppo_v2_saved_rewards','workflow_pid':os.getpid(),
            'source_checkpoint':str(args.checkpoint.resolve()),'source_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'actor_observation_dim':273,'critic_observation_dim':122,'action_count':23,
            'arm_start_joint_rad':[0.]*6,'arm_goal_solver':config.get('wf_arm_goal_solver','legacy_dls_v1'),
            'actor_uses_simulator_velocity':False,'training_only_critic_state':True,
            'num_envs':args.num_envs,'seed':args.seed,'requested_updates':args.iterations,
            'workspace_fraction':config['commands']['ee_pose']['workspace_fraction'],
            'workspace_boundary_fraction':environment.boundary_fraction,
            'training_robustness_refinement':{'leg_reset_range_rad':environment.leg_reset_range,
                'sensor_noise_scale':environment.sensor_noise_scale,'arm_home_joint_rad':[0.]*6},
            'automatic_deployment':False,'whole_robot_accepted':False,
            'requires_independent_two_engine_acceptance':True,'grouped_ppo':grouped,'workspace_rehearsal':reference}
        path=args.output/'mujoco_training.json';path.write_text(json.dumps(metadata,indent=2)+'\n')
        runner.learn(num_learning_iterations=args.iterations,init_at_random_ep_len=False)
        metadata.update(status='runtime_only_not_accepted' if args.iterations<=8 else 'adaptation_finished_pending_physical_acceptance',
            completed_updates=grouped['updates'],last_physical_metrics=environment.last_metrics,
            training_goal_visit_counts=environment.goal_visit_counts.tolist(),
            boundary_goal_pool=environment.boundary_pool.tolist(),
            final_checkpoint=str(max(args.output.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))))
        path.write_text(json.dumps(metadata,indent=2,default=lambda x:x.detach().cpu().tolist() if torch.is_tensor(x) else str(x))+'\n')
        print(json.dumps({'status':metadata['status'],'completed_updates':metadata['completed_updates'],
                          'checkpoint':metadata['final_checkpoint']}),flush=True)
    finally:
        environment.close()


if __name__=='__main__':
    main()
