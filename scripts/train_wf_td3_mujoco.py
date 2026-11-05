"""Bounded real-physics TD3 interface check; never promotes a policy."""
import argparse
import copy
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
from wf_training import save_source_snapshot
from wf_td3 import WfTD3


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--rehearsal-checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=8)
    parser.add_argument('--num-envs',type=int,default=8)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=540)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if args.output.exists() or not 1<=args.iterations<=1000:raise ValueError('Use a new bounded experiment directory')
    torch.set_num_threads(args.workers);torch.manual_seed(args.seed)
    args.output.mkdir(parents=True);shutil.copytree(args.checkpoint.parent/'params',args.output/'params')
    agent=yaml.safe_load((args.output/'params/agent.yaml').read_text())
    agent.update(device=args.device,seed=args.seed,logger='tensorboard',max_iterations=args.iterations)
    (args.output/'params/agent.yaml').write_text(yaml.safe_dump(agent,sort_keys=False))
    env=MujocoWholeRobotEnv(args.checkpoint,args.num_envs,args.seed,args.workers)
    try:
        cfg=copy.deepcopy(env.cfg);cfg['wf_training_backend']='mujoco_direct_td3_v1';cfg['wf_training_algorithm']='wf_asymmetric_td3_v1'
        (args.output/'params/env.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));(args.output/'params/env.pkl').unlink(missing_ok=True)
        register_bounded_actor();runner=OnPolicyRunner(env,agent,log_dir=str(args.output),device=args.device)
        runner.load(str(args.checkpoint),load_optimizer=False,map_location=args.device)
        runner.alg.policy.actor_obs_normalizer.until=0
        learner=WfTD3(runner,args.checkpoint,args.rehearsal_checkpoint,args.output,args.iterations,
            seed=args.seed,buffer_size=100000)
        save_source_snapshot(args.output)
        contract=dict(status='runtime_running',workflow_pid=os.getpid(),actor_observation_dim=273,
            action_count=23,actor_uses_simulator_velocity=False,arm_goal_solver=cfg.get('wf_arm_goal_solver'),
            workspace_fraction=cfg['commands']['ee_pose']['workspace_fraction'],
            arm_start_joint_rad=[0.]*6,td3=learner.record,workspace_rehearsal=learner.reference.record,
            automatic_deployment=False)
        path=args.output/'runtime_contract.json';path.write_text(json.dumps(contract,indent=2)+'\n')
        learner.learn_rollouts()
        contract.update(status=learner.record['status'],completed_rollouts=learner.completed_rollouts,
            actor_optimizer_steps=learner.actor_steps,checkpoint=learner.record['checkpoint'])
        path.write_text(json.dumps(contract,indent=2)+'\n')
        print(json.dumps({key:contract[key] for key in ['status','completed_rollouts','actor_optimizer_steps','checkpoint']}),flush=True)
    finally:env.close()


if __name__=='__main__':main()
