"""Run a separate MoE-CTS feasibility pilot; never publish its weights.

Use the user's original CTS core in this process only. The 'single_obs'
channel intentionally carries all 273 history values so the verified arm and
existing body weights can be retained exactly during initialization.
"""

import os
import argparse,json,sys,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--cts-source',type=Path,default=Path(os.environ.get("WF_CTS_SOURCE", "external/rsl_rl")))
p.add_argument('--num-envs',type=int,default=16);p.add_argument('--iterations',type=int,default=6)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);args=p.parse_args()
if args.num_envs<4 or args.iterations<1:p.error('CTS pilot requires >=4 environments and positive iterations')
sys.path.insert(0,str(args.cts_source.resolve()));sys.path.insert(0,str(ROOT/'scripts/rsl_rl'))
app=AppLauncher(args).app

import gymnasium as gym
import torch
from tensordict import TensorDict
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.utils.io import dump_yaml
import LeggedManip_Lab.tasks
from wf_training import (configure_stage,configure_folded_workspace,configure_unified_locomotion,
                         configure_play_ranges,configure_mild_terrain)
from wf_cts_pilot_adapter import WFActorCriticMoECTSPilot,CTSStudentActor
import rsl_rl.runners.on_policy_runner_cts as cts_runner
cts_runner.WFActorCriticMoECTSPilot=WFActorCriticMoECTSPilot


def main():
    torch.set_num_threads(4);torch.manual_seed(5381)
    folder=ROOT/'logs/wf_cts_pilot'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S')
    folder.mkdir(parents=True)
    cfg=parse_env_cfg('WF-ARM-TBOT-WBC',device=args.device,num_envs=args.num_envs)
    configure_stage(cfg,'WF-ARM-TBOT-WBC','wbc',1.,.2)
    configure_folded_workspace(cfg,.5,ROOT/'data/wf_arm_workspace_piper_x_v2.json')
    configure_unified_locomotion(cfg,.1);configure_play_ranges(cfg,args.checkpoint)
    # Match the gentle terrain used for the future robustness comparison.
    # This short pilot establishes interfaces and finite updates, not efficacy.
    env=RslRlVecEnvWrapper(gym.make('WF-ARM-TBOT-WBC',cfg=cfg),clip_actions=1.)
    old_get,old_reset,old_step=env.get_observations,env.reset,env.step
    def attach(obs):obs['single_obs']=obs['policy'].clone();return obs
    def get():return attach(old_get())
    def reset():
        obs,extras=old_reset();return attach(obs),extras
    def step(actions):
        obs,reward,done,extras=old_step(actions);return attach(obs),reward,done,extras
    env.get_observations=get;env.reset=reset;env.step=step
    train={'num_steps_per_env':24,'save_interval':50,'logger':'tensorboard','disable_logs':False,
        'obs_groups':{'policy':['policy'],'critic':['critic']},'robogauge':{'enabled':False},
        'policy':{'class_name':'WFActorCriticMoECTSPilot','reference_checkpoint':str(args.checkpoint.resolve()),
            'actor_obs_normalization':True,'critic_obs_normalization':True,'noise_std_type':'log',
            'actor_hidden_dims':[512,256,128],'critic_hidden_dims':[512,256,128],
            'teacher_encoder_hidden_dims':[512,256],'student_encoder_hidden_dims':[512,256,128],
            'expert_num':8,'latent_dim':32,'norm_type':'l2norm','activation':'elu','init_noise_std':.1},
        'algorithm':{'class_name':'MoECTS','num_learning_epochs':5,'num_mini_batches':4,'clip_param':.2,
            'gamma':.99,'lam':.95,'value_loss_coef':1.,'entropy_coef':.001,'load_balance_coef':.01,
            'learning_rate':1.e-4,'student_encoder_learning_rate':1.e-4,'schedule':'adaptive','desired_kl':.01,
            'max_grad_norm':1.,'teacher_env_ratio':.75,'rnd_cfg':None,'symmetry_cfg':None}}
    runner=cts_runner.OnPolicyRunnerCTS(env,train,log_dir=str(folder),device=args.device)
    policy=runner.alg.policy
    runner.alg.optimizer.register_step_post_hook(lambda *_:policy.project_variance())
    obs=env.get_observations().to(args.device)
    with torch.inference_mode():
        normalized=policy.single_obs_normalizer(obs['policy'])
        reference=policy.actor.reference(normalized)
        student=policy.act_inference(obs)
        policy.act(obs,is_teacher=True);teacher=policy.action_mean.clone()
        initial_error=max(float((student-reference).abs().max()),float((teacher-reference).abs().max()))
    if initial_error>1.e-5:raise RuntimeError('CTS initialization changed pretrained motor means')
    initial_arm={k:v.detach().clone() for k,v in policy.actor.reference.state_dict().items()}
    dump_yaml(str(folder/'params/env.yaml'),cfg);dump_yaml(str(folder/'params/agent.yaml'),train)
    runner.learn(args.iterations,init_at_random_ep_len=True)
    arm_error=max(float((v-initial_arm[k]).abs().max()) for k,v in policy.actor.reference.state_dict().items())
    exported=CTSStudentActor(policy).cpu().eval()
    with torch.inference_mode():finite=bool(torch.isfinite(exported(torch.zeros(4,273))).all())
    torch.jit.script(exported).save(str(folder/'student_policy.pt'))
    provenance=args.cts_source/'rsl_rl/algorithms/moe_cts.py'
    report={'status':'feasibility_pilot_completed_not_approved','cts_core':str(provenance.resolve()),
        'cts_core_sha256':hashlib.sha256(provenance.read_bytes()).hexdigest(),
        'source_checkpoint':str(args.checkpoint.resolve()),'teacher_fraction':.75,'student_experts':8,
        'external_input':273,'critic_input':122,'actor_history_input':273,'actions':23,
        'initial_motor_mean_max_error':initial_error,'frozen_reference_max_change':arm_error,
        'finite_student_actions':finite,'iterations':args.iterations,'num_envs':args.num_envs,
        'concurrent_teacher_student':True,'shared_body_actor':True,'deployment_approved':False,
        'effectiveness_against_ppo_validated':False,'whole_robot_physical_acceptance':False}
    (folder/'pilot_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True);env.close();return 0


try:code=main()
finally:app.close()
raise SystemExit(code)
