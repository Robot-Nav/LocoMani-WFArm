"""Exercise asymmetric TD3 in the installed training interpreter."""

import sys
from pathlib import Path
import os
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path(os.environ.get("WF_TRAIN_PYTHON", sys.executable))


@pytest.mark.skipif(not PYTHON.exists(),reason='Training interpreter is unavailable')
def test_td3_actor_privacy_warm_start_updates_and_checkpoint_continuation(tmp_path):
    program=r'''
import sys,json,shutil
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,'scripts')
import wf_mujoco_training  # Same standalone package bootstrap as MuJoCo training.
import numpy as np,torch,yaml
from torch import nn
sys.path.insert(0,'scripts/rsl_rl')
from wf_td3 import WfTD3,WfTD3VecEnv
torch.set_num_threads(1);torch.manual_seed(7023)
root=Path(sys.argv[1]);source=root/'source';source.mkdir();(source/'params').mkdir()
cfg={'commands':{'base_velocity':{'ranges':{'lin_vel_x':[-1.,1.],'lin_vel_y':[-.1,.1],'ang_vel_z':[-.2,.2]}}}}
(source/'params/env.yaml').write_text(yaml.safe_dump(cfg));(source/'params/agent.yaml').write_text(yaml.safe_dump({'policy':{}}))
class Mean(nn.Module):
 def __init__(self):
  super().__init__();self.base=nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,16),nn.Tanh());self.arm=nn.Sequential(nn.Linear(273,32),nn.ELU(),nn.Linear(32,7),nn.Tanh())
 def forward(self,x):return torch.cat((self.base(x),self.arm(x)),-1)
class Policy(nn.Module):
 def __init__(self):
  super().__init__();self.actor=Mean();self.critic=nn.Sequential(nn.Linear(122,32),nn.ELU(),nn.Linear(32,1));self.actor_obs_normalizer=nn.Identity();self.critic_obs_normalizer=nn.Identity();self.log_std=nn.Parameter(torch.full((23,),-3.5));self.wheel_state_noise=False
class Physics:
 num_envs=4;num_actions=23;isaac_envs=3;device='cpu'
 def __init__(self):
  self.step_count=0;self.obs=torch.zeros(4,273);self.obs[:,[220,223,226]]=.1;self.critic=torch.zeros(4,122)
 def get_observations(self):return {'policy':self.obs.clone(),'critic':self.critic.clone()}
 def step(self,actions):
  self.step_count+=1;self.obs[:,:23]=actions*.05;self.critic[:,:23]=self.obs[:,:23]
  done=torch.full((4,),self.step_count%7==0,dtype=torch.bool)
  if done.any():self.obs[:,:23]=0.;self.critic[:,:23]=0.
  return self.get_observations(),.1-actions.square().mean(-1),done,{'time_outs':done.clone(),'log':{}}
 def close(self):pass
class Runner:
 device='cpu'
 def __init__(self,policy):self.env=Physics();self.alg=SimpleNamespace(policy=policy,gamma=.99);self.current_learning_iteration=0
 def save(self,path):raise AssertionError('TD3 must not depend on the uninitialized PPO logger')
policy=Policy();checkpoint=source/'model_0.pt';torch.save({'model_state_dict':policy.state_dict(),'iter':0},checkpoint)
output=root/'output';output.mkdir();shutil.copytree(source/'params',output/'params')
runner=Runner(policy);model=WfTD3(runner,checkpoint,checkpoint,output,4,seed=17,buffer_size=1024,gradient_steps=4,actor_warmup_updates=0)
packet={key:torch.tensor(value) for key,value in model.env.reset().items()}
assert model.record['initial_mean_action_max_abs_change']==0.
with torch.no_grad():
 expected=policy.actor(packet['policy']);torch.testing.assert_close(model.actor(packet),expected,rtol=0,atol=0)
 private={key:value.clone() for key,value in packet.items()};private['critic'].fill_(99.);private['domain']=1-private['domain']
 torch.testing.assert_close(model.actor(packet),model.actor(private),rtol=0,atol=0)
 q=model.critic(packet,expected)[0];torch.testing.assert_close(q,policy.critic(packet['critic']),rtol=0,atol=1e-7)
 weights=model._domain_weights(packet);assert abs(float(weights.mean())-1.)<1e-6
 assert abs(float((weights*(packet['domain']<.5)).mean())-.5)<1e-6
initial={name:value.clone() for name,value in model.actor.mu.actor.state_dict().items()}
model.learn_rollouts()
assert model.completed_rollouts==4 and model._n_updates==16 and model.actor_steps==8
assert any(not torch.equal(value,initial[name]) for name,value in model.actor.mu.actor.state_dict().items())
assert (output/'model_3.pt').exists() and (output/'td3_state_3.pt').exists()
saved=torch.load(output/'model_3.pt',weights_only=True);restored=Policy();restored.load_state_dict(saved['model_state_dict'])
with torch.no_grad():torch.testing.assert_close(restored.actor(packet['policy']),model.actor(packet),rtol=0,atol=0)
cfg['wf_training_algorithm']='wf_asymmetric_td3_v1';(output/'params/env.yaml').write_text(yaml.safe_dump(cfg))
next_output=root/'resumed';next_output.mkdir()
continued=WfTD3(Runner(restored),output/'model_3.pt',checkpoint,next_output,1,seed=19,buffer_size=128,gradient_steps=2)
assert continued._n_updates==16 and continued.record['restored_training_state']==str((output/'td3_state_3.pt').resolve())
with torch.no_grad():torch.testing.assert_close(continued.actor(packet),model.actor(packet),rtol=0,atol=0)
print('TD3 privacy, Q warm start, balanced domains, real updates, and resume passed')
'''
    result=subprocess.run([str(PYTHON),'-c',program,str(tmp_path)],cwd=ROOT,
        env=os.environ|{'OMP_NUM_THREADS':'1','PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1'},capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
