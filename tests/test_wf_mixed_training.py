"""Both physics batches must share one sensor/action contract and correct resets."""

import os, sys
from pathlib import Path
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path(os.environ.get("WF_TRAIN_PYTHON", sys.executable))


@pytest.mark.skipif(not PYTHON.exists(),reason='Local RSL environment is unavailable')
@pytest.mark.parametrize('parallel',[False,True])
def test_shared_policy_batches_route_actions_timeouts_and_episode_lengths(parallel):
    program=r'''
import sys
sys.path.insert(0,'scripts')
import wf_mujoco_training
from wf_mixed_training import MixedWholeRobotEnv
import torch
from tensordict import TensorDict
from types import SimpleNamespace
class Fake:
 def __init__(self,checkpoint=None,num_envs=2,**kwargs):
  self.num_envs=num_envs;self.num_actions=23;self.device='cpu';self.max_episode_length=1500
  self.episode_length_buf=torch.zeros(num_envs,dtype=torch.long);self.unwrapped=SimpleNamespace(cfg={});self.closed=False
 def get_observations(self):
  return TensorDict({'policy':torch.full((self.num_envs,273),float(self.num_envs)),
   'critic':torch.ones(self.num_envs,122)},batch_size=[self.num_envs])
 def step(self,actions):
  self.last_actions=actions.clone();self.episode_length_buf+=1
  return self.get_observations(),torch.full((self.num_envs,),float(self.num_envs)),torch.zeros(self.num_envs,dtype=torch.bool),{'time_outs':torch.ones(self.num_envs,dtype=torch.bool),'log':{'physical':.1}}
 def close(self):self.closed=True
first=Fake();mixed=MixedWholeRobotEnv(first,'unused',1,{},mujoco_factory=Fake,parallel_physics=PARALLEL_PHYSICS)
try:
 obs=mixed.get_observations();assert obs['policy'].shape==(3,273) and obs['critic'].shape==(3,122)
 assert set(obs.keys())=={'policy','critic'}
 assert mixed.domain_contract['engine_identifier_in_actor'] is False
 assert mixed.domain_contract['shared_policy_and_advantage'] is True
 weights=mixed.balanced_domain_weights()
 torch.testing.assert_close(weights[:2].sum(),weights[2:].sum())
 torch.testing.assert_close(weights.mean(),torch.tensor(1.))
 assert torch.equal(obs['policy'][:2],torch.full((2,273),2.))
 assert torch.equal(obs['policy'][2:],torch.ones(1,273))
 mixed.episode_length_buf=torch.tensor([3,5,7])
 assert first.episode_length_buf.tolist()==[3,5] and mixed.mujoco.episode_length_buf.tolist()==[7]
 actions=torch.arange(69,dtype=torch.float32).reshape(3,23)
 obs,reward,done,info=mixed.step(actions)
 torch.testing.assert_close(first.last_actions,actions[:2]);torch.testing.assert_close(mixed.mujoco.last_actions,actions[2:])
 assert reward.tolist()==[2.,2.,1.] and done.shape==(3,) and info['time_outs'].all()
 assert mixed.episode_length_buf.tolist()==[4,6,8]
 assert 'MuJoCo/physical' in info['log'] and 'physical' in info['log']
finally:mixed.close()
assert first.closed and mixed.mujoco.closed
'''
    result=subprocess.run([str(PYTHON),'-c',program.replace('PARALLEL_PHYSICS',str(parallel))],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr


@pytest.mark.skipif(not PYTHON.exists(),reason='Local RSL environment is unavailable')
@pytest.mark.parametrize('failure',['isaac','mujoco'])
def test_parallel_engines_overlap_and_join_before_error_recovery(failure):
    program=r'''
import sys,threading
sys.path.insert(0,'scripts')
import wf_mujoco_training
from wf_mixed_training import MixedWholeRobotEnv
import torch
from tensordict import TensorDict
from types import SimpleNamespace
started=threading.Event();release=threading.Event();ended=threading.Event()
class Fake:
 def __init__(self,checkpoint=None,num_envs=2,**kwargs):
  self.num_envs=num_envs;self.num_actions=23;self.device='cpu';self.max_episode_length=1500
  self.episode_length_buf=torch.zeros(num_envs,dtype=torch.long);self.unwrapped=SimpleNamespace(cfg={});self.closed=False;self.failure=False
 def get_observations(self):
  return TensorDict({'policy':torch.zeros(self.num_envs,273),'critic':torch.zeros(self.num_envs,122)},batch_size=[self.num_envs])
 def result(self):return self.get_observations(),torch.zeros(self.num_envs),torch.zeros(self.num_envs,dtype=torch.bool),{}
 def close(self):self.closed=True
class Isaac(Fake):
 def step(self,actions):
  assert started.wait(3),'The CPU engine was not started independently'
  release.set()
  if self.failure:raise RuntimeError('isaac failed')
  return self.result()
class Mujoco(Fake):
 def step(self,actions):
  self.mode=(torch.is_inference_mode_enabled(),torch.is_grad_enabled());started.set()
  assert release.wait(3),'The caller did not advance the other engine concurrently'
  ended.set()
  if self.failure:raise RuntimeError('mujoco failed')
  return self.result()
first=Isaac();mixed=MixedWholeRobotEnv(first,'unused',1,{},mujoco_factory=Mujoco,parallel_physics=True)
try:
 with torch.inference_mode():mixed.step(torch.zeros(3,23))
 assert ended.is_set() and mixed.mujoco.mode==(True,False)
 for event in [started,release,ended]:event.clear()
 (first if sys.argv[1]=='isaac' else mixed.mujoco).failure=True
 try:mixed.step(torch.zeros(3,23))
 except RuntimeError as error:assert str(error)==sys.argv[1]+' failed'
 else:raise AssertionError('Physics failure was not propagated')
 assert ended.is_set(),'Recovery returned while a physics worker was still active'
 assert mixed.mujoco.mode==(False,True)
finally:mixed.close()
assert first.closed and mixed.mujoco.closed
'''
    result=subprocess.run([str(PYTHON),'-c',program,failure],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr


SOURCE=ROOT/'logs/rsl_rl/wf_arm_tbot_unified_cartesian_piper_x/2026-10-31_19-25-34_arm_0.75_speed_1.0_1000/model_1996.pt'


@pytest.mark.skipif(not PYTHON.exists() or not SOURCE.exists(),reason='Local adaptation fixture is unavailable')
def test_parallel_real_mujoco_rollouts_match_serial_including_noise_and_resets():
    program=r'''
import sys
sys.path.insert(0,'scripts')
from wf_mujoco_training import MujocoWholeRobotEnv,deploy
from wf_mixed_training import MixedWholeRobotEnv
import torch
from tensordict import TensorDict
from types import SimpleNamespace
class FakeIsaac:
 def __init__(self):
  self.num_envs=8;self.num_actions=23;self.device='cpu';self.max_episode_length=1500
  self.episode_length_buf=torch.zeros(8,dtype=torch.long);self.unwrapped=SimpleNamespace(cfg={})
 def get_observations(self):
  return TensorDict({'policy':torch.zeros(8,273),'critic':torch.zeros(8,122)},batch_size=[8])
 def step(self,actions):
  self.episode_length_buf+=1
  return self.get_observations(),torch.zeros(8),torch.zeros(8,dtype=torch.bool),{}
 def close(self):pass
torch.set_num_threads(2)
configuration=deploy.training_config(sys.argv[1])
serial=MixedWholeRobotEnv(FakeIsaac(),sys.argv[1],4,configuration,seed=19217,parallel_physics=False)
parallel=MixedWholeRobotEnv(FakeIsaac(),sys.argv[1],4,configuration,seed=19217,parallel_physics=True)
try:
 # Exercise automatic reset and sensor-noise history, not only free physics.
 serial.mujoco.max_episode_length=parallel.mujoco.max_episode_length=3
 with torch.inference_mode():
  for step in range(8):
   actions=torch.linspace(-.2,.2,12*23).reshape(12,23)
   first=serial.step(actions);second=parallel.step(actions)
   for key in ['policy','critic']:torch.testing.assert_close(first[0][key],second[0][key],rtol=0,atol=0)
   for index in [1,2]:torch.testing.assert_close(first[index],second[index],rtol=0,atol=0)
   torch.testing.assert_close(first[3]['time_outs'],second[3]['time_outs'],rtol=0,atol=0)
   torch.testing.assert_close(serial.episode_length_buf,parallel.episode_length_buf,rtol=0,atol=0)
finally:serial.close();parallel.close()
'''
    result=subprocess.run([str(PYTHON),'-c',program,str(SOURCE)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
