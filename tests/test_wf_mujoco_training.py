"""Check the direct adaptation sensor contract against hidden-state leakage."""

import os, sys
from pathlib import Path
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path(os.environ.get("WF_TRAIN_PYTHON", sys.executable))
SOURCE=ROOT/'logs/rsl_rl/wf_arm_tbot_unified_cartesian_piper_x/2026-10-31_19-25-34_arm_0.75_speed_1.0_1000/model_1996.pt'


@pytest.mark.skipif(not PYTHON.exists(),reason='Local adaptation environment is unavailable')
def test_mujoco_velocity_goals_follow_saved_endpoint_rest_and_axis_sampling():
    program=r'''
import sys
sys.path.insert(0,'scripts')
from wf_mujoco_training import MujocoWholeRobotEnv,velocity_sampling_configuration
import numpy as np
env=MujocoWholeRobotEnv.__new__(MujocoWholeRobotEnv)
env.lower=np.array([-1.,-.1,-.2]);env.upper=-env.lower
env.velocity=np.zeros((4000,3));env.rng=np.random.default_rng(8173)
def configure(endpoint,standing,proportions):
 env.velocity_sampling_config=velocity_sampling_configuration({'commands':{'base_velocity':{
  'endpoint_fraction':endpoint,'rel_standing_envs':standing,'moving_proportions':proportions,
  'mixed_plane_proportions':(1/3,1/3,1/3)}}})
configure(1.,0.,(1.,0.,0.,0.));env._sample_velocity(np.arange(4000))
assert np.all(np.abs(env.velocity[:,0])==1.) and np.all(env.velocity[:,1:]==0.)
configure(0.,.6,(0.,0.,1.,0.));env._sample_velocity(np.arange(4000))
assert np.all(env.velocity[:,[0,2]]==0.)
assert abs(np.mean(env.velocity[:,1]==0.)-.6)<.03
assert np.all(np.abs(env.velocity[:,1])<.1)
configure(.5,.2,(0.,0.,1.,0.));env._sample_velocity(np.arange(4000))
moving=env.velocity[:,1]!=0.
assert abs(np.mean(np.abs(env.velocity[moving,1])==.1)-.5)<.03
assert abs(np.mean(~moving)-.2)<.03
'''
    result=subprocess.run([str(PYTHON),'-c',program],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr


@pytest.mark.skipif(not PYTHON.exists() or not SOURCE.exists(),reason='Local adaptation fixture is unavailable')
def test_direct_mujoco_observations_keep_arm_origin_and_hide_true_base_velocity():
    program="""
import sys
sys.path.insert(0,'scripts')
from wf_mujoco_training import MujocoWholeRobotEnv,mujoco
from wf_teacher_observation import mujoco_base_velocity_b
import torch,numpy as np
torch.set_num_threads(2)
env=MujocoWholeRobotEnv(sys.argv[1],num_envs=2,sensor_noise_scale=0.)
try:
 before=env.get_observations()['policy'].clone();critic=env.get_observations()['critic'].clone()
 assert before.shape==(2,273) and critic.shape==(2,122)
 for d,io in zip(env.data,env.io):assert np.abs(d.qpos[io.qadr[16:22]]).max()==0.
 # MuJoCo free-joint velocity is at the root link. Verify the offset term
 # against MuJoCo's independent body-COM velocity query under rotation.
 d=env.data[1];io=env.io[1];d.qvel[3:6]=[.2,-.1,.3];mujoco.mj_forward(env.model,d)
 spatial=np.zeros(6);mujoco.mj_objectVelocity(env.model,d,mujoco.mjtObj.mjOBJ_BODY,io.base_id,spatial,0)
 expected=d.xmat[io.base_id].reshape(3,3).T@spatial[3:]
 np.testing.assert_allclose(mujoco_base_velocity_b(env.model,d,io.base_id),expected,atol=1e-10)
 d.qvel[3:6]=0.;mujoco.mj_forward(env.model,d)
 env.data[0].qvel[:3]=[.2,-.1,.05];mujoco.mj_forward(env.model,env.data[0]);env._update_observations()
 torch.testing.assert_close(env.get_observations()['policy'],before,rtol=0,atol=1e-6)
 assert (env.get_observations()['critic'][0,91:94]-critic[0,91:94]).norm()>.1
 # The saved Isaac objective uses angular magnitude, L1 leg deviation and
 # the configured 1cm gripper kernel. A different objective invalidates a
 # paired training-backend comparison even if the sensor dimensions match.
 original_rewards=env.cfg['rewards']
 env.cfg['rewards']={name:None for name in original_rewards}
 env.cfg['rewards'].update(tcp_orientation={'weight':-2.,'params':{}},
     leg_posture={'weight':-.05,'params':{}},
     gripper_opening={'weight':.5,'params':{'std':.01}})
 state=env._physical_state()
 state['joint_position'][:,:12]=torch.tensor(env.io[0].defaults[:12],dtype=torch.float32)
 state['joint_position'][:,0]+=.1
 state['joint_position'][:,22]=.02;state['joint_position'][:,23]=-.02
 state['pose'][:,3:]=torch.tensor([1.,0.,0.,0.])
 env.pose_targets[:,3:]=[np.cos(.1),0.,0.,np.sin(.1)]
 env.opening[:]=.05
 reward,_=env._reward(state,torch.zeros(2,23))
 expected=(-2.*.2-.05*.1+.5*np.exp(-1.))*.02
 torch.testing.assert_close(reward,torch.full((2,),expected),rtol=1e-4,atol=1e-7)
 env.cfg['rewards']=original_rewards
 env._update_observations()
 for _ in range(5):
  old=np.stack([d.ctrl[io.actuator_ids[16:22]].copy() for d,io in zip(env.data,env.io)])
  obs,reward,done,info=env.step(torch.ones(2,23))
  current=np.stack([d.ctrl[io.actuator_ids[16:22]] for d,io in zip(env.data,env.io)])
  assert np.abs(current-old).max()<=.016001
  assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
finally:env.close()
"""
    result=subprocess.run([str(PYTHON),'-c',program,str(SOURCE)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
