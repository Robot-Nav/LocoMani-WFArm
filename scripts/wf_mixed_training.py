"""Train one deployable policy on Isaac and MuJoCo rollout environments.

The actor gets the same 273 sensor/command channels in both domains, with no
engine identifier. Only physics stepping is routed; no action is overridden.
"""
from concurrent.futures import ThreadPoolExecutor
import torch
from tensordict import TensorDict


class MixedWholeRobotEnv:
    def __init__(self,isaac,checkpoint,mujoco_envs,configuration,seed=537,sensor_noise_scale=.2,mujoco_factory=None,parallel_physics=False):
        if mujoco_factory is None:
            from wf_mujoco_training import MujocoWholeRobotEnv
            mujoco_factory=MujocoWholeRobotEnv
        self.isaac=isaac;self.isaac_envs=isaac.num_envs;self.device=isaac.device
        if not 1<=mujoco_envs<=self.isaac_envs:raise ValueError('MuJoCo rollout count must be in [1, Isaac environment count]')
        self.mujoco=mujoco_factory(checkpoint,num_envs=mujoco_envs,seed=seed+100003,workers=4,
            sensor_noise_scale=sensor_noise_scale,configuration=configuration)
        self.num_envs=self.isaac_envs+mujoco_envs;self.num_actions=isaac.num_actions
        self.max_episode_length=isaac.max_episode_length
        if self.num_actions!=23 or self.mujoco.num_actions!=23:
            self.mujoco.close();raise ValueError('Mixed whole-robot training requires 23 motor actions')
        self.mujoco.max_episode_length=self.max_episode_length
        self._physics_executor=ThreadPoolExecutor(max_workers=1) if parallel_physics else None
        self.domain_contract=dict(version='isaac_mujoco_joint_ppo_v1',isaac_envs=self.isaac_envs,
            mujoco_envs=mujoco_envs,actor_input_dim=273,critic_input_dim=122,action_count=23,
            engine_identifier_in_actor=False,shared_policy_and_advantage=True,
            sensor_noise_scale=sensor_noise_scale,
            isaac_surface_type=(configuration.get('scene',{}).get('terrain') or {}).get('terrain_type','unknown'),
            mujoco_surface_type='plane',
            arm_reset_joint_rad=[0.]*6,automatic_deployment=False,
            parallel_independent_physics=bool(parallel_physics),rollout_synchronization='join_each_policy_tick')
        self.domain_contract['mujoco_velocity_sampling']=getattr(self.mujoco,'velocity_sampling_config',None)

    @property
    def unwrapped(self):return self.isaac.unwrapped

    @property
    def cfg(self):return self.unwrapped.cfg

    @property
    def episode_length_buf(self):
        return torch.cat((self.isaac.episode_length_buf,self.mujoco.episode_length_buf.to(self.device)))

    @episode_length_buf.setter
    def episode_length_buf(self,value):
        if len(value)!=self.num_envs:raise ValueError('Mixed episode lengths must cover both domains')
        self.isaac.episode_length_buf.copy_(value[:self.isaac_envs])
        self.mujoco.episode_length_buf.copy_(value[self.isaac_envs:].cpu())

    def _observations(self,isaac,mujoco):
        values={}
        for key,dimension in [('policy',273),('critic',122)]:
            if isaac[key].shape[-1]!=dimension or mujoco[key].shape[-1]!=dimension:
                raise ValueError(f'Both physics domains must provide the same {key} sensor contract')
            values[key]=torch.cat((isaac[key],mujoco[key].to(device=self.device,dtype=isaac[key].dtype)),dim=0)
        return TensorDict(values,batch_size=[self.num_envs],device=self.device)

    def get_observations(self):
        return self._observations(self.isaac.get_observations(),self.mujoco.get_observations())

    def balanced_domain_weights(self):
        """Equal objective mass for both domains, with unchanged rollout counts."""
        return torch.cat((torch.full((self.isaac_envs,),self.num_envs/(2*self.isaac_envs),device=self.device),
            torch.full((self.mujoco.num_envs,),self.num_envs/(2*self.mujoco.num_envs),device=self.device)))

    def step(self,actions):
        if actions.shape!=(self.num_envs,23):raise ValueError('Mixed actions must contain one row per physics environment')
        if self._physics_executor is None:
            first,reward,done,info=self.isaac.step(actions[:self.isaac_envs])
            second,mreward,mdone,minfo=self.mujoco.step(actions[self.isaac_envs:].detach().cpu())
        else:
            # Each engine owns its state. Join both before returning this tick;
            # no stale observations, actions, rewards or reset flags are reused.
            future=self._physics_executor.submit(self._step_mujoco,
                actions[self.isaac_envs:].detach().cpu(),
                torch.is_inference_mode_enabled(),torch.is_grad_enabled())
            try:
                first,reward,done,info=self.isaac.step(actions[:self.isaac_envs])
            except BaseException:
                # Finish the independent CPU step before propagating an Isaac
                # error, so close/recovery cannot race a live physics worker.
                try:future.result()
                except BaseException:pass
                raise
            second,mreward,mdone,minfo=future.result()
        extra=dict(info);extra['log']=dict(info.get('log',{}))
        extra['log'].update({'MuJoCo/'+key:value for key,value in minfo.get('log',{}).items()})
        timeout=info.get('time_outs',torch.zeros_like(done))
        mtimeout=minfo.get('time_outs',torch.zeros_like(mdone))
        extra['time_outs']=torch.cat((timeout,mtimeout.to(device=self.device,dtype=timeout.dtype)))
        return (self._observations(first,second),torch.cat((reward,mreward.to(device=self.device,dtype=reward.dtype))),
            torch.cat((done,mdone.to(device=self.device,dtype=done.dtype))),extra)

    def _step_mujoco(self,actions,inference_mode,grad_enabled):
        # Torch execution modes are thread-local; preserve the caller's mode.
        with torch.inference_mode(inference_mode),torch.set_grad_enabled(grad_enabled):
            return self.mujoco.step(actions)

    def close(self):
        try:
            if self._physics_executor is not None:self._physics_executor.shutdown(wait=True,cancel_futures=True)
        finally:
            try:self.mujoco.close()
            finally:self.isaac.close()
