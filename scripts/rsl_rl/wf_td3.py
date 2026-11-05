"""Optional asymmetric TD3 with the unchanged deployable WF actor.

Replay stores raw actor observations and private critic labels separately.
Only the critic sees the physics-domain label. No gait or action is prescribed.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from stable_baselines3 import TD3
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.td3.policies import Actor,TD3Policy

from wf_grouped_ppo import snapshot_actor_step,reject_actor_step,gaussian_mean_head_kl,clip_head_gradients
from wf_rehearsal import bounded_auxiliary_gradients,base_retention_mask,reference_workspace_mask,reference_tracking_mask,load_fixed_body_replay


class PacketFeatures(BaseFeaturesExtractor):
    def __init__(self,observation_space,role,normalizer=None):
        super().__init__(observation_space,273 if role=='policy' else 123)
        self.role=role;self.normalizer=copy.deepcopy(normalizer) if normalizer is not None else nn.Identity()
        if hasattr(self.normalizer,'until'):self.normalizer.until=0
    def forward(self,observations):
        if self.role=='policy':return observations['policy']
        return torch.cat((self.normalizer(observations['critic']),observations['domain']*2.-1.),-1)


class RawMeanActor(nn.Module):
    def __init__(self,source_policy):
        super().__init__();self.actor=copy.deepcopy(source_policy.actor)
        self.actor_obs_normalizer=copy.deepcopy(source_policy.actor_obs_normalizer)
        if hasattr(self.actor_obs_normalizer,'until'):self.actor_obs_normalizer.until=0
    def forward(self,observation):return self.actor(self.actor_obs_normalizer(observation))


class WfTD3Policy(TD3Policy):
    def __init__(self,*args,source_policy,**kwargs):
        object.__setattr__(self,'_wf_source_policy',source_policy)
        kwargs.update(net_arch=[512,256,128],activation_fn=nn.ELU,share_features_extractor=False,normalize_images=False)
        super().__init__(*args,**kwargs)
    def make_actor(self,features_extractor=None):
        actor=Actor(self.observation_space,self.action_space,[],PacketFeatures(self.observation_space,'policy'),273,nn.ELU,False)
        actor.mu=RawMeanActor(self._wf_source_policy)
        return actor.to(self.device)
    def make_critic(self,features_extractor=None):
        source=self._wf_source_policy
        critic=ContinuousCritic(self.observation_space,self.action_space,[512,256,128],
            PacketFeatures(self.observation_space,'critic',source.critic_obs_normalizer),123,
            activation_fn=nn.ELU,normalize_images=False,n_critics=2,share_features_extractor=False)
        networks=[]
        for index in range(2):
            network=copy.deepcopy(source.critic)
            first=next(i for i,layer in enumerate(network) if isinstance(layer,nn.Linear))
            old=network[first]
            if old.in_features!=122:raise ValueError('TD3 requires the existing 122-channel training critic')
            replacement=nn.Linear(146,old.out_features,device=old.weight.device,dtype=old.weight.dtype)
            with torch.no_grad():
                replacement.weight.zero_();replacement.weight[:,:122].copy_(old.weight);replacement.bias.copy_(old.bias)
            network[first]=replacement
            if index:
                last=next(layer for layer in reversed(network) if isinstance(layer,nn.Linear))
                with torch.no_grad():last.weight.add_(torch.randn_like(last.weight)*1e-3)
            setattr(critic,f'qf{index}',network);networks.append(network)
        critic.q_networks=networks
        return critic.to(self.device)


class WfTD3VecEnv(VecEnv):
    """Use a fresh RSL vector environment; episode autoresets remain in physics."""
    def __init__(self,environment):
        self.environment=environment;self.device=environment.device
        self.isaac_envs=int(getattr(environment,'isaac_envs',0))
        self.domain=np.ones((environment.num_envs,1),np.float32);self.domain[:self.isaac_envs]=0.
        observation_space=spaces.Dict({'policy':spaces.Box(-np.inf,np.inf,(273,),np.float32),
            'critic':spaces.Box(-np.inf,np.inf,(122,),np.float32),'domain':spaces.Box(0.,1.,(1,),np.float32)})
        self.pending=None;self.returns=np.zeros(environment.num_envs);self.lengths=np.zeros(environment.num_envs,dtype=int)
        self.started=time.monotonic();self.last_log={}
        super().__init__(environment.num_envs,observation_space,spaces.Box(-1.,1.,(23,),np.float32))
    def _packet(self,observation):
        return {key:observation[key].detach().cpu().numpy().astype(np.float32,copy=True) for key in ['policy','critic']}|{'domain':self.domain.copy()}
    def reset(self):return self._packet(self.environment.get_observations())
    def step_async(self,actions):self.pending=actions
    def step_wait(self):
        obs,reward,done,extra=self.environment.step(torch.as_tensor(self.pending,device=self.device,dtype=torch.float32))
        reward=reward.detach().cpu().numpy().astype(np.float32);done=done.detach().cpu().numpy().astype(bool)
        self.returns+=reward;self.lengths+=1;self.last_log=extra.get('log',{})
        infos=[]
        for index in range(self.num_envs):
            # The environment returns reset observations after a timeout.
            # Treat its finite episode boundary as terminal; never bootstrap
            # a terminal transition from the next episode's initial state.
            info={'TimeLimit.truncated':False}
            if done[index]:
                info['episode']=dict(r=float(self.returns[index]),l=int(self.lengths[index]),t=time.monotonic()-self.started)
                self.returns[index]=0.;self.lengths[index]=0
            infos.append(info)
        return self._packet(obs),reward,done,infos
    def close(self):self.environment.close()
    def get_attr(self,name,indices=None):
        count=len(self._get_indices(indices))
        return [None if name=='render_mode' else getattr(self.environment,name,None)]*count
    def set_attr(self,name,value,indices=None):setattr(self.environment,name,value)
    def env_method(self,method_name,*args,indices=None,**kwargs):
        return [getattr(self.environment,method_name)(*args,**kwargs)]*len(self._get_indices(indices))
    def env_is_wrapped(self,wrapper_class,indices=None):return [False]*len(self._get_indices(indices))


class TrainingReference:
    def __init__(self,source_policy,checkpoint,device):
        self.actor=RawMeanActor(source_policy).to(device).eval()
        state=torch.load(checkpoint,map_location=device,weights_only=True)['model_state_dict']
        from wf_velocity_estimator import configure_wheel_reference
        configure_wheel_reference(self.actor.actor,{key.removeprefix('actor.'):value for key,value in state.items() if key.startswith('actor.')})
        self.actor.actor.load_state_dict({key.removeprefix('actor.'):value for key,value in state.items() if key.startswith('actor.')})
        self.actor.actor_obs_normalizer.load_state_dict({key.removeprefix('actor_obs_normalizer.'):value for key,value in state.items() if key.startswith('actor_obs_normalizer.')})
        for parameter in self.actor.parameters():parameter.requires_grad_(False)
        import yaml
        from wf_training import ConfigLoader
        cfg=yaml.load((checkpoint.parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
        metadata=json.loads((checkpoint.parent/'workspace_supervised.json').read_text()) if (checkpoint.parent/'workspace_supervised.json').exists() else {}
        agent=yaml.safe_load((checkpoint.parent/'params/agent.yaml').read_text())
        if hasattr(self.actor.actor.base,'velocity_feature_scale'):
            self.actor.actor.base.velocity_feature_scale=float(agent['policy'].get('workspace_velocity_feature_scale',1.))
        self.bounds=torch.tensor([cfg['commands']['base_velocity']['ranges'][key] for key in ['lin_vel_x','lin_vel_y','ang_vel_z']],device=device)
        self.joint_bounds=None;self.tracking=None;self.fixed=None
        if metadata.get('base_reference_arm_joint_bounds_rad') is not None:
            self.joint_bounds=torch.tensor(metadata['base_reference_arm_joint_bounds_rad'],device=device)
            arm=cfg['actions']['arm'];names=arm['joint_names']
            self.scale=torch.tensor([arm['scale'][name] for name in names],device=device)
            self.offset=torch.tensor([arm['offset'][name] for name in names],device=device)
        if metadata.get('base_reference_tracking_tolerances_m_s') is not None:
            self.tracking=torch.tensor(metadata['base_reference_tracking_tolerances_m_s'],device=device)
        self.body_weight=float(metadata.get('base_retention_weight',20.))
        self.restrict_arm=bool(metadata.get('restrict_arm_reference_to_trained_support',False))
        self.record=dict(checkpoint=str(checkpoint.resolve()),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            fixed_body_replay=None,inference_reference=False,body_auxiliary_budget_separates_observer=True)
        if metadata.get('base_reference_replay_file'):
            self.fixed,fixed_record=load_fixed_body_replay(metadata['base_reference_replay_file'],checkpoint,device,self.bounds)
            if self.joint_bounds is not None:
                self.fixed=self.fixed[reference_workspace_mask(self.fixed,self.joint_bounds,self.scale,self.offset)]
            if len(self.fixed)<32:raise ValueError('Insufficient covered fixed reference states')
            fixed_record.update(retained_rows=len(self.fixed),weight=float(metadata.get('base_reference_replay_weight',self.body_weight)))
            self.record['fixed_body_replay']=fixed_record
    def loss(self,actor,observations):
        raw=observations['policy'];predicted=actor(raw)
        with torch.no_grad():target=self.actor(raw)
        error=predicted-target;commands=raw[:,219:228].reshape(-1,3,3)
        keep=base_retention_mask(commands,self.bounds,True,False)
        supported=torch.ones(len(raw),device=raw.device,dtype=torch.bool)
        if self.joint_bounds is not None:
            supported=reference_workspace_mask(raw,self.joint_bounds,self.scale,self.offset);keep&=supported
        if self.tracking is not None:keep&=reference_tracking_mask(raw[:,225:228],observations['critic'][:,91:94]/2.,self.tracking)
        loss=self.body_weight*((error[:,:12].square().mean(-1)+error[:,12:16].square().mean(-1))*keep).mean()
        loss+=200*((error[:,16:22].square().mean(-1)*(supported if self.restrict_arm else 1)).mean()+error[:,22].square().mean())
        if hasattr(actor.actor.base,'estimate'):
            estimate=actor.actor.base.estimate(actor.actor_obs_normalizer(raw))
            loss+=50*((estimate-observations['critic'][:,91:94]/2.)/estimate.new_tensor([1.,.1,.2])).square().mean()
        if self.fixed is not None:
            ids=torch.randint(len(self.fixed),(min(2048,len(self.fixed)),),device=self.fixed.device);states=self.fixed[ids]
            with torch.no_grad():target=self.actor(states)
            error=actor(states)-target
            loss+=self.record['fixed_body_replay']['weight']*(error[:,:12].square().mean()+error[:,12:16].square().mean())
        return loss


class WfTD3(TD3):
    def __init__(self,runner,checkpoint,reference,output,iterations,seed=540,buffer_size=1000000,gradient_steps=40,actor_warmup_updates=64):
        self.runner=runner;self.output=Path(output);self.iterations=iterations;self.completed_rollouts=0
        self.actor_warmup_updates=actor_warmup_updates;self.actor_steps=0
        environment=WfTD3VecEnv(runner.env)
        self.isaac_count=environment.isaac_envs;self.mujoco_count=environment.num_envs-self.isaac_count
        source=runner.alg.policy
        self.record=dict(version='wf_asymmetric_td3_v1',actor_input_dim=273,action_count=23,
            torch_version=torch.__version__,target_smoothing='0.2 times inherited global action standard deviation',
            critic_initialization='source value network; initially zero action and domain columns',
            environment_critic_dim=122,q_state_dim=123,q_input_dim=146,actor_uses_simulator_truth=False,
            engine_label_in_actor=False,engine_label_in_training_critic=True,
            isaac_envs=self.isaac_count,mujoco_envs=self.mujoco_count,
            source_checkpoint=str(checkpoint.resolve()),actor_warmup_critic_updates=actor_warmup_updates,
            finite_episode_terminal_bootstrap=False,automatic_deployment=False,
            exploration='frozen_inherited_state_dependent_gaussian_no_new_floor',
            replay_capacity=buffer_size,replay_persisted_on_resume=False,mean_update_kl_limit=.015,
            rejected_actor_steps={'base':0,'arm':0})
        super().__init__(WfTD3Policy,environment,learning_rate=1e-4,buffer_size=buffer_size,
            learning_starts=0,batch_size=1024,tau=.005,gamma=float(runner.alg.gamma),
            train_freq=(24,'step'),gradient_steps=gradient_steps,policy_delay=2,
            policy_kwargs={'source_policy':source},seed=seed,device=runner.device,
            tensorboard_log=str(self.output),verbose=0)
        self.actor.optimizer=torch.optim.Adam([
            dict(params=list(self.actor.mu.actor.base.parameters()),lr=1e-6,wf_group='body'),
            dict(params=list(self.actor.mu.actor.arm.parameters()),lr=1e-6,wf_group='arm')])
        self.reference=TrainingReference(source,reference,self.device)
        self.sigma=(source.log_std.detach().exp() if hasattr(source,'log_std') else source.std.detach()).to(self.device)
        self.noise_model=copy.deepcopy(source.wheel_noise).to(self.device).eval() if getattr(source,'wheel_state_noise',False) else None
        self.noise_normalizer=copy.deepcopy(source.actor_obs_normalizer).to(self.device).eval()
        if hasattr(self.noise_normalizer,'until'):self.noise_normalizer.until=0
        if self.noise_model is not None:
            for parameter in self.noise_model.parameters():parameter.requires_grad_(False)
        with torch.no_grad():
            packet={key:torch.as_tensor(value,device=self.device) for key,value in environment.reset().items()}
            expected=source.actor(source.actor_obs_normalizer(packet['policy']))
            self.record['initial_mean_action_max_abs_change']=float((self.actor(packet)-expected).abs().max())
        if self.record['initial_mean_action_max_abs_change']>1e-5:raise ValueError('TD3 initialization changed existing motor means')
        self._restore_training_state(checkpoint)
    def _domain_weights(self,observations):
        if not self.isaac_count or not self.mujoco_count:return torch.ones_like(observations['domain'])
        total=self.isaac_count+self.mujoco_count
        return torch.where(observations['domain']>.5,total/(2*self.mujoco_count),total/(2*self.isaac_count))
    def _std(self,raw):
        sigma=self.sigma.expand(len(raw),-1)
        return self.noise_model(self.noise_normalizer(raw),sigma) if self.noise_model is not None else sigma
    def _sample_action(self,learning_starts,action_noise=None,n_envs=1):
        with torch.no_grad():
            packet={key:torch.as_tensor(value,device=self.device) for key,value in self._last_obs.items()}
            action=(self.actor(packet)+torch.randn_like(packet['policy'][:,:23])*self._std(packet['policy'])).clamp(-1,1)
        value=action.cpu().numpy();return value,value.copy()
    def train(self,gradient_steps,batch_size=100):
        self.policy.set_training_mode(True);critic_losses=[];actor_losses=[]
        for _ in range(gradient_steps):
            self._n_updates+=1;sample=self.replay_buffer.sample(batch_size,env=self._vec_normalize_env)
            weights=self._domain_weights(sample.observations)
            with torch.no_grad():
                scale=self.sigma*.2;noise=(torch.randn_like(sample.actions)*scale).clamp(-3*scale,3*scale)
                actions=(self.actor_target(sample.next_observations)+noise).clamp(-1,1)
                future=torch.cat(self.critic_target(sample.next_observations,actions),1).min(1,keepdim=True).values
                target=sample.rewards+(1-sample.dones)*self.gamma*future
            predictions=self.critic(sample.observations,sample.actions)
            critic_loss=sum(((prediction-target).square()*weights).mean() for prediction in predictions)
            self.critic.optimizer.zero_grad();critic_loss.backward();nn.utils.clip_grad_norm_(self.critic.parameters(),10.)
            self.critic.optimizer.step();critic_losses.append(float(critic_loss.detach()))
            if self._n_updates>=self.actor_warmup_updates and self._n_updates%self.policy_delay==0:
                old_mean=self.actor(sample.observations)
                actor_loss=-(self.critic.q1_forward(sample.observations,old_mean)*weights).mean()
                self.actor.optimizer.zero_grad();actor_loss.backward()
                auxiliary=self.reference.loss(self.actor.mu,sample.observations)
                parameters=list(self.actor.mu.actor.named_parameters())
                gradients=torch.autograd.grad(auxiliary,[parameter for name,parameter in parameters])
                self.reference.record['gradient_groups']=bounded_auxiliary_gradients(parameters,gradients,separate_observer=True)
                clip_head_gradients(self.actor.mu,1.)
                snapshot=snapshot_actor_step(self.actor.mu,self.actor.optimizer)
                self.actor.optimizer.step()
                with torch.no_grad():
                    new_mean=self.actor(sample.observations)
                    kl=gaussian_mean_head_kl(new_mean,self._std(sample.observations['policy']),old_mean.detach())
                    rejected={name for name,value in kl.items() if not torch.isfinite(value) or value>.015}
                    reject_actor_step(self.actor.optimizer,snapshot,rejected)
                    for name in rejected:self.record['rejected_actor_steps'][name]+=1
                    for group in self.actor.optimizer.param_groups:
                        if {'body':'base','arm':'arm'}[group['wf_group']] in rejected:group['lr']=max(1e-8,group['lr']/1.5)
                self.actor_steps+=1;actor_losses.append(float(actor_loss.detach()))
                self.reference.record.update(last_loss=float(auxiliary.detach()),optimizer_steps=self.actor_steps)
                polyak_update(self.critic.parameters(),self.critic_target.parameters(),self.tau)
                polyak_update(self.actor.parameters(),self.actor_target.parameters(),self.tau)
        self.completed_rollouts+=1
        self.record.update(completed_rollouts=self.completed_rollouts,critic_optimizer_steps=self._n_updates,
            actor_optimizer_steps=self.actor_steps,critic_loss=float(np.mean(critic_losses)),
            actor_loss=float(np.mean(actor_losses)) if actor_losses else None,workspace_rehearsal=self.reference.record)
        self.logger.record('train/critic_loss',self.record['critic_loss'])
        if actor_losses:self.logger.record('train/actor_loss',self.record['actor_loss'])
        print(f'Learning iteration {self.completed_rollouts-1}/{self.iterations}',flush=True)
        print(json.dumps({key:self.record[key] for key in ['completed_rollouts','critic_optimizer_steps','actor_optimizer_steps','critic_loss','actor_loss','rejected_actor_steps']}),flush=True)
        if self.completed_rollouts==1 or self.completed_rollouts%250==0 or self.completed_rollouts==self.iterations:self.save_standard_checkpoint()
        if self.completed_rollouts%10==0:self._write_record()
    def _write_record(self):
        path=self.output/'td3_training.json';temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.record,indent=2)+'\n');temporary.replace(path)
    def save_standard_checkpoint(self):
        index=self.completed_rollouts-1;policy=self.runner.alg.policy
        policy.actor.load_state_dict(self.actor.mu.actor.state_dict())
        policy.actor_obs_normalizer.load_state_dict(self.actor.mu.actor_obs_normalizer.state_dict())
        self.runner.current_learning_iteration=index
        path=self.output/f'model_{index}.pt'
        optimizer=getattr(self.runner.alg,'optimizer',None)
        torch.save(dict(model_state_dict=policy.state_dict(),
            optimizer_state_dict=optimizer.state_dict() if optimizer is not None else {},
            iter=index,infos={'training_algorithm':self.record['version']}),path)
        torch.save(dict(version=self.record['version'],critic=self.critic.state_dict(),critic_target=self.critic_target.state_dict(),
            actor_target=self.actor_target.state_dict(),actor_optimizer=self.actor.optimizer.state_dict(),
            critic_optimizer=self.critic.optimizer.state_dict(),critic_updates=self._n_updates),self.output/f'td3_state_{index}.pt')
        self.record['checkpoint']=str(path.resolve());self._write_record()
    def _restore_training_state(self,checkpoint):
        import yaml
        from wf_training import ConfigLoader
        cfg=yaml.load((checkpoint.parent/'params/env.yaml').read_text(),Loader=ConfigLoader)
        if cfg.get('wf_training_algorithm')!='wf_asymmetric_td3_v1':return
        index=int(checkpoint.stem.split('_')[-1]);path=checkpoint.parent/f'td3_state_{index}.pt'
        if not path.exists():raise ValueError('TD3 continuation requires its matching critic and optimizer checkpoint')
        saved=torch.load(path,map_location=self.device,weights_only=True)
        if saved.get('version')!=self.record['version']:raise ValueError('TD3 checkpoint version differs')
        self.critic.load_state_dict(saved['critic']);self.critic_target.load_state_dict(saved['critic_target'])
        self.actor_target.load_state_dict(saved['actor_target']);self.actor.optimizer.load_state_dict(saved['actor_optimizer'])
        self.critic.optimizer.load_state_dict(saved['critic_optimizer']);self._n_updates=saved['critic_updates']
        self.record['restored_training_state']=str(path.resolve())
    def learn_rollouts(self):
        self.learn(total_timesteps=self.iterations*24*self.env.num_envs,log_interval=1,tb_log_name='td3')
        if self.completed_rollouts!=self.iterations:raise RuntimeError('TD3 did not complete the requested physical rollouts')
        self.record['status']='runtime_only_not_accepted' if self.iterations<=8 else 'training_finished_pending_physical_acceptance'
        self._write_record()
        self.logger.close()
