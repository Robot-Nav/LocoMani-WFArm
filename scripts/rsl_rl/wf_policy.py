"""Bound WF actor means and restore the saved output convention for inference.

The Gaussian exploration distribution retains RSL-RL's likelihood calculation;
only its mean is tanh bounded. The environment still clips sampled actions.
Appending a parameter-free activation keeps every checkpoint tensor key intact.
"""

from pathlib import Path

import yaml


def scale_initial_wheel_exploration(policy,scale):
    """Change only the initial wheel sampling spread; means remain identical."""
    import torch
    if not .01<=scale<=1.:raise ValueError('Initial wheel standard-deviation scale must be in [.01,1]')
    if getattr(policy,'wheel_min_std',0.):raise ValueError('Initial wheel scaling requires no wheel exploration floor')
    logarithmic=hasattr(policy,'log_std')
    parameter=policy.log_std if logarithmic else policy.std
    with torch.no_grad():
        before=parameter[12:16].exp().clone() if logarithmic else parameter[12:16].clone()
        after=before*scale
        parameter[12:16].copy_(after.log() if logarithmic else after)
    return {'scale':scale,'before_normalized_std':before.tolist(),'after_normalized_std':after.tolist(),
        'actor_mean_changed':False,'leg_sampling_changed':False,'runtime_floor_added':False}


def scale_initial_leg_exploration(policy,scale):
    """One precision-pilot initialization; keep state adaptation and zero floor."""
    import torch
    if not .01<=scale<=1.:raise ValueError('Initial leg standard-deviation scale must be in [.01,1]')
    if getattr(policy,'leg_min_std',0.):raise ValueError('Initial leg scaling requires no leg exploration floor')
    logarithmic=hasattr(policy,'log_std')
    parameter=policy.log_std if logarithmic else policy.std
    with torch.no_grad():
        before=parameter[:12].exp().clone() if logarithmic else parameter[:12].clone()
        after=before*scale
        parameter[:12].copy_(after.log() if logarithmic else after)
    return dict(scale=scale,before_normalized_std=before.tolist(),after_normalized_std=after.tolist(),
        actor_mean_changed=False,wheel_or_arm_sampling_changed=False,runtime_floor_added=False,
        state_dependent_adaptation_preserved=True)


def wheel_exploration_std(std, minimum=.3,leg_minimum=0.):
    """Retain coordinated wheel exploration across the skid-steer dead zone."""
    import torch
    return torch.cat((std[..., :12].clamp_min(leg_minimum), std[..., 12:16].clamp_min(minimum), std[..., 16:]), dim=-1)


def assisted_wheel_mean(mean, raw_obs, strength):
    """Training-only skid-turn curriculum; deterministic inference bypasses it.

    Adjust only the left/right differential component. This is part of the
    actual Normal mean used for sampling AND PPO likelihoods, with ordinary
    autograd through the blend. No action override or straight-through gradient.
    """
    import torch
    if not 0. <= strength <= 1.:
        raise ValueError("WF yaw assistance must be in [0, 1]")
    if strength == 0.:
        return mean
    yaw, omega = raw_obs[..., 227], raw_obs[..., 8] * 4.
    basis = mean.new_tensor([-1., 1., -1., 1.])
    original = (mean[..., 12:16] * basis).mean(dim=-1)
    desired = (1.8 * yaw + 2. * (yaw - omega)).clamp(-.8, .8)
    correction = strength * (desired - original) * (yaw.abs() > .05)
    wheels = (mean[..., 12:16] + correction[..., None] * basis).clamp(-1., 1.)
    return torch.cat((mean[..., :12], wheels, mean[..., 16:]), dim=-1)


def register_bounded_actor():
    import torch
    from rsl_rl.modules import ActorCritic
    import rsl_rl.runners.on_policy_runner as runner_module

    if hasattr(runner_module, "WFActorCritic"):
        return runner_module.WFActorCritic

    class WFActorCritic(ActorCritic):
        wheel_min_std = .3

        def __init__(self, *args, wheel_min_std=.3, leg_min_std=0.,yaw_assistance=0., workspace_split=False, workspace_full_tcp=False, workspace_arm_residual=False, workspace_arm_feedback=False, workspace_arm_joint_goal=False, workspace_body_velocity=False, workspace_velocity_feature_scale=1., workspace_wheel_precision=False, workspace_gripper_independent=False, workspace_base_proprioception_only=False, temporal_exploration_alpha=0., wheel_state_noise=False, state_noise_actions=4, maximum_body_std=None, **kwargs):
            super().__init__(*args, **kwargs)
            if not 0. <= wheel_min_std <= .5:
                raise ValueError("WF wheel exploration floor must be in [0, 0.5]")
            self.wheel_min_std = float(wheel_min_std)
            if not 0.<=leg_min_std<=.6:raise ValueError('Leg exploration floor must be in [0,.6]')
            self.leg_min_std=float(leg_min_std)
            if maximum_body_std is not None and not 0.<maximum_body_std<=1.:
                raise ValueError('WF maximum body exploration std must be in (0,1]')
            self.maximum_body_std=maximum_body_std
            if not 0. <= yaw_assistance <= 1.:
                raise ValueError("WF yaw assistance must be in [0, 1]")
            self.yaw_assistance = float(yaw_assistance)
            if self.state_dependent_std:
                raise ValueError("WF bounded means require fixed action variance")
            self.actor.append(torch.nn.Tanh())
            self.workspace_split=workspace_split
            self.workspace_body_velocity=bool(workspace_body_velocity)
            self.workspace_wheel_precision=bool(workspace_wheel_precision)
            if workspace_wheel_precision and not (workspace_split and workspace_body_velocity):
                raise ValueError('Wheel precision requires a split velocity body actor')
            if not 0.<float(workspace_velocity_feature_scale)<=100.:raise ValueError('Velocity feature scale must be in (0,100]')
            self.workspace_velocity_feature_scale=float(workspace_velocity_feature_scale)
            if workspace_body_velocity and not workspace_split:raise ValueError('Body velocity observer requires the split actor')
            if not 0<=temporal_exploration_alpha<1:raise ValueError('Temporal exploration alpha must be in [0,1)')
            self.temporal_exploration_alpha=float(temporal_exploration_alpha)
            self._wf_context=None
            if workspace_split:
                from wf_actor import WorkspaceActor,ResidualWorkspaceActor,FeedbackWorkspaceActor,JointGoalWorkspaceActor
                actor_type=JointGoalWorkspaceActor if workspace_arm_joint_goal else FeedbackWorkspaceActor if workspace_arm_feedback else ResidualWorkspaceActor if workspace_arm_residual else WorkspaceActor
                self.actor=actor_type(self.actor,full_tcp=workspace_full_tcp,body_velocity=workspace_body_velocity)
                if workspace_body_velocity:self.actor.base.velocity_feature_scale=self.workspace_velocity_feature_scale
                if workspace_wheel_precision:self.actor.base.enable_wheel_precision()
                print('WF actor architecture: separate learned base and arm heads')
            self.workspace_gripper_independent=bool(workspace_gripper_independent)
            if self.workspace_gripper_independent:
                if not workspace_body_velocity:raise ValueError('Gripper independence requires the velocity body')
                from wf_velocity_estimator import lock_gripper_independence
                lock_gripper_independence(self.actor.base)
            self.workspace_base_proprioception_only=bool(workspace_base_proprioception_only)
            if self.workspace_base_proprioception_only:
                if not workspace_body_velocity:raise ValueError('Base proprioception constraint requires velocity body')
                from wf_velocity_estimator import lock_base_proprioception
                lock_base_proprioception(self.actor.base)
            self.wheel_state_noise=bool(wheel_state_noise)
            self.state_noise_actions=int(state_noise_actions)
            if self.wheel_state_noise:
                if wheel_min_std:raise ValueError('Learned wheel noise requires no wheel exploration floor')
                if self.state_noise_actions==16 and leg_min_std:raise ValueError('Learned base noise requires no leg exploration floor')
                from wf_wheel_noise import WheelStateNoise
                width=(self.actor.base.observation_dim if workspace_body_velocity else self.actor.base[0].in_features) if workspace_split else self.actor[0].in_features
                self.wheel_noise=WheelStateNoise(width,self.state_noise_actions)
            print("WF actor output mean: Tanh (sampled actions retain environment clipping)")
            print(f"WF sampled wheel action std minimum: {self.wheel_min_std}")
            print(f"WF training yaw assistance: {self.yaw_assistance}; deterministic inference: 0")

        def _update_distribution(self, obs):
            super()._update_distribution(obs)
            mean = self.distribution.mean
            if self.yaw_assistance:
                normalizer = self.actor_obs_normalizer
                raw = normalizer.inverse(obs) if self.actor_obs_normalization else obs
                mean = assisted_wheel_mean(mean, raw, self.yaw_assistance)
            std=wheel_exploration_std(self.distribution.stddev,self.wheel_min_std,self.leg_min_std)
            if self.wheel_state_noise:std=self.wheel_noise(obs,std)
            if self.maximum_body_std is not None:
                std=torch.cat((std[...,:16].clamp(max=self.maximum_body_std),std[...,16:]),dim=-1)
            if self.temporal_exploration_alpha:
                from wf_temporal_exploration import contextual_normal
                mean,std=contextual_normal(mean,std,self._wf_context,self.temporal_exploration_alpha)
            self.distribution=torch.distributions.Normal(mean,std)

        def act(self,obs,**kwargs):
            self._wf_context=obs.get('wf_exploration_context',None) if self.temporal_exploration_alpha else None
            return super().act(obs,**kwargs)

        def load_state_dict(self,state_dict,strict=True):
            if self.wheel_state_noise:
                # Old checkpoints have the same mean actor; add only the new
                # identity-initialized training distribution parameters.
                state_dict=dict(state_dict)
                key='wheel_noise.encoder.2.weight'
                if self.state_noise_actions==16 and key in state_dict and state_dict[key].shape[0]==4:
                    state_dict[key]=torch.nn.functional.pad(state_dict[key],(0,0,12,0))
                    key='wheel_noise.encoder.2.bias';state_dict[key]=torch.nn.functional.pad(state_dict[key],(12,0))
                for name,value in self.state_dict().items():
                    if name.startswith('wheel_noise.') and name not in state_dict:state_dict[name]=value
            result=super().load_state_dict(state_dict,strict=strict)
            if self.workspace_gripper_independent:
                from wf_velocity_estimator import lock_gripper_independence
                lock_gripper_independence(self.actor.base,validate=True)
            if self.workspace_base_proprioception_only:
                from wf_velocity_estimator import lock_base_proprioception
                lock_base_proprioception(self.actor.base,validate=True)
            return result

    runner_module.WFActorCritic = WFActorCritic
    return WFActorCritic


def configure_policy(agent_cfg, checkpoint=None, bounded=False, wheel_min_std=None, yaw_assistance=0.):
    if checkpoint is not None:
        with (Path(checkpoint).parent / "params/agent.yaml").open() as file:
            saved_policy = yaml.safe_load(file)["policy"]
        policy_class = saved_policy["class_name"]
        wheel_min_std = saved_policy.get("wheel_min_std", .3)
        yaw_assistance = saved_policy.get("yaw_assistance", 0.)
    else:
        policy_class = "WFActorCritic" if bounded else "ActorCritic"
    if policy_class not in ("ActorCritic", "WFActorCritic"):
        raise ValueError(f"Unsupported WF policy class: {policy_class}")
    if policy_class == "WFActorCritic":
        register_bounded_actor()
        agent_cfg.policy.wheel_min_std = .3 if wheel_min_std is None else float(wheel_min_std)
        agent_cfg.policy.leg_min_std=saved_policy.get('leg_min_std',0.) if checkpoint is not None else 0.
        agent_cfg.policy.yaw_assistance = float(yaw_assistance)
        agent_cfg.policy.workspace_split = saved_policy.get('workspace_split',False) if checkpoint is not None else False
        agent_cfg.policy.workspace_full_tcp = saved_policy.get('workspace_full_tcp',False) if checkpoint is not None else False
        agent_cfg.policy.wheel_state_noise = saved_policy.get('wheel_state_noise',False) if checkpoint is not None else False
        agent_cfg.policy.state_noise_actions = saved_policy.get('state_noise_actions',4) if checkpoint is not None else 4
        agent_cfg.policy.workspace_arm_residual = saved_policy.get('workspace_arm_residual',False) if checkpoint is not None else False
        agent_cfg.policy.workspace_arm_feedback = saved_policy.get('workspace_arm_feedback',False) if checkpoint is not None else False
        agent_cfg.policy.workspace_arm_joint_goal = saved_policy.get('workspace_arm_joint_goal',False) if checkpoint is not None else False
        agent_cfg.policy.workspace_body_velocity = saved_policy.get('workspace_body_velocity',False) if checkpoint is not None else False
        agent_cfg.policy.workspace_velocity_feature_scale = saved_policy.get('workspace_velocity_feature_scale',1.) if checkpoint is not None else 1.
        agent_cfg.policy.workspace_wheel_precision = saved_policy.get('workspace_wheel_precision',False) if checkpoint is not None else False
        agent_cfg.policy.workspace_gripper_independent = saved_policy.get('workspace_gripper_independent',False) if checkpoint is not None else False
        agent_cfg.policy.workspace_base_proprioception_only = saved_policy.get('workspace_base_proprioception_only',False) if checkpoint is not None else False
        agent_cfg.policy.maximum_body_std = saved_policy.get('maximum_body_std') if checkpoint is not None else None
    elif hasattr(agent_cfg.policy, "wheel_min_std"):
        delattr(agent_cfg.policy, "wheel_min_std")
    if policy_class != "WFActorCritic" and hasattr(agent_cfg.policy, "yaw_assistance"):
        delattr(agent_cfg.policy, "yaw_assistance")
    agent_cfg.policy.class_name = policy_class


def restore_actor_architecture(agent_cfg,checkpoint):
    """Restore structural checkpoint fields without overriding PPO exploration flags."""
    with (Path(checkpoint).parent/'params/agent.yaml').open() as file:
        saved=yaml.safe_load(file)['policy']
    agent_cfg.policy.workspace_split=bool(saved.get('workspace_split',False))
    agent_cfg.policy.workspace_full_tcp=bool(saved.get('workspace_full_tcp',False))
    agent_cfg.policy.wheel_state_noise=bool(saved.get('wheel_state_noise',False))
    agent_cfg.policy.state_noise_actions=int(saved.get('state_noise_actions',4))
    agent_cfg.policy.workspace_arm_residual=bool(saved.get('workspace_arm_residual',False))
    agent_cfg.policy.workspace_arm_feedback=bool(saved.get('workspace_arm_feedback',False))
    agent_cfg.policy.workspace_arm_joint_goal=bool(saved.get('workspace_arm_joint_goal',False))
    agent_cfg.policy.workspace_body_velocity=bool(saved.get('workspace_body_velocity',False))
    agent_cfg.policy.workspace_velocity_feature_scale=float(saved.get('workspace_velocity_feature_scale',1.))
    agent_cfg.policy.workspace_wheel_precision=bool(saved.get('workspace_wheel_precision',False))
    agent_cfg.policy.workspace_gripper_independent=bool(saved.get('workspace_gripper_independent',False))
    agent_cfg.policy.workspace_base_proprioception_only=bool(saved.get('workspace_base_proprioception_only',False))
    agent_cfg.policy.maximum_body_std=saved.get('maximum_body_std')
