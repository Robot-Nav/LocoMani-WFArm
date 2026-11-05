"""Isolated adapter for the user's read-only MoE-CTS implementation.

The shared body actor retains the trained history input and starts with zero
latent weights. The arm/gripper neural head is frozen during this diagnostic.
No main-training modules or acceptance manifests are replaced.
"""
import copy
from pathlib import Path
import torch
from torch import nn
import yaml
from rsl_rl.modules import ActorCriticMoECTS
from wf_actor import JointGoalWorkspaceActor


def mlp(dimensions,activation='elu',bounded=False):
    activation_class={'elu':nn.ELU,'tanh':nn.Tanh,'relu':nn.ReLU}[activation]
    layers=[]
    for i,(a,b) in enumerate(zip(dimensions,dimensions[1:])):
        layers.append(nn.Linear(a,b))
        if i<len(dimensions)-2:layers.append(activation_class())
    if bounded:layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def prepend_latent(network,latent):
    old=network[0];new=nn.Linear(old.in_features+latent,old.out_features)
    with torch.no_grad():
        new.weight.zero_();new.weight[:,latent:]=old.weight;new.bias.copy_(old.bias)
    network[0]=new


class RetainedArmCTSActor(nn.Module):
    def __init__(self,reference,latent_dim):
        super().__init__();self.body=copy.deepcopy(reference.base)
        prepend_latent(self.body,latent_dim)
        self.reference=reference;self.latent_dim=latent_dim
        for p in self.reference.parameters():p.requires_grad_(False)
    def forward(self,latent_and_history):
        body=self.body(latent_and_history)[:,:16]
        arm=self.reference(latent_and_history[:,self.latent_dim:])[:,16:]
        return torch.cat((body,arm),dim=-1)


class WFActorCriticMoECTSPilot(ActorCriticMoECTS):
    def __init__(self,*args,reference_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        source=Path(reference_checkpoint)
        cfg=yaml.safe_load((source.parent/'params/agent.yaml').read_text())['policy']
        if not cfg.get('workspace_arm_joint_goal'):raise ValueError('CTS pilot requires the verified planned-arm contract')
        state=torch.load(source,map_location='cpu',weights_only=True)['model_state_dict']
        if state['actor_obs_normalizer._mean'].shape[-1]!=273:raise ValueError('CTS initialization must be a deployable 273-input student')
        base=mlp([273,*cfg['actor_hidden_dims'],23],cfg['activation'],bounded=True)
        reference=JointGoalWorkspaceActor(base,full_tcp=True)
        reference.load_state_dict({k.removeprefix('actor.'):v for k,v in state.items() if k.startswith('actor.')})
        self.actor=RetainedArmCTSActor(reference,kwargs.get('latent_dim',32))
        critic=mlp([122,*cfg['critic_hidden_dims'],1],cfg['activation'])
        critic.load_state_dict({k.removeprefix('critic.'):v for k,v in state.items() if k.startswith('critic.')})
        prepend_latent(critic,kwargs.get('latent_dim',32));self.critic=critic
        for target,prefix in [(self.actor_obs_normalizer,'actor_obs_normalizer.'),
                              (self.single_obs_normalizer,'actor_obs_normalizer.'),
                              (self.critic_obs_normalizer,'critic_obs_normalizer.')]:
            target.load_state_dict({k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)})
            target.until=0
        with torch.no_grad():
            self.log_std.copy_(state['log_std'] if 'log_std' in state else state['std'].log())
            self.log_std[:16].clamp_(max=-.6931471805599453)
        self.register_buffer('fixed_manipulation_log_std',self.log_std[16:].detach().clone())
        self.log_std.register_hook(lambda g:torch.cat((g[:16],torch.zeros_like(g[16:]))))
    def _update_distribution(self,obs):
        super()._update_distribution(obs)
        std=self.distribution.stddev
        std=torch.cat((std[:,:16].clamp(max=.5),std[:,16:]),dim=-1)
        self.distribution=torch.distributions.Normal(self.distribution.mean,std)
    @torch.no_grad()
    def project_variance(self):
        self.log_std[:16].clamp_(max=-.6931471805599453)
        self.log_std[16:]=self.fixed_manipulation_log_std


class CTSStudentActor(nn.Module):
    """Portable student inference: raw 273 inputs, all 23 motor outputs."""
    def __init__(self,policy):
        super().__init__()
        self.history_normalizer=copy.deepcopy(policy.actor_obs_normalizer)
        self.actor_normalizer=copy.deepcopy(policy.single_obs_normalizer)
        self.encoder=copy.deepcopy(policy.student_moe_encoder)
        self.actor=copy.deepcopy(policy.actor)
    def forward(self,observations):
        latent,_=self.encoder(self.history_normalizer(observations))
        return self.actor(torch.cat((latent,self.actor_normalizer(observations)),dim=-1))
