"""Training-only correlated exploration with explicit, replayed random context.

The context follows an exogenous Gaussian process, independent of actions.
PPO stores it with each transition and recomputes the same conditional Normal
during updates. The learned action variance has no added lower bound, and
deterministic inference keeps the original feedforward actor.
"""
import math
import torch

CONTEXT_KEY='wf_exploration_context'


def contextual_normal(mean,std,context,alpha):
    if context is None or alpha==0.:return mean,std
    if not 0<=alpha<1:raise ValueError('Exploration mixture alpha must be in [0,1)')
    if context.shape!=mean[...,:12].shape:raise ValueError('Temporal exploration requires twelve leg context values')
    shifted=torch.cat((mean[...,:12]+alpha*std[...,:12]*context,mean[...,12:]),dim=-1)
    innovation=torch.cat((std[...,:12]*math.sqrt(1-alpha*alpha),std[...,12:]),dim=-1)
    return shifted,innovation


def install_temporal_context(env,rho=.95):
    if not 0<=rho<1:raise ValueError('Context correlation rho must be in [0,1)')
    context=torch.randn(env.num_envs,12,device=env.device)
    original_get,original_reset,original_step=env.get_observations,env.reset,env.step
    def attach(obs):
        obs[CONTEXT_KEY]=context.clone();return obs
    def get_observations():return attach(original_get())
    def reset():
        obs,extras=original_reset();context.normal_();return attach(obs),extras
    def step(actions):
        obs,reward,done,extras=original_step(actions)
        context.mul_(rho).add_(torch.randn_like(context),alpha=math.sqrt(1-rho*rho))
        ids=done.nonzero(as_tuple=False).flatten()
        if len(ids):context[ids]=torch.randn(len(ids),12,device=context.device)
        return attach(obs),reward,done,extras
    env.get_observations=get_observations;env.reset=reset;env.step=step
    return {'version':'wf_exogenous_temporal_context_v1','rho':rho,'leg_context_dim':12,
        'policy_observation_group_dim':273,'deterministic_inference_context':None,
        'forced_leg_lift':False,'variance_floor_added':False,'stored_with_rollout':True}
