import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl'))
from wf_temporal_exploration import contextual_normal,install_temporal_context,CONTEXT_KEY


def test_temporal_exploration_preserves_marginal_variance_and_other_actuators():
    torch.manual_seed(367)
    mean=torch.zeros(30000,23);std=torch.full_like(mean,.2);context=torch.randn(30000,12)
    shifted,innovation=contextual_normal(mean,std,context,.95)
    samples=shifted+innovation*torch.randn_like(std)
    torch.testing.assert_close(samples[:,:12].mean(0),torch.zeros(12),atol=.005,rtol=0)
    torch.testing.assert_close(samples[:,:12].var(0),torch.full((12,),.04),atol=.0015,rtol=0)
    torch.testing.assert_close(shifted[:,12:],mean[:,12:],atol=0,rtol=0)
    torch.testing.assert_close(innovation[:,12:],std[:,12:],atol=0,rtol=0)
    unchanged=contextual_normal(mean,std,None,.95)
    assert unchanged[0] is mean and unchanged[1] is std


def test_random_context_is_explicit_stored_and_independent_of_action_values():
    class Env:
        num_envs=1000;device='cpu'
        def get_observations(self):return {'policy':torch.zeros(self.num_envs,273)}
        def reset(self):return self.get_observations(),{}
        def step(self,actions):return self.get_observations(),torch.zeros(self.num_envs),torch.zeros(self.num_envs,dtype=torch.long),{}
    torch.manual_seed(49);env=Env();install_temporal_context(env,rho=.95)
    before=env.get_observations()[CONTEXT_KEY].clone()
    observation=env.get_observations();next_obs,*_=env.step(torch.zeros(1000,23))
    torch.testing.assert_close(observation[CONTEXT_KEY],before,atol=0,rtol=0)
    correlation=torch.corrcoef(torch.stack((before.flatten(),next_obs[CONTEXT_KEY].flatten())))[0,1]
    assert .94<float(correlation)<.96
    assert observation['policy'].shape==(1000,273)
