from pathlib import Path
import sys
import pytest
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wf_episode_warmup import desynchronize_physical_episodes


class PhysicalEpisodes:
    num_envs=64
    max_episode_length=31
    device='cpu'
    def __init__(self):
        self.episode_length_buf=torch.zeros(self.num_envs,dtype=torch.long)
        self.physical_age=torch.zeros_like(self.episode_length_buf)
        self.arm_position=torch.zeros(self.num_envs)
        self.home_resets=torch.zeros_like(self.episode_length_buf)
    def get_observations(self):return self.arm_position[:,None].clone()
    def step(self,actions):
        self.episode_length_buf+=1;self.physical_age+=1;self.arm_position+=.001
        done=self.episode_length_buf>=self.max_episode_length
        self.home_resets+=done
        self.episode_length_buf[done]=0;self.physical_age[done]=0;self.arm_position[done]=0
        return self.get_observations(),torch.zeros(self.num_envs),done,{}


class Policy(nn.Module):
    is_recurrent=False
    def __init__(self):
        super().__init__();self.bias=nn.Parameter(torch.zeros(23));self.register_buffer('normalization',torch.ones(3))
    def act(self,observations):return self.bias.expand(len(observations),-1)


@pytest.mark.parametrize('training',[False,True])
def test_learning_starts_in_physically_reset_staggered_episodes_without_weight_changes(training):
    torch.manual_seed(8127);env=PhysicalEpisodes();policy=Policy().train(training)
    initial=env.arm_position.clone();before={k:v.clone() for k,v in policy.state_dict().items()};records=[]
    report=desynchronize_physical_episodes(env,policy,'cpu',records.append)
    assert initial.count_nonzero()==0 and (env.home_resets>=1).all()
    torch.testing.assert_close(env.physical_age,env.episode_length_buf,rtol=0,atol=0)
    torch.testing.assert_close(env.arm_position,env.physical_age*.001,rtol=0,atol=1e-7)
    assert env.episode_length_buf.unique().numel()>10
    for key,value in policy.state_dict().items():torch.testing.assert_close(value,before[key],rtol=0,atol=0)
    assert policy.training is training
    assert report['optimizer_updates']==0 and report['policy_parameters_and_normalization_unchanged']
    assert report['all_learning_episodes_physically_reset']
    assert not report['robot_poses_written_by_warmup']
    assert records[-1]['status']=='physical_warmup_complete_no_learning'


def test_missing_physical_resets_fail_without_changing_policy_or_its_mode():
    class NeverResets(PhysicalEpisodes):
        def step(self,actions):
            self.episode_length_buf+=1
            return self.get_observations(),torch.zeros(self.num_envs),torch.zeros(self.num_envs,dtype=torch.bool),{}
    policy=Policy().train()
    with pytest.raises(RuntimeError,match='physically reset'):
        desynchronize_physical_episodes(NeverResets(),policy,'cpu')
    assert policy.training
    assert policy.bias.count_nonzero()==0
