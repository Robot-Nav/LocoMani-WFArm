"""PPO settings for the 23-action WF arm task, with Isaac Lab 2.x/main APIs."""

import isaaclab_rl.rsl_rl as rsl_rl
from isaaclab.utils import configclass


@configclass
class WFArmTbotFlatPPORunnerCfg(rsl_rl.RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 250
    experiment_name = "wf_arm_tbot_flat"
    clip_actions = 1.0
    check_for_nan = True

    # Isaac Lab main / RSL-RL 5 use separate actor and critic models.
    # Isaac Lab 2.x / RSL-RL 3 use one ActorCritic policy configuration.
    if hasattr(rsl_rl, "RslRlMLPModelCfg"):
        obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        actor = rsl_rl.RslRlMLPModelCfg(
            hidden_dims=[512, 256, 128],
            activation="elu",
            obs_normalization=True,
            distribution_cfg=rsl_rl.RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5, std_type="log"),
        )
        critic = rsl_rl.RslRlMLPModelCfg(
            hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True,
        )
    else:
        obs_groups = {"policy": ["policy"], "critic": ["critic"]}
        # Isaac Lab 2.2 / older RSL-RL normalize observations in the runner.
        # Isaac Lab 2.3 / RSL-RL 3 moved normalization into ActorCritic.
        empirical_normalization = True
        policy = rsl_rl.RslRlPpoActorCriticCfg(
            init_noise_std=0.5,
            noise_std_type="log",
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        )
        if hasattr(policy, "actor_obs_normalization"):
            policy.actor_obs_normalization = True
            policy.critic_obs_normalization = True
            empirical_normalization = None

    algorithm = rsl_rl.RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class WFArmTbotWBCPPORunnerCfg(WFArmTbotFlatPPORunnerCfg):
    experiment_name = "wf_arm_tbot_wbc"
