"""WF wheel-legged mobile manipulation training tasks."""

import gymnasium as gym

from . import agents

for mode in ("Flat", "WBC"):
    for play in (False, True):
        gym.register(
            id=f"WF-ARM-TBOT-{mode}" + ("-Play" if play else ""),
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": (
                    f"{__name__}.env_cfg:WFArmTbot{mode}EnvCfg" + ("_PLAY" if play else "")
                ),
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WFArmTbot{mode}PPORunnerCfg",
            },
        )
