"""Explicit separate Gym tasks, loaded by the Rough entry points only."""
import gymnasium as gym

for name in ('WF-ARM-TBOT-Rough', 'WF-ARM-TBOT-Rough-Play'):
    if name not in gym.registry:
        gym.register(name, entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True)
