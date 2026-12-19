"""W2 motor setpoints from normalized actions. No reference or pose feedback here."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    policy_dt: float = 0.02
    physics_dt: float = 0.00125
    seconds: float = 6.0
    settle_seconds: float = 0.6
    history: int = 10
    arm_home: str = 'asset'
    leg_scale: float = 0.4
    wheel_scale: float = 12.0
    arm_scale: tuple = (1.8, 1.55, 1.55, 1.25, 1.4, 1.8)
    leg_rate: float = 3.0
    arm_rate: float = 1.5
    wheel_rate: float = 40.0
    filter_gain: float = 0.28
    gripper_opening: float = 0.04


class Drives:
    def __init__(self, env):
        self.env = env
        self.cfg = cfg = env.cfg
        bounds = json.loads((env.robot_spec.ASSET_DIR / 'config/operating_limits.json').read_text())
        env.limits[17, 1].clamp_max_(env.robot_spec.TRAINING_PROFILE['arm_joint2_upper_rad'])
        env.limits[20, 0].clamp_min_(bounds['arm_joint5_lower_rad'])
        env.limits[20, 1].clamp_max_(bounds['arm_joint5_upper_rad'])
        self.scale = env.tensor([cfg.leg_scale] * 12 + [cfg.wheel_scale] * 4 + list(cfg.arm_scale))
        rates = env.tensor([cfg.leg_rate] * 12 + [cfg.wheel_rate] * 4 + [cfg.arm_rate] * 6)
        self.step_limit = cfg.policy_dt * rates / self.scale
        self.filtered = env.zeros(env.num_envs, 22)
        self.lag = env.zeros(env.num_envs, 1)
        self.bias = env.zeros(env.num_envs, 6)
        env.gripper_target = env.zeros(env.num_envs) + cfg.gripper_opening

    def reset(self, ids, difficulty):
        env = self.env
        self.filtered[ids] = 0
        if env.training:
            self.bias[ids] = env.uniform(len(ids), (-0.018, 0.018), width=6) * difficulty
            self.lag[ids] = env.uniform(len(ids), (0.0, 0.50), width=1) * difficulty
        else:
            self.bias[ids] = 0
            self.lag[ids] = 0

    def apply(self, actions):
        # The shared simulator multiplies leg offsets and wheel velocities by
        # their scales and applies the hardware wheel axis directions once.
        env = self.env
        delta = (actions - self.filtered) * self.cfg.filter_gain * (1.0 - self.lag)
        self.filtered = self.filtered + delta.clamp(-self.step_limit, self.step_limit)
        arm = env.defaults[16:22] + self.filtered[:, 16:] * self.scale[16:] + self.bias
        env.arm_target = arm.clamp(env.limits[16:22, 0], env.limits[16:22, 1])
        return self.filtered[:, :16]

    def metadata(self):
        env = self.env
        return dict(
            joints=env.robot_spec.POLICY_JOINTS,
            wheel_axis_signs=env.signs.tolist(),
            scale=self.scale.tolist(),
            leg_center=env.defaults[:12].tolist(),
            arm_center=env.defaults[16:22].tolist(),
            arm_limits=env.limits[16:22].tolist(),
            leg_limits=env.limits[:12].tolist(),
            max_step=self.step_limit.tolist(),
        )
