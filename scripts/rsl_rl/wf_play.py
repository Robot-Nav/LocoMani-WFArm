"""Optional WF Play demonstration; imported after launching Isaac Sim."""

import torch

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot.mdp import TcpPoseCommand


class DemoTcpPoseCommand(TcpPoseCommand):
    """Alternate two targets inside the trained workspace to make motion clear."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._high_target = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids):
        low_z, high_z = (1.12, 1.28) if self.cfg.world_height else (0.59, 0.72)
        low = self._command.new_tensor([0.36, -0.13, low_z])
        high = self._command.new_tensor([0.49, 0.01, high_z])
        self._command[env_ids, :3] = torch.where(self._high_target[env_ids, None], high, low)
        self._command[env_ids, 3:] = self._orientation
        self._high_target[env_ids] = ~self._high_target[env_ids]


def configure_arm_demo(cfg):
    if hasattr(cfg.commands.ee_pose,'workspace_fraction'):
        cfg.commands.ee_pose.home_fraction=0.
    else:
        cfg.commands.ee_pose.class_type = DemoTcpPoseCommand
        cfg.commands.ee_pose.resampling_time_range = (2.0, 2.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.rel_standing_envs = 1.0
