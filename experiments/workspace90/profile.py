"""Apply one prepared full-workspace profile to a fresh environment config."""
import json
from pathlib import Path


def apply_profile(cfg, profile_file):
    profile = json.loads(Path(profile_file).read_text())
    bank = json.loads(Path(profile['workspace_file']).read_text())
    if not bank['coverage_target_met'] or profile['workspace_fraction'] != 1.:
        raise ValueError('The profile must cover full-arm target cells without scaling joint angles')
    command = cfg.commands.ee_pose
    if not hasattr(command, 'workspace_file') or command.world_height != profile['tcp_world_height']:
        raise ValueError('Apply the profile to its matching folded-workspace task, preserving the TCP frame')
    command.workspace_file = profile['workspace_file']
    command.workspace_fraction = 1.
    command.boundary_fraction = 0.
    command.path_duration_s = bank['path_duration_s']
    for i, axis in enumerate('xyz'):
        offset = .56 if axis == 'z' and command.world_height else 0.
        setattr(command.ranges, 'pos_'+axis, (bank['position_lower_m'][i]+offset,
                                             bank['position_upper_m'][i]+offset))
    return cfg
