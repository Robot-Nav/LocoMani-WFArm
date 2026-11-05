"""Construct the new Rough task from exact archived Flat settings, without editing them."""
from copy import deepcopy
import os
from pathlib import Path
import yaml
from isaaclab.managers import (SceneEntityCfg, ObservationGroupCfg, ObservationTermCfg,
                               RewardTermCfg, EventTermCfg, CurriculumTermCfg)
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab.utils.string import string_to_callable
from LeggedManip_Lab.assets.wf_arm_tbot.robot_spec import BASE_BODY
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot.env_cfg import WFArmTbotWBCEnvCfg
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.wf_arm_tbot import mdp as flat_mdp
from experiments.rough import mdp, terrain

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(os.environ.get('WF_BASELINE_DIR', str(ROOT/'configs/wf_arm_tbot/original6500')))/'model_4491.pt'


def decode(value):
    if isinstance(value, dict):
        if 'name' in value and any(key in value for key in ('joint_names', 'body_names', 'joint_ids', 'body_ids')):
            keys = ('name', 'joint_names', 'body_names', 'fixed_tendon_names', 'object_collection_names', 'preserve_order')
            return SceneEntityCfg(**{key: value[key] for key in keys if key in value})
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


@configclass
class TerrainCriticCfg(ObservationGroupCfg):
    heights = ObservationTermCfg(func=mdp.terrain_critic)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class ContextCfg(ObservationGroupCfg):
    flat = ObservationTermCfg(func=mdp.flat_context)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


def add_terrain_observations(cfg):
    cfg.observations = deepcopy(cfg.observations)
    cfg.observations.rough_critic = TerrainCriticCfg()
    cfg.observations.rough_context = ContextCfg()
    add_height_scanner(cfg)


def add_height_scanner(cfg):
    cfg.scene.height_scanner = RayCasterCfg(prim_path='{ENV_REGEX_NS}/Robot/'+BASE_BODY,
        offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 10.)), ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=.1, size=(.6, .4)),
        mesh_prim_paths=['/World/ground'], update_period=.02, debug_vis=False)


def apply_terrain(cfg):
    cfg.scene.terrain.terrain_type = 'generator'
    cfg.scene.terrain.terrain_generator = terrain.generator()
    cfg.scene.terrain.max_init_terrain_level = 0
    add_height_scanner(cfg)
    cfg.rewards.base_height = RewardTermCfg(func=flat_mdp.terrain_relative_base_height_l2,
        weight=cfg.rewards.base_height.weight,
        params={'sensor_cfg': SceneEntityCfg('height_scanner'), 'target_height': .5})
    cfg.curriculum.terrain_levels = CurriculumTermCfg(func=mdp.curriculum)


def make_cfg(play=False):
    from wf_training import ConfigLoader, configure_play_ranges
    cfg = deepcopy(WFArmTbotWBCEnvCfg())
    saved = yaml.load((BASELINE.parent/'params/env.yaml').read_text(), Loader=ConfigLoader)
    configure_play_ranges(cfg, BASELINE)
    # Restore the successful task's actual reward functions and weights, not
    # current generic defaults that may belong to another experiment.
    for name, value in list(vars(cfg.rewards).items()):
        if isinstance(value, RewardTermCfg):
            setattr(cfg.rewards, name, None)
    for name, value in saved['rewards'].items():
        if value is not None and isinstance(value, dict) and 'func' in value:
            setattr(cfg.rewards, name, RewardTermCfg(func=string_to_callable(value['func']),
                    weight=value['weight'], params=decode(value.get('params', {}))))
    for group_name in ('policy', 'critic'):
        group = getattr(cfg.observations, group_name)
        for name, value in saved['observations'][group_name].items():
            if isinstance(value, dict) and 'func' in value:
                noise = value.get('noise')
                noise = None if noise is None else UniformNoiseCfg(n_min=noise['n_min'], n_max=noise['n_max'],
                                                                   operation=noise.get('operation', 'add'))
                term = ObservationTermCfg(func=string_to_callable(value['func']), params=decode(value.get('params', {})),
                    noise=noise, clip=value.get('clip'), scale=value.get('scale'),
                    history_length=value.get('history_length', 0), flatten_history_dim=value.get('flatten_history_dim', True))
                setattr(group, name, term)
            elif not isinstance(value, dict):
                setattr(group, name, value)
    for name in ('base_velocity', 'ee_pose', 'gripper_opening'):
        # Existing command classes and all six-axis pose semantics are retained.
        getattr(cfg.commands, name).from_dict(saved['commands'][name])
        getattr(cfg.commands, name).debug_vis = False
    from dataclasses import fields
    event_fields = {f.name for f in fields(EventTermCfg)}
    for name, value in saved['events'].items():
        if value is None:
            setattr(cfg.events, name, None)
        elif isinstance(value, dict) and 'func' in value:
            kwargs = {key: decode(item) for key, item in value.items() if key in event_fields}
            kwargs['func'] = string_to_callable(kwargs['func'])
            setattr(cfg.events, name, EventTermCfg(**kwargs))
    cfg.events.small_push = EventTermCfg(func=flat_mdp.small_velocity_push, mode='interval',
                                         interval_range_s=(10., 15.), params={'max_delta': .1})
    apply_terrain(cfg)
    add_terrain_observations(cfg)
    cfg.wf_rough_version = 'asymmetric_ppo_flat_retention_v1'
    cfg.wf_flat_baseline = str(BASELINE)
    if play:
        cfg.observations.policy.enable_corruption = False
        for name in ('actuator_gains', 'physics_material', 'payload', 'small_push'):
            setattr(cfg.events, name, None)
        cfg.curriculum.terrain_levels = None
    return cfg
