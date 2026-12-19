"""Shared flat scene. The caller supplies the selected chassis articulation."""

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .terrain import LocalPlaneTerrainImporter


@configclass
class WheelArmSceneCfg(InteractiveSceneCfg):
    height_scanner: RayCasterCfg | None = None
    terrain = TerrainImporterCfg(
        class_type=LocalPlaneTerrainImporter,
        prim_path='/World/ground',
        terrain_type='plane',
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode='average',
            restitution_combine_mode='min',
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.2, 0.23)),
    )
    robot: ArticulationCfg = MISSING
    contact_forces = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/.*',
        history_length=3,
        track_air_time=False,
    )
    light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DomeLightCfg(intensity=1500.0))
