"""Mixed terrain with bounded elevations, matched height-field export and no gait rules."""
import math
from pathlib import Path
import numpy as np
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainGeneratorCfg, MeshPlaneTerrainCfg, HfTerrainBaseCfg, HfRandomUniformTerrainCfg
from isaaclab.terrains.height_field import hf_terrains
from isaaclab.terrains.height_field.utils import height_field_to_mesh


def export(meshes, origin, cfg, difficulty):
    if not cfg.export_heightfield_path:
        return
    vertices = np.asarray(meshes[0].vertices)
    x, xi = np.unique(vertices[:, 0], return_inverse=True)
    y, yi = np.unique(vertices[:, 1], return_inverse=True)
    if len(x)*len(y) != len(vertices):
        raise ValueError('Matched terrain export requires a regular height field')
    height = np.empty((len(x), len(y)))
    height[xi, yi] = vertices[:, 2]-origin[2]
    path = Path(cfg.export_heightfield_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x-origin[0], y=y-origin[1], height=height, origin=origin,
                        difficulty=float(difficulty), coordinate_frame='environment origin; height[x,y]')


def rough_surface(difficulty, cfg):
    amplitude = .005+.020*float(np.clip(difficulty, 0., 1.))
    meshes, origin = hf_terrains.random_uniform_terrain(difficulty, cfg.replace(noise_range=(-amplitude, amplitude)))
    export(meshes, origin, cfg, difficulty)
    return meshes, origin


@height_field_to_mesh
def _bounded_slope(difficulty, cfg):
    nx, ny = [int(size/cfg.horizontal_scale) for size in cfg.size]
    x = (np.arange(nx)-(nx-1)/2)*cfg.horizontal_scale
    slope = math.tan(math.radians(6.*float(np.clip(difficulty, 0., 1.))))
    # Six-degree ramps without a half-metre hill that invalidates arm goals.
    amplitude = .5*slope
    height = amplitude*(2/np.pi)*np.arcsin(np.sin(np.pi*x))
    return np.repeat(np.rint(height/cfg.vertical_scale).astype(np.int16)[:, None], ny, axis=1)


def slope_surface(difficulty, cfg):
    meshes, origin = _bounded_slope(difficulty, cfg)
    export(meshes, origin, cfg, difficulty)
    return meshes, origin


@height_field_to_mesh
def _low_platforms(difficulty, cfg):
    nx, ny = [int(size/cfg.horizontal_scale) for size in cfg.size]
    x = (np.arange(nx)-(nx-1)/2)*cfg.horizontal_scale
    height = .005+.035*float(np.clip(difficulty, 0., 1.))
    # Repeated up/down curbs, not a staircase accumulating 40 cm elevation.
    platforms = ((np.floor((x+.6)/.6).astype(int) % 2) == 0) & (np.abs(x) > .65)
    values = np.rint(platforms*height/cfg.vertical_scale).astype(np.int16)
    return np.repeat(values[:, None], ny, axis=1)


def step_surface(difficulty, cfg):
    meshes, origin = _low_platforms(difficulty, cfg)
    export(meshes, origin, cfg, difficulty)
    return meshes, origin


@configclass
class RoughCfg(HfRandomUniformTerrainCfg):
    function = rough_surface
    export_heightfield_path: str = ''


@configclass
class SlopeCfg(HfTerrainBaseCfg):
    function = slope_surface
    export_heightfield_path: str = ''


@configclass
class LowStepCfg(HfTerrainBaseCfg):
    function = step_surface
    export_heightfield_path: str = ''


def generator():
    return TerrainGeneratorCfg(seed=81293, curriculum=True, size=(8., 8.), border_width=5.,
        num_rows=6, num_cols=20, horizontal_scale=.1, vertical_scale=.0025,
        use_cache=False, color_scheme='none', sub_terrains={
            'flat': MeshPlaneTerrainCfg(proportion=.5),
            'gentle_rough': RoughCfg(proportion=.25, noise_range=(-.005, .005), noise_step=.0025,
                                    downsampled_scale=.3, border_width=.25, slope_threshold=None),
            'gentle_slope': SlopeCfg(proportion=.15, border_width=.25, slope_threshold=None),
            'low_steps': LowStepCfg(proportion=.10, border_width=.25, slope_threshold=None)})
