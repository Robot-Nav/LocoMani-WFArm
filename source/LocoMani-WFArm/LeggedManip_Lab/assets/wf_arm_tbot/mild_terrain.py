"""Gentle mixed terrain for a proprioceptive whole-body baseline."""
import math
from pathlib import Path
import numpy as np
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainGeneratorCfg,HfRandomUniformTerrainCfg,HfPyramidSlopedTerrainCfg,MeshPlaneTerrainCfg
from isaaclab.terrains.height_field import hf_terrains


def mild_random_rough(difficulty,cfg):
    # Stock random_uniform_terrain ignores difficulty. Explicitly scale the
    # geometry here; the curriculum changes terrain, never the robot's gait.
    amplitude=.005+.01*max(0.,min(1.,float(difficulty)))
    meshes,origin=hf_terrains.random_uniform_terrain(difficulty,cfg.replace(noise_range=(-amplitude,amplitude)))
    export_surface(meshes,origin,cfg,difficulty)
    return meshes,origin


def export_surface(meshes,origin,cfg,difficulty):
    if cfg.export_heightfield_path:
        # Use the actual generated mesh, including borders and spawn-height
        # offset. MuJoCo must see the same sampled surface, not another seed.
        vertices=np.asarray(meshes[0].vertices)
        x,xi=np.unique(vertices[:,0],return_inverse=True)
        y,yi=np.unique(vertices[:,1],return_inverse=True)
        if len(x)*len(y)!=len(vertices):raise ValueError('Export requires a regular mild height field')
        height=np.empty((len(x),len(y)));height[xi,yi]=vertices[:,2]-origin[2]
        path=Path(cfg.export_heightfield_path);path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,x=x-origin[0],y=y-origin[1],height=height,
            origin=origin,difficulty=float(difficulty),
            coordinate_frame='environment origin; height[x,y]')


def mild_slope(difficulty,cfg):
    meshes,origin=hf_terrains.pyramid_sloped_terrain(difficulty,cfg)
    export_surface(meshes,origin,cfg,difficulty)
    return meshes,origin


@configclass
class MildRandomRoughCfg(HfRandomUniformTerrainCfg):
    function=mild_random_rough
    export_heightfield_path:str=''


@configclass
class MildSlopedCfg(HfPyramidSlopedTerrainCfg):
    function=mild_slope
    export_heightfield_path:str=''


def mild_terrain_generator():
    return TerrainGeneratorCfg(seed=6713,curriculum=True,size=(8.,8.),border_width=5.,
        num_rows=4,num_cols=10,horizontal_scale=.1,vertical_scale=.0025,use_cache=False,color_scheme='none',
        sub_terrains={
            'flat':MeshPlaneTerrainCfg(proportion=.7),
            'gentle_rough':MildRandomRoughCfg(proportion=.2,noise_range=(-.005,.005),noise_step=.0025,
                downsampled_scale=.4,border_width=.25),
            'gentle_slope':MildSlopedCfg(proportion=.1,slope_range=(0.,math.tan(math.radians(3.))),
                platform_width=1.,border_width=.25),
        })
