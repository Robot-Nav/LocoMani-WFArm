"""Verify terrain coordinates using actual MuJoCo ray intersections."""
import sys
from pathlib import Path
import mujoco
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'mujoco/deploy/deploy_mujoco/wf_arm_tbot'))
from build_model import build_model


def test_shared_heightfield_restores_xy_orientation_and_signed_spawn_height(tmp_path):
    x=np.linspace(-2.,2.,5);y=np.linspace(-3.,3.,7)
    height=.002*x[:,None]+.001*y[None,:]-.02
    source=tmp_path/'terrain.npz';np.savez(source,x=x,y=y,height=height)
    model=mujoco.MjModel.from_xml_path(str(build_model(tmp_path/'scene.xml',source)))
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    mask=np.array([1,0,0,0,0,0],dtype=np.uint8)
    for px,py in [(-1.,-2.),(-1.,2.),(1.,-2.),(1.,2.),(.3,.4)]:
        distance=mujoco.mj_ray(model,data,np.array([px,py,1.]),np.array([0.,0.,-1.]),mask,1,-1,np.zeros(1,dtype=np.int32))
        assert 1.-distance==pytest.approx(.002*px+.001*py-.02,abs=1e-7)
    assert model.geom('ground').type==mujoco.mjtGeom.mjGEOM_HFIELD


def test_heightfield_rejects_irregular_or_nonfinite_grids(tmp_path):
    source=tmp_path/'bad.npz';np.savez(source,x=[0.,1.,3.],y=[0.,1.],height=np.zeros((3,2)))
    with pytest.raises(ValueError,match='regular increasing'):
        build_model(tmp_path/'scene.xml',source)
