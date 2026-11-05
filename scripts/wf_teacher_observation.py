"""Reconstruct training-only critic channels for diagnostic MuJoCo rollouts."""
import numpy as np


def mujoco_base_velocity_b(model,data,base_id):
    """Match Isaac root_com_lin_vel_b, including the base inertial offset."""
    rotation=data.xmat[base_id].reshape(3,3)
    return rotation.T@data.qvel[:3]+np.cross(data.qvel[3:6],model.body_ipos[base_id])


def latest_policy_columns():
    columns=[]
    for start,width in [(0,3),(9,3),(18,20),(78,24),(150,23),(219,3),(228,7),(249,1),(252,7)]:
        columns.extend(range(start+2*width,start+3*width))
    return columns


def teacher_observation(policy_observation,base_velocity_b,joint_torques,wheel_force_w):
    policy=np.asarray(policy_observation)
    if policy.shape!=(273,) or np.shape(base_velocity_b)!=(3,) or np.shape(joint_torques)!=(24,) or np.shape(wheel_force_w)!=(4,3):
        raise ValueError('Teacher diagnostic requires 273 policy + 122 critic channels')
    contacts=np.clip(np.linalg.norm(wheel_force_w,axis=-1),0.,500.)*.01
    return np.r_[policy,policy[latest_policy_columns()],2*np.asarray(base_velocity_b),.01*np.asarray(joint_torques),contacts].astype(np.float32)


def mujoco_wheel_forces(model,data,wheel_body_ids):
    import mujoco
    result=np.zeros((4,3));lookup={int(body):i for i,body in enumerate(wheel_body_ids)}
    for ci,contact in enumerate(data.contact):
        body1=int(model.geom_bodyid[contact.geom1]);body2=int(model.geom_bodyid[contact.geom2])
        if body1 not in lookup and body2 not in lookup:continue
        force=np.zeros(6);mujoco.mj_contactForce(model,data,ci,force)
        # mjContact.frame stores world-frame axes as rows; force acts 1 -> 2.
        # https://mujoco.readthedocs.io/en/stable/programming/simulation.html
        world=contact.frame.reshape(3,3).T@force[:3]
        if body1 in lookup:result[lookup[body1]]-=world
        if body2 in lookup:result[lookup[body2]]+=world
    return result
