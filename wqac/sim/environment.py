"""MuJoCo physics adapter using exactly the same task/rewards as Isaac Lab."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch

from .build_model import build_model
from .tensors import TensorBatch


class BatchEnvironment(TensorBatch):
    def __init__(self, num_envs, config, directory, device='cpu', configure_scene=None, *, robot_spec):
        self.device = torch.device(device)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.robot_spec = robot = robot_spec
        scene_path = build_model(directory / 'scene.xml', robot_spec=robot)
        if configure_scene is not None:
            configure_scene(scene_path)
        self.model = model = mujoco.MjModel.from_xml_path(str(scene_path))
        model.opt.timestep = config.physics_dt
        self.substeps = round(config.policy_dt / config.physics_dt)
        self.physics_observer = None
        self.datas = [mujoco.MjData(model) for _ in range(num_envs)]
        joints = np.array([model.joint(n).id for n in robot.ALL_JOINTS])
        self.qadr, self.vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.actuators = np.array([model.actuator(n).id for n in robot.ALL_JOINTS])
        self.leg_stiffness = self.tensor(model.actuator_gainprm[self.actuators[:12], 0])
        self.arm_stiffness = self.tensor(model.actuator_gainprm[self.actuators[16:22], 0])
        self.leg_effort_limits = self.tensor(model.actuator_forcerange[self.actuators[:12], 1])
        urdf = ET.parse(robot.URDF_PATH).getroot()
        self.leg_speed_limits = self.tensor(
            [float(urdf.find(f"joint[@name='{n}']/limit").get('velocity')) for n in robot.LEG_JOINTS]
        )
        self.mount = model.body(robot.ARM_BASE_BODY).id
        self.base = model.body(robot.BASE_BODY).id
        self.tcp = model.site('tcp').id
        self.wheels = [model.body(n).id for n in robot.WHEEL_BODIES]
        self.tires = [model.geom(f'{n}_collision_0').id for n in robot.WHEEL_BODIES]
        self.arm_bodies = {i for i in range(model.nbody) if model.body(i).name.startswith('piper_')}
        self.ground = model.geom('ground').id
        self.default_q = np.array([robot.DEFAULT_JOINT_POS[n] for n in robot.ALL_JOINTS])
        if getattr(config, 'arm_home', 'zero') == 'zero':
            self.default_q[16:22] = 0
        self.default_q[22:] = [0.02, -0.02]
        self.forces = np.zeros((num_envs, 4))
        self.slips, self.collisions = np.zeros(num_envs), np.zeros(num_envs)
        self.initialize_task(
            num_envs,
            config,
            device,
            self.tensor(model.jnt_range[joints]),
            self.tensor(self.default_q),
            self.tensor([model.body_mass.sum() * 9.81] * num_envs),
            robot.WHEEL_FORWARD_SIGNS,
            robot.WHEEL_RADIUS,
            robot.DEFAULT_TCP_QUAT,
        )

    def _reset_physics(self, ids):
        for i in ids.cpu().tolist():
            d = self.datas[i]
            mujoco.mj_resetData(self.model, d)
            d.qpos[self.qadr] = self.default_q
            d.qvel[:] = 0
            d.ctrl[self.actuators] = self.default_q
            mujoco.mj_forward(self.model, d)
            self.forces[i] = 0
            self.slips[i] = self.collisions[i] = 0

    def _read_state(self):
        rows = []
        for i, d in enumerate(self.datas):
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, d.qpos[3:7])
            rotation = rotation.reshape(3, 3)
            tcp_quat = np.empty(4)
            mujoco.mju_mat2Quat(tcp_quat, d.site_xmat[self.tcp])
            heights = []
            for geom in self.tires:
                axis_z = d.geom_xmat[geom].reshape(3, 3)[2, 2]
                radius, halfwidth = self.model.geom_size[geom, :2]
                extent = radius * np.sqrt(max(0.0, 1 - axis_z**2)) + halfwidth * abs(axis_z)
                heights.append(extent - (d.geom_xpos[geom, 2] - d.qpos[2]))
            rows.append(
                dict(
                    q=d.qpos[self.qadr],
                    dq=d.qvel[self.vadr],
                    root_pos=d.qpos[:3].copy(),
                    root_quat=d.qpos[3:7].copy(),
                    lin_vel_b=rotation.T @ d.qvel[:3],
                    ang_vel_b=d.qvel[3:6].copy(),
                    tcp_pos=d.site_xpos[self.tcp].copy(),
                    tcp_quat=tcp_quat,
                    mount_pos=d.xpos[self.mount].copy(),
                    mount_quat=d.xquat[self.mount].copy(),
                    wheel_center=d.geom_xpos[self.tires].copy(),
                    center_of_mass=d.subtree_com[self.base].copy(),
                    kinematic_height=np.median(heights),
                    force=self.forces[i].copy(),
                    slip=self.slips[i],
                    arm_collision=self.collisions[i],
                    torque=d.qfrc_actuator[self.vadr],
                )
            )
        return {key: self.tensor(np.stack([row[key] for row in rows])) for key in rows[0]}

    def _contacts(self, d):
        forces, slips, collision = np.zeros(4), [], 0.0
        for i in range(d.ncon):
            contact = d.contact[i]
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, d, i, wrench)
            geoms = [int(contact.geom1), int(contact.geom2)]
            bodies = [int(self.model.geom_bodyid[g]) for g in geoms]
            if self.ground in geoms:
                body = bodies[1] if geoms[0] == self.ground else bodies[0]
                if body in self.wheels:
                    forces[self.wheels.index(body)] += abs((contact.frame.reshape(3, 3).T @ wrench[:3])[2])
                    jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
                    mujoco.mj_jac(self.model, d, jp, jr, contact.pos, body)
                    slips.append(np.sum((jp @ d.qvel)[:2] ** 2))
            if self.arm_bodies.intersection(bodies):
                collision = max(collision, abs(wrench[0]))
        return forces, np.mean(slips) if slips else 0.0, collision

    def _advance(self, actions):
        targets = self.defaults.expand(self.num_envs, -1).clone()
        targets[:, :12] = (self.defaults[:12] + self.cfg.leg_scale * actions[:, :12]).clamp(
            self.limits[:12, 0], self.limits[:12, 1]
        )
        targets[:, 12:16] = self.cfg.wheel_scale * self.signs * actions[:, 12:16]
        targets[:, 16:22] = self.arm_target
        targets[:, 22] = self.gripper_target / 2
        targets[:, 23] = -self.gripper_target / 2
        targets = targets.cpu().numpy()
        for i, d in enumerate(self.datas):
            d.ctrl[self.actuators] = targets[i]
            self.forces[i] = 0
            self.slips[i] = self.collisions[i] = 0
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, d)
                if self.physics_observer is not None:
                    self.physics_observer(d)
                force, slip, collision = self._contacts(d)
                self.forces[i] += force / self.substeps
                self.slips[i] += slip / self.substeps
                self.collisions[i] = max(self.collisions[i], collision)
            mujoco.mj_forward(self.model, d)

    def close(self):
        pass
