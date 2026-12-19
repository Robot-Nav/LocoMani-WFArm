"""Isaac Lab / PhysX GPU scene with tensor-only WQAC rollout data.

Import after AppLauncher. The existing articulation supplies the same URDF,
motor gains, joint order, self-contact filtering and camera payload.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

from . import torch_geometry as g
from .robot.articulation import w2_arm_articulation
from .robot.scene_cfg import WheelArmSceneCfg
from .tensors import TensorBatch


class IsaacBatchEnvironment(TensorBatch):
    def __init__(self, num_envs, config, directory, device='cuda:0', configure_scene=None, *, robot_spec):
        if not str(device).startswith('cuda') or not torch.cuda.is_available():
            raise RuntimeError('The Isaac WQAC backend requires a working CUDA GPU')
        self.device = torch.device(device)
        self.robot_spec = robot_spec
        asset = self.robot_spec
        self.physics_observer = None
        self.substeps = round(config.policy_dt / config.physics_dt)
        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=config.physics_dt, device=str(device), render_interval=self.substeps)
        )
        scene_cfg = WheelArmSceneCfg(
            num_envs=num_envs,
            env_spacing=5.0,
            replicate_physics=True,
            robot=w2_arm_articulation(asset).replace(prim_path='{ENV_REGEX_NS}/Robot'),
        )
        # Keep generated assets in this new run instead of updating an old cache.
        scene_cfg.robot.spawn.usd_dir = str(Path(directory).resolve() / 'usd')
        scene_cfg.robot.spawn.usd_file_name = 'w2_arm.usd'
        if configure_scene is not None:
            configure_scene(scene_cfg)
        self.scene = InteractiveScene(scene_cfg)
        self.robot = self.scene['robot']
        self.contacts = self.scene['contact_forces']
        self.sim.reset()
        self.scene.update(config.physics_dt)
        self.joints, _ = self.robot.find_joints(asset.ALL_JOINTS, preserve_order=True)
        self.position_ids = self.joints[:12] + self.joints[16:]
        self.wheel_ids = self.joints[12:16]
        self.wheel_bodies, _ = self.robot.find_bodies(asset.WHEEL_BODIES, preserve_order=True)
        self.mount_body = self.robot.find_bodies(asset.ARM_BASE_BODY)[0][0]
        self.tcp_body = self.robot.find_bodies(asset.END_EFFECTOR_BODY)[0][0]
        self.wheel_sensors, _ = self.contacts.find_bodies(asset.WHEEL_BODIES, preserve_order=True)
        self.arm_sensors = [i for i, name in enumerate(self.contacts.body_names) if name.startswith('piper_')]
        self.tcp_offset = torch.tensor(asset.TCP_OFFSET, device=self.device)
        self.default_root = self.robot.data.default_root_state.clone()
        self.default_joint = self.robot.data.default_joint_pos.clone()
        defaults = torch.tensor([asset.DEFAULT_JOINT_POS[n] for n in asset.ALL_JOINTS], device=self.device)
        if getattr(config, 'arm_home', 'zero') == 'zero':
            defaults[16:22] = 0
        self.default_joint[:, self.joints[16:22]] = defaults[16:22]
        self.default_joint[:, self.joints[22]] = 0.02
        self.default_joint[:, self.joints[23]] = -0.02
        self._forces = torch.zeros(num_envs, 4, device=self.device)
        self._slip = torch.zeros(num_envs, device=self.device)
        self._arm_collision = torch.zeros(num_envs, device=self.device)
        self._load_wheel_geometry()
        limits = self.robot.data.joint_pos_limits[0, self.joints].clone()
        defaults[22:] = self.default_joint[0, self.joints[22:]]
        self.body_masses = self.robot.root_physx_view.get_masses().to(self.device)
        self.leg_stiffness = self.robot.data.joint_stiffness[0, self.joints[:12]].clone()
        self.arm_stiffness = self.robot.data.joint_stiffness[0, self.joints[16:22]].clone()
        self.leg_effort_limits = self.robot.data.joint_effort_limits[0, self.joints[:12]].clone()
        self.leg_speed_limits = self.robot.data.joint_vel_limits[0, self.joints[:12]].clone()
        mass = self.body_masses.sum(-1) * 9.81
        self.initialize_task(
            num_envs,
            config,
            device,
            limits,
            defaults,
            mass,
            asset.WHEEL_FORWARD_SIGNS,
            asset.WHEEL_RADIUS,
            asset.DEFAULT_TCP_QUAT,
        )
        if self.robot.data.joint_pos.device.type != 'cuda':
            raise RuntimeError('PhysX articulation tensors are not on CUDA')
        name = self.framework
        print(
            f'[{name}] GPU PhysX ready: {num_envs} environments, {self.device}, '
            f'{self.substeps} physics substeps/control tick',
            flush=True,
        )

    def _load_wheel_geometry(self):
        asset = self.robot_spec
        links = {x.get('name'): x for x in ET.parse(asset.URDF_PATH).getroot().findall('link')}
        offsets, rpy, radii, halfwidth = [], [], [], []
        for name in asset.WHEEL_BODIES:
            collision = links[name].find('collision')
            cylinder = collision.find('geometry/cylinder')
            origin = collision.find('origin')
            offsets.append([float(v) for v in origin.get('xyz', '0 0 0').split()] if origin is not None else [0.0] * 3)
            rpy.append([float(v) for v in origin.get('rpy', '0 0 0').split()] if origin is not None else [0.0] * 3)
            radii.append(float(cylinder.get('radius')))
            halfwidth.append(float(cylinder.get('length')) / 2)
        self.wheel_offsets = torch.tensor(offsets, device=self.device)
        angles = torch.tensor(rpy, device=self.device)
        self.wheel_geom_quat = g.from_euler(*angles.unbind(-1))
        self.radii = torch.tensor(radii, device=self.device)
        self.halfwidth = torch.tensor(halfwidth, device=self.device)

    def _wheel_geometry(self):
        q = self.robot.data.body_quat_w[:, self.wheel_bodies]
        pos = self.robot.data.body_pos_w[:, self.wheel_bodies] + g.rotate(q, self.wheel_offsets)
        geom_q = g.multiply(q, self.wheel_geom_quat)
        up = torch.zeros_like(pos)
        up[..., 2] = 1
        axis = g.rotate(geom_q, up)
        axis_z = axis[..., 2]
        extent = self.radii * torch.sqrt((1 - axis_z.square()).clamp_min(0)) + self.halfwidth * axis_z.abs()
        contact = pos + g.cylinder_bottom_offset(axis, self.radii, self.halfwidth)
        return pos, extent, contact

    def _read_state(self):
        data = self.robot.data
        root = data.root_pos_w - self.scene.env_origins
        quat = data.body_quat_w[:, self.tcp_body]
        tcp = data.body_pos_w[:, self.tcp_body] - self.scene.env_origins + g.rotate(quat, self.tcp_offset)
        wheels, extent, _ = self._wheel_geometry()
        height = (extent - (wheels[..., 2] - data.root_pos_w[:, 2:3])).sort(-1).values[:, 1:3].mean(-1)
        center_of_mass = (data.body_com_pos_w * self.body_masses[..., None]).sum(1) / self.body_masses.sum(-1)[:, None]
        return dict(
            q=data.joint_pos[:, self.joints],
            dq=data.joint_vel[:, self.joints],
            root_pos=root,
            root_quat=data.root_quat_w,
            lin_vel_b=data.root_lin_vel_b,
            ang_vel_b=data.root_ang_vel_b,
            tcp_pos=tcp,
            tcp_quat=quat,
            mount_pos=data.body_pos_w[:, self.mount_body] - self.scene.env_origins,
            mount_quat=data.body_quat_w[:, self.mount_body],
            kinematic_height=height,
            force=self._forces,
            slip=self._slip,
            arm_collision=self._arm_collision,
            wheel_center=wheels - self.scene.env_origins[:, None, :],
            center_of_mass=center_of_mass - self.scene.env_origins,
            torque=data.applied_torque[:, self.joints],
        )

    def _reset_physics(self, ids):
        root = self.default_root[ids].clone()
        root[:, :3] += self.scene.env_origins[ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids=ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids=ids)
        self.robot.write_joint_state_to_sim(
            self.default_joint[ids], torch.zeros_like(self.default_joint[ids]), env_ids=ids
        )
        self.scene.reset(ids)
        self._forces[ids] = 0
        self._slip[ids] = 0
        self._arm_collision[ids] = 0
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(0.0)

    def _advance(self, actions):
        position = self.default_joint.clone()
        position[:, self.joints[:12]] = (self.defaults[:12] + self.cfg.leg_scale * actions[:, :12]).clamp(
            self.limits[:12, 0], self.limits[:12, 1]
        )
        position[:, self.joints[16:22]] = self.arm_target
        position[:, self.joints[22]] = self.gripper_target / 2
        position[:, self.joints[23]] = -self.gripper_target / 2
        self.robot.set_joint_position_target(position[:, self.position_ids], joint_ids=self.position_ids)
        self.robot.set_joint_velocity_target(
            self.cfg.wheel_scale * self.signs * actions[:, 12:16], joint_ids=self.wheel_ids
        )
        self._forces.zero_()
        self._slip.zero_()
        self._arm_collision.zero_()
        for _ in range(self.substeps):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.cfg.physics_dt)
            if self.physics_observer is not None:
                self.physics_observer(self.robot.data)
            forces = self.contacts.data.net_forces_w
            self._forces += forces[:, self.wheel_sensors, 2].abs() / self.substeps
            if self.arm_sensors:
                impact = self._arm_impact(forces)
                self._arm_collision = torch.maximum(self._arm_collision, impact)
            _, _, contact_point = self._wheel_geometry()
            # Isaac's body_lin_vel_w is a COM velocity, whereas body_pos_w is
            # the link origin. Keep the lever and velocity in the COM frame.
            velocity = g.point_velocity(
                contact_point,
                self.robot.data.body_com_pos_w[:, self.wheel_bodies],
                self.robot.data.body_com_lin_vel_w[:, self.wheel_bodies],
                self.robot.data.body_com_ang_vel_w[:, self.wheel_bodies],
            )
            contact = forces[:, self.wheel_sensors, 2].abs() > 1
            slip = (velocity[..., :2].square().sum(-1) * contact).sum(-1) / contact.sum(-1).clamp_min(1)
            self._slip += slip / self.substeps

    def _arm_impact(self, forces):
        return forces[:, self.arm_sensors].norm(dim=-1).amax(-1)

    def close(self):
        self.sim.clear_all_callbacks()
        # Unsubscribe Isaac Lab's STOP callback before stopping. Otherwise its
        # interactive render-until-play loop prevents a headless run from exiting.
        self.sim.clear_instance()
        self.sim.stop()
