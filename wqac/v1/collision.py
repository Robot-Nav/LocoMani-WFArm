"""Collision oracle for the WFArm planner and joint-command guard.

Set WFARM_COLLISION_THREADS=1 for serial checks. By default at most eight
CPU workers share the read-only MuJoCo model.
"""

import os
import tempfile
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch

from wqac.sim import torch_geometry as geometry
from wqac.sim.build_model import build_model


class CollisionGuard:
    """Check URDF collision shapes in an independent, kinematic scene.

    Both physics backends share the guard. Wheel spin has no effect on the
    cylinder geometry. Other moving joints and the floor retain the URDF
    placement and the physical scene's adjacent-link exclusions.
    """

    def __init__(self, env, clearance_m):
        with tempfile.TemporaryDirectory(prefix='wfarm-collision-') as directory:
            path = build_model(Path(directory) / 'robot.xml', robot_spec=env.robot_spec)
            self.model = mujoco.MjModel.from_xml_path(str(path))
        model = self.model
        self.clearance_m = clearance_m
        self.work = mujoco.MjData(model)
        self.addresses = np.array([model.jnt_qposadr[model.joint(name).id] for name in env.robot_spec.ALL_JOINTS])
        self._qpos = np.r_[2:7, self.addresses]
        self.defaults = env.defaults
        self.lower, self.upper = env.limits.unbind(-1)
        collision = model.geom_contype != 0
        arm_body = np.asarray([model.body(i).name.startswith('piper_') for i in range(model.nbody)])
        arm = collision & arm_body[model.geom_bodyid]
        other = collision & ~arm
        self.arm_geom = arm
        self.distance_limits = np.where(arm[:, None] & arm[None, :], min(0.003, clearance_m), clearance_m)
        model.geom_contype[arm] = 1
        model.geom_conaffinity[arm] = 3
        model.geom_contype[other] = 2
        model.geom_conaffinity[other] = 1
        model.geom_margin[collision] = clearance_m
        model.geom_gap[collision] = 0.0
        try:
            cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = os.cpu_count() or 1
        self._threads = min(cpus, int(os.environ.get('WFARM_COLLISION_THREADS', '8')))
        if self._threads < 1:
            raise ValueError('WFARM_COLLISION_THREADS must be a positive integer')
        self._pool = None
        self._local = threading.local()

    def configurations(self, posture, joints):
        roll, pitch, height = posture.unbind(-1)
        root = geometry.from_euler(roll, pitch, torch.zeros_like(roll))
        return torch.cat((height[..., None], root, joints), dim=-1)

    @staticmethod
    def _zero_wheels(configurations):
        # Wheels are rotationally symmetric. Use the encoder-independent
        # transform to avoid wrapping large accumulated wheel rotations.
        configurations[..., 5 + 12 : 5 + 16] = 0.0

    def _within_margin(self, work, configuration):
        work.qpos[self._qpos] = configuration
        mujoco.mj_fwdPosition(self.model, work)
        # Most broad-phase candidates lie outside the pair-specific margin.
        # Filter in NumPy before constructing any Python contact objects.
        contacts = work.contact
        return contacts.dist <= self.distance_limits[contacts.geom1, contacts.geom2]

    def contacts(self, configuration):
        row = np.copy(configuration)
        self._zero_wheels(row)
        within = self._within_margin(self.work, row)
        return [self.work.contact[i] for i in np.flatnonzero(within)]

    def _check_chunk(self, trajectories):
        # mj_fwdPosition releases the GIL. Its mutable data and contact
        # buffers must stay private to each thread, including across sweeps.
        if not hasattr(self._local, 'work'):
            self._local.work = mujoco.MjData(self.model)
        work = self._local.work
        return [any(self._within_margin(work, row).any() for row in path) for path in trajectories]

    def sweep(self, posture, joints):
        """Return which of the batched joint trajectories enter the margin."""
        array = self.configurations(posture, joints).detach().cpu().numpy()
        blocked = ~np.isfinite(array).all(axis=(1, 2))
        valid = np.flatnonzero(~blocked)
        if self._threads > 1 and len(valid) >= 4:
            # Extra chunks balance early exits on paths that hit a margin.
            paths = array[valid]
            self._zero_wheels(paths)
            chunks = np.array_split(paths, min(len(valid), 2 * self._threads))
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self._threads, thread_name_prefix='wfarm-collision')
                weakref.finalize(self, self._pool.shutdown, wait=False)
            blocked[valid] = np.concatenate(list(self._pool.map(self._check_chunk, chunks)))
        else:
            for i in valid:
                blocked[i] = any(self.contacts(row) for row in array[i])
        return torch.as_tensor(blocked, dtype=torch.bool, device=joints.device)

    def planned_paths(self, start, end, support):
        span = torch.linspace(0.0, 1.0, 65, device=end.device)
        samples = start[:, None].lerp(end[:, None], span[None, :, None])
        return self.posture_path(samples, support)

    def posture_path(self, samples, support, foot_xy=None):
        poses = samples[..., :3]
        joints, _, _ = support.solve(poses.flatten(0, 1), foot_xy)
        leg = joints.reshape(*poses.shape[:2], 12)
        passive = self.defaults.expand(*poses.shape[:2], -1)
        joints = torch.cat((leg, passive[..., 12:16], samples[..., 3:], passive[..., 22:]), dim=-1)
        return self.sweep(poses, joints)

    def commands(self, measured_pose, measured, velocity, planned_pose, target):
        """Check the commanded sweep and the short motion during braking."""
        alpha = target.new_tensor([0.0, 0.33, 0.67, 1.0])[None, :, None]
        poses = measured_pose[:, None].lerp(planned_pose[:, None], alpha)
        joints = measured[:, None].lerp(target[:, None], alpha)
        braking = measured[:, None] + (target.new_tensor([0.08, 0.16])[None, :, None] * velocity[:, None]).clamp(
            -0.24, 0.24
        )
        poses = torch.cat((poses, measured_pose[:, None].expand(-1, 2, -1)), dim=1)
        joints = torch.cat((joints, braking.clamp(self.lower, self.upper)), dim=1)
        return self.sweep(poses, joints)
