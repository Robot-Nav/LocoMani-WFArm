"""Batched URDF arm FK used to request reachable poses from the folded home.

This module has no Isaac Sim imports. The training target and deployment
workspace therefore use the same physical chain, rather than an arbitrary box.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch


def multiply(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.linalg.cross(av, bv)), -1)


def quaternion_rotate(q, v):
    vector, v = torch.broadcast_tensors(q[..., 1:], v)
    cross = torch.linalg.cross(vector, v)
    return v + 2 * (q[..., :1] * cross + torch.linalg.cross(vector, cross))


def weighted_pose_error(target, actual):
    conjugate = torch.cat((actual[..., 3:4], -actual[..., 4:]), dim=-1)
    delta = multiply(target[..., 3:], conjugate)
    delta = torch.where(delta[..., :1] < 0, -delta, delta)
    length = delta[..., 1:].norm(dim=-1, keepdim=True)
    angular = delta[..., 1:] * (2 * torch.atan2(length, delta[..., :1].clamp_min(0)) / length.clamp_min(1e-9))
    return torch.cat((target[..., :3] - actual[..., :3], 0.2 * angular), dim=-1)


class ArmKinematics:
    def __init__(self, urdf, arm_base, tip, joints, tcp_offset):
        tree = ET.parse(Path(urdf)).getroot()
        by_child = {j.find('child').get('link'): j for j in tree.findall('joint')}
        chain = []
        while tip != arm_base:
            joint = by_child[tip]
            chain.append(joint)
            tip = joint.find('parent').get('link')
        self.chain = []
        self.joints = list(joints)
        self.offset = tuple(tcp_offset)
        limits = {}
        for joint in reversed(chain):
            origin = joint.find('origin')
            xyz = [float(v) for v in origin.get('xyz', '0 0 0').split()] if origin is not None else [0.0] * 3
            r, p, y = [float(v) / 2 for v in origin.get('rpy', '0 0 0').split()] if origin is not None else [0.0] * 3
            cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
            quat = [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ]
            name = joint.get('name')
            index = self.joints.index(name) if name in self.joints else None
            axis = [float(v) for v in joint.find('axis').get('xyz').split()] if index is not None else [0.0] * 3
            self.chain.append((xyz, quat, index, axis))
            if index is not None:
                limit = joint.find('limit')
                limits[name] = (float(limit.get('lower')), float(limit.get('upper')))
        self.limits = [limits[n] for n in self.joints]
        self.scales = [max(abs(a), abs(b)) for a, b in self.limits]

    def forward(self, angles):
        if angles.shape[-1] != len(self.joints):
            raise ValueError('Expected six arm joint angles')
        position = torch.zeros_like(angles[..., :3])
        quat = torch.zeros_like(angles[..., :4])
        quat[..., 0] = 1
        for xyz, rotation, index, axis in self.chain:
            position = position + quaternion_rotate(quat, angles.new_tensor(xyz))
            quat = multiply(quat, angles.new_tensor(rotation).expand_as(quat))
            if index is not None:
                half = angles[..., index : index + 1] / 2
                delta = torch.cat((half.cos(), half.sin() * angles.new_tensor(axis)), dim=-1)
                quat = multiply(quat, delta)
        position = position + quaternion_rotate(quat, angles.new_tensor(self.offset))
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        quat = torch.where(quat[..., :1] < 0, -quat, quat)
        return torch.cat((position, quat), dim=-1)

    def jacobian(self, angles):
        """Geometric TCP Jacobian in the arm mounting frame (training labels)."""
        return self.forward_and_jacobian(angles)[1]

    def forward_and_jacobian(self, angles):
        """Compute pose and geometric Jacobian in one pass through the chain."""
        if angles.shape[-1] != len(self.joints):
            raise ValueError('Expected six arm joint angles')
        position = torch.zeros_like(angles[..., :3])
        quat = torch.zeros_like(angles[..., :4])
        quat[..., 0] = 1
        origins = {}
        axes = {}
        for xyz, rotation, index, axis in self.chain:
            position = position + quaternion_rotate(quat, angles.new_tensor(xyz))
            quat = multiply(quat, angles.new_tensor(rotation).expand_as(quat))
            if index is not None:
                origins[index] = position
                axes[index] = quaternion_rotate(quat, angles.new_tensor(axis))
                half = angles[..., index : index + 1] / 2
                quat = multiply(quat, torch.cat((half.cos(), half.sin() * angles.new_tensor(axis)), dim=-1))
        tip = position + quaternion_rotate(quat, angles.new_tensor(self.offset))
        linear = torch.stack([torch.linalg.cross(axes[i], tip - origins[i]) for i in range(len(self.joints))], dim=-1)
        angular = torch.stack([axes[i] for i in range(len(self.joints))], dim=-1)
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        quat = torch.where(quat[..., :1] < 0, -quat, quat)
        return torch.cat((tip, quat), dim=-1), torch.cat((linear, angular), dim=-2)

    @torch.no_grad()
    def inverse(self, pose, seed, iterations=16, limits=None):
        """Batched damped IK for offline labels; returns solution and residuals."""
        q = seed.clone()
        limits = torch.as_tensor(self.limits if limits is None else limits, device=q.device, dtype=q.dtype)
        q = q.maximum(limits[:, 0]).minimum(limits[:, 1])
        identity = torch.eye(len(self.joints), device=q.device, dtype=q.dtype)
        for _ in range(iterations):
            actual, jac = self.forward_and_jacobian(q)
            conjugate = torch.cat((actual[..., 3:4], -actual[..., 4:]), dim=-1)
            delta = multiply(pose[..., 3:], conjugate)
            delta = torch.where(delta[..., :1] < 0, -delta, delta)
            length = delta[..., 1:].norm(dim=-1, keepdim=True)
            angular = delta[..., 1:] * (2 * torch.atan2(length, delta[..., :1].clamp_min(0)) / length.clamp_min(1e-9))
            error = torch.cat((pose[..., :3] - actual[..., :3], 0.2 * angular), dim=-1)
            jac = jac.clone()
            jac[..., 3:, :] *= 0.2
            jt = jac.transpose(-1, -2)
            step = torch.linalg.solve(jt @ jac + 0.0004 * identity, (jt @ error.unsqueeze(-1))).squeeze(-1)
            q = (q + step.clamp(-0.12, 0.12)).maximum(limits[:, 0]).minimum(limits[:, 1])
        actual = self.forward(q)
        position = (actual[..., :3] - pose[..., :3]).norm(dim=-1)
        orientation = 2 * torch.acos((actual[..., 3:] * pose[..., 3:]).sum(-1).abs().clamp(max=1))
        return q, position, orientation

    @torch.no_grad()
    def refine_failed(self, pose, q, position, orientation, limits=None, preserve_direction=False):
        failed = (position > 0.005) | (orientation > 0.03)
        if failed.any():
            improved, pe, oe = self.refine_bounded(
                pose[failed], q[failed], limits=limits, preserve_direction=preserve_direction
            )
            old = weighted_pose_error(pose[failed], self.forward(q[failed])).square().sum(-1)
            new = weighted_pose_error(pose[failed], self.forward(improved)).square().sum(-1)
            use = new < old
            q = q.clone()
            position = position.clone()
            orientation = orientation.clone()
            q[failed] = torch.where(use[:, None], improved, q[failed])
            position[failed] = torch.where(use, pe, position[failed])
            orientation[failed] = torch.where(use, oe, orientation[failed])
        return q, position, orientation

    @torch.no_grad()
    def refine_bounded(self, pose, seed, iterations=8, limits=None, preserve_direction=False):
        """Refine a constrained reference without increasing its pose error.

        Fixed joints are removed from the local free-variable solve. Backtracking
        compares complete FK poses; clipping one joint cannot silently turn an
        otherwise useful Jacobian step into an ascent step.
        """
        q = seed.clone()
        bounds = torch.as_tensor(self.limits if limits is None else limits, device=q.device, dtype=q.dtype)
        q = q.maximum(bounds[:, 0]).minimum(bounds[:, 1])
        identity = torch.eye(len(self.joints), device=q.device, dtype=q.dtype)
        for _ in range(iterations):
            actual, jac = self.forward_and_jacobian(q)
            error = weighted_pose_error(pose, actual)
            jac = jac.clone()
            jac[..., 3:, :] *= 0.2
            jt = jac.transpose(-1, -2)
            step = torch.linalg.solve(jt @ jac + 0.0004 * identity, (jt @ error.unsqueeze(-1))).squeeze(-1)
            lower = bounds[:, 0] - q
            upper = bounds[:, 1] - q
            fixed = torch.zeros_like(q, dtype=torch.bool)
            fixed_step = torch.zeros_like(q)
            for _ in range(3):
                newly_fixed = ((step < lower) | (step > upper)) & ~fixed
                fixed_step = torch.where(newly_fixed, step.maximum(lower).minimum(upper), fixed_step)
                fixed |= newly_fixed
                free = jac * (~fixed).unsqueeze(-2)
                remaining = error - (jac @ fixed_step.unsqueeze(-1)).squeeze(-1)
                transpose = free.transpose(-1, -2)
                step = (
                    torch.linalg.solve(
                        transpose @ free + 0.0004 * identity, (transpose @ remaining.unsqueeze(-1))
                    ).squeeze(-1)
                    + fixed_step
                )
            # This is a numerical trust region, separate from motor slew limits.
            step = step.maximum(lower).minimum(upper)
            if preserve_direction:
                step = step * (0.12 / step.abs().amax(-1, keepdim=True).clamp_min(0.12))
            else:
                step = step.clamp(-0.12, 0.12)
            fractions = q.new_tensor([1.0, 0.5, 0.25, 0.0])
            candidates = q.unsqueeze(-2) + fractions[:, None] * step.unsqueeze(-2)
            residual = weighted_pose_error(pose.unsqueeze(-2), self.forward(candidates))
            selected = residual.square().sum(-1).argmin(-1)
            q = candidates.gather(-2, selected[..., None, None].expand(*selected.shape, 1, len(self.joints))).squeeze(
                -2
            )
        actual = self.forward(q)
        position = (actual[..., :3] - pose[..., :3]).norm(dim=-1)
        orientation = 2 * torch.acos((actual[..., 3:] * pose[..., 3:]).sum(-1).abs().clamp(max=1))
        return q, position, orientation


def limited_joint_target(previous, action, scale, limits, max_delta, offset=None):
    """Apply an affine joint target, physical limits, and bounded motion per policy tick."""
    requested = action.clamp(-1, 1) * scale
    if offset is not None:
        requested = requested + offset
    requested = torch.maximum(torch.minimum(requested, limits[..., 1]), limits[..., 0])
    return previous + (requested - previous).clamp(-max_delta, max_delta)
