"""V2 sensor and command interface. The policy has no robot model or pose solver."""

import torch
from torch import nn

from wqac.sim import torch_geometry as g

# Order defines the raw SI input accepted by the exported frame encoder.
FIELDS = {
    'command': 3,
    'commanded': 1,
    'position_only': 1,
    'desired_travel': 3,
    'tcp_command': 6,
    'target_twist': 6,
    'final_command': 6,
    'gravity': 3,
    'gyro': 3,
    'gyro_z_integral': 1,
    'position_offset': 18,
    'joint_delta': 22,
    'joint_velocity': 22,
    'previous_action': 22,
    'time': 1,
}
FRAME = sum(FIELDS.values())


def latest(name):
    offset = 0
    for key, width in FIELDS.items():
        if key == name:
            return slice(offset - FRAME, offset + width - FRAME or None)
        offset += width
    raise KeyError(name)


class FrameEncoder(nn.Module):
    """Only per-channel input scaling and history. No target-to-motor weights."""

    def __init__(self, seconds):
        super().__init__()
        pose = [8.0] * 3 + [4.0] * 3
        scale = (
            [25.0, 40.0, 15.0]
            + [1.0, 1.0]
            + [5.0, 10.0, 3.0]
            + pose
            + [6.0] * 3
            + [3.0] * 3
            + pose
            + [1.0] * 3
            + [0.5] * 3
            + [3.0]
            + [2.0] * 18
            + [2.0] * 12
            + [0.25] * 4
            + [1.0] * 6
            + [0.1] * 22
            + [1.0] * 22
            + [1.0 / seconds]
        )
        self.register_buffer('scale', torch.tensor(scale))

    def forward(self, history, frame):
        return torch.cat((history[:, 1:], (frame * self.scale)[:, None]), dim=1)


def actor_frame(
    velocity,
    commanded,
    position_only,
    travel,
    tcp_command,
    twist,
    final_command,
    gravity,
    gyro,
    gyro_z_integral,
    position_offset,
    joint_delta,
    joint_velocity,
    previous_action,
    seconds,
):
    """Build one raw frame from the command stream, IMU, encoders and last action."""
    return torch.cat(
        (
            velocity,
            commanded[:, None].float(),
            position_only[:, None].float(),
            travel,
            tcp_command,
            twist,
            final_command,
            gravity,
            gyro,
            gyro_z_integral,
            position_offset,
            joint_delta,
            joint_velocity,
            previous_action,
            seconds[:, None],
        ),
        -1,
    )


def error(target, pose):
    return torch.cat((target[:, :3] - pose[:, :3], g.rotation_error(target[:, 3:], pose[:, 3:])), dim=-1)


def ground_truth(state, anchor, rotation):
    xyz = g.inverse_rotate(rotation, state['tcp_pos'] - anchor)
    return torch.cat((xyz, g.multiply(g.conjugate(rotation), state['tcp_quat'])), dim=-1)


def privileged(env, state, target):
    """Simulator inputs for the PPO teacher and the two training critics."""
    truth = ground_truth(state, env.anchor, env.anchor_q)
    return torch.cat(
        (
            error(target, truth) * env.pose_scale,
            env.twist * env.twist_scale,
            state['lin_vel_b'] * 3.0,
            state['force'] / 100.0,
            state['slip'][:, None].sqrt(),
            state['torque'][:, :22] / 40.0,
            (env.travel - env.ref['travel']) * env.travel_scale,
            env.drives.lag,
            env.drives.bias * 50.0,
            env.dynamic_params,
            env.force / 40.0,
            env.encoder_gain - 1.0,
        ),
        dim=-1,
    )
