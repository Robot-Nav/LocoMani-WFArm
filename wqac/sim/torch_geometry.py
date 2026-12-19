"""Batched wxyz pose operations; every result stays on the input device."""

import torch


def cylinder_bottom_offset(axis, radius, halfwidth):
    """Lowest point relative to a cylinder center, given its world unit axis."""
    up = torch.zeros_like(axis)
    up[..., 2] = 1.0
    z = axis[..., 2]
    radial = (-up + z[..., None] * axis) / (1 - z.square()).clamp_min(1e-9).sqrt()[..., None]
    return radius[..., None] * radial - halfwidth[..., None] * z.sign()[..., None] * axis


def point_velocity(point, reference_position, reference_velocity, angular_velocity):
    """World point velocity; reference position and velocity share one origin."""
    return reference_velocity + torch.cross(angular_velocity, point - reference_position, dim=-1)


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def multiply(a, b):
    a, b = torch.broadcast_tensors(a, b)
    return torch.cat(
        (
            a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True),
            a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + torch.cross(a[..., 1:], b[..., 1:], dim=-1),
        ),
        -1,
    )


def rotate(q, v):
    xyz, v = torch.broadcast_tensors(q[..., 1:], v)
    uv = torch.cross(xyz, v, dim=-1)
    return v + 2 * (q[..., :1] * uv + torch.cross(xyz, uv, dim=-1))


def inverse_rotate(q, v):
    return rotate(conjugate(q), v)


def from_euler(roll, pitch, yaw):
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    return torch.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        -1,
    )


def euler(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            torch.asin((2 * (w * y - z * x)).clamp(-1, 1)),
            torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ),
        -1,
    )


def rotation_error(target, actual):
    delta = torch.nn.functional.normalize(multiply(target, conjugate(actual)), dim=-1)
    delta = torch.where(delta[..., :1] < 0, -delta, delta)
    length = delta[..., 1:].norm(dim=-1, keepdim=True)
    return delta[..., 1:] * (2 * torch.atan2(length, delta[..., :1]) / length.clamp_min(1e-12))


def rotation6(q):
    x = torch.zeros_like(q[..., 1:])
    x[..., 0] = 1
    y = torch.zeros_like(x)
    y[..., 1] = 1
    return torch.cat((rotate(q, x), rotate(q, y)), -1)


def interpolate(a, b, weight):
    dot = (a * b).sum(-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    dot = dot.abs().clamp(0, 1)
    angle = torch.acos(dot.clamp_max(1 - 1e-7))
    w = weight[..., None]
    curved = (torch.sin((1 - w) * angle) * a + torch.sin(w * angle) * b) / torch.sin(angle).clamp_min(1e-8)
    result = torch.where(dot > 0.9995, (1 - w) * a + w * b, curved)
    return torch.nn.functional.normalize(result, dim=-1)


def smooth(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def wrap(x):
    return (x + torch.pi) % (2 * torch.pi) - torch.pi
