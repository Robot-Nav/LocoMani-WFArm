"""Wheel footprint and quasi-static support geometry, batched on the GPU."""

import torch


def spans(wheel_centers_body):
    """Signed left/right wheelbases and front/rear tracks; order FL, FR, RL, RR."""
    p = wheel_centers_body
    return torch.stack(
        (p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 3, 0], p[:, 0, 1] - p[:, 1, 1], p[:, 2, 1] - p[:, 3, 1]), -1
    )


def support_margin(wheel_centers, center_of_mass, contact):
    """Signed CoM distance to the convex hull of contacting wheel projections.

    Every pair defines a hull edge iff all other contacting points are on one
    side. This handles three/four contacts and unordered or crossed wheel poses
    without sorting or assuming a convex quadrilateral. A line/point has zero
    support area and receives zero margin. This is a quasi-static flat-floor
    measure, not a dynamic ZMP estimate.
    """
    pair = torch.triu_indices(4, 4, offset=1, device=wheel_centers.device)
    start = wheel_centers[:, pair[0], :2]
    edge = wheel_centers[:, pair[1], :2] - start
    relative = wheel_centers[:, None, :, :2] - start[:, :, None, :]
    cross = edge[:, :, None, 0] * relative[..., 1] - edge[:, :, None, 1] * relative[..., 0]
    present = contact[:, None, :]
    positive = ((cross >= -1e-7) | ~present).all(-1)
    negative = ((cross <= 1e-7) | ~present).all(-1)
    length = edge.norm(dim=-1)
    valid = (positive | negative) & contact[:, pair[0]] & contact[:, pair[1]] & (length > 1e-6)
    offset = center_of_mass[:, None, :2] - start
    signed = edge[..., 0] * offset[..., 1] - edge[..., 1] * offset[..., 0]
    signed *= torch.where(positive, 1.0, -1.0)
    distances = signed / length.clamp_min(1e-6)
    margin = distances.masked_fill(~valid, float('inf')).amin(-1)
    pair_contact = contact[:, pair[0]] & contact[:, pair[1]]
    area = (cross.abs() * present * pair_contact[:, :, None]).amax(dim=(-1, -2))
    polygon = (contact.sum(-1) >= 3) & (area > 1e-7)
    return torch.where(polygon, margin, 0.0)
