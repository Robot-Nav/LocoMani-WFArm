"""Convert upstream TCP goals to the same V2 command, independently of training."""

import torch

from wqac.sim import torch_geometry as g


class TargetAdapter:
    """Keep the initial TCP fixed while the source frame or the target moves.

    Coordinates use metres and unit quaternions in wxyz order. The work axes
    are the initial heading axes used by Commands. All transforms come from
    the caller. No robot model, controller or sensor driver is involved.
    """

    def __init__(self, start_tcp):
        self.start = torch.tensor(start_tcp, dtype=torch.float64)

    def __call__(self, desired, *, work_from_source=None):
        """Return the TCP fields for Commands.assign or an evaluation case.

        Supply xyz for a position goal, xyz+wxyz for a pose. By default the
        target already uses work coordinates. An optional xyz+wxyz transform
        maps the target's source frame into work coordinates at capture time.
        """
        target = torch.tensor(desired, dtype=torch.float64)
        if target.shape not in ((3,), (7,)):
            raise ValueError('Expected a TCP position [x,y,z] or pose [x,y,z,qw,qx,qy,qz]')
        point, rotation = target[:3], target[3:]
        if work_from_source is not None:
            transform = torch.tensor(work_from_source, dtype=torch.float64)
            point = transform[:3] + g.rotate(transform[3:], point)
            if rotation.numel():
                rotation = g.multiply(transform[3:], rotation)

        offset = (point - self.start[:3]).tolist()
        if not rotation.numel():
            return dict(offset=offset, position_only=True)
        if self.start.numel() != 7:
            raise ValueError('Pose tracking requires the initial TCP orientation')
        return dict(offset=offset, rotation=g.rotation_error(rotation, self.start[3:]).tolist())
