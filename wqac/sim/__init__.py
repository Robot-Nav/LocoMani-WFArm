"""W2-arm physics, geometry and simulation startup. No policy imports."""

import os


def launch_isaac(backend):
    if backend == 'isaac':
        os.environ.pop('DISPLAY', None)
        os.environ.pop('WAYLAND_DISPLAY', None)
        from isaaclab.app import AppLauncher

        return AppLauncher(
            dict(headless=True, device='cuda:0', kit_args='--/renderer/multiGpu/autoEnable=false'), multi_gpu=False
        ).app
    return None
