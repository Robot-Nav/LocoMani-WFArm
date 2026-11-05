"""Read Linux gamepads through evdev and map them to policy task commands.

No exclusive grab, force feedback, or direct joint commands. Standard Xbox
axis/button codes include the GameSir Nova 2 Lite USB receiver.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno

import numpy as np


@dataclass
class PadState:
    left_x: float = 0.0
    left_y: float = 0.0
    right_x: float = 0.0
    right_y: float = 0.0
    dpad_x: float = 0.0
    dpad_y: float = 0.0
    left_trigger: float = 0.0
    right_trigger: float = 0.0
    enable: bool = False
    orientation: bool = False
    home: bool = False
    stop: bool = False
    reset: bool = False
    lateral: bool = False
    arm_focus: bool = False
    ready: bool = False


class GamepadDisconnected(RuntimeError):
    pass


class GamepadDevice:
    def __init__(self, path=None, deadzone=0.12):
        try:
            import evdev
        except ImportError as error:
            raise RuntimeError("Gamepad mode requires evdev: python -m pip install evdev") from error
        if not np.isfinite(deadzone) or not 0 <= deadzone < 1:
            raise ValueError("Gamepad deadzone must be in [0, 1)")
        self.evdev = evdev
        self.deadzone = deadzone
        self.device = None
        errors = []
        paths = [str(path)] if path else sorted(evdev.list_devices())
        for candidate in paths:
            device = None
            try:
                device = evdev.InputDevice(candidate)
                capabilities = device.capabilities(absinfo=False)
                axes = set(capabilities.get(evdev.ecodes.EV_ABS, []))
                buttons = set(capabilities.get(evdev.ecodes.EV_KEY, []))
                if {0, 1, 3, 4}.issubset(axes) and {304, 310}.issubset(buttons):
                    self.device = device
                    break
                device.close()
                if path:
                    errors.append(f"{candidate}: missing standard left/right sticks or A/LB buttons")
            except OSError as error:
                if device is not None:
                    device.close()
                errors.append(f"{candidate}: {error}")
        if self.device is None:
            detail = "; ".join(errors) if errors else "no accessible gamepad event device"
            raise RuntimeError(f"Gamepad unavailable ({detail}). Check /dev/input and device read permissions.")
        try:
            self.axis_info = dict(self.device.capabilities().get(evdev.ecodes.EV_ABS, []))
            self.values = {code: info.value for code, info in self.axis_info.items()}
            self.buttons = set(self.device.active_keys())
            self._sync_lost = False
        except BaseException:
            self.device.close()
            raise

    @property
    def description(self):
        info = self.device.info
        return dict(name=self.device.name, path=self.device.path, vendor=f"{info.vendor:04x}",
                    product=f"{info.product:04x}", axes=sorted(self.axis_info))

    def _resync(self):
        self.buttons = set(self.device.active_keys())
        self.values = {code: self.device.absinfo(code).value for code in self.axis_info}

    def _axis(self, code, trigger=False):
        if code not in self.axis_info:
            return 0.0
        info = self.axis_info[code]
        if info.max <= info.min:
            return 0.0
        raw = self.values.get(code, info.value)
        if trigger:
            value = float(np.clip((raw - info.min) / (info.max - info.min), 0, 1))
            return 0.0 if value < 0.05 else value
        value = float(np.clip(2 * (raw - info.min) / (info.max - info.min) - 1, -1, 1))
        if code in (16, 17):
            return value
        return 0.0 if abs(value) <= self.deadzone else np.sign(value) * (abs(value) - self.deadzone) / (1 - self.deadzone)

    def poll(self):
        e = self.evdev.ecodes
        try:
            while True:
                try:
                    events = list(self.device.read())
                except BlockingIOError:
                    break
                if not events:
                    raise GamepadDisconnected("Gamepad input stream closed")
                for event in events:
                    if event.type == e.EV_SYN and event.code == e.SYN_DROPPED:
                        self._sync_lost = True
                        continue
                    if self._sync_lost:
                        # Ignore the incomplete packet; query state at its boundary.
                        if event.type == e.EV_SYN and event.code == e.SYN_REPORT:
                            self._resync()
                            self._sync_lost = False
                        continue
                    if event.type == e.EV_ABS:
                        self.values[event.code] = event.value
                    elif event.type == e.EV_KEY:
                        if event.value:
                            self.buttons.add(event.code)
                        else:
                            self.buttons.discard(event.code)
        except OSError as error:
            if error.errno in (errno.ENODEV, errno.EIO, errno.EBADF):
                raise GamepadDisconnected(f"Gamepad disconnected: {self.device.path}") from error
            raise
        return PadState(
            left_x=self._axis(0), left_y=self._axis(1), right_x=self._axis(3), right_y=self._axis(4),
            dpad_x=self._axis(16), dpad_y=self._axis(17), left_trigger=self._axis(2, True),
            right_trigger=self._axis(5, True), enable=310 in self.buttons, orientation=311 in self.buttons,
            home=304 in self.buttons, stop=305 in self.buttons, reset=315 in self.buttons,
            lateral=307 in self.buttons,
            arm_focus=308 in self.buttons,ready=318 in self.buttons,
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.device.close()


def multiply_quaternions(a, b):
    return np.r_[a[0] * b[0] - np.dot(a[1:], b[1:]),
                 a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def relative_rpy(reference,orientation):
    delta=multiply_quaternions(np.asarray(reference)*[1,-1,-1,-1],orientation)
    w,x,y,z=delta/np.linalg.norm(delta)
    return np.array([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x),-1,1)),np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))])


class GamepadCommands:
    def __init__(self, commands):
        self.commands = commands
        self.rpy = np.zeros(3)
        self.was_reset = False
        self.was_focus=False;self.was_ready=False
        # Opening the device never inherits a previous keyboard/CLI drive command.
        with commands.lock:
            commands.value[:3] = 0

    def update(self, state, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Gamepad update dt must be positive and finite")
        fields = [state.left_x, state.left_y, state.right_x, state.right_y, state.dpad_x, state.dpad_y,
                  state.left_trigger, state.right_trigger]
        if not np.isfinite(fields).all() or max(abs(value) for value in fields) > 1:
            raise ValueError("Gamepad axes must be finite normalized values")
        with self.commands.lock:
            command = self.commands.value
            command[:3] = 0
            if state.arm_focus and not self.was_focus:
                self.commands.arm_focus=not getattr(self.commands,'arm_focus',False)
            self.was_focus=state.arm_focus
            ready_edge=state.ready and not self.was_ready;self.was_ready=state.ready
            if state.reset and not self.was_reset:
                self.commands.reset_requested = True
                command[:] = self.commands.default
                command[:3] = 0
                self.rpy[:] = 0
                self.commands.cancel_transition=True;self.commands.ready_requested=False
                if hasattr(self.commands,'arm_home'):self.commands.arm_home=self.commands.workspace is not None
            self.was_reset = state.reset
            if state.home:
                command[3:] = self.commands.default[3:]
                self.rpy[:] = 0
                self.commands.cancel_transition=True;self.commands.ready_requested=False
                if hasattr(self.commands,'arm_home'):self.commands.arm_home=self.commands.workspace is not None
                return
            if state.stop or not state.enable or state.reset:
                self.commands.cancel_transition=True
                return
            if ready_edge and getattr(self.commands,'workspace',None) is not None:
                self.commands.ready_requested=True
                return
            focus=getattr(self.commands,'arm_focus',False)
            arm_axes=[state.right_x,state.right_y,state.dpad_x,state.dpad_y]
            if focus:arm_axes += [state.left_x,state.left_y]
            if max(abs(v) for v in arm_axes)>0 and hasattr(self.commands,'arm_home'):
                self.commands.arm_home=False
                self.commands.cancel_transition=True
                self.commands.trusted_workspace_path=False
            fine=.25 if focus and state.orientation else 1.
            if not focus:
                command[0] = -state.left_y * self.commands.velocity_limits[0]
                if state.lateral:command[1]=-state.left_x*getattr(self.commands,'lateral_limit',0.)
                else:command[2] = -state.left_x * self.commands.velocity_limits[1]
            if (focus or state.orientation) and getattr(self.commands,'workspace',None) is not None:
                # Fixed arm-base axes. Quaternion increments avoid Euler-angle
                # accumulation and allow all six Cartesian inputs together.
                r,p,y=np.array([state.right_x,-state.right_y,-state.dpad_x])*(.08*dt*fine)/2.
                cr,sr,cp,sp,cy,sy=np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
                delta=np.array([cr*cp*cy+sr*sp*sy,sr*cp*cy-cr*sp*sy,cr*sp*cy+sr*cp*sy,cr*cp*sy-sr*sp*cy])
                command[6:10]=multiply_quaternions(delta,command[6:10]);command[6:10]/=np.linalg.norm(command[6:10])
            elif focus or state.orientation:
                # Resume from the accepted pose after IK rejection, rather
                # than accumulating an unreachable hidden orientation target.
                self.rpy[:]=relative_rpy(self.commands.default[6:10],command[6:10])
                self.rpy += np.array([state.right_x, -state.right_y, -state.dpad_x]) * (0.08 * dt)
                angle=.8 if getattr(self.commands,'workspace',None) is not None else .1
                self.rpy[:] = np.clip(self.rpy, -angle, angle)
                r, p, y = self.rpy / 2
                cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
                delta = np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                                  cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy])
                quat = multiply_quaternions(self.commands.default[6:10], delta)
                command[6:10] = quat / np.linalg.norm(quat)
            if focus:
                command[3]-=state.left_y*.05*dt*fine
                command[4]-=state.left_x*.05*dt*fine
            elif not state.orientation:
                command[3] -= state.right_y * 0.05 * dt
                command[4] -= state.right_x * 0.05 * dt
            command[5] -= state.dpad_y * 0.05 * dt*fine
            command[10] += (state.right_trigger - state.left_trigger) * 0.04 * dt
            lower,upper=self.commands.position_bounds
            command[3:6] = np.clip(command[3:6], lower, upper)
            command[10] = np.clip(command[10], 0, 0.08)
