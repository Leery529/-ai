"""Controllers: map spec actions [steer, accel] onto game input.

VirtualGamepad uses ``vgamepad`` (ViGEmBus, Windows only), imported lazily so
this module imports on Linux.
"""
from __future__ import annotations

import numpy as np


class Controller:
    def apply(self, action) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def release(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError


def _clip_action(action) -> np.ndarray:
    a = np.asarray(action, dtype=np.float64).reshape(2)
    return np.clip(np.nan_to_num(a), -1.0, 1.0)


class NullController(Controller):
    def apply(self, action) -> None:
        _clip_action(action)

    def release(self) -> None:
        pass


class RecordingController(Controller):
    """Stores actions (for tests / fake game). ``current`` is the active action."""

    def __init__(self):
        self.actions = []
        self.current = np.zeros(2)
        self.released = 0

    def apply(self, action) -> None:
        a = _clip_action(action)
        self.actions.append(a.copy())
        self.current = a

    def release(self) -> None:
        self.released += 1
        self.current = np.zeros(2)


class VirtualGamepad(Controller):
    """Xbox 360 pad via ViGEm.

    car:  left stick X = -steer (spec +steer = left, stick +x = right),
          right trigger = throttle (accel > 0), left trigger = brake/reverse (accel < 0).
    foot: right stick X = turn (= -steer), left stick Y = forward speed (accel),
          sprint = left-stick press (L3) while accel > 0.8.
    """

    def __init__(self, mode: str = "car", deadzone: float = 0.02):
        try:
            import vgamepad as vg  # lazy, Windows only
        except Exception as e:  # pragma: no cover
            raise RuntimeError("vgamepad not available: install ViGEmBus + `pip install vgamepad` (Windows)") from e
        self._vg = vg
        self.pad = vg.VX360Gamepad()
        self.mode = mode
        self.deadzone = deadzone
        self._sprint = False

    def apply(self, action) -> None:  # pragma: no cover - needs Windows
        steer, accel = _clip_action(action)
        if abs(steer) < self.deadzone:
            steer = 0.0
        if abs(accel) < self.deadzone:
            accel = 0.0
        p = self.pad
        if self.mode == "car":
            p.left_joystick_float(x_value_float=float(-steer), y_value_float=0.0)
            p.right_trigger_float(value_float=float(max(accel, 0.0)))
            p.left_trigger_float(value_float=float(max(-accel, 0.0)))
        else:
            p.right_joystick_float(x_value_float=float(-steer), y_value_float=0.0)
            p.left_joystick_float(x_value_float=0.0, y_value_float=float(accel))
            btn = self._vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB
            want = accel > 0.8
            if want and not self._sprint:
                p.press_button(button=btn)
            elif not want and self._sprint:
                p.release_button(button=btn)
            self._sprint = want
        p.update()

    def release(self) -> None:  # pragma: no cover - needs Windows
        try:
            self.pad.reset()
            self.pad.update()
        finally:
            self._sprint = False
