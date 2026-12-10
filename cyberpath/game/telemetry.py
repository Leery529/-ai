"""Telemetry from the CET mod (mods/cyberpath_telemetry) -> spec conventions.

The mod overwrites ``telemetry.json`` (one JSON object) ~20x per second.

Coordinate assumption (REDengine / Cyberpunk 2077):
  * game x = east/right, game y = north/forward, game z = up, meters.
    This matches spec world coords directly: spec (x, y) = game (x, y).
  * yaw is derived from the horizontal *forward vector* via atan2(fwd.y, fwd.x)
    (0 = facing +x/east, CCW positive). This avoids any question about the sign
    or zero of Euler angles in GetWorldOrientation(). Facing game +y => yaw = pi/2.
  * forward speed: vehicle:GetCurrentSpeed() (m/s; assumed signed, negative when
    reversing -- UNVERIFIED in game). If absent (on foot) the mod's finite
    difference velocity is projected onto the forward vector.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from cyberpath.spec import N_LIDAR


@dataclass
class GameState:
    valid: bool
    frame: int = -1
    t: float = 0.0
    pos_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    z: float = 0.0
    yaw: float = 0.0
    forward_speed: float = 0.0
    in_vehicle: bool = False
    vehicle_record: str = ""
    mappin_xy: Optional[np.ndarray] = None
    lidar: Optional[np.ndarray] = None  # (N_LIDAR,) meters, ray 0 forward then CCW
    stale: bool = False
    raw: dict = field(default_factory=dict)


def yaw_from_forward(fwd) -> float:
    """Game forward vector (x, y, z) -> spec yaw (rad)."""
    return float(math.atan2(float(fwd[1]), float(fwd[0])))


def parse_telemetry(d: dict) -> GameState:
    """Convert one decoded telemetry dict into a GameState (spec conventions)."""
    if not isinstance(d, dict) or not d.get("valid", False):
        return GameState(valid=False, frame=int(d.get("frame", -1)) if isinstance(d, dict) else -1,
                         raw=d if isinstance(d, dict) else {})
    in_veh = bool(d.get("in_vehicle", False)) and isinstance(d.get("vehicle"), dict)
    src = d["vehicle"] if in_veh else d.get("player", {})
    pos = src.get("pos") or d.get("player", {}).get("pos")
    fwd = src.get("fwd") or d.get("player", {}).get("fwd") or [1.0, 0.0, 0.0]
    if pos is None:
        return GameState(valid=False, frame=int(d.get("frame", -1)), raw=d)
    yaw = yaw_from_forward(fwd)
    speed = src.get("speed") if in_veh else None
    if speed is None:
        vel = src.get("vel") or d.get("player", {}).get("vel") or [0.0, 0.0, 0.0]
        speed = float(vel[0]) * math.cos(yaw) + float(vel[1]) * math.sin(yaw)
    mp = d.get("mappin")
    mappin_xy = np.array([float(mp[0]), float(mp[1])]) if mp else None
    lid = d.get("lidar")
    lidar = None
    if lid is not None and len(lid) == N_LIDAR:
        lidar = np.asarray(lid, dtype=np.float64)
    return GameState(
        valid=True,
        frame=int(d.get("frame", -1)),
        t=float(d.get("t", 0.0)),
        pos_xy=np.array([float(pos[0]), float(pos[1])]),
        z=float(pos[2]) if len(pos) > 2 else 0.0,
        yaw=yaw,
        forward_speed=float(speed),
        in_vehicle=in_veh,
        vehicle_record=str((d.get("vehicle") or {}).get("record", "")) if in_veh else "",
        mappin_xy=mappin_xy,
        lidar=lidar,
        raw=d,
    )


class TelemetryReader:
    """Robust reader for the telemetry file.

    * partial/corrupt writes (the mod overwrites in place) -> last good state is kept.
    * stale detection: if the frame counter has not advanced for ``stale_after``
      seconds (measured with the injected ``clock``) the state is flagged stale.
    """

    def __init__(self, path, stale_after: float = 1.0, clock=None):
        import time
        self.path = str(path)
        self.stale_after = float(stale_after)
        self.clock = clock or time.monotonic
        self.last: Optional[GameState] = None
        self._last_frame = None
        self._last_change = None
        self.parse_errors = 0

    def _read_raw(self) -> Optional[dict]:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                txt = f.read()
        except OSError:
            return None
        txt = txt.strip()
        if not txt:
            return None
        # file may contain several lines (log-like) -> take the last complete one
        for line in reversed(txt.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except ValueError:
                self.parse_errors += 1
                return None
        return None

    def read(self) -> GameState:
        now = self.clock()
        d = self._read_raw()
        if d is not None:
            st = parse_telemetry(d)
            if st.frame != self._last_frame:
                self._last_frame = st.frame
                self._last_change = now
            self.last = st
        if self.last is None:
            return GameState(valid=False, stale=True)
        st = self.last
        st.stale = self._last_change is None or (now - self._last_change) > self.stale_after
        return st

    def wait_valid(self, timeout: float = 30.0, sleep=None, poll: float = 0.05) -> GameState:
        import time
        sleep = sleep or time.sleep
        t0 = self.clock()
        while True:
            st = self.read()
            if st.valid and not st.stale:
                return st
            if self.clock() - t0 > timeout:
                raise TimeoutError(f"no valid telemetry in {self.path} within {timeout}s")
            sleep(poll)
