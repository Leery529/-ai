"""Fahrdynamik: kinematisches Einspurmodell (car) und Unicycle (foot), dt = 0.1 s."""
from __future__ import annotations

import numpy as np

from cyberpath.spec import AgentProfile

DT = 0.1


def step_dynamics(pos: np.ndarray, yaw: float, speed: float, action: np.ndarray,
                  profile: AgentProfile, dt: float = DT) -> tuple[np.ndarray, float, float, bool]:
    """Integriert einen Schritt. Liefert (pos, yaw, speed, sliding)."""
    steer, accel = float(action[0]), float(action[1])
    sliding = False
    if profile.mode == "car":
        v = speed
        if accel >= 0.0:
            a = accel * profile.max_accel
        elif v > 0.1:
            a = accel * profile.max_brake          # bremsen
        else:
            a = accel * profile.max_accel          # rueckwaerts beschleunigen
        a -= profile.max_accel * np.sign(v) * (v / profile.max_speed) ** 2  # Luftwiderstand
        a -= 0.3 * np.sign(v)                                               # Rollwiderstand
        v_new = v + a * dt
        if v > 0 and v_new < 0 and accel >= 0.0:  # Widerstand kehrt Richtung nicht um
            v_new = 0.0
        if v < 0 and v_new > 0 and accel <= 0.0:
            v_new = 0.0
        v_new = float(np.clip(v_new, -profile.max_reverse, profile.max_speed))
        v_mid = 0.5 * (v + v_new)
        kappa = np.tan(steer * profile.max_steer) / profile.wheelbase
        lat = v_mid * v_mid * abs(kappa)
        if lat > profile.lat_accel_limit:  # Untersteuern
            kappa = np.sign(kappa) * profile.lat_accel_limit / (v_mid * v_mid)
            sliding = True
        yaw_new = yaw + v_mid * kappa * dt
        yaw_avg = 0.5 * (yaw + yaw_new)
        pos_new = pos + v_mid * dt * np.array([np.cos(yaw_avg), np.sin(yaw_avg)])
    else:
        target = accel * (profile.max_speed if accel >= 0 else profile.max_reverse)
        dv = target - speed
        lim = (profile.max_accel if abs(target) >= abs(speed) else profile.max_brake) * dt
        v_new = float(speed + np.clip(dv, -lim, lim))
        yaw_new = yaw + steer * profile.max_steer * dt
        v_mid = 0.5 * (speed + v_new)
        yaw_avg = 0.5 * (yaw + yaw_new)
        pos_new = pos + v_mid * dt * np.array([np.cos(yaw_avg), np.sin(yaw_avg)])
    yaw_new = (yaw_new + np.pi) % (2 * np.pi) - np.pi
    return pos_new, float(yaw_new), v_new, sliding
