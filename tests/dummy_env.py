"""Winzige, selbststaendige Env nach dem CyberpathEnv-Vertrag (nur fuer Tests).

Kinematisches Fahrradmodell (car) bzw. Punktmasse mit Drehrate (foot) auf
offener Flaeche, Route = zufaelliger Polygonzug. Lidar = immer max range.
"Crash" = mehr als off_route_limit Meter von der Route entfernt.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from cyberpath import spec


class DummyCyberpathEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, profile="car", seed=None, max_episode_steps=300, n_waypoints=16, dt=0.1,
                 off_route_limit=None):
        self.profile = spec.PROFILES[profile]
        self.max_episode_steps = max_episode_steps
        self.n_wp = n_waypoints
        self.dt = dt
        self.off_route_limit = off_route_limit or (3.0 * self.profile.waypoint_spacing)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (spec.OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (spec.ACT_DIM,), np.float32)
        self._seed = seed

    def _route(self):
        sp = self.profile.waypoint_spacing
        pts, heading = [np.zeros(2)], 0.0
        for _ in range(self.n_wp):
            heading += self.np_random.uniform(-0.45, 0.45)
            pts.append(pts[-1] + sp * np.array([np.cos(heading), np.sin(heading)]))
        return np.array(pts[1:])

    def reset(self, *, seed=None, options=None):
        if seed is None and self._seed is not None:
            seed, self._seed = self._seed, None
        super().reset(seed=seed)
        self.wps = self._route()
        self.pos = np.zeros(2)
        self.yaw = float(self.np_random.uniform(-0.3, 0.3))
        self.v = 0.0
        self.idx = 0
        self.t = 0
        self.prev_act = np.zeros(2)
        return self._obs(), self._info(False, False)

    def _remaining(self):
        rest = np.sum(np.linalg.norm(np.diff(self.wps[self.idx:], axis=0), axis=1)) if self.idx < self.n_wp - 1 else 0.0
        return float(np.linalg.norm(self.wps[self.idx] - self.pos) + rest)

    def _obs(self):
        p = self.profile
        return spec.build_observation(self.pos, self.yaw, self.v, self.wps[self.idx:], self._remaining(),
                                      np.full(spec.N_LIDAR, p.lidar_range), self.prev_act, p)

    def _info(self, success, crashed):
        return {"success": bool(success), "crashed": bool(crashed),
                "progress": self.idx / (self.n_wp - 1), "speed": float(self.v)}

    def step(self, action):
        p = self.profile
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1, 1)
        steer, acc = a
        if p.mode == "foot":  # zu Fuss: accel = Ziel-Lauftempo
            target = acc * (p.max_speed if acc >= 0 else p.max_reverse)
            self.v += float(np.clip(target - self.v, -p.max_brake * self.dt, p.max_accel * self.dt))
        elif acc >= 0:
            self.v += acc * p.max_accel * self.dt
        else:
            self.v += acc * p.max_brake * self.dt
        self.v = float(np.clip(self.v, -p.max_reverse, p.max_speed))
        if p.mode == "car":
            yaw_rate = self.v / p.wheelbase * np.tan(steer * p.max_steer)
            # Rutschen: Querbeschleunigung begrenzen
            if abs(self.v * yaw_rate) > p.lat_accel_limit:
                yaw_rate = np.sign(yaw_rate) * p.lat_accel_limit / max(abs(self.v), 1e-3)
        else:
            yaw_rate = steer * p.max_steer
        self.yaw += yaw_rate * self.dt
        self.pos = self.pos + self.v * self.dt * np.array([np.cos(self.yaw), np.sin(self.yaw)])
        self.prev_act = a
        self.t += 1

        old_idx = self.idx
        reach = 0.6 * p.waypoint_spacing
        while self.idx < self.n_wp - 1:
            ego = spec.world_to_ego(self.wps[self.idx], self.pos, self.yaw)[0]
            if np.hypot(*ego) < reach or (ego[0] < 0 and np.hypot(*ego) < 2 * p.waypoint_spacing):
                self.idx += 1
            else:
                break
        success = self.idx == self.n_wp - 1 and np.linalg.norm(self.wps[-1] - self.pos) < reach
        # Abstand zur Route (naechster Wegpunkt-Abstand als grobe Naeherung)
        off = np.min(np.linalg.norm(self.wps - self.pos, axis=1))
        crashed = bool(off > self.off_route_limit and not success)
        reward = (self.idx - old_idx) * 1.0 + 0.01 * self.v / p.max_speed - 0.01
        if success:
            reward += 10.0
        if crashed:
            reward -= 10.0
        terminated = bool(success or crashed)
        truncated = bool(self.t >= self.max_episode_steps and not terminated)
        return self._obs(), float(reward), terminated, truncated, self._info(success, crashed)


def make_dummy_env(profile="car", seed=None, max_episode_steps=300):
    return DummyCyberpathEnv(profile=profile, seed=seed, max_episode_steps=max_episode_steps)
