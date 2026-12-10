"""Gymnasium-Umgebung: Routenfahrt durch eine prozedurale Stadt."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cyberpath.spec import ACT_DIM, N_WAYPOINTS, OBS_DIM, PROFILES, AgentProfile, build_observation
from cyberpath.sim.dynamics import DT, step_dynamics
from cyberpath.sim.world import World

_DEFAULT_ROUTE = {"car": (400.0, 2000.0), "foot": (80.0, 400.0)}


class CyberpathEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / DT)}

    def __init__(self, profile: str | AgentProfile = "car", seed: int | None = None,
                 max_episode_steps: int = 1500, min_route_m: float | None = None,
                 max_route_m: float | None = None, render_mode: str | None = None,
                 new_world_every: int = 20, world_kwargs: dict | None = None):
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        lo, hi = _DEFAULT_ROUTE[self.profile.mode]
        self.min_route_m = lo if min_route_m is None else float(min_route_m)
        self.max_route_m = hi if max_route_m is None else float(max_route_m)
        self.max_episode_steps = int(max_episode_steps)
        self.render_mode = render_mode
        self.new_world_every = int(new_world_every)
        self.world_kwargs = world_kwargs or {}
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.reach_radius = max(2.0, 0.6 * self.profile.waypoint_spacing)
        self.world: World | None = None
        self._resets_on_world = 0
        self._init_seed = seed
        self._seeded = False

    # ---------------------------------------------------------------- helpers
    def _footprint_ok(self) -> bool:
        p = self.profile
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        hl, hw = 0.5 * p.length, 0.5 * p.width
        loc = np.array([[hl, hw], [hl, -hw], [-hl, hw], [-hl, -hw]])
        pts = self.pos + np.stack([c * loc[:, 0] - s * loc[:, 1], s * loc[:, 0] + c * loc[:, 1]], 1)
        return bool(np.all(self.world.is_on_road(pts)))

    def _route_progress(self) -> float:
        """Bogenlaenge der Projektion von pos auf das Routensegment vor wp_index."""
        i = max(1, min(self.wp_index, len(self.waypoints) - 1))
        a, b = self.waypoints[i - 1], self.waypoints[i]
        ab = b - a
        L = float(np.hypot(*ab))
        t = float(np.clip((self.pos - a) @ ab / max(L * L, 1e-9), 0.0, 1.0))
        return float(self._cum[i - 1] + t * L)

    def _advance_waypoints(self):
        n = len(self.waypoints)
        while self.wp_index < n - 1:
            w = self.waypoints[self.wp_index]
            d = self.pos - w
            passed = d @ (self.waypoints[self.wp_index + 1] - w) > 0.0
            if d @ d < self.reach_radius ** 2 or passed:
                self.wp_index += 1
            else:
                break

    def _lidar(self) -> np.ndarray:
        return self.world.lidar(self.pos, self.yaw, self.profile.lidar_range)

    def _obs(self) -> np.ndarray:
        wps = self.waypoints[self.wp_index:self.wp_index + N_WAYPOINTS]
        return build_observation(self.pos, self.yaw, self.speed, wps,
                                 self.route_length - self._progress_m, self._lidar(),
                                 self.prev_action, self.profile)

    def _info(self) -> dict:
        return {"success": self._success, "crashed": self._crashed,
                "progress": self._progress_m / max(self.route_length, 1e-9),
                "speed": float(self.speed), "pos": self.pos.copy(), "yaw": float(self.yaw),
                "route_length": float(self.route_length), "wp_index": int(self.wp_index)}

    # -------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is None and not self._seeded:
            seed = self._init_seed
        super().reset(seed=seed)
        if seed is not None:
            self._seeded = True
        options = options or {}
        if (self.world is None or options.get("new_world") or seed is not None
                or self._resets_on_world >= self.new_world_every):
            self.world = World(seed=int(self.np_random.integers(2**31)), **self.world_kwargs)
            self._resets_on_world = 0
        self._resets_on_world += 1

        w = self.world
        n = len(w.nodes)
        for _ in range(200):
            start = int(self.np_random.integers(n))
            dist = w.dijkstra(start)
            cand = np.flatnonzero((dist >= self.min_route_m) & (dist <= self.max_route_m))
            if len(cand):
                goal = int(self.np_random.choice(cand))
                break
        else:  # Fallback: entferntester Knoten
            goal = int(np.argmax(np.where(np.isfinite(dist), dist, -1)))
        self.route = w.plan_route(start, goal)
        self.waypoints = w.route_waypoints(self.route, self.profile.waypoint_spacing)
        seg = np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1)
        self._cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.route_length = float(self._cum[-1])

        self.pos = self.waypoints[0].copy()
        d = self.waypoints[1] - self.waypoints[0]
        self.yaw = float(np.arctan2(d[1], d[0]))
        self.speed = 0.0
        self.wp_index = 1
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        self.steps = 0
        self._progress_m = 0.0
        self._success = False
        self._crashed = False
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        self.pos, self.yaw, self.speed, sliding = step_dynamics(
            self.pos, self.yaw, self.speed, a, self.profile)
        self.steps += 1
        self._advance_waypoints()

        new_prog = max(self._progress_m, self._route_progress())
        reward = 0.1 * (new_prog - self._progress_m)            # Fortschritt (m)
        self._progress_m = new_prog
        reward -= 0.01                                        # Zeitstrafe
        reward -= 0.05 * float(abs(a[0] - self.prev_action[0]))  # Lenk-Ruck

        terminated = False
        if not self._footprint_ok():
            self._crashed = True
            terminated = True
            reward -= 10.0
        elif (self.wp_index >= len(self.waypoints) - 1
              and np.hypot(*(self.pos - self.waypoints[-1])) < self.reach_radius):
            self._success = True
            self._progress_m = self.route_length
            terminated = True
            reward += 20.0
        truncated = (not terminated) and self.steps >= self.max_episode_steps
        self.prev_action = a
        return self._obs(), float(reward), terminated, truncated, self._info()

    # --------------------------------------------------------------- render
    def render(self, size: int = 512):
        """Einfache Draufsicht (RGB, size x size) zentriert auf den Agenten, 1 px ~ 0.5 m * Skala."""
        if self.render_mode != "rgb_array" and self.render_mode is not None:
            return None
        view = 4.0 * self.profile.lidar_range  # m Seitenlaenge
        r = (np.arange(size) / size - 0.5) * view
        px, py = np.meshgrid(self.pos[0] + r, self.pos[1] - r, indexing="xy")
        road = self.world.is_on_road(np.stack([px, py], -1))
        img = np.full((size, size, 3), 20, dtype=np.uint8)
        img[road] = (70, 70, 90)

        def to_px(p):
            q = (np.asarray(p) - self.pos) / view * size + size / 2
            return np.stack([q[..., 0], size - q[..., 1]], -1).astype(int)

        for q in to_px(self.waypoints):
            x, y = q
            if 1 <= x < size - 1 and 1 <= y < size - 1:
                img[y - 1:y + 2, x - 1:x + 2] = (240, 220, 0)
        c = size // 2
        img[c - 3:c + 4, c - 3:c + 4] = (255, 0, 120)
        h = to_px(self.pos + 8 * np.array([np.cos(self.yaw), np.sin(self.yaw)]))
        img[np.clip(h[1], 0, size - 1), np.clip(h[0], 0, size - 1)] = (0, 255, 255)
        return img
