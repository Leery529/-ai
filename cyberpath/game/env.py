"""Real-time gymnasium env for Cyberpunk 2077 (telemetry in, gamepad out)."""
from __future__ import annotations

import time
from typing import Callable, Optional

import gymnasium as gym
import numpy as np

from cyberpath import spec
from cyberpath.game.controls import Controller, NullController
from cyberpath.game.route import RoadGraphBuilder, RouteTracker, straight_line_route
from cyberpath.game.telemetry import GameState, TelemetryReader

# Reward (mirrors the simulator's shaping: progress along route, time penalty, goal bonus)
PROGRESS_SCALE = 0.1    # per meter of route progress (same as cyberpath.sim.env)
TIME_PENALTY = 0.01     # per step
GOAL_BONUS = 20.0       # same as cyberpath.sim.env


class CyberpunkEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        telemetry_path,
        profile="car",
        controller: Optional[Controller] = None,
        graph_path=None,
        goal=None,
        hz: float = 10.0,
        max_steps: int = 3000,
        goal_radius: Optional[float] = None,
        stale_after: float = 1.0,
        reset_timeout: float = 60.0,
        clock: Optional[Callable[[], float]] = None,
        sleep: Optional[Callable[[float], None]] = None,
    ):
        super().__init__()
        self.profile = spec.PROFILES[profile] if isinstance(profile, str) else profile
        self.controller = controller or NullController()
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep
        self.reader = TelemetryReader(telemetry_path, stale_after=stale_after, clock=self.clock)
        self.graph = RoadGraphBuilder.load(graph_path) if graph_path else None
        self.fixed_goal = None if goal is None else np.asarray(goal, dtype=np.float64).reshape(2)
        self.dt = 1.0 / float(hz)
        self.max_steps = max_steps
        self.goal_radius = goal_radius if goal_radius is not None else max(self.profile.waypoint_spacing * 0.5, 3.0)
        self.reset_timeout = reset_timeout
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(spec.OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(spec.ACT_DIM,), dtype=np.float32)
        self.tracker: Optional[RouteTracker] = None
        self.goal = None
        self.prev_action = np.zeros(spec.ACT_DIM)
        self._t_next = None
        self._steps = 0
        self._prev_remaining = 0.0
        self.state: Optional[GameState] = None

    # ------------------------------------------------------------------
    def plan(self, pos, goal) -> np.ndarray:
        sp = self.profile.waypoint_spacing
        wps = self.graph.route(pos, goal, sp) if self.graph is not None else None
        if wps is None or len(wps) == 0:
            wps = straight_line_route(pos, goal, sp)
        return wps

    def _lidar(self, st: GameState) -> np.ndarray:
        if st.lidar is None:
            return np.full(spec.N_LIDAR, self.profile.lidar_range)
        return np.minimum(np.nan_to_num(st.lidar, nan=self.profile.lidar_range), self.profile.lidar_range)

    def _obs(self, st: GameState, remaining: float) -> np.ndarray:
        wps = self.tracker.next_waypoints(spec.N_WAYPOINTS)
        return spec.build_observation(st.pos_xy, st.yaw, st.forward_speed, wps, remaining,
                                      self._lidar(st), self.prev_action, self.profile)

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.controller.release()
        st = self.reader.wait_valid(timeout=self.reset_timeout, sleep=self.sleep)
        goal = None
        if options and options.get("goal") is not None:
            goal = np.asarray(options["goal"], dtype=np.float64).reshape(2)
        elif self.fixed_goal is not None:
            goal = self.fixed_goal
        elif st.mappin_xy is not None:
            goal = st.mappin_xy
        if goal is None:
            raise RuntimeError("no goal: pass goal=(x, y) or track a map pin in the game")
        self.goal = goal
        self.tracker = RouteTracker(self.plan(st.pos_xy, goal), reach=max(self.profile.waypoint_spacing * 0.6, 2.0),
                                    max_off_route=max(self.profile.waypoint_spacing * 3.0, 10.0))
        self.prev_action = np.zeros(spec.ACT_DIM)
        self._steps = 0
        self._prev_remaining = self.tracker.update(st.pos_xy)
        self._t_next = self.clock() + self.dt
        self.state = st
        return self._obs(st, self._prev_remaining), {"pos": st.pos_xy.copy(), "goal": goal.copy(),
                                                     "route": self.tracker.wps.copy()}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(spec.ACT_DIM), -1.0, 1.0)
        self.controller.apply(a)
        # hold the control rate
        wait = self._t_next - self.clock()
        if wait > 0:
            self.sleep(wait)
        self._t_next = max(self._t_next + self.dt, self.clock())
        self.prev_action = a
        self._steps += 1

        st = self.reader.read()
        info = {"stale": st.stale, "valid": st.valid}
        if not st.valid or st.stale:
            self.controller.release()
            obs = self._obs(self.state, self._prev_remaining)
            info["reason"] = "stale_telemetry"
            return obs, 0.0, False, True, info
        self.state = st

        remaining = self.tracker.update(st.pos_xy)
        if self.tracker.needs_replan:
            self.tracker = RouteTracker(self.plan(st.pos_xy, self.goal), reach=self.tracker.reach,
                                        max_off_route=self.tracker.max_off_route)
            remaining = self.tracker.update(st.pos_xy)
            self._prev_remaining = remaining
            info["replanned"] = True
        progress = self._prev_remaining - remaining
        self._prev_remaining = remaining
        reward = PROGRESS_SCALE * progress - TIME_PENALTY

        terminated = bool(np.hypot(*(st.pos_xy - self.goal)) < self.goal_radius)
        truncated = self._steps >= self.max_steps
        if terminated:
            reward += GOAL_BONUS
            info["reason"] = "goal"
        elif truncated:
            info["reason"] = "timeout"
        if terminated or truncated:
            self.controller.release()
        info.update(pos=st.pos_xy.copy(), remaining=remaining, speed=st.forward_speed)
        return self._obs(st, remaining), float(reward), terminated, truncated, info

    def close(self):
        try:
            self.controller.release()
        finally:
            super().close()
