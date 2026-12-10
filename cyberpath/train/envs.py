"""Env-Factory. Importiert den Simulator (cyberpath.sim) erst beim Aufruf."""
from __future__ import annotations

import functools

import gymnasium as gym
import numpy as np

from cyberpath import spec


def make_env(profile: str = "car", seed: int | None = None, max_episode_steps: int = 1500) -> gym.Env:
    """Erzeugt die Simulator-Env (cyberpath.sim.CyberpathEnv)."""
    from cyberpath.sim import CyberpathEnv  # lazy: Simulator wird parallel entwickelt

    env = CyberpathEnv(profile=profile, seed=seed, max_episode_steps=max_episode_steps)
    if seed is not None:
        env.action_space.seed(seed)
    return env


def make_env_fn(profile: str = "car", seed: int | None = None, max_episode_steps: int = 1500):
    """Picklebare Thunk (fuer SubprocVecEnv) -> make_env(profile, seed)."""
    return functools.partial(make_env, profile, seed, max_episode_steps)


class SpacesOnlyEnv(gym.Env):
    """Minimal-Env, die nur die Spaces aus spec.py traegt (z.B. um eine SB3-Policy
    ohne Simulator zu bauen, etwa fuer BC auf Spiel-Aufnahmen)."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (spec.OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (spec.ACT_DIM,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(spec.OBS_DIM, np.float32), {}

    def step(self, action):
        return np.zeros(spec.OBS_DIM, np.float32), 0.0, True, False, {}
