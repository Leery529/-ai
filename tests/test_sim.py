import time

import gymnasium as gym
import numpy as np
import pytest

from cyberpath import spec
from cyberpath.sim import CyberpathEnv, World


def pure_pursuit(env: CyberpathEnv) -> np.ndarray:
    """Klassischer Regler: Lenkung auf Lookahead-Punkt, Tempo nach kommender Kruemmung."""
    p = env.profile
    wps = env.waypoints
    i = env.wp_index
    v = max(env.speed, 0.0)
    look = np.clip(0.6 * v, 6.0 if p.mode == "car" else 1.5, 30.0)
    # Lookahead-Punkt entlang der Route
    j = i
    while j < len(wps) - 1 and np.hypot(*(wps[j] - env.pos)) < look:
        j += 1
    ego = spec.world_to_ego(wps[j], env.pos, env.yaw)[0]
    alpha = np.arctan2(ego[1], ego[0])
    if p.mode == "car":
        Ld = max(np.hypot(*ego), 1e-3)
        delta = np.arctan(2 * p.wheelbase * np.sin(alpha) / Ld)
        steer = np.clip(delta / p.max_steer, -1, 1)
        # Kurvengeschwindigkeit: max. Richtungswechsel auf den naechsten Metern
        v_lim = p.max_speed
        h0 = env.yaw
        for k in range(max(i - 1, 0), min(i + 14, len(wps) - 1)):
            d = wps[k + 1] - wps[k]
            h = np.arctan2(d[1], d[0])
            turn = abs((h - h0 + np.pi) % (2 * np.pi) - np.pi)
            if turn > 0.2:
                dist = max(np.hypot(*(wps[k] - env.pos)), 0.0)
                r_turn = 7.0 / max(turn, 1e-3)  # grobe Kurvenradius-Schaetzung
                v_c = np.sqrt(0.8 * p.lat_accel_limit * r_turn)
                v_lim = min(v_lim, np.sqrt(v_c ** 2 + 2 * 0.5 * p.max_brake * dist))
        rem = env.route_length - env._progress_m
        v_lim = min(v_lim, np.sqrt(2 * 0.7 * p.max_brake * rem) + 3.0)
        accel = np.clip((v_lim - v) / 3.0, -1, 1)
    else:
        steer = np.clip(alpha / (p.max_steer * 0.3), -1, 1)
        accel = 1.0 if abs(alpha) < 0.8 else 0.3
    return np.array([steer, accel], dtype=np.float32)


@pytest.mark.parametrize("profile", ["car", "foot"])
def test_obs_space_and_random_rollout(profile):
    env = CyberpathEnv(profile=profile, seed=0, max_episode_steps=300)
    obs, info = env.reset()
    assert obs.shape == (spec.OBS_DIM,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    for k in ("success", "crashed", "progress", "speed", "pos", "yaw", "route_length"):
        assert k in info
    for _ in range(600):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert np.isfinite(r)
        assert 0.0 <= info["progress"] <= 1.0
        if term or trunc:
            obs, info = env.reset()


def test_determinism():
    def roll(seed):
        env = CyberpathEnv("car", seed=seed)
        o, _ = env.reset(seed=seed)
        out = [o]
        rng = np.random.default_rng(1)
        for _ in range(50):
            o, r, t, tr, _ = env.step(rng.uniform(-1, 1, 2))
            out.append(np.append(o, r))
            if t or tr:
                break
        return out
    a, b = roll(3), roll(3)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
    c = roll(4)
    assert not np.array_equal(a[0], c[0])


def test_astar_connected_and_optimal():
    w = World(seed=5)
    for s, g in [(0, 63), (10, 50), (7, 56)]:
        route = w.plan_route(s, g)
        assert route[0] == s and route[-1] == g
        for a, b in zip(route[:-1], route[1:]):
            assert b in w.adj[a]
        assert abs(w.route_length(route) - w.dijkstra(s)[g]) < 1e-6
    wps = w.route_waypoints(w.plan_route(0, 63), 15.0)
    assert np.all(w.is_on_road(wps))
    assert np.max(np.linalg.norm(np.diff(wps, axis=0), axis=1)) <= 15.0 + 1e-6


def test_lidar_and_edge_distance():
    w = World(seed=1)
    p = w.nodes[0]
    assert w.is_on_road(p) and w.dist_to_road_edge(p) > 0
    d = w.lidar(p, 0.0, 80.0)
    assert d.shape == (spec.N_LIDAR,) and np.all((d > 0) & (d <= 80.0))
    assert not w.is_on_road(w.origin - 100.0)


def test_gym_registration():
    import cyberpath.sim  # noqa: F401
    env = gym.make("CyberpathDrive-v0")
    assert env.reset(seed=0)[0].shape == (spec.OBS_DIM,)
    env = gym.make("CyberpathFoot-v0")
    assert env.unwrapped.profile.mode == "foot"


@pytest.mark.parametrize("profile,min_success", [("car", 3), ("foot", 3)])
def test_pure_pursuit_solves(profile, min_success):
    env = CyberpathEnv(profile=profile, max_episode_steps=1500)
    succ = 0
    for seed in range(5):
        env.reset(seed=seed)
        while True:
            _, _, term, trunc, info = env.step(pure_pursuit(env))
            if term or trunc:
                break
        succ += info["success"]
    assert succ >= min_success


def test_speed():
    env = CyberpathEnv("car", seed=0)
    env.reset()
    n, t0 = 2000, time.perf_counter()
    for _ in range(n):
        _, _, term, trunc, _ = env.step(np.array([0.0, 0.3]))
        if term or trunc:
            env.reset()
    assert n / (time.perf_counter() - t0) > 500


def test_crash_terminates_and_render():
    env = CyberpathEnv("car", seed=0, render_mode="rgb_array")
    env.reset()
    term = False
    for _ in range(1500):
        _, r, term, trunc, info = env.step(np.array([1.0, 1.0]))  # Vollgas im Kreis -> Abflug
        if term or trunc:
            break
    assert term and info["crashed"] and not info["success"] and r < -5
    img = env.render()
    assert img.shape == (512, 512, 3) and img.dtype == np.uint8
