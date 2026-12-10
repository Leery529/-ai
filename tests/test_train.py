import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from dummy_env import make_dummy_env  # noqa: E402

from cyberpath import spec  # noqa: E402
from cyberpath.train.baseline import PurePursuitPolicy, RandomPolicy  # noqa: E402
from cyberpath.train.evaluate import evaluate  # noqa: E402

EXPECTED_KEYS = {"success_rate", "crash_rate", "mean_progress", "mean_speed", "mean_return", "mean_steps"}


def _env_fn(seed=None):
    return make_dummy_env("car", seed, max_episode_steps=200)


@pytest.mark.parametrize("profile", ["car", "foot"])
def test_baseline_shape_and_range(profile):
    pol = PurePursuitPolicy(profile)
    env = make_dummy_env(profile, 0)
    obs, _ = env.reset(seed=0)
    a, state = pol.predict(obs, deterministic=True)
    assert a.shape == (spec.ACT_DIM,) and state is None
    assert np.all(np.abs(a) <= 1.0)
    batch = np.random.default_rng(0).uniform(-1, 1, (16, spec.OBS_DIM)).astype(np.float32)
    ab, _ = pol.predict(batch)
    assert ab.shape == (16, spec.ACT_DIM) and np.all(np.abs(ab) <= 1.0) and np.all(np.isfinite(ab))


def test_baseline_steers_toward_left_waypoints():
    pol = PurePursuitPolicy("car")
    obs = np.zeros(spec.OBS_DIM, np.float32)
    obs[spec.IDX_SPEED] = 0.2
    wps = np.array([[10, 3], [20, 8], [30, 15], [40, 24], [50, 35]], np.float32) / spec.WP_SCALE
    obs[spec.IDX_WPS] = wps.reshape(-1)
    obs[spec.IDX_GOAL] = 0.5
    obs[spec.IDX_LIDAR] = 1.0
    a, _ = pol.predict(obs)
    assert a[0] > 0  # links = positiv


@pytest.mark.parametrize("profile", ["car", "foot"])
def test_baseline_beats_random(profile):
    fn = lambda s: make_dummy_env(profile, s, max_episode_steps=200)  # noqa: E731
    base = evaluate(PurePursuitPolicy(profile), fn, episodes=5, seed=0)
    rand = evaluate(RandomPolicy(0), fn, episodes=5, seed=0)
    assert EXPECTED_KEYS <= set(base)
    assert base["mean_progress"] > rand["mean_progress"]
    assert base["success_rate"] >= 0.8
    assert base["mean_return"] > rand["mean_return"]


def test_load_recordings(tmp_path):
    from cyberpath.train.bc import load_recordings
    rng = np.random.default_rng(0)
    for i in range(2):
        np.savez(tmp_path / f"rec{i}.npz", obs=rng.normal(size=(10, spec.OBS_DIM)).astype(np.float32),
                 act=rng.uniform(-1, 1, (10, 2)).astype(np.float32))
    obs, act = load_recordings(str(tmp_path))
    assert obs.shape == (20, spec.OBS_DIM) and act.shape == (20, 2)


def test_bc_reduces_loss(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    import torch
    torch.set_num_threads(2)
    from cyberpath.train.bc import collect_expert, train_bc
    obs, act = collect_expert(_env_fn, PurePursuitPolicy("car"), 3000, seed=0)
    assert obs.shape == (3000, spec.OBS_DIM) and act.shape == (3000, 2)
    model, hist = train_bc(obs, act, epochs=8, batch_size=128, lr=1e-3, verbose=False)
    assert hist[-1]["train_loss"] < 0.5 * hist[0]["train_loss"]
    path = tmp_path / "bc" / "policy.zip"
    os.makedirs(path.parent)
    model.save(str(path))
    from stable_baselines3 import PPO
    loaded = PPO.load(str(path), device="cpu")
    a1, _ = model.predict(obs[:5], deterministic=True)
    a2, _ = loaded.predict(obs[:5], deterministic=True)
    np.testing.assert_allclose(a1, a2, atol=1e-5)
    res = evaluate(loaded, _env_fn, episodes=2, seed=0)
    assert EXPECTED_KEYS <= set(res)


def test_ppo_short_run_and_roundtrip(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from cyberpath.train.ppo import train
    out = tmp_path / "ppo"
    m = train("car", timesteps=2048, n_envs=2, seed=0, out=str(out), env_fn=_env_fn, subproc=False,
              eval_freq=1024, eval_episodes=2, verbose=0, n_steps=512, batch_size=128, n_epochs=2)
    assert (out / "policy.zip").exists() and (out / "metrics.json").exists()
    metrics = json.loads((out / "metrics.json").read_text())
    assert EXPECTED_KEYS <= set(metrics["final"]) and len(metrics["history"]) >= 1
    model = PPO.load(str(out / "policy.zip"), device="cpu")
    obs = np.zeros((3, spec.OBS_DIM), np.float32)
    a, _ = model.predict(obs, deterministic=True)
    assert a.shape == (3, 2)
    # Warmstart: --init laedt die Gewichte
    train("car", timesteps=512, n_envs=1, seed=1, out=str(tmp_path / "ppo2"), init=str(out / "policy.zip"),
          env_fn=_env_fn, subproc=False, eval_freq=10**9, eval_episodes=1, verbose=0, n_steps=256,
          batch_size=128, n_epochs=1)
    assert (tmp_path / "ppo2" / "policy.zip").exists()


def test_real_sim_smoke():
    """Gegen den echten Simulator, falls vorhanden (sonst skip)."""
    pytest.importorskip("cyberpath.sim")
    from cyberpath.train.envs import make_env
    try:
        env = make_env("car", 0)
    except Exception as e:  # Simulator noch im Bau
        pytest.skip(f"cyberpath.sim nicht nutzbar: {e}")
    env.close()
    res = evaluate(PurePursuitPolicy("car"), lambda s: make_env("car", s, 400), episodes=2, seed=0)
    assert EXPECTED_KEYS <= set(res)
    assert res["mean_progress"] > 0.05
