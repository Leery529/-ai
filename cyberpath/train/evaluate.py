"""Evaluation einer Policy (alles mit SB3-artigem ``predict``) auf der Env.

CLI:  python -m cyberpath.train.evaluate --profile car --policy baseline|<path.zip> --episodes 50
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def evaluate(policy, env_fn, episodes: int = 20, seed: int = 0, deterministic: bool = True) -> dict:
    """Spielt ``episodes`` Episoden; env_fn(seed) -> gymnasium.Env oder env_fn() -> Env."""
    try:
        env = env_fn(seed)
    except TypeError:
        env = env_fn()
    succ, crash, prog, speed, rets, steps = [], [], [], [], [], []
    try:
        for ep in range(episodes):
            obs, info = env.reset(seed=seed + ep)
            done, ret, n, speeds = False, 0.0, 0, []
            while not done:
                act, _ = policy.predict(obs, deterministic=deterministic)
                obs, r, term, trunc, info = env.step(np.asarray(act, dtype=np.float32).reshape(-1))
                ret += float(r)
                n += 1
                speeds.append(float(info.get("speed", 0.0)))
                done = term or trunc
            succ.append(bool(info.get("success", False)))
            crash.append(bool(info.get("crashed", False)))
            prog.append(float(info.get("progress", 0.0)))
            speed.append(float(np.mean(speeds)) if speeds else 0.0)
            rets.append(ret)
            steps.append(n)
    finally:
        env.close()
    return {
        "success_rate": float(np.mean(succ)),
        "crash_rate": float(np.mean(crash)),
        "mean_progress": float(np.mean(prog)),
        "mean_speed": float(np.mean(speed)),
        "mean_return": float(np.mean(rets)),
        "mean_steps": float(np.mean(steps)),
        "episodes": int(episodes),
    }


def load_policy(name: str, profile: str):
    if name == "baseline":
        from cyberpath.train.baseline import PurePursuitPolicy
        return PurePursuitPolicy(profile)
    if name == "random":
        from cyberpath.train.baseline import RandomPolicy
        return RandomPolicy(0)
    from stable_baselines3 import PPO
    return PPO.load(name, device="cpu")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="car", choices=["car", "foot"])
    ap.add_argument("--policy", default="baseline", help="baseline | random | Pfad zu policy.zip")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--max-episode-steps", type=int, default=1500)
    ap.add_argument("--stochastic", action="store_true")
    a = ap.parse_args(argv)
    from cyberpath.train.envs import make_env
    pol = load_policy(a.policy, a.profile)
    res = evaluate(pol, lambda s: make_env(a.profile, s, a.max_episode_steps), a.episodes, a.seed,
                   deterministic=not a.stochastic)
    res.update(profile=a.profile, policy=a.policy)
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
