"""PPO-Training (stable-baselines3) auf dem Cyberpath-Simulator.

CLI:
  python -m cyberpath.train.ppo --profile car --timesteps 300000 --n-envs 8 --seed 0 \
      --out runs/ppo_car [--init runs/bc_car/policy.zip]

Ausgabe in --out: policy.zip (SB3-Modell), metrics.json (Eval-Verlauf + Endergebnis).
Keine Observation-Normalisierung (VecNormalize): die Obs aus spec.py ist bereits
normiert, so bleibt die Policy ohne Zusatzzustand im Spiel einsetzbar.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

POLICY_KWARGS = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5)


def _set_threads():
    import torch
    torch.set_num_threads(1)


class _ThreadLimitedFn:
    """Picklebarer Wrapper: begrenzt Torch-Threads im Env-Subprozess."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self):
        try:
            _set_threads()
        except Exception:
            pass
        return self.fn()


def linear_schedule(start: float):
    return lambda progress_remaining: progress_remaining * start


def make_model(env, seed: int = 0, lr: float = 3e-4, n_steps: int = 1024, batch_size: int = 256,
               verbose: int = 0, **overrides):
    from stable_baselines3 import PPO
    kw = dict(learning_rate=linear_schedule(lr), n_steps=n_steps, batch_size=batch_size, n_epochs=10,
              gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=1e-3, vf_coef=0.5,
              max_grad_norm=0.5, policy_kwargs=POLICY_KWARGS, seed=seed, device="cpu", verbose=verbose)
    kw.update(overrides)
    return PPO("MlpPolicy", env, **kw)


def init_from(model, path: str):
    """Gewichte (z.B. BC-Warmstart) aus einer policy.zip in das Modell kopieren."""
    from stable_baselines3 import PPO
    src = PPO.load(path, device="cpu")
    model.policy.load_state_dict(src.policy.state_dict())
    return model


def _make_eval_callback(env_fn, eval_freq: int, episodes: int, seed: int, history: list):
    from stable_baselines3.common.callbacks import BaseCallback
    from cyberpath.train.evaluate import evaluate

    class EvalCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last = 0

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= eval_freq:
                self.last = self.num_timesteps
                res = evaluate(self.model, env_fn, episodes, seed)
                res["timesteps"] = int(self.num_timesteps)
                history.append(res)
                for k in ("success_rate", "crash_rate", "mean_progress", "mean_speed", "mean_return"):
                    self.logger.record(f"eval/{k}", res[k])
                if self.verbose or True:
                    print(f"[eval] t={self.num_timesteps} success={res['success_rate']:.2f} "
                          f"crash={res['crash_rate']:.2f} prog={res['mean_progress']:.2f} "
                          f"v={res['mean_speed']:.1f}", flush=True)
            return True

    return EvalCallback()


def train(profile: str = "car", timesteps: int = 300_000, n_envs: int = 8, seed: int = 0,
          out: str = "runs/ppo_car", init: str | None = None, env_fn=None, subproc: bool = True,
          eval_freq: int = 50_000, eval_episodes: int = 10, max_episode_steps: int = 1500,
          verbose: int = 1, **model_kw) -> dict:
    """Trainiert PPO. env_fn(seed) -> Env (Default: Simulator via envs.make_env)."""
    _set_threads()
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
    from cyberpath.train.envs import make_env_fn

    if env_fn is None:
        thunks = [_ThreadLimitedFn(make_env_fn(profile, seed + i, max_episode_steps)) for i in range(n_envs)]
        eval_env_fn = lambda s: make_env_fn(profile, s, max_episode_steps)()  # noqa: E731
    else:
        import functools
        thunks = [_ThreadLimitedFn(functools.partial(env_fn, seed + i)) for i in range(n_envs)]
        eval_env_fn = env_fn
    vec_cls = SubprocVecEnv if (subproc and n_envs > 1) else DummyVecEnv
    venv = VecMonitor(vec_cls(thunks))

    model = make_model(venv, seed=seed, verbose=verbose, **model_kw)
    if init:
        init_from(model, init)
    history: list = []
    cb = _make_eval_callback(eval_env_fn, eval_freq, eval_episodes, 1_000_000 + seed, history)
    t0 = time.time()
    try:
        model.learn(total_timesteps=timesteps, callback=cb, progress_bar=False)
    finally:
        venv.close()
    os.makedirs(out, exist_ok=True)
    model.save(os.path.join(out, "policy.zip"))

    from cyberpath.train.evaluate import evaluate
    final = evaluate(model, eval_env_fn, eval_episodes, 2_000_000 + seed)
    metrics = dict(profile=profile, timesteps=int(timesteps), n_envs=n_envs, seed=seed, init=init,
                   wall_time_s=round(time.time() - t0, 1), final=final, history=history)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({"final": final}), flush=True)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="car", choices=["car", "foot"])
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--init", default=None, help="policy.zip (z.B. aus bc.py) als Warmstart")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-freq", type=int, default=50_000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--max-episode-steps", type=int, default=1500)
    ap.add_argument("--no-subproc", action="store_true", help="DummyVecEnv statt SubprocVecEnv")
    a = ap.parse_args(argv)
    out = a.out or f"runs/ppo_{a.profile}"
    return train(a.profile, a.timesteps, a.n_envs, a.seed, out, a.init, subproc=not a.no_subproc,
                 eval_freq=a.eval_freq, eval_episodes=a.eval_episodes,
                 max_episode_steps=a.max_episode_steps, lr=a.lr)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
