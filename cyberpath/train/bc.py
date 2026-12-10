"""Behaviour Cloning: Experte (Pure Pursuit) oder Spiel-Aufnahmen -> SB3-PPO-Policy.

Das Ergebnis (policy.zip) ist ein vollwertiges SB3-PPO-Modell mit derselben
Architektur wie in ppo.py und kann dort per --init als Warmstart dienen.

CLI:
  python -m cyberpath.train.bc --profile car --source expert --steps 50000 --epochs 20 --out runs/bc_car
  python -m cyberpath.train.bc --profile car --source recordings/ --epochs 20 --out runs/bc_car_game

Aufnahme-Format (.npz, vom Game-Bridge-Recorder): Arrays "obs" (N, 33) float32, "act" (N, 2) in [-1, 1].
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from cyberpath import spec


def collect_expert(env_fn, policy, n_steps: int, seed: int = 0, noise: float = 0.1,
                   noise_frac: float = 0.5):
    """Sammelt (obs, act) des Experten. Mit DAgger-artiger Stoerung: in einem Teil der
    Schritte wird eine verrauschte Action AUSGEFUEHRT, gelabelt wird aber stets die
    Experten-Action -> Policy lernt auch Korrekturen aus leicht falschen Zustaenden."""
    try:
        env = env_fn(seed)
    except TypeError:
        env = env_fn()
    rng = np.random.default_rng(seed)
    obs_buf = np.zeros((n_steps, spec.OBS_DIM), np.float32)
    act_buf = np.zeros((n_steps, spec.ACT_DIM), np.float32)
    obs, _ = env.reset(seed=seed)
    ep = 0
    for i in range(n_steps):
        a, _ = policy.predict(obs, deterministic=True)
        a = np.asarray(a, np.float32).reshape(spec.ACT_DIM)
        obs_buf[i], act_buf[i] = obs, a
        exec_a = a
        if noise > 0 and rng.random() < noise_frac:
            exec_a = np.clip(a + rng.normal(0, noise, spec.ACT_DIM), -1, 1).astype(np.float32)
        obs, _, term, trunc, _ = env.step(exec_a)
        if term or trunc:
            ep += 1
            obs, _ = env.reset(seed=seed + ep)
    env.close()
    return obs_buf, act_buf


def load_recordings(path: str):
    """Laedt alle .npz unter ``path`` (Datei oder Verzeichnis, rekursiv) -> (obs, act)."""
    files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*.npz"), recursive=True))
    if not files:
        raise FileNotFoundError(f"keine .npz-Aufnahmen unter {path}")
    obs_l, act_l = [], []
    for f in files:
        with np.load(f) as d:
            o = np.asarray(d["obs"], np.float32).reshape(-1, spec.OBS_DIM)
            a = np.asarray(d["act"], np.float32).reshape(-1, spec.ACT_DIM)
        if len(o) != len(a):
            raise ValueError(f"{f}: obs/act Laenge ungleich ({len(o)} vs {len(a)})")
        obs_l.append(o)
        act_l.append(a)
    obs, act = np.concatenate(obs_l), np.clip(np.concatenate(act_l), -1, 1)
    ok = np.isfinite(obs).all(1) & np.isfinite(act).all(1)
    return obs[ok], act[ok]


def _mean_action(policy, obs_t):
    features = policy.extract_features(obs_t, policy.pi_features_extractor)
    latent_pi = policy.mlp_extractor.forward_actor(features)
    return policy.action_net(latent_pi)


def train_bc(obs: np.ndarray, act: np.ndarray, epochs: int = 20, batch_size: int = 256, lr: float = 1e-3,
             seed: int = 0, model=None, val_frac: float = 0.1, verbose: bool = True):
    """Trainiert den Actor (Mittelwert der Gauss-Policy) per MSE. Gibt (model, history) zurueck."""
    import torch
    from cyberpath.train.envs import SpacesOnlyEnv
    from cyberpath.train.ppo import make_model

    torch.manual_seed(seed)
    if model is None:
        model = make_model(SpacesOnlyEnv(), seed=seed, verbose=0)
    policy = model.policy
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(obs))
    n_val = int(len(obs) * val_frac) if len(obs) >= 20 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    o_t = torch.as_tensor(obs, dtype=torch.float32)
    a_t = torch.as_tensor(act, dtype=torch.float32)
    params = (list(policy.features_extractor.parameters()) + list(policy.pi_features_extractor.parameters())
              + list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters()))
    params = list({id(p): p for p in params}.values())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    def eval_loss(idx):
        if len(idx) == 0:
            return float("nan")
        with torch.no_grad():
            return float(torch.mean((_mean_action(policy, o_t[idx]) - a_t[idx]) ** 2))

    history = [{"epoch": 0, "train_loss": eval_loss(tr_idx), "val_loss": eval_loss(val_idx)}]
    policy.set_training_mode(True)
    for ep in range(1, epochs + 1):
        rng.shuffle(tr_idx)
        for s in range(0, len(tr_idx), batch_size):
            b = tr_idx[s:s + batch_size]
            loss = torch.mean((_mean_action(policy, o_t[b]) - a_t[b]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        policy.set_training_mode(False)
        history.append({"epoch": ep, "train_loss": eval_loss(tr_idx), "val_loss": eval_loss(val_idx)})
        policy.set_training_mode(True)
        if verbose:
            print(f"[bc] epoch {ep}: train {history[-1]['train_loss']:.5f} val {history[-1]['val_loss']:.5f}",
                  flush=True)
    policy.set_training_mode(False)
    # Explorationsrauschen fuer anschliessendes PPO-Finetuning klein halten
    with torch.no_grad():
        policy.log_std.fill_(-1.0)
    return model, history


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="car", choices=["car", "foot"])
    ap.add_argument("--source", default="expert", help="expert | Verzeichnis/Datei mit .npz-Aufnahmen")
    ap.add_argument("--steps", type=int, default=50_000, help="Experten-Samples (nur --source expert)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-episodes", type=int, default=10, help="0 = keine Sim-Evaluation")
    ap.add_argument("--max-episode-steps", type=int, default=1500)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    out = a.out or f"runs/bc_{a.profile}"

    from cyberpath.train.envs import make_env
    env_fn = lambda s: make_env(a.profile, s, a.max_episode_steps)  # noqa: E731
    if a.source == "expert":
        from cyberpath.train.baseline import PurePursuitPolicy
        obs, act = collect_expert(env_fn, PurePursuitPolicy(a.profile), a.steps, seed=a.seed)
    else:
        obs, act = load_recordings(a.source)
    print(f"[bc] {len(obs)} samples", flush=True)
    model, hist = train_bc(obs, act, a.epochs, a.batch_size, a.lr, a.seed)
    os.makedirs(out, exist_ok=True)
    model.save(os.path.join(out, "policy.zip"))
    metrics = {"profile": a.profile, "source": a.source, "samples": int(len(obs)), "history": hist}
    if a.eval_episodes > 0:
        from cyberpath.train.evaluate import evaluate
        metrics["eval"] = evaluate(model, env_fn, a.eval_episodes, 3_000_000 + a.seed)
        print(json.dumps(metrics["eval"]), flush=True)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    main()
