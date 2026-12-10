"""Training: klassische Baseline (Pure Pursuit), Behaviour Cloning, PPO, Evaluation.

Module:
  baseline  - PurePursuitPolicy (Baseline + BC-Experte), RandomPolicy
  envs      - make_env(profile, seed): Simulator-Factory (lazy import von cyberpath.sim)
  bc        - collect_expert, load_recordings (.npz aus der Game-Bridge), train_bc
  ppo       - SB3-PPO-Training (optional mit BC-Warmstart)
  evaluate  - evaluate(policy, env_fn, episodes, seed)

evaluate wird bewusst NICHT hier importiert (Namenskonflikt Modul/Funktion,
runpy-Warnung bei `python -m cyberpath.train.evaluate`):
  from cyberpath.train.evaluate import evaluate
"""
from cyberpath.train.baseline import PurePursuitPolicy, RandomPolicy
from cyberpath.train.envs import make_env, make_env_fn

__all__ = ["PurePursuitPolicy", "RandomPolicy", "make_env", "make_env_fn"]
