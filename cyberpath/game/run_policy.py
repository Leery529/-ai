"""Drive in the game with a trained policy.

    python -m cyberpath.game.run_policy --telemetry <.../telemetry.json> --policy runs/x/policy.zip --profile car
    python -m cyberpath.game.run_policy --telemetry <...> --policy baseline --goal 1234 -567

SAFETY: Ctrl+C in this console releases all virtual pad inputs immediately.
Keep a hand on the real controller/keyboard; switching to the console window
(Alt+Tab) and pressing Ctrl+C is the emergency stop.
"""
from __future__ import annotations

import argparse

import numpy as np

from cyberpath import spec


def load_policy(path: str, profile):
    if path == "baseline":
        from cyberpath.train.baseline import PurePursuitPolicy  # lazy
        return PurePursuitPolicy(profile)
    from stable_baselines3 import PPO, SAC  # lazy
    last = None
    for cls in (PPO, SAC):
        try:
            return cls.load(path, device="cpu")
        except Exception as e:  # wrong algorithm class
            last = e
    raise RuntimeError(f"could not load policy {path}: {last}")


def main(argv=None):
    from cyberpath.game.controls import NullController, VirtualGamepad
    from cyberpath.game.env import CyberpunkEnv

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--telemetry", required=True)
    ap.add_argument("--policy", required=True, help="policy.zip (SB3) or 'baseline'")
    ap.add_argument("--profile", default="car")
    ap.add_argument("--graph", default=None, help="road graph from record.py --graph-out")
    ap.add_argument("--goal", type=float, nargs=2, default=None, help="goal x y (default: tracked map pin)")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="no gamepad, only print actions")
    args = ap.parse_args(argv)

    profile = spec.PROFILES[args.profile]
    controller = NullController() if args.dry_run else VirtualGamepad(mode=profile.mode)
    env = CyberpunkEnv(args.telemetry, profile=profile, controller=controller, graph_path=args.graph,
                       goal=args.goal, hz=args.hz)
    policy = load_policy(args.policy, profile)
    try:
        for ep in range(args.episodes):
            obs, info = env.reset()
            print(f"episode {ep}: goal {info['goal']}, {len(info['route'])} waypoints")
            done = False
            ret = 0.0
            while not done:
                action, _ = policy.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(np.asarray(action, dtype=np.float32))
                ret += r
                done = term or trunc
                if args.dry_run:
                    print(np.round(action, 2), info.get("remaining"))
            print(f"episode {ep} finished: {info.get('reason')} return={ret:.2f}")
    except KeyboardInterrupt:
        print("interrupted - releasing controls")
    finally:
        controller.release()
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
