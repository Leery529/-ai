"""Record HUMAN driving/walking in the game for behaviour cloning.

    python -m cyberpath.game.record --telemetry <.../cyberpath_telemetry/telemetry.json> \
        --out recordings/session1.npz --profile car [--graph-out recordings/roads.json]

Stop with Ctrl+C; the file is written then.

Action labels are inferred by *inverse dynamics* from telemetry (an approximation!):
  * car steer: kinematic bicycle model, yaw_rate = v / wheelbase * tan(delta)
      => delta = atan(yaw_rate * wheelbase / v), steer = delta / max_steer
      (left turn => yaw_rate > 0 => steer > 0). Below 1 m/s steer = 0.
    Cyberpunk's handling (drift, slip) is NOT a bicycle model; labels are noisy.
  * foot steer: yaw_rate / max_steer (max turn rate).
  * car accel: dv/dt / max_accel when speeding up, dv/dt / max_brake when slowing.
    Cruising at constant speed yields ~0 although the human holds some throttle.
  * foot accel: v / max_speed (stick deflection ~ walking speed).
Optionally (``--xinput``) the real pad state is read through the ``inputs``
package (lazy, Windows) and used instead of the inferred labels.

Observations use hindsight routes: the waypoints of step i are the human's own
future trajectory, resampled with profile.waypoint_spacing; the remaining distance
is the driven path length to the end of the session.
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np

from cyberpath import spec
from cyberpath.game.route import RoadGraphBuilder, resample_polyline


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def inverse_dynamics(t, yaw, speed, profile: spec.AgentProfile) -> np.ndarray:
    """Infer (N, 2) actions [steer, accel] in [-1, 1] from time series t, yaw, forward speed."""
    t = np.asarray(t, dtype=np.float64)
    yaw = np.asarray(yaw, dtype=np.float64)
    v = np.asarray(speed, dtype=np.float64)
    n = len(t)
    act = np.zeros((n, 2), dtype=np.float64)
    if n < 2:
        return act.astype(np.float32)
    dt = np.maximum(np.diff(t), 1e-3)
    yaw_rate = _wrap(np.diff(yaw)) / dt
    dv = np.diff(v) / dt
    vm = 0.5 * (v[1:] + v[:-1])
    if profile.mode == "car":
        steer = np.zeros(n - 1)
        moving = np.abs(vm) > 1.0
        delta = np.arctan(yaw_rate[moving] * profile.wheelbase / vm[moving])
        steer[moving] = delta / profile.max_steer
        accel = np.where(dv >= 0, dv / profile.max_accel, dv / profile.max_brake)
    else:
        steer = yaw_rate / profile.max_steer
        accel = vm / profile.max_speed
    act[:-1, 0] = steer
    act[:-1, 1] = accel
    act[-1] = act[-2]
    return np.clip(act, -1.0, 1.0).astype(np.float32)


def build_dataset(t, pos, yaw, speed, lidar, profile: spec.AgentProfile, act=None) -> dict:
    """Turn a recorded trajectory into BC arrays obs (N,33), act (N,2), pos (N,2), t (N,)."""
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    n = len(pos)
    if act is None:
        act = inverse_dynamics(t, yaw, speed, profile)
    seg = np.hypot(*np.diff(pos, axis=0).T) if n > 1 else np.zeros(0)
    tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) if n > 1 else np.zeros(1)
    obs = np.zeros((n, spec.OBS_DIM), dtype=np.float32)
    sp = profile.waypoint_spacing
    horizon = sp * (spec.N_WAYPOINTS + 1)
    for i in range(n):
        # future trajectory up to the needed horizon
        j = i + 1
        while j < n and tail[i] - tail[j] < horizon:
            j += 1
        fut = resample_polyline(pos[i:min(j + 1, n)], sp)
        wps = fut[1:] if len(fut) > 1 else pos[-1:]
        prev = act[i - 1] if i > 0 else np.zeros(2)
        lid = lidar[i] if lidar is not None and lidar[i] is not None else np.full(spec.N_LIDAR, profile.lidar_range)
        obs[i] = spec.build_observation(pos[i], float(yaw[i]), float(speed[i]), wps, float(tail[i]), lid, prev, profile)
    return {"obs": obs, "act": np.asarray(act, dtype=np.float32), "pos": pos.astype(np.float32),
            "t": np.asarray(t, dtype=np.float64)}


def _read_xinput():  # pragma: no cover - Windows only, optional
    """Return a callable giving [steer, accel] from the physical pad, or None."""
    try:
        import inputs  # noqa
    except Exception:
        return None
    state = {"lx": 0.0, "rt": 0.0, "lt": 0.0}

    def poll():
        try:
            for ev in inputs.get_gamepad():
                if ev.code == "ABS_X":
                    state["lx"] = ev.state / 32768.0
                elif ev.code == "ABS_RZ":
                    state["rt"] = ev.state / 255.0
                elif ev.code == "ABS_Z":
                    state["lt"] = ev.state / 255.0
        except Exception:
            pass
        return np.array([-state["lx"], state["rt"] - state["lt"]], dtype=np.float32)

    return poll


def main(argv=None):
    from cyberpath.game.telemetry import TelemetryReader

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--telemetry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="car")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--graph-out", default=None, help="also add the trace to a road graph (.json/.npz; extended if it exists)")
    ap.add_argument("--graph-cell", type=float, default=10.0)
    ap.add_argument("--xinput", action="store_true", help="read real pad inputs via `inputs` (optional)")
    args = ap.parse_args(argv)

    profile = spec.PROFILES[args.profile]
    reader = TelemetryReader(args.telemetry)
    pad = _read_xinput() if args.xinput else None
    T, P, Y, V, L, A = [], [], [], [], [], []
    last_frame = None
    print("recording... Ctrl+C to stop")
    try:
        while True:
            st = reader.read()
            if st.valid and not st.stale and st.frame != last_frame:
                if profile.mode == "car" and not st.in_vehicle:
                    pass  # only record while driving
                else:
                    last_frame = st.frame
                    T.append(st.t); P.append(st.pos_xy.copy()); Y.append(st.yaw); V.append(st.forward_speed)
                    L.append(st.lidar)
                    if pad is not None:
                        A.append(pad())
            time.sleep(1.0 / args.hz)
    except KeyboardInterrupt:
        pass
    if len(P) < 3:
        print("too few samples, nothing written")
        return 1
    act = np.asarray(A, dtype=np.float32) if pad is not None and len(A) == len(P) else None
    data = build_dataset(np.array(T), np.array(P), np.array(Y), np.array(V), L, profile, act=act)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **data)
    print(f"wrote {len(P)} samples to {args.out}")
    if args.graph_out:
        g = RoadGraphBuilder.load(args.graph_out) if os.path.exists(args.graph_out) else RoadGraphBuilder(args.graph_cell)
        g.add_trace(data["pos"])
        g.save(args.graph_out)
        print(f"road graph: {len(g.nodes)} nodes -> {args.graph_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
