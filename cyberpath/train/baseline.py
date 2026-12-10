"""Klassische Baseline: Pure Pursuit + kurvenabhaengige Zielgeschwindigkeit.

Arbeitet AUSSCHLIESSLICH auf dem 33-dim Observation-Vektor aus spec.py und ist
damit 1:1 im Simulator und im echten Spiel einsetzbar. Dient als Vergleichs-
Baseline und als Experte fuer Behaviour-Cloning-Warmstart.
"""
from __future__ import annotations

import numpy as np

from cyberpath import spec


def _menger_curvature(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Kruemmung des Kreises durch drei Punkte (1/m)."""
    ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
    denom = ab * bc * ca
    if denom < 1e-6:
        return 0.0
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return float(2.0 * abs(cross) / denom)


class PurePursuitPolicy:
    """Pure-Pursuit-Regler mit SB3-kompatiblem ``predict``.

    Parameter (alle mit sinnvollen Defaults pro Profil):
      lookahead_time / min_lookahead: Lookahead-Distanz L = max(min_L, t * v)
      lat_accel: erlaubte Querbeschleunigung fuer v = sqrt(a_lat / kappa)
      brake_frac: Anteil von max_brake, der fuer Vorausplanung angenommen wird
    """

    def __init__(self, profile: str | spec.AgentProfile = "car", lookahead_time: float | None = None,
                 min_lookahead: float | None = None, lat_accel: float | None = None,
                 brake_frac: float = 0.6, speed_cap: float = 0.97,
                 unknown_corner_radius: float | None = None, avoid_gain: float | None = None,
                 avoid_dist: float | None = None):
        self.profile = spec.PROFILES[profile] if isinstance(profile, str) else profile
        p = self.profile
        self.is_car = p.mode == "car"
        self.lookahead_time = lookahead_time if lookahead_time is not None else (1.0 if self.is_car else 0.5)
        self.min_lookahead = min_lookahead if min_lookahead is not None else (
            max(8.0, 1.0 * p.waypoint_spacing) if self.is_car else 1.5)
        self.lat_accel = lat_accel if lat_accel is not None else 0.8 * p.lat_accel_limit
        self.brake = brake_frac * p.max_brake
        self.v_max = speed_cap * p.max_speed
        self.avoid_gain = avoid_gain if avoid_gain is not None else (0.3 if self.is_car else 0.0)
        self.avoid_dist = avoid_dist if avoid_dist is not None else (10.0 if self.is_car else 1.5)
        # angenommener Radius einer unsichtbaren Kurve hinter dem Sichthorizont
        self.unknown_corner_radius = unknown_corner_radius if unknown_corner_radius is not None else (
            0.7 * p.waypoint_spacing)

    # --- SB3-artige API -------------------------------------------------
    def predict(self, obs, state=None, episode_start=None, deterministic: bool = True):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim == 1:
            return self._act(obs), None
        return np.stack([self._act(o) for o in obs]).astype(np.float32), None

    __call__ = predict

    # --- Regler ----------------------------------------------------------
    def target_speed(self, obs: np.ndarray) -> float:
        p = self.profile
        wps = obs[spec.IDX_WPS].reshape(spec.N_WAYPOINTS, 2).astype(np.float64) * spec.WP_SCALE
        pts = [np.zeros(2)]
        for w in wps:  # Duplikate (Ziel-Padding) entfernen
            if np.linalg.norm(w - pts[-1]) > 0.5:
                pts.append(w)
        pts = np.array(pts)
        v_t = self.v_max
        if len(pts) >= 3:
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(seg)])  # Bogenlaenge bis Punkt i
            for i in range(1, len(pts) - 1):
                k = _menger_curvature(pts[i - 1], pts[i], pts[i + 1])
                if k < 1e-6:
                    continue
                v_corner = np.sqrt(self.lat_accel / k)
                # aus Distanz s[i] noch auf v_corner herunterbremsen koennen
                v_t = min(v_t, np.sqrt(v_corner ** 2 + 2.0 * self.brake * max(s[i] - 0.5 * seg[i - 1], 0.0)))
        # Sichthorizont: hinter dem letzten sichtbaren Wegpunkt koennte eine scharfe
        # Kurve (~90 Grad) kommen -> dort noch auf deren Kurvengeschwindigkeit bremsen koennen.
        rem_route = max(float(obs[spec.IDX_GOAL]), 0.0) * spec.GOAL_SCALE
        s_end = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) >= 2 else 0.0
        if rem_route > s_end + 0.5 * p.waypoint_spacing:
            v_unknown = np.sqrt(self.lat_accel * self.unknown_corner_radius)
            v_t = min(v_t, np.sqrt(v_unknown ** 2 + 2.0 * self.brake * s_end))
        # Hindernis direkt voraus (nur Strahl 0, Seitenstrahlen treffen sonst Strassenraender)
        d_front = max(float(obs[spec.IDX_LIDAR][0]), 0.0) * p.lidar_range
        if d_front < 0.98 * p.lidar_range:
            margin = 1.5 * p.length
            v_t = min(v_t, np.sqrt(2.0 * self.brake * max(d_front - margin, 0.0)))
        # Am Ziel nicht ueberschiessen: auf Restdistanz mit moderater Geschwindigkeit ankommen
        rem = max(float(obs[spec.IDX_GOAL]), 0.0) * spec.GOAL_SCALE
        v_goal_end = 0.3 * p.max_speed
        v_t = min(v_t, np.sqrt(v_goal_end ** 2 + 2.0 * self.brake * rem))
        return float(max(v_t, 0.05 * p.max_speed if self.is_car else 0.3 * p.max_speed))

    def _act(self, obs: np.ndarray) -> np.ndarray:
        p = self.profile
        v = float(obs[spec.IDX_SPEED]) * p.max_speed
        wps = obs[spec.IDX_WPS].reshape(spec.N_WAYPOINTS, 2).astype(np.float64) * spec.WP_SCALE
        dists = np.hypot(wps[:, 0], wps[:, 1])
        L = max(self.min_lookahead, self.lookahead_time * max(v, 0.0))
        idx = int(np.argmax(dists >= L)) if np.any(dists >= L) else spec.N_WAYPOINTS - 1
        tx, ty = wps[idx]
        # Wegpunkt-Interpolation: Punkt auf dem Segment davor genau bei Distanz L
        if idx > 0 and dists[idx] > L > dists[idx - 1]:
            a, b = wps[idx - 1], wps[idx]
            t = (L - dists[idx - 1]) / max(dists[idx] - dists[idx - 1], 1e-6)
            tx, ty = a + t * (b - a)
        alpha = np.arctan2(ty, tx)
        Ld = max(np.hypot(tx, ty), 1e-3)
        if self.is_car:
            kappa = 2.0 * np.sin(alpha) / Ld          # Pure Pursuit
            delta = np.arctan(kappa * p.wheelbase)    # Lenkwinkel
            steer = delta / p.max_steer
            if v < 0.5 and abs(alpha) > np.pi / 2:      # steht falsch herum
                steer = np.sign(alpha)
        else:
            steer = 2.5 * alpha / p.max_steer           # Drehrate proportional zum Winkelfehler
        if self.avoid_gain > 0:
            # Lidar-Abstossung: nahe Waende links (Strahlen 1-3) / rechts (13-15) wegdruecken
            lid = np.maximum(obs[spec.IDX_LIDAR].astype(np.float64), 0.0) * p.lidar_range
            d0 = self.avoid_dist
            push_l = sum(max(0.0, 1.0 - lid[i] / d0) for i in (1, 2, 3))
            push_r = sum(max(0.0, 1.0 - lid[i] / d0) for i in (13, 14, 15))
            steer += self.avoid_gain * (push_r - push_l)
        v_t = self.target_speed(obs)
        if not self.is_car:
            v_t *= max(np.cos(alpha), 0.2)              # erst drehen, dann laufen
        if self.is_car:
            # P-Regler + Vorsteuerung gegen Luft-/Rollwiderstand (Sim-Naeherung)
            ff = ((max(v, 0.0) / p.max_speed) ** 2 * p.max_accel + 0.3) / p.max_accel
            accel = ff + (v_t - v) / (0.25 * p.max_accel)
        else:
            accel = v_t / p.max_speed                  # zu Fuss: accel = gewuenschtes Lauftempo
        return np.clip(np.array([steer, accel], dtype=np.float32), -1.0, 1.0)


class RandomPolicy:
    """Zufalls-Policy mit predict-API (fuer Vergleiche)."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, state=None, episode_start=None, deterministic: bool = True):
        obs = np.asarray(obs)
        shape = (spec.ACT_DIM,) if obs.ndim == 1 else (obs.shape[0], spec.ACT_DIM)
        return self.rng.uniform(-1, 1, shape).astype(np.float32), None
