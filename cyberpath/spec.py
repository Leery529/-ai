"""Gemeinsamer Vertrag zwischen Simulator, Spiel-Bridge und Training.

Alles, was eine Policy sieht (Observation) und tut (Action), ist HIER definiert.
Simulator (`cyberpath.sim`) und Spiel-Anbindung (`cyberpath.game`) muessen beide
`build_observation` benutzen - nur so laesst sich eine im Simulator trainierte
Policy spaeter ohne Umbau im echten Spiel einsetzen (Sim-to-Game-Transfer).

Koordinaten-Konvention (ueberall im Python-Code):
  * Welt: x nach Osten, y nach Norden, Einheiten in Metern (wie im Spiel).
  * yaw: Radiant, 0 = Blick entlang +x, positiv = gegen den Uhrzeigersinn.
  * Ego-Frame: x = nach vorne, y = nach links.

Action (Box(-1, 1, shape=(2,))):
  [0] steer : -1 = voll rechts, +1 = voll links   (zu Fuss: Drehrate)
  [1] accel : -1 = voll bremsen/rueckwaerts, +1 = Vollgas (zu Fuss: Lauftempo)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_LIDAR = 16          # Strahlen, gleichmaessig ueber 360 Grad, Strahl 0 = nach vorne, dann gegen den Uhrzeigersinn
N_WAYPOINTS = 5       # naechste Routen-Wegpunkte in der Observation
WP_SCALE = 100.0      # m, Normierung der Wegpunkt-Koordinaten
GOAL_SCALE = 2000.0   # m, Normierung der Rest-Routenlaenge
ACT_DIM = 2
OBS_DIM = 1 + 2 + 1 + 2 * N_WAYPOINTS + 1 + N_LIDAR + ACT_DIM  # = 33

# Index-Layout der Observation
IDX_SPEED = 0                       # Vorwaertsgeschwindigkeit / profile.max_speed
IDX_HEAD_SIN, IDX_HEAD_COS = 1, 2   # Richtungsfehler zum naechsten Wegpunkt
IDX_WP_DIST = 3                     # Distanz zum naechsten Wegpunkt / WP_SCALE, [0, 1]
IDX_WPS = slice(4, 4 + 2 * N_WAYPOINTS)        # (x, y) im Ego-Frame / WP_SCALE, [-1, 1]
IDX_GOAL = 4 + 2 * N_WAYPOINTS                 # Rest-Routenlaenge / GOAL_SCALE, [0, 1]
IDX_LIDAR = slice(IDX_GOAL + 1, IDX_GOAL + 1 + N_LIDAR)  # Distanz / profile.lidar_range, [0, 1]
IDX_PREV_ACT = slice(OBS_DIM - ACT_DIM, OBS_DIM)


@dataclass(frozen=True)
class AgentProfile:
    """Physik-/Wahrnehmungsparameter eines Agenten (Fahrzeug oder Fussgaenger)."""

    name: str
    mode: str              # "car" | "foot"
    max_speed: float       # m/s
    max_accel: float       # m/s^2
    max_brake: float       # m/s^2
    max_reverse: float     # m/s
    wheelbase: float       # m (car); bei "foot" ungenutzt
    max_steer: float       # rad Lenkwinkel (car) bzw. rad/s Drehrate (foot)
    length: float          # m Kollisionsbox
    width: float           # m
    lidar_range: float     # m
    waypoint_spacing: float  # m Abstand der Routen-Wegpunkte
    lat_accel_limit: float   # m/s^2, darueber rutscht das Auto (Sim-Naeherung)


# Rayfield Caliburn: schnellstes regulaeres Auto in Cyberpunk 2077 (~211 mph = ~94 m/s).
CALIBURN = AgentProfile(
    name="rayfield_caliburn", mode="car",
    max_speed=94.0, max_accel=12.0, max_brake=18.0, max_reverse=12.0,
    wheelbase=2.7, max_steer=0.55, length=4.6, width=2.0,
    lidar_range=80.0, waypoint_spacing=15.0, lat_accel_limit=11.0,
)

# V zu Fuss (Sprint ~7 m/s).
ON_FOOT = AgentProfile(
    name="v_on_foot", mode="foot",
    max_speed=7.0, max_accel=20.0, max_brake=30.0, max_reverse=3.0,
    wheelbase=0.0, max_steer=3.0, length=0.6, width=0.6,
    lidar_range=25.0, waypoint_spacing=4.0, lat_accel_limit=1e9,
)

PROFILES = {p.name: p for p in (CALIBURN, ON_FOOT)}
PROFILES["car"] = CALIBURN
PROFILES["foot"] = ON_FOOT


def lidar_angles() -> np.ndarray:
    """Winkel der Lidar-Strahlen im Ego-Frame (rad), Strahl 0 = vorne, CCW."""
    return np.arange(N_LIDAR, dtype=np.float64) * (2.0 * np.pi / N_LIDAR)


def world_to_ego(points_xy: np.ndarray, pos_xy: np.ndarray, yaw: float) -> np.ndarray:
    """Weltpunkte (N, 2) -> Ego-Frame (x vorne, y links)."""
    d = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2) - np.asarray(pos_xy, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def build_observation(
    pos_xy,
    yaw: float,
    forward_speed: float,
    waypoints_xy,
    remaining_dist: float,
    lidar_dist,
    prev_action,
    profile: AgentProfile,
) -> np.ndarray:
    """Baut den Observation-Vektor (float32, shape (OBS_DIM,)).

    waypoints_xy: die naechsten Routen-Wegpunkte in WELT-Koordinaten, Form (k, 2),
        k >= 1; bei k < N_WAYPOINTS wird mit dem letzten Punkt (Ziel) aufgefuellt.
    remaining_dist: verbleibende Routenlaenge bis zum Ziel in Metern.
    lidar_dist: (N_LIDAR,) Distanzen in Metern (>= lidar_range = frei).
    prev_action: (ACT_DIM,) zuletzt ausgefuehrte Action.
    """
    wps = np.asarray(waypoints_xy, dtype=np.float64).reshape(-1, 2)
    if len(wps) == 0:
        raise ValueError("mindestens ein Wegpunkt noetig")
    if len(wps) < N_WAYPOINTS:
        wps = np.concatenate([wps, np.repeat(wps[-1:], N_WAYPOINTS - len(wps), axis=0)])
    ego = world_to_ego(wps[:N_WAYPOINTS], pos_xy, yaw)

    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[IDX_SPEED] = np.clip(forward_speed / profile.max_speed, -1.0, 1.0)
    dist0 = float(np.hypot(ego[0, 0], ego[0, 1]))
    ang0 = float(np.arctan2(ego[0, 1], ego[0, 0])) if dist0 > 1e-6 else 0.0
    obs[IDX_HEAD_SIN] = np.sin(ang0)
    obs[IDX_HEAD_COS] = np.cos(ang0)
    obs[IDX_WP_DIST] = np.clip(dist0 / WP_SCALE, 0.0, 1.0)
    obs[IDX_WPS] = np.clip(ego / WP_SCALE, -1.0, 1.0).reshape(-1)
    obs[IDX_GOAL] = np.clip(remaining_dist / GOAL_SCALE, 0.0, 1.0)
    lidar = np.asarray(lidar_dist, dtype=np.float64).reshape(N_LIDAR)
    obs[IDX_LIDAR] = np.clip(lidar / profile.lidar_range, 0.0, 1.0)
    obs[IDX_PREV_ACT] = np.clip(np.asarray(prev_action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
    return obs
