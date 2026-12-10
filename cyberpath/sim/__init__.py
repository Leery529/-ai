"""2D-Top-Down-Simulator fuer das Cyberpath-Pre-Training."""
import gymnasium as gym

from cyberpath.sim.env import CyberpathEnv
from cyberpath.sim.world import World
from cyberpath.sim.dynamics import step_dynamics, DT

__all__ = ["CyberpathEnv", "World", "step_dynamics", "DT"]

for _id, _prof in (("CyberpathDrive-v0", "car"), ("CyberpathFoot-v0", "foot")):
    if _id not in gym.registry:
        gym.register(id=_id, entry_point="cyberpath.sim.env:CyberpathEnv", kwargs={"profile": _prof})
