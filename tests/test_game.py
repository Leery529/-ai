import json
import math

import numpy as np
import pytest

from cyberpath import spec
from cyberpath.game.controls import RecordingController
from cyberpath.game.env import CyberpunkEnv
from cyberpath.game.record import build_dataset, inverse_dynamics
from cyberpath.game.route import RoadGraphBuilder, RouteTracker, straight_line_route
from cyberpath.game.telemetry import TelemetryReader, parse_telemetry, yaw_from_forward


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += max(dt, 0.0)


def _tel(frame, pos, fwd, speed=0.0, in_vehicle=True, **kw):
    d = {"valid": True, "frame": frame, "t": frame * 0.05,
         "player": {"pos": list(pos), "fwd": list(fwd), "vel": [0, 0, 0]},
         "in_vehicle": in_vehicle}
    if in_vehicle:
        d["vehicle"] = {"pos": list(pos), "fwd": list(fwd), "speed": speed, "record": "Vehicle.v_sport1_rayfield_caliburn_player"}
    d.update(kw)
    return d


def test_yaw_conversion():
    assert yaw_from_forward([0, 1, 0]) == pytest.approx(math.pi / 2)
    assert yaw_from_forward([1, 0, 0]) == pytest.approx(0.0)
    st = parse_telemetry(_tel(1, [10, 20, 3], [0, 1, 0], speed=5.0))
    assert st.valid and st.yaw == pytest.approx(math.pi / 2)
    assert np.allclose(st.pos_xy, [10, 20]) and st.forward_speed == 5.0
    # on foot: speed from velocity projected on forward
    d = _tel(2, [0, 0, 0], [0, 1, 0], in_vehicle=False)
    d["player"]["vel"] = [1.0, 3.0, 0.0]
    assert parse_telemetry(d).forward_speed == pytest.approx(3.0)
    assert not parse_telemetry({"valid": False, "frame": 3}).valid


def test_reader_partial_and_stale(tmp_path):
    p = tmp_path / "telemetry.json"
    clk = FakeClock()
    r = TelemetryReader(p, stale_after=0.5, clock=clk)
    assert not r.read().valid  # missing file
    p.write_text(json.dumps(_tel(1, [1, 2, 0], [1, 0, 0])))
    st = r.read()
    assert st.valid and not st.stale and st.frame == 1
    p.write_text('{"valid": true, "frame": 2, "play')  # partial write
    st = r.read()
    assert st.valid and st.frame == 1  # last good state kept
    clk.t = 1.0
    assert r.read().stale  # frame did not advance
    p.write_text(json.dumps(_tel(5, [1, 2, 0], [1, 0, 0])))
    assert not r.read().stale


def test_route_tracker_progress():
    wps = straight_line_route([0, 0], [100, 0], 10.0)
    assert len(wps) == 10 and np.allclose(wps[-1], [100, 0])
    tr = RouteTracker(wps, reach=5.0, max_off_route=20.0)
    r0 = tr.update([0, 0])
    assert r0 == pytest.approx(100.0)
    r1 = tr.update([35, 0])
    assert r1 == pytest.approx(65.0) and tr.idx >= 3
    assert np.allclose(tr.next_waypoints(5)[0], [40, 0])
    tr.update([50, 50])
    assert tr.needs_replan


def test_road_graph_astar(tmp_path):
    # L-shaped trace: east along y=0 to x=200, then north to y=200
    a = np.stack([np.linspace(0, 200, 81), np.zeros(81)], 1)
    b = np.stack([np.full(81, 200.0), np.linspace(0, 200, 81)], 1)
    g = RoadGraphBuilder(cell=10.0)
    g.add_trace(np.concatenate([a, b]))
    for ext in ("json", "npz"):
        g.save(tmp_path / f"g.{ext}")
        g2 = RoadGraphBuilder.load(tmp_path / f"g.{ext}")
        wps = g2.route([0, 0], [200, 200], 15.0)
        assert wps is not None and np.allclose(wps[-1], [200, 200])
        # route follows the L, never cuts the corner (diagonal would pass near (100, 100))
        assert np.min(np.hypot(wps[:, 0] - 100, wps[:, 1] - 100)) > 50
        d = np.hypot(*np.diff(wps, axis=0).T)
        assert np.all(d <= 15.0 + 1e-6)
        length = d.sum() + np.hypot(*wps[0])
        assert length == pytest.approx(400.0, rel=0.05)


class FakeGame:
    """Tiny kinematic bicycle 'game' that writes telemetry like the CET mod."""

    def __init__(self, path, controller, clock, profile=spec.CALIBURN):
        self.path, self.ctrl, self.clock, self.p = path, controller, clock, profile
        self.x, self.y, self.yaw, self.v, self.frame = 0.0, 0.0, 0.0, 0.0, 0
        self.write()

    def write(self):
        self.frame += 1
        d = _tel(self.frame, [self.x, self.y, 0.0], [math.cos(self.yaw), math.sin(self.yaw), 0.0], self.v,
                 lidar=[50.0] * spec.N_LIDAR, mappin=[150.0, 60.0, 0.0])
        d["t"] = self.clock.t
        self.path.write_text(json.dumps(d))

    def sleep(self, dt):
        steps = max(1, int(round(dt / 0.05)))
        for _ in range(steps):
            h = dt / steps
            steer, accel = self.ctrl.current
            self.v = float(np.clip(self.v + (accel * (self.p.max_accel if accel > 0 else self.p.max_brake)) * h,
                                   -self.p.max_reverse, 30.0))
            self.yaw += self.v / self.p.wheelbase * math.tan(steer * self.p.max_steer) * h
            self.x += self.v * math.cos(self.yaw) * h
            self.y += self.v * math.sin(self.yaw) * h
            self.clock.t += h
        self.write()


def _pursuit(obs):
    s, c = obs[spec.IDX_HEAD_SIN], obs[spec.IDX_HEAD_COS]
    ang = math.atan2(s, c)
    speed = obs[spec.IDX_SPEED] * spec.CALIBURN.max_speed
    return np.array([np.clip(2.0 * ang, -1, 1), 0.6 if speed < 15 else 0.0], dtype=np.float32)


def test_env_episode_reaches_goal(tmp_path):
    p = tmp_path / "telemetry.json"
    clk = FakeClock()
    ctrl = RecordingController()
    game = FakeGame(p, ctrl, clk)
    env = CyberpunkEnv(p, profile="car", controller=ctrl, hz=10, clock=clk, sleep=game.sleep, max_steps=600)
    obs, info = env.reset()  # goal from tracked mappin
    assert np.allclose(info["goal"], [150, 60])
    assert obs.shape == (33,) and env.observation_space.contains(obs)
    total = 0.0
    for _ in range(600):
        obs, r, term, trunc, info = env.step(_pursuit(obs))
        total += r
        assert obs.shape == (33,) and env.observation_space.contains(obs)
        if term or trunc:
            break
    assert term and info["reason"] == "goal"
    assert total > 0
    assert ctrl.released >= 2 and np.allclose(ctrl.current, 0)


def test_env_truncates_on_stale(tmp_path):
    p = tmp_path / "telemetry.json"
    p.write_text(json.dumps(_tel(1, [0, 0, 0], [1, 0, 0])))
    clk = FakeClock()
    ctrl = RecordingController()
    env = CyberpunkEnv(p, controller=ctrl, goal=(100, 0), clock=clk, sleep=clk.sleep, stale_after=0.5)
    env.reset()
    for _ in range(10):
        obs, r, term, trunc, info = env.step([0, 1])
        if trunc:
            break
    assert trunc and info["reason"] == "stale_telemetry" and np.allclose(ctrl.current, 0)


def test_inverse_dynamics_sign():
    prof = spec.CALIBURN
    t = np.arange(20) * 0.1
    v = 10.0 + np.arange(20) * 0.5  # accelerating
    delta = 0.2
    yaw = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) / prof.wheelbase * math.tan(delta) * 0.1)])  # turning left (CCW)
    act = inverse_dynamics(t, yaw, v, prof)
    assert act.shape == (20, 2)
    assert np.all(act[:, 0] > 0)  # left => steer > 0
    assert np.all(act[:, 1] > 0)
    assert act[5, 0] == pytest.approx(delta / prof.max_steer, rel=0.15)
    act_r = inverse_dynamics(t, -yaw, v[::-1], prof)
    assert np.all(act_r[:, 0] < 0) and np.all(act_r[:, 1] < 0)
    pos = np.stack([np.arange(20) * 1.0, np.zeros(20)], 1)
    data = build_dataset(t, pos, np.zeros(20), np.full(20, 10.0), [None] * 20, prof)
    assert data["obs"].shape == (20, 33) and data["obs"].dtype == np.float32
    assert data["act"].shape == (20, 2) and data["act"].dtype == np.float32
