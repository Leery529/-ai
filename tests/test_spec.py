import numpy as np
import pytest

from cyberpath import spec


def _obs(**kw):
    args = dict(
        pos_xy=(0.0, 0.0), yaw=0.0, forward_speed=10.0,
        waypoints_xy=[(10.0, 0.0), (20.0, 0.0)], remaining_dist=500.0,
        lidar_dist=np.full(spec.N_LIDAR, 40.0), prev_action=(0.0, 0.0),
        profile=spec.CALIBURN,
    )
    args.update(kw)
    return spec.build_observation(**args)


def test_shape_dtype_bounds():
    o = _obs()
    assert o.shape == (spec.OBS_DIM,) == (33,)
    assert o.dtype == np.float32
    assert np.all(o >= -1.0) and np.all(o <= 1.0)


def test_waypoint_straight_ahead():
    o = _obs()
    assert o[spec.IDX_HEAD_SIN] == pytest.approx(0.0, abs=1e-6)
    assert o[spec.IDX_HEAD_COS] == pytest.approx(1.0)
    assert o[spec.IDX_WP_DIST] == pytest.approx(10.0 / spec.WP_SCALE)


def test_left_is_positive_y():
    # Blick nach Norden (+y), Wegpunkt im Westen (-x) => liegt links => ego y > 0, sin > 0
    o = _obs(yaw=np.pi / 2, waypoints_xy=[(-10.0, 0.0)])
    wps = o[spec.IDX_WPS].reshape(-1, 2)
    assert wps[0, 1] > 0
    assert o[spec.IDX_HEAD_SIN] == pytest.approx(1.0)


def test_padding_with_goal():
    o = _obs(waypoints_xy=[(10.0, 0.0)])
    wps = o[spec.IDX_WPS].reshape(-1, 2)
    assert np.allclose(wps, wps[0])


def test_lidar_normalised_and_clipped():
    o = _obs(lidar_dist=np.full(spec.N_LIDAR, 1e6))
    assert np.allclose(o[spec.IDX_LIDAR], 1.0)


def test_profiles():
    assert spec.PROFILES["car"] is spec.CALIBURN
    assert spec.PROFILES["foot"].mode == "foot"
    assert len(spec.lidar_angles()) == spec.N_LIDAR
