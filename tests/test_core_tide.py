"""
Test the :mod:`xoa.core.tide` module
"""

import numpy as np
import pytest

from xoa.core import tide as ctide


def test_doodson_multipliers():
    np.testing.assert_allclose(ctide.doodson_multipliers("255.555"), [2, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(ctide.doodson_multipliers("165.555"), [1, 1, 0, 0, 0, 0])


def test_astronomical_args_ranges():
    for arg in ctide.astronomical_args(1.7e9):
        assert 0 <= arg < 360


def test_phase_conventions_roundtrip():
    rng = np.random.default_rng(0)
    g = rng.uniform(0, 2 * np.pi, (3, 5))
    v0, u = rng.uniform(0, 2 * np.pi, 3), rng.uniform(-0.3, 0.3, 3)
    local = ctide.greenwich_to_local(g, v0, u)
    assert local.min() > -np.pi and local.max() <= np.pi
    np.testing.assert_allclose(ctide.local_to_greenwich(local, v0, u), g % (2 * np.pi))


def test_ssh_solve_predict_roundtrip():
    t = np.arange(500) * 3600.0
    omega = 2 * np.pi / (np.array([12.42, 24.0]) * 3600)
    amp, phase = np.array([[1.0, 2.0], [0.3, 0.1]]), np.array([[0.5, 1.0], [2.0, -1.0]])
    h0 = np.array([0.2, -0.1])
    h = ctide.predict_ssh(t, omega, h0, amp, phase)
    Ai = ctide.design_matrix_pinv(ctide.design_matrix(t, omega))
    h0_, amp_, phase_ = ctide.solve_ssh(Ai, h)
    np.testing.assert_allclose(h0_, h0, atol=1e-8)
    np.testing.assert_allclose(amp_, amp, atol=1e-8)
    np.testing.assert_allclose(np.cos(phase_), np.cos(phase), atol=1e-8)


@pytest.mark.parametrize("uncertainty", [False, True])
def test_analyse_ssh_by_slabs(uncertainty):
    rng = np.random.default_rng(1)
    t = np.arange(300) * 3600.0
    omega = 2 * np.pi / (np.array([12.42, 24.0]) * 3600)
    A = ctide.design_matrix(t, omega)
    Ai = ctide.design_matrix_pinv(A)
    h = rng.standard_normal((300, 50)).astype("f4")
    h[:, 7] = np.nan  # land
    full = ctide.analyse_ssh(A, Ai, h, uncertainty, slab=50)
    slabs = ctide.analyse_ssh(A, Ai, h, uncertainty, slab=7)
    assert full.shape == (1 + (4 if uncertainty else 2) * 2, 50) and full.dtype == "d"
    np.testing.assert_allclose(full, slabs, rtol=1e-12, atol=1e-14)
    h0, amp, phase = ctide.solve_ssh(Ai, h.astype("d"))
    np.testing.assert_allclose(full[:5], np.vstack([h0[None], amp, phase]))
    assert np.isnan(full[:, 7]).all()


def test_rotary_ellipse_roundtrip():
    smaj, smin, incl, phase = 0.8, -0.3, 0.4, 1.1
    wp, wm = ctide.rotary_components(smaj, smin, incl, phase)
    out = ctide.ellipse_from_rotary(wp, wm)
    np.testing.assert_allclose(out, [smaj, smin, incl, phase])
    ellipticity, rotation = ctide.ellipse_properties(smaj, smin)
    assert ellipticity == smin / smaj and rotation == -1
    assert np.isnan(ctide.ellipse_properties(0.0, 0.0)[0])
    u, v = ctide.ellipse_vector(smaj, smin, incl, phase, np.array([0.0, np.pi]))
    np.testing.assert_allclose([u[0], v[0]], -np.array([u[1], v[1]]), atol=1e-12)


def test_high_waters_skew_surge_and_springs():
    h = np.cos(2 * np.pi * np.arange(24 * 30) / 12.42) + 0.3 * np.cos(
        2 * np.pi * np.arange(720) / 354
    )
    hw = ctide.high_water_mask(h)
    assert abs(hw.sum() - 720 / 12.42) <= 2
    surge = ctide.skew_surge_series(h + 0.1, h, hw)
    np.testing.assert_allclose(surge[hw & ~np.isnan(surge)], 0.1)
    spring = ctide.spring_mask(h, hw)
    assert 0 < spring.sum() < hw.sum() and not (spring & ~hw).any()


def test_astronomical_args():
    # Reference values of the mean longitudes at 2024-01-01 00:00 UTC
    t = float(np.datetime64("2024-01-01", "s").astype(float))
    s, h, p, N, Np, _ = ctide.astronomical_args(t)
    np.testing.assert_allclose([s, h, p, Np], [156.019, 280.158, 339.86, 339.123], atol=0.05)


def test_analyse_currents_by_slabs_and_nans():
    rng = np.random.default_rng(2)
    t = np.arange(300) * 3600.0
    omega = 2 * np.pi / (np.array([12.42, 24.0]) * 3600)
    Mi = ctide.design_matrix_currents_pinv(ctide.design_matrix_currents(t, omega))
    u, v = (rng.standard_normal((300, 20)).astype("f4") for _ in range(2))
    ref = np.vstack([r[None] if r.ndim == 1 else r for r in ctide.solve_currents(Mi, u, v)])
    out = ctide.analyse_currents(Mi, u, v, slab=7)
    assert out.shape == (2 + 4 * 2, 20) and out.dtype == "d"
    np.testing.assert_allclose(out, ref, rtol=1e-10, atol=1e-12)
    u[3, 4] = v[:, 9] = np.nan  # a gap and a land point: NaN, the others are unchanged
    out = ctide.analyse_currents(Mi, u, v, slab=7)
    assert np.isnan(out[:, [4, 9]]).all()
    keep = np.setdiff1d(np.arange(20), [4, 9])
    np.testing.assert_allclose(out[:, keep], ref[:, keep], rtol=1e-10, atol=1e-12)
