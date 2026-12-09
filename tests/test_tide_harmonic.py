"""
Test the :mod:`xoa.tide.harmonic` module
"""

import numpy as np
import pytest
import xarray as xr
from conftest import TIDE_NAMES, TIDE_NX, TIDE_NY, TIDE_TIME, make_tide_ssh

import xoa.tide as xtide
from xoa.exceptions import XoaError


@pytest.mark.parametrize("greenwich", [False, True])
def test_analysis_prediction_roundtrip_3d(greenwich, tide_ssh):
    da, h0, amp, phase = tide_ssh
    coef = xtide.harmonic_analysis(da, names=TIDE_NAMES, nodal=True, greenwich=greenwich)
    assert coef["amp"].dims == ("constituent", "y", "x")
    assert coef["h0"].dims == ("y", "x")
    assert coef.attrs["phase_convention"] == ("greenwich" if greenwich else "local")
    np.testing.assert_allclose(coef["h0"], h0, atol=1e-8)
    pred = xtide.harmonic_predict(coef, da.time.values)
    assert pred.dims == da.dims
    np.testing.assert_allclose(pred, da, atol=1e-8)
    # prediction on another period
    later = TIDE_TIME[-1] + np.arange(1, 49) * np.timedelta64(3600, "s")
    assert xtide.harmonic_predict(coef, later).shape == (48, TIDE_NY, TIDE_NX)


def test_analysis_without_nodal_recovers_coefficients():
    da, h0, amp, phase = make_tide_ssh(nodal=False)
    coef = xtide.harmonic_analysis(da, names=TIDE_NAMES, nodal=False, uncertainty=False)
    np.testing.assert_allclose(coef["amp"], amp, atol=1e-8)
    np.testing.assert_allclose(np.cos(coef["phase"]), np.cos(phase), atol=1e-8)
    assert "amp_std" not in coef


def test_analysis_uncertainty_and_ensemble(tide_ssh):
    da, *_ = tide_ssh
    da = da + np.random.default_rng(3).normal(scale=0.05, size=da.shape)
    th = xtide.TidalHarmonic(da.time.values, TIDE_NAMES)
    coef = th.analyse(da)
    assert (coef["amp_std"] > 0).all()
    ens = th.ensemble(coef, n_members=5, seed=0)
    assert ens["amp"].dims[:2] == ("constituent", "member")
    pred = th.predict(ens, da.time.values)
    assert pred.dims[:2] == ("time", "member")
    with pytest.raises(Exception):
        th.ensemble(th.analyse(da, uncertainty=False))


def test_analysis_1d_and_nan_points(tide_ssh):
    da, *_ = tide_ssh
    da[:, 0, 0] = np.nan
    coef = xtide.harmonic_analysis(da, names=TIDE_NAMES)
    assert np.isnan(coef["amp"].isel(y=0, x=0)).all()
    assert coef["amp"].isel(y=1, x=1).notnull().all()
    coef1d = xtide.harmonic_analysis(da.isel(y=1, x=1), names=TIDE_NAMES)
    assert coef1d["amp"].dims == ("constituent",)
    assert xtide.harmonic_predict(coef1d, da.time.values).dims == ("time",)


def test_analysis_1d_with_gaps(tide_ssh, tide_uv):
    da, *_ = tide_ssh
    da1 = da.isel(y=1, x=1)
    ref = xtide.harmonic_analysis(da1, names=TIDE_NAMES)
    gaps = da1.copy()
    gaps[np.random.default_rng(0).random(gaps.size) < 0.08] = np.nan
    coef = xtide.harmonic_analysis(gaps, names=TIDE_NAMES)
    np.testing.assert_allclose(coef["amp"], ref["amp"], atol=1e-8)
    np.testing.assert_allclose(coef["phase"], ref["phase"], atol=1e-8)
    assert coef["amp_std"].notnull().all()

    u, v = (a.isel(y=1, x=1).copy() for a in tide_uv[:2])
    ref = xtide.harmonic_analysis_uv(u, v, names=TIDE_NAMES)
    u[::5] = np.nan
    coef = xtide.harmonic_analysis_uv(u, v, names=TIDE_NAMES)
    np.testing.assert_allclose(coef["semi_major"], ref["semi_major"], atol=1e-8)

    with pytest.warns(UserWarning, match="missing"):
        xtide.harmonic_analysis(gaps.where(np.arange(gaps.size) % 2 == 0), names=TIDE_NAMES)
    with pytest.raises(XoaError):
        xtide.harmonic_analysis(gaps.where(np.arange(gaps.size) < 5), names=TIDE_NAMES)


def get_ssh_with_lonlat(tide_ssh):
    da, *_ = tide_ssh
    return da.assign_coords(
        lon=("x", np.arange(TIDE_NX) * 1.0), lat=("y", np.arange(TIDE_NY) * 1.0)
    )


def test_analysis_keeps_spatial_coords(tide_ssh):
    da = get_ssh_with_lonlat(tide_ssh)
    coef = xtide.harmonic_analysis(da, names=TIDE_NAMES, uncertainty=False)
    assert "lon" in coef.coords and "lat" in coef.coords
    pred = xtide.harmonic_predict(coef, da.time.values[:5])
    assert pred.dims == ("time", "y", "x") and "lon" in pred.coords and "lat" in pred.coords


def test_analysis_dask(tide_ssh):
    pytest.importorskip("dask")
    da = get_ssh_with_lonlat(tide_ssh)
    coef = xtide.harmonic_analysis(da.chunk({"y": 1}), names=TIDE_NAMES, uncertainty=False)
    ref = xtide.harmonic_analysis(da, names=TIDE_NAMES, uncertainty=False)
    np.testing.assert_allclose(coef["amp"], ref["amp"])
    assert "lon" in coef.coords


def test_predict_dask_is_lazy(tide_ssh, tide_uv):
    pytest.importorskip("dask")
    da, *_ = tide_ssh
    coef = xtide.harmonic_analysis(da, names=TIDE_NAMES, greenwich=True)
    pred = xtide.harmonic_predict(coef.chunk({"y": 1}), da.time.values)
    assert pred.chunks is not None and pred.dims == da.dims
    np.testing.assert_allclose(pred, xtide.harmonic_predict(coef, da.time.values))
    da_u, da_v, *_ = tide_uv
    coef = xtide.harmonic_analysis_uv(da_u, da_v, names=TIDE_NAMES)
    u, v = xtide.harmonic_predict_uv(coef.chunk({"y": 1}), da_u.time.values)
    ref_u, ref_v = xtide.harmonic_predict_uv(coef, da_u.time.values)
    assert u.chunks is not None and v.chunks is not None
    np.testing.assert_allclose(u, ref_u)
    np.testing.assert_allclose(v, ref_v)


def test_analysis_lazy_with_dask(tide_ssh):
    pytest.importorskip("dask")
    da, *_ = tide_ssh
    coef = xtide.harmonic_analysis(da.chunk({"y": 1}), names=TIDE_NAMES)
    assert coef["amp"].chunks is not None


@pytest.mark.parametrize("use_dask", [False, True])
def test_time_in_any_position(use_dask, tide_ssh, tide_uv):
    da, *_ = tide_ssh
    da_u, da_v, *_ = tide_uv
    ref = xtide.harmonic_analysis(da, names=TIDE_NAMES, greenwich=True)
    ref_uv = xtide.harmonic_analysis_uv(da_u, da_v, names=TIDE_NAMES)
    moved = [x.transpose("y", "time", "x") for x in (da, da_u, da_v)]
    if use_dask:
        pytest.importorskip("dask")
        moved = [x.chunk({"x": 2}) for x in moved]
    coef = xtide.harmonic_analysis(moved[0], names=TIDE_NAMES, greenwich=True)
    assert coef["amp"].dims == ("y", "constituent", "x")
    np.testing.assert_allclose(coef["amp"].transpose(*ref["amp"].dims), ref["amp"])
    np.testing.assert_allclose(coef["phase"].transpose(*ref["phase"].dims), ref["phase"])
    coef_uv = xtide.harmonic_analysis_uv(moved[1], moved[2], names=TIDE_NAMES)
    np.testing.assert_allclose(
        coef_uv["semi_major"].transpose(*ref_uv["semi_major"].dims), ref_uv["semi_major"]
    )
    pred = xtide.harmonic_predict(coef, da.time.values)
    assert pred.dims == ("y", "time", "x")
    np.testing.assert_allclose(pred.transpose(*da.dims), da, atol=1e-8)
    u, v = xtide.harmonic_predict_uv(coef_uv, da.time.values)
    assert u.dims == v.dims == ("y", "time", "x")
    np.testing.assert_allclose(u.transpose(*da.dims), da_u, atol=1e-8)


def test_auto_names(tide_ssh):
    da, *_ = tide_ssh
    th = xtide.TidalHarmonic(da.time.values)
    assert th.names == xtide.auto_constituents(29.96, 1.0)


def test_currents_roundtrip(tide_uv):
    da_u, da_v, smaj, smin = tide_uv
    coef = xtide.harmonic_analysis_uv(da_u, da_v, names=TIDE_NAMES, nodal=False)
    np.testing.assert_allclose(coef["semi_major"], smaj, atol=1e-8)
    np.testing.assert_allclose(coef["semi_minor"], smin, atol=1e-8)
    u, v = xtide.harmonic_predict_uv(coef, da_u.time.values)
    np.testing.assert_allclose(u, da_u, atol=1e-8)
    np.testing.assert_allclose(v, da_v, atol=1e-8)


def test_time_dim_and_variables_are_searched(tide_ssh, tide_uv):
    da, *_ = tide_ssh
    ref = xtide.harmonic_analysis(da, names=TIDE_NAMES)
    renamed = da.rename(time="valid_time")
    coef = xtide.harmonic_analysis(renamed.to_dataset(name="ssh"), names=TIDE_NAMES)
    np.testing.assert_allclose(coef["amp"], ref["amp"])
    assert xtide.harmonic_predict(coef, renamed.valid_time).dims == renamed.dims
    da_u, da_v, *_ = tide_uv
    coef = xtide.harmonic_analysis_uv(
        xr.Dataset({"u": da_u, "v": da_v}), names=TIDE_NAMES, nodal=False
    )
    assert "semi_major" in coef
    with pytest.raises(XoaError):
        xtide.harmonic_analysis(xr.Dataset({"foo": da}))


@pytest.mark.parametrize("nodal_step", [86400.0, None])
def test_predict_follows_nodal_corrections(nodal_step):
    names = ["M2", "K1", "O1"]
    rng = np.random.default_rng(0)
    amp, phase = rng.uniform(0.5, 2, 3), rng.uniform(0, 2 * np.pi, 3)
    t0 = np.datetime64("2020-01-01", "s")
    coef = xr.Dataset(
        {
            "amp": ("constituent", amp),
            "phase": ("constituent", phase),
            "h0": 0.1,
        },
        coords={"constituent": names},
        attrs={"nodal": True, "phase_convention": "greenwich", "t_ref": float(t0.astype("d"))},
    )
    times = t0 + np.arange(0, 5 * 365 * 24, 1001) * np.timedelta64(3600, "s")
    pred = xtide.harmonic_predict(coef, times, nodal_step=nodal_step)
    # exact formula at each time: h0 + Σ f(t)·A·cos(V0(t) + u(t) − g)
    t_sec = times.astype("d")
    f, u = xtide.nodal_corrections(t_sec, names)
    v0 = xtide.equilibrium_argument(names, t_sec)
    ref = 0.1 + (f * amp[:, None] * np.cos(v0 + u - phase[:, None])).sum(axis=0)
    if nodal_step is None:  # nodal corrections of t_ref only: wrong after a few months
        assert abs(pred - ref).max() > 0.05
    else:
        # V0 + ω(t - t_ref) drifts slightly from V0(t), whose rates are those of Schureman
        np.testing.assert_allclose(pred, ref, atol=1e-4)


def test_analysis_with_nodal_steps_recovers_long_signal():
    names = ["M2", "S2", "K1", "O1"]
    coef = xr.Dataset(
        {
            "amp": ("constituent", [1.5, 0.5, 0.2, 0.1]),
            "phase": ("constituent", [1.0, 2.0, 3.0, 4.0]),
            "h0": 0.0,
        },
        coords={"constituent": names},
        attrs={"nodal": True, "phase_convention": "greenwich", "t_ref": 0.0},
    )
    times = np.datetime64("2020-01-01", "s") + np.arange(400 * 24) * np.timedelta64(3600, "s")
    da = xtide.harmonic_predict(coef, times)
    ana = xtide.harmonic_analysis(da, names=names, greenwich=True, uncertainty=False)
    np.testing.assert_allclose(ana["amp"], coef["amp"], atol=1e-6)
    np.testing.assert_allclose(np.cos(ana["phase"] - coef["phase"]), 1, atol=1e-10)
    old = xtide.harmonic_analysis(
        da, names=names, greenwich=True, uncertainty=False, nodal_step=None
    )
    assert abs(old["amp"] - coef["amp"]).max() > 5e-5


@pytest.mark.parametrize("use_dask", [False, True])
def test_float32_is_kept(use_dask, tide_ssh, tide_uv):
    ssh = tide_ssh[0].astype("f4")
    u, v = (a.astype("f4") for a in tide_uv[:2])
    if use_dask:
        ssh, u, v = (a.chunk({d: 3 for d in a.dims if d != "time"}) for a in (ssh, u, v))
    th = xtide.TidalHarmonic(ssh.time.values, TIDE_NAMES)
    coef = th.analyse(ssh, greenwich=True)
    assert {a.dtype for a in coef.data_vars.values()} == {np.dtype("f4")}
    assert xtide.harmonic_predict(coef, ssh.time.values[:5]).dtype == "f4"
    coef_uv = th.analyse_uv(u, v)
    assert {a.dtype for a in coef_uv.data_vars.values()} == {np.dtype("f4")}
    pu, pv = xtide.harmonic_predict_uv(coef_uv, ssh.time.values[:5])
    assert pu.dtype == pv.dtype == "f4"
    ref = xtide.TidalHarmonic(ssh.time.values, TIDE_NAMES).analyse(
        ssh.astype("d").compute(), greenwich=True
    )
    np.testing.assert_allclose(coef.amp.values, ref.amp.values, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("greenwich", [False, True])
def test_tidal_predictor_reuse(greenwich, tide_ssh):
    da, *_ = tide_ssh
    coef = xtide.harmonic_analysis(da, names=TIDE_NAMES, greenwich=greenwich, uncertainty=False)
    predictor = xtide.TidalPredictor(coef)
    times = da.time.values
    full = predictor.predict(times)
    np.testing.assert_allclose(full, da, atol=1e-8)
    for i in (0, 100, 500):  # one instant at a time, with the cached coefficients
        np.testing.assert_allclose(
            predictor.predict(times[i : i + 1]).isel(time=0), da[i], atol=1e-8
        )
    # float32 coefficients give a float32 prediction
    coef32 = coef.astype("f4")
    assert xtide.TidalPredictor(coef32).predict(times[:3]).dtype == np.float32


def test_tidal_predictor_local_needs_t_ref(tide_ssh):
    da, *_ = tide_ssh
    coef = xtide.harmonic_analysis(da, names=TIDE_NAMES, uncertainty=False)
    del coef.attrs["t_ref"]
    with pytest.raises(XoaError, match="t_ref"):
        xtide.TidalPredictor(coef)
