"""Unit tests for xoa.signal."""

import numpy as np
import pytest
import xarray as xr

from xoa import exceptions
from xoa import signal as xsignal


@pytest.fixture
def series():
    time = xr.date_range("2024-01-01", periods=10, freq="D")
    data = 2.0 * np.arange(10.0)[:, None] + np.array([1.0, 5.0])
    data[3, 0] = np.nan
    return xr.DataArray(
        data.astype("f"),
        dims=("time", "depth"),
        coords={"time": time, "depth": [5.0, 50.0]},
        name="temp",
        attrs={"units": "degC"},
    )


@pytest.fixture
def ssh():
    lon = np.linspace(-6, -2, 8)
    lat = np.linspace(44, 46, 6)
    data = 0.1 * np.add.outer(np.arange(6.0), 2 * np.arange(8.0))[None] + np.array(
        [[[0.0]], [[1.0]]]
    )
    data[:, :2, :2] = np.nan  # land
    return xr.Dataset(
        {"ssh": (("time", "lat", "lon"), data, {"units": "m"}), "flag": ("time", [1, 2])},
        coords={"time": xr.date_range("2024-01-01", periods=2), "lon": lon, "lat": lat},
        attrs={"title": "SSH"},
    )


def test_detrend_time(series):
    """The default dimension is time: lines are removed, gaps are kept"""
    out = xsignal.detrend(series)
    assert out.dims == series.dims
    assert out.dtype == series.dtype
    assert out.name == "temp" and out.attrs == series.attrs
    xr.testing.assert_identical(out.time, series.time)
    assert np.isnan(out[3, 0])
    np.testing.assert_allclose(out.fillna(0), 0, atol=1e-5)


def test_detrend_constant(series):
    out = xsignal.detrend(series, kind="mean")
    np.testing.assert_allclose(out.mean("time"), 0, atol=1e-5)
    xr.testing.assert_identical(xsignal.detrend(series, kind="none"), series)


def test_detrend_plane_dataset(ssh):
    """A plane is removed over two dimensions, the other variables are copied"""
    out = xsignal.detrend(ssh, ["lat", "lon"])
    np.testing.assert_allclose(out.ssh.fillna(0), 0, atol=1e-10)
    assert bool(out.ssh[:, :2, :2].isnull().all())
    xr.testing.assert_identical(out.flag, ssh.flag)
    assert out.ssh.attrs == ssh.ssh.attrs and out.attrs == ssh.attrs
    assert out.ssh.dims == ssh.ssh.dims


def test_detrend_dask(series):
    out = xsignal.detrend(series.chunk({"depth": 1}))
    assert out.chunks is not None
    xr.testing.assert_allclose(out.compute(), xsignal.detrend(series))


def test_detrend_errors(series):
    with pytest.raises(exceptions.XoaError, match="Unknown"):
        xsignal.detrend(series, "x")
    with pytest.raises(exceptions.XoaError, match="time dimension"):
        xsignal.detrend(series.rename(time="n").drop_vars("n"))
    with pytest.raises(ValueError, match="detrend kind"):
        xsignal.detrend(series, kind="quadratic")
