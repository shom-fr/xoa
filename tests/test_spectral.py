"""Unit tests for xoa.spectral."""

import warnings

import numpy as np
import pytest
import xarray as xr

from xoa import exceptions
from xoa import spectral as xspectral


@pytest.fixture
def mooring():
    time = xr.date_range("2024-01-01", periods=24 * 60, freq="h")
    hours = np.arange(time.size)
    data = np.cos(2 * np.pi * hours / 12.42)[:, None] * np.array([1.0, 2.0])
    data[100:130, 0] = np.nan
    return xr.DataArray(
        data,
        dims=("time", "depth"),
        coords={"time": time, "depth": [5.0, 50.0]},
        name="temp",
        attrs={"units": "degC", "long_name": "Temperature"},
    )


@pytest.fixture
def ssh():
    rng = np.random.default_rng(0)
    lon = np.linspace(-6, -2, 64)
    lat = np.linspace(44, 46, 48)
    data = rng.standard_normal((2, lat.size, lon.size))
    data[:, :10, :12] = np.nan  # land
    return xr.Dataset(
        {
            "ssh": (("time", "lat", "lon"), data, {"units": "m"}),
            "flag": ("time", [1, 2]),
        },
        coords={
            "time": xr.date_range("2024-01-01", periods=2, freq="D"),
            "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
            "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
        },
    )


def test_frequency_spectrum(mooring):
    spec = xspectral.frequency_spectrum(mooring, nperseg=24 * 15)
    assert spec.dims == ("frequency", "depth")
    assert spec.frequency.attrs["units"] == "cpd"
    assert spec.attrs["units"] == "degC2 cpd-1"
    assert spec.frequency[0] > 0
    fpeak = spec.frequency[spec.isel(depth=1).argmax("frequency")]
    assert abs(fpeak - 24 / 12.42) < 0.1
    np.testing.assert_allclose(spec.period, 1 / spec.frequency)
    var = (spec * float(spec.frequency[0])).sum("frequency")
    np.testing.assert_allclose(var, [0.5, 2.0], rtol=0.1)


def test_frequency_spectrum_cph(mooring):
    spec = xspectral.frequency_spectrum(mooring, nperseg=240, units="cph")
    assert abs(spec.frequency[spec.isel(depth=1).argmax("frequency")] - 1 / 12.42) < 0.005


def test_frequency_spectrum_irregular(mooring):
    with pytest.raises(exceptions.XoaError, match="not regular"):
        xspectral.frequency_spectrum(mooring.isel(time=[0, 1, 3, 4, 5]))


def test_frequency_spectrum_dask(mooring):
    spec = xspectral.frequency_spectrum(mooring.chunk(depth=1), nperseg=240)
    assert spec.chunks is not None
    ref = xspectral.frequency_spectrum(mooring, nperseg=240)
    xr.testing.assert_allclose(spec.compute(), ref)


def test_wavenumber_spectrum_dataset(ssh):
    with warnings.catch_warnings():
        warnings.simplefilter("error", exceptions.XoaWarning)
        spec = xspectral.wavenumber_spectrum(ssh)
    assert spec.ssh.dims == ("time", "wavenumber")
    assert spec.flag.dims == ("time",)
    assert spec.wavenumber.attrs["units"] == "cpkm"
    np.testing.assert_allclose(spec.wavelength, 1 / spec.wavenumber)
    assert spec.ssh.attrs["units"] == "m2 cpkm-1"
    # White noise: E(k) grows like k
    slope = xspectral.spectral_slope(spec.ssh.mean("time"))
    assert 0.7 < float(slope) < 1.3


def test_wavenumber_spectrum_2d(ssh):
    spec = xspectral.wavenumber_spectrum(ssh.ssh, isotropic=False, units="cpm")
    assert spec.dims == ("time", "wavenumber_y", "wavenumber_x")
    assert spec.sizes["wavenumber_x"] == 32  # 63 differences along x
    assert (np.diff(spec.wavenumber_y) > 0).all()


def test_wavenumber_spectrum_explicit_steps(ssh):
    data = ssh.ssh.drop_vars(["lon", "lat"])
    with pytest.raises(exceptions.XoaError):
        xspectral.wavenumber_spectrum(data, xdim="lon", ydim="lat")
    spec = xspectral.wavenumber_spectrum(data, xdim="lon", ydim="lat", dx=5e3, dy=4e3)
    assert spec.wavenumber[0] == pytest.approx(1 / (47 * 4))  # 47 differences along y


def test_wavenumber_spectrum_dask(ssh):
    spec = xspectral.wavenumber_spectrum(ssh.ssh.chunk(time=1))
    xr.testing.assert_allclose(spec.compute(), xspectral.wavenumber_spectrum(ssh.ssh))


def test_band_variance(mooring):
    spec = xspectral.frequency_spectrum(mooring, nperseg=24 * 15)
    bands = {"subtidal": (None, 1.5), "semidiurnal": (1.5, 2.5), "high": (2.5, None)}
    var = xspectral.band_variance(spec, bands)
    assert var.dims == ("band", "depth")
    assert list(var.band.values) == list(bands)
    assert np.isnan(var.kmin[0]) and var.kmax[0] == 1.5
    np.testing.assert_allclose(var.sel(band="semidiurnal"), [0.5, 2.0], rtol=0.1)
    assert (var.sel(band="subtidal") < 0.01).all()


def test_band_variance_list(ssh):
    spec = xspectral.wavenumber_spectrum(ssh)
    var = xspectral.band_variance(spec, [(None, 0.02), (0.02, None)])
    assert var.ssh.sizes["band"] == 2
    assert "wavelength" not in var.coords


def test_frequency_spectrum_duration(mooring):
    """The segments can be durations along time"""
    expected = xspectral.frequency_spectrum(mooring, nperseg=24 * 15, noverlap=24 * 5)
    for nperseg, noverlap in (("15D", "5D"), (np.timedelta64(15, "D"), np.timedelta64(120, "h"))):
        spec = xspectral.frequency_spectrum(mooring, nperseg=nperseg, noverlap=noverlap)
        xr.testing.assert_allclose(spec, expected)


def test_frequency_spectrum_duration_errors(mooring):
    with pytest.raises(exceptions.XoaError, match="two points"):
        xspectral.frequency_spectrum(mooring, nperseg="30min")
    series = mooring.isel(depth=0, drop=True).assign_coords(time=np.arange(mooring.time.size))
    with pytest.raises(exceptions.XoaError, match="duration"):
        xspectral.frequency_spectrum(series, dim="time", nperseg="1D")


def test_get_sampling_step(mooring):
    assert xspectral.get_sampling_step(mooring.time) == (pytest.approx(1 / 24), "cpd")
    assert xspectral.get_sampling_step(mooring.time, "cph") == (pytest.approx(1), "cph")
    depth = xr.DataArray([0.0, 2.0, 4.0], dims="depth", name="depth", attrs={"units": "m"})
    assert xspectral.get_sampling_step(depth) == (2.0, "cycles per m")
    with pytest.raises(exceptions.XoaError, match="regular"):
        xspectral.get_sampling_step(depth.copy(data=[0.0, 1.0, 3.0]))
    with pytest.raises(ValueError, match="units"):
        xspectral.get_sampling_step(mooring.time, "cpy")


@pytest.mark.parametrize(
    "data_units, spectral_units, expected",
    [
        ("m", "cpkm", "m2 cpkm-1"),
        ("m s-1", "cpd", "(m s-1)2 cpd-1"),
        ("m", "cycles per m", "m2 / (cycles per m)"),
        ("m", None, "m2"),
        (None, "cpd", None),
    ],
)
def test_get_psd_units(data_units, spectral_units, expected):
    assert xspectral.get_psd_units(data_units, spectral_units) == expected


def test_get_spectral_dim(mooring):
    spec = xspectral.frequency_spectrum(mooring)
    assert xspectral.get_spectral_dim(spec) == "frequency"
    assert xspectral.get_spectral_dim(spec, "depth") == "depth"
    assert xspectral.get_spectral_dim(xr.DataArray([1.0, 2.0], dims="k")) == "k"
    with pytest.raises(exceptions.XoaError):
        xspectral.get_spectral_dim(xr.DataArray(np.ones((2, 2)), dims=("a", "b")))


def test_spectral_slope_range(mooring):
    """The range of the fit is in the attributes of the slopes"""
    spec = xspectral.frequency_spectrum(mooring.to_dataset())
    slope = xspectral.spectral_slope(spec, kmin=2.5)
    assert slope.temp.attrs["kmin"] == 2.5
    assert np.isnan(slope.temp.attrs["kmax"])


def test_get_bands(mooring):
    bands = {"subtidal": (None, 0.8), "semidiurnal": (1.7, 2.2), "high": (2.2, None)}
    var = xspectral.band_variance(xspectral.frequency_spectrum(mooring), bands)
    assert xspectral.get_bands(var) == bands
    assert xspectral.get_bands(var.to_dataset(name="temp")) == bands
    with pytest.raises(exceptions.XoaError, match="kmin"):
        xspectral.get_bands(var.drop_vars("kmin"))


def test_spectral_attrs(mooring):
    """The attributes describe the spectra of the data, the copied variables keep theirs"""
    ds = mooring.to_dataset().assign(
        flag=("x", [1], {"long_name": "Flag"}),
    )
    ds.temp.attrs.update(standard_name="sea_water_temperature", valid_min=-2.0)
    spec = xspectral.frequency_spectrum(ds)
    assert spec.temp.attrs == {
        "long_name": "Power spectral density of Temperature",
        "units": "degC2 cpd-1",
    }
    slope = xspectral.spectral_slope(spec)
    assert (
        slope.temp.attrs["long_name"] == "Spectral slope of Power spectral density of Temperature"
    )
    var = xspectral.band_variance(spec, {"sd": (1.7, 2.2)})
    assert var.temp.attrs == {"long_name": "Variance in band of Temperature", "units": "degC2"}
    for out in (spec, slope, var):
        xr.testing.assert_identical(out.flag, ds.flag)


def test_band_variance_dataarray_attrs(mooring):
    var = xspectral.band_variance(xspectral.frequency_spectrum(mooring), {"sd": (1.7, 2.2)})
    assert var.name == "temp"
    assert var.attrs == {"long_name": "Variance in band of Temperature", "units": "degC2"}
