"""Test the spectrum plots of :mod:`xoa.plot`"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.collections as mcollections
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from xoa import exceptions
from xoa import plot as xplot
from xoa import spectral as xspectral


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ssh_spectra():
    rng = np.random.default_rng(0)
    lon = np.linspace(-6, -2, 64)
    lat = np.linspace(44, 46, 48)
    coords = {
        "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
        "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
    }
    out = {}
    for label, scale in (("Model", 1.0), ("Altimetry", 2.0)):
        ssh = xr.DataArray(
            scale * rng.standard_normal((2, lat.size, lon.size)),
            dims=("time", "lat", "lon"),
            coords=coords,
            name="ssh",
            attrs={"units": "m"},
        )
        out[label] = xspectral.wavenumber_spectrum(ssh).mean("time", keep_attrs=True)
    return out


@pytest.fixture
def mooring_spectrum():
    time = xr.date_range("2024-01-01", periods=24 * 30, freq="h")
    temp = xr.DataArray(
        np.cos(2 * np.pi * np.arange(time.size) / 12.42),
        dims="time",
        coords={"time": time},
        name="temp",
        attrs={"units": "degC"},
    )
    return xspectral.frequency_spectrum(temp, nperseg=24 * 10)


def test_plot_spectrum_compare(ssh_spectra):
    bands = {"large": (None, 0.02), "small": (0.02, None)}
    ax = xplot.plot_spectrum(ssh_spectra, slopes=[-5, -11 / 3], bands=bands)
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    labels = [line.get_label() for line in ax.get_lines()]
    assert labels[:2] == ["Model", "Altimetry"]
    texts = [t.get_text().strip() for t in ax.texts]
    assert "k⁻⁵" in texts and "k⁻¹¹ᐟ³" in texts
    assert "large" in texts and "small" in texts
    assert ax.get_legend() is not None
    assert "cpkm" in ax.get_xlabel()
    assert "m²" in ax.get_ylabel()
    assert ax.child_axes  # wavelength axis
    assert ax.child_axes[0].get_xlabel() == "Wavelength [km]"


def test_plot_spectrum_frequency(mooring_spectrum):
    ax = xplot.plot_spectrum(mooring_spectrum, slopes={"red": -2})
    assert ax.get_legend() is None
    assert ax.child_axes[0].get_xlabel() == "Period [d]"
    assert "cpd" in ax.get_xlabel()


def test_plot_spectrum_not_1d(ssh_spectra):
    spec = xr.concat([ssh_spectra["Model"]] * 2, "time")
    with pytest.raises(exceptions.XoaError, match="1D"):
        xplot.plot_spectrum(spec)


def test_format_slope():
    assert xplot._format_slope_(-3) == "k⁻³"
    assert xplot._format_slope_(-5 / 3) == "k⁻⁵ᐟ³"


def test_plot_spectrum_2d():
    rng = np.random.default_rng(1)
    ssh = xr.DataArray(rng.standard_normal((32, 40)), dims=("y", "x"), attrs={"units": "m"})
    spec = xspectral.wavenumber_spectrum(ssh, xdim="x", ydim="y", dx=2e3, dy=2e3, isotropic=False)
    mappable = xplot.plot_spectrum_2d(spec)
    assert isinstance(mappable, mcollections.QuadMesh)
    assert isinstance(mappable.norm, matplotlib.colors.LogNorm)
    assert len(mappable.axes.figure.axes) == 2  # colorbar


def test_plot_band_variance(ssh_spectra):
    bands = {"large": (None, 0.02), "small": (0.02, None)}
    var = {label: xspectral.band_variance(spec, bands) for label, spec in ssh_spectra.items()}
    ax = xplot.plot_band_variance(var)
    assert len(ax.patches) == 4
    assert [t.get_text() for t in ax.get_xticklabels()] == ["large", "small"]

    ax = xplot.plot_band_variance(var, ref="Altimetry")
    heights = [p.get_height() for p in ax.patches]
    np.testing.assert_allclose(heights, 0.25, rtol=0.3)
    assert ax.get_ylabel() == "Variance ratio to Altimetry"

    with pytest.raises(exceptions.XoaError):
        xplot.plot_band_variance(var, ref="Unknown")


def test_add_spectral_bands_outside_axis(ssh_spectra):
    ax = xplot.plot_spectrum(ssh_spectra["Model"])
    xmin, xmax = ax.get_xlim()
    bands = {"before": (None, xmin / 2), "inside": (xmin * 2, xmax / 2), "after": (xmax * 2, None)}
    patches = xplot.add_spectral_bands(ax, bands)
    assert len(patches) == 1
    assert [t.get_text() for t in ax.texts] == ["inside"]
    assert ax.get_xlim() == (xmin, xmax)
