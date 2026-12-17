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
    assert "$k^{-5}$" in texts and "$k^{-11/3}$" in texts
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


def test_plot_spectrum_squeeze(ssh_spectra):
    """The dimensions of size 1 other than the spectral one are dropped"""
    spec = ssh_spectra["Model"].expand_dims(depth=[5.0])
    ax = xplot.plot_spectrum(spec)
    assert len(ax.get_lines()) == 1


def test_format_power_law():
    assert xplot.format_power_law(-3) == "k⁻³"
    assert xplot.format_power_law(-5 / 3) == "k⁻⁵ᐟ³"
    assert xplot.format_power_law(-2, var="ω") == "ω⁻²"
    assert xplot.format_power_law(-0.33, max_denominator=3) == "k⁻¹ᐟ³"
    assert xplot.format_power_law(-11 / 3, math=True) == "$k^{-11/3}$"


@pytest.mark.parametrize(
    "units, label",
    [
        ("degC2 cpd-1", "Power spectral density [°C² / cpd]"),
        ("m2 cpkm-1", "Power spectral density [m² / cpkm]"),
        ("(m s-1)2 cpd-1", "Power spectral density [(m s-1)² / cpd]"),
        ("m2 / (cycles per m)", "Power spectral density [m² / cycles per m]"),
        ("m2", "Power spectral density [m²]"),
        (None, "Power spectral density"),
    ],
)
def test_get_psd_label(units, label):
    """No superscript minus in the labels: many fonts lack it"""
    attrs = {"units": units} if units else {}
    assert xplot._get_psd_label_(xr.DataArray([1.0], attrs=attrs)) == label


def test_plot_spectrum_psd_label(ssh_spectra):
    ax = xplot.plot_spectrum(ssh_spectra["Model"])
    assert ax.get_ylabel() == "Power spectral density [m² / cpkm]"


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


def test_add_spectral_bands_from_variances(ssh_spectra):
    """The bands can be those of the variances of band_variance"""
    spec = ssh_spectra["Model"]
    var = xspectral.band_variance(spec, {"large": (None, 1 / 100), "small": (1 / 100, None)})
    ax = xplot.plot_spectrum(spec, bands=var)
    assert [t.get_text() for t in ax.texts] == ["large", "small"]


def test_plot_band_variance_squeeze(ssh_spectra):
    """The dimensions of size 1 other than the band one are dropped"""
    bands = {"large": (None, 1 / 100), "small": (1 / 100, None)}
    var = xspectral.band_variance(ssh_spectra["Model"], bands).expand_dims(depth=[5.0])
    ax = xplot.plot_band_variance({"Model": var, "Ref": var * 2}, ref="Ref")
    np.testing.assert_allclose([p.get_height() for p in ax.patches], 0.5)
    with pytest.raises(exceptions.XoaError, match="1D"):
        xplot.plot_band_variance(xr.concat([var, var], "depth"))


def test_plot_spectrum_same_names(ssh_spectra):
    """Spectra of the same variable in a list are all plotted"""
    spectra = [ssh_spectra["Model"].rename("ssh"), ssh_spectra["Altimetry"].rename("ssh")]
    ax = xplot.plot_spectrum(spectra)
    assert len(ax.get_lines()) == 2
