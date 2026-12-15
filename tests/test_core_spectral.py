"""Unit tests for xoa.core.spectral."""

import numpy as np
import pytest

from xoa.core import spectral as cspectral


def power_law_field(slope, ny=256, nx=256, seed=0):
    """Random 2D field whose isotropic spectrum is proportional to ``k**slope``"""
    rng = np.random.default_rng(seed)
    ky = np.fft.fftfreq(ny)
    kx = np.fft.fftfreq(nx)
    kk = np.hypot(ky[:, None], kx[None, :])
    kk[0, 0] = 1.0
    # E(k) = 2 pi k P(k) and P = |amp|**2
    amp = kk ** ((slope - 1) / 2)
    amp[0, 0] = 0.0
    phase = np.exp(2j * np.pi * rng.random((ny, nx)))
    return np.real(np.fft.ifft2(amp * phase))


@pytest.mark.parametrize("kind", ["constant", "linear"])
def test_detrend_removes_plane(kind):
    plane = np.add.outer(np.arange(20.0), 3 * np.arange(30.0)) + 5
    plane[2:5, 3:9] = np.nan
    out = cspectral.detrend(plane, kind, naxes=2)
    assert np.isnan(out[3, 4])
    if kind == "linear":
        np.testing.assert_allclose(out[np.isfinite(out)], 0, atol=1e-10)
    else:
        np.testing.assert_allclose(np.nanmean(out), 0, atol=1e-10)


def test_detrend_too_few_points():
    data = np.full((2, 5), np.nan)
    data[0] = np.arange(5.0)
    data[1, 0] = 1.0
    out = cspectral.detrend(data, "linear")
    np.testing.assert_allclose(out[0], 0, atol=1e-12)
    assert np.isnan(out[1]).all()


def test_detrend_invalid():
    with pytest.raises(ValueError):
        cspectral.detrend(np.ones(4), "quadratic")


def test_psd_1d_parseval_white_noise():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((4, 8192))
    d = 0.5
    freqs, psd = cspectral.psd_1d(data, d, nperseg=512)
    assert freqs.size == 257
    df = freqs[1] - freqs[0]
    np.testing.assert_allclose(psd.sum(axis=-1) * df, data.var(axis=-1), rtol=0.05)
    # One-sided white noise level: 2 * variance * d
    np.testing.assert_allclose(psd[:, 5:-5].mean(), 2 * d, rtol=0.05)


def test_psd_1d_peak_with_gaps():
    hours = np.arange(24 * 60.0)
    data = np.cos(2 * np.pi * hours / 12.42)
    data[100:150] = np.nan
    data[800:820] = np.nan
    freqs, psd = cspectral.psd_1d(data, 1 / 24, nperseg=24 * 15)  # cycles per day
    assert abs(freqs[np.nanargmax(psd)] - 24 / 12.42) < freqs[1]
    np.testing.assert_allclose(np.nansum(psd) * freqs[1], 0.5, rtol=0.1)


def test_psd_1d_min_valid():
    data = np.full(100, np.nan)
    data[:10] = 1.0
    psd = cspectral.psd_1d(data, nperseg=100)[1]
    assert np.isnan(psd).all()


def test_psd_1d_bad_segments():
    with pytest.raises(ValueError):
        cspectral.psd_1d(np.ones(10), nperseg=4, noverlap=4)


def test_psd_2d_parseval():
    data = power_law_field(-3)
    ky, kx, psd = cspectral.psd_2d(data, 2.0, 3.0, window=None, detrend="none")
    assert psd.shape == (256, 129)
    np.testing.assert_allclose(psd.sum() * kx[1] * abs(ky[1]), data.var(), rtol=1e-6)


@pytest.mark.parametrize("slope", [-3.0, -5.0, -11 / 3])
def test_isotropic_slope(slope):
    data = power_law_field(slope)
    ky, kx, psd = cspectral.psd_2d(data, window=None, detrend="none")
    k, spec = cspectral.isotropic_spectrum(psd, ky, kx)
    np.testing.assert_allclose(spec.sum() * (k[1] - k[0]), data.var(), rtol=0.05)
    fitted = cspectral.fit_power_law(k, spec, 0.02, 0.3)[0]
    assert abs(fitted - slope) < 0.1


def test_isotropic_slope_with_land():
    data = power_law_field(-3)
    data[:60, :40] = np.nan
    ky, kx, psd = cspectral.psd_2d(data)
    k, spec = cspectral.isotropic_spectrum(psd, ky, kx)
    assert abs(cspectral.fit_power_law(k, spec, 0.02, 0.3)[0] + 3) < 0.15


@pytest.mark.parametrize("slope", [-5.0, -11 / 3, -2.0])
def test_prewhiten_steep_spectrum_with_land(slope):
    data = power_law_field(slope)
    data[:80, :60] = np.nan  # a large rectangular land block
    ky, kx, psd = cspectral.psd_2d(data)
    k, spec = cspectral.isotropic_spectrum(psd, ky, kx)
    raw = cspectral.fit_power_law(k, spec, 0.02, 0.2)[0]
    ky, kx, psd = cspectral.psd_2d(data, prewhiten=True, mask_taper=3)
    k, spec = cspectral.isotropic_spectrum(psd, ky, kx)
    assert abs(cspectral.fit_power_law(k, spec, 0.02, 0.2)[0] - slope) < 0.15
    if slope == -5:
        assert raw > -3  # without prewhitening, the coast leakage hides the slope


def test_prewhiten_same_level():
    data = power_law_field(-3)
    ky, kx, psd = cspectral.psd_2d(data)
    k, ref = cspectral.isotropic_spectrum(psd, ky, kx)
    ky, kx, psd = cspectral.psd_2d(data, prewhiten=True)
    kp, spec = cspectral.isotropic_spectrum(psd, ky, kx)
    ratio = np.interp(k[5:100], kp, spec) / ref[5:100]
    np.testing.assert_allclose(np.median(ratio), 1, rtol=0.1)


def test_prewhiten_1d():
    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.standard_normal((8, 4096)), axis=-1)  # f**-2
    walk[:, 1000:1100] = np.nan
    freqs, psd = cspectral.psd_1d(walk, nperseg=512, prewhiten=True, min_valid=0.5)
    slope = cspectral.fit_power_law(freqs, psd.mean(axis=0), 0.01, 0.2)[0]
    assert abs(slope + 2) < 0.15
    assert psd[..., 0].max() == 0


def test_get_mask_taper():
    valid = np.ones((30, 30), dtype=bool)
    valid[:, :10] = False
    weights = cspectral.get_mask_taper(valid, 5, naxes=2)
    assert (weights[:, :10] == 0).all()
    assert weights[15, 10] < 0.1 and weights[15, 25] == 1
    assert (np.diff(weights[15, 10:20]) >= 0).all()
    np.testing.assert_array_equal(cspectral.get_mask_taper(valid, 0), valid)


def test_isotropic_wavenumbers():
    k = cspectral.get_isotropic_wavenumbers(100, 50, 1.0, 2.0)
    np.testing.assert_allclose(k[0], 0.01)
    assert k[-1] <= 0.25 + 1e-12


def test_fit_power_law_batch_and_missing():
    k = np.linspace(0.01, 1, 50)
    psd = np.stack([3 * k**-2, k**-4, np.full_like(k, np.nan)])
    slope, intercept = cspectral.fit_power_law(k, psd)
    np.testing.assert_allclose(slope[:2], [-2, -4])
    np.testing.assert_allclose(intercept[0], np.log10(3))
    assert np.isnan(slope[2])


def test_get_taper():
    taper = cspectral.get_taper((4, 6), "hann")
    assert taper.shape == (4, 6)
    assert taper[0].max() == 0
    np.testing.assert_array_equal(cspectral.get_taper(5, None), 1)
