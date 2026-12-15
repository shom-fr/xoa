"""
Spectral analysis of numpy arrays

The power spectral densities (PSD) are computed along the last axes of the arrays and
normalised so that their integral over the frequencies or wavenumbers equals the
variance of the detrended data (Parseval). Missing values are allowed: the data are
detrended on their valid points, tapered to zero near the missing points (``mask_taper``),
set to zero there, and the PSD is divided by the energy of the taper.

See :mod:`xoa.spectral` for xarray objects.
"""

# Copyright 2020-2026 Shom
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np

#: Kinds of detrending, see :func:`detrend`
DETREND_KINDS = ("none", "constant", "linear")


def _check_detrend_kind(kind):
    if kind is None or kind is False:
        return "none"
    if kind == "mean":
        return "constant"
    if kind not in DETREND_KINDS:
        raise ValueError(f"Invalid detrend kind: {kind!r}. Choose one of {DETREND_KINDS}")
    return kind


def detrend(data, kind="linear", naxes=1):
    """Remove a constant or a linear trend over the last axes, ignoring missing values

    Parameters
    ----------
    data: numpy.ndarray
    kind: {"linear", "constant", "none"}
        ``"linear"`` removes a line in 1D and a plane in 2D, fitted by least squares
        on the valid points; ``"constant"`` (or ``"mean"``) removes the mean.
    naxes: int
        Number of the last axes over which to detrend.

    Return
    ------
    numpy.ndarray
        Detrended data, in double precision, missing where `data` is missing, and
        where there are fewer valid points than the parameters of the trend.
    """
    kind = _check_detrend_kind(kind)
    data = np.asarray(data, dtype="d")
    if kind == "none":
        return data.copy()
    shape = data.shape[-naxes:]
    npix = int(np.prod(shape))
    flat = data.reshape(-1, npix)
    valid = np.isfinite(flat)
    xz = np.where(valid, flat, 0.0)

    # Design matrix: ones, then the normalised positions along each axis
    terms = [np.ones(npix)]
    if kind == "linear":
        for pos in np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing="ij"):
            terms.append(pos.ravel())
    gmat = np.stack(terms, axis=1)  # (npix, nterms)

    mat = np.einsum("pi,pj,rp->rij", gmat, gmat, valid.astype("d"))
    rhs = np.einsum("pi,rp->ri", gmat, xz)
    coefs = np.einsum("rij,rj->ri", np.linalg.pinv(mat), rhs)
    trend = coefs @ gmat.T
    out = np.where(valid, flat - trend, np.nan)
    out[valid.sum(axis=1) < gmat.shape[1]] = np.nan
    return out.reshape(data.shape)


def get_taper(shape, window="hann"):
    """Get a separable taper window

    Parameters
    ----------
    shape: int, tuple of int
    window: str, tuple, None
        Window as accepted by :func:`scipy.signal.get_window`, like ``"hann"`` or
        ``("tukey", 0.25)``. None or ``"boxcar"`` means no tapering.

    Return
    ------
    numpy.ndarray
        Product of the 1D windows of the dimensions, of shape `shape`.
    """
    from scipy.signal import get_window

    shape = (shape,) if np.isscalar(shape) else tuple(shape)
    taper = np.ones(shape)
    if window is None:
        return taper
    for iaxis, n in enumerate(shape):
        win = get_window(window, n, fftbins=True) if n > 1 else np.ones(1)
        taper = taper * win.reshape([n if i == iaxis else 1 for i in range(len(shape))])
    return taper


def get_mask_taper(valid, width, naxes=1):
    """Weights that go smoothly from one inside the valid data to zero at their edges

    They taper the data near the coasts and the gaps, so that filling the missing values
    with zeros does not create discontinuities, whose spectrum would hide the small scales
    of steep spectra.

    Parameters
    ----------
    valid: numpy.ndarray
        Boolean array of the valid points.
    width: int
        Number of points over which the weights rise from zero to one, along each of the
        last `naxes` axes. Zero means no tapering: the weights are `valid`.
    naxes: int

    Return
    ------
    numpy.ndarray
        Weights between zero and one, zero at the missing points.
    """
    weights = valid.astype("d")
    width = int(width)
    if width <= 0 or valid.all():
        return weights
    from scipy.ndimage import convolve1d
    from scipy.signal import get_window

    kernel = get_window("hann", 2 * width + 1, fftbins=False)
    kernel /= kernel.sum()
    smooth = weights
    for axis in range(-naxes, 0):
        smooth = convolve1d(smooth, kernel, axis=axis, mode="nearest")
    # 1/2 at the edges and 1 at `width` points inside: map it to a sin² ramp from 0 to 1
    ramp = np.clip(2 * smooth - 1, 0, 1)
    return np.sin(0.5 * np.pi * ramp) ** 2 * valid


def _psd_last_axes(data, deltas, window, detrend_kind, min_valid, mask_taper=0):
    """One-sided PSD over the last ``len(deltas)`` axes, the last one being halved"""
    naxes = len(deltas)
    shape = data.shape[-naxes:]
    axes = tuple(range(-naxes, 0))
    xdt = detrend(data, detrend_kind, naxes)
    valid = np.isfinite(xdt)
    taper = get_taper(shape, window)
    weights = taper * get_mask_taper(valid, mask_taper, naxes)
    norm = np.sum(weights**2, axis=axes)
    frac = norm / np.sum(taper**2)

    spec = np.fft.rfftn(np.where(valid, xdt, 0.0) * weights, axes=axes)
    psd = np.abs(spec) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        psd *= np.prod(deltas) / norm[(...,) + (None,) * naxes]

    # One-sided along the last axis: double all but the zero and Nyquist frequencies
    nlast = shape[-1]
    stop = None if nlast % 2 else -1
    psd[..., 1:stop] *= 2

    bad = (frac < min_valid) | (norm == 0)
    psd[bad] = np.nan
    return psd


#: Detrending of the differences that matches that of the data when prewhitening
_PREWHITEN_DETREND = {"linear": "constant", "constant": "none", "none": "none"}


def _diff_transfer(k, d):
    """Squared transfer function of a forward difference at wavenumbers `k`"""
    return (2 * np.sin(np.pi * k * d)) ** 2


def get_frequencies(n, d=1.0):
    """Frequencies of a one-sided spectrum of `n` points sampled every `d`"""
    return np.fft.rfftfreq(n, d)


def psd_1d(
    data,
    d=1.0,
    nperseg=None,
    noverlap=None,
    window="hann",
    detrend="linear",
    min_valid=0.8,
    mask_taper=0,
    prewhiten=False,
):
    """Power spectral density along the last axis, with the Welch method

    Parameters
    ----------
    data: numpy.ndarray
        Data sampled regularly along their last axis, possibly with missing values.
    d: float
        Sampling step, which sets the units of the frequencies.
    nperseg: int, None
        Length of the segments, which defaults to the length of the data (no averaging).
    noverlap: int, None
        Overlap of the segments, which defaults to half a segment.
    window: str, tuple, None
        Taper applied to each segment, see :func:`get_taper`.
    detrend: {"linear", "constant", "none"}
        Detrending of each segment, see :func:`detrend`.
    min_valid: float
        Minimal fraction of the taper energy over valid points for a segment to be used.
    mask_taper: int
        Width in points of the taper at the edges of the gaps, see :func:`get_mask_taper`.
    prewhiten: bool
        Compute the spectrum of the differences of the data, then divide it by the transfer
        function of the difference, see :func:`psd_2d`. The segments then hold
        ``nperseg`` differences.

    Return
    ------
    numpy.ndarray
        Frequencies, of size ``nperseg // 2 + 1``, in cycles per unit of `d`.
    numpy.ndarray
        One-sided PSD, the mean over the usable segments, missing when there is none.
        Its integral over the frequencies is the variance of the detrended data.
    """
    data = np.asarray(data, dtype="d")
    detrend = _check_detrend_kind(detrend)
    if prewhiten:
        data = np.diff(data, axis=-1)
        detrend = _PREWHITEN_DETREND[detrend]
    n = data.shape[-1]
    nperseg = n if nperseg is None else min(int(nperseg), n)
    if nperseg < 2:
        raise ValueError("At least two points per segment are needed")
    noverlap = nperseg // 2 if noverlap is None else int(noverlap)
    if not 0 <= noverlap < nperseg:
        raise ValueError("noverlap must be positive and lower than nperseg")
    step = nperseg - noverlap
    segs = np.lib.stride_tricks.sliding_window_view(data, nperseg, axis=-1)[..., ::step, :]
    psd = _psd_last_axes(segs, (d,), window, detrend, min_valid, mask_taper)
    with np.errstate(invalid="ignore"), _ignore_mean_of_empty():
        psd = np.nanmean(psd, axis=-2)
    freqs = get_frequencies(nperseg, d)
    if prewhiten:
        with np.errstate(divide="ignore", invalid="ignore"):
            psd = psd / _diff_transfer(freqs, d)
        psd[..., 0] = 0.0
    return freqs, psd


def psd_2d(
    data,
    dy=1.0,
    dx=1.0,
    window="hann",
    detrend="linear",
    min_valid=0.5,
    mask_taper=0,
    prewhiten=False,
):
    """2D power spectral density over the last two axes ``(y, x)``

    Parameters
    ----------
    data: numpy.ndarray
        Data on a regular grid, possibly with missing values, like land points.
    dy: float
        Grid step along y.
    dx: float
        Grid step along x.
    window: str, tuple, None
        Separable taper, see :func:`get_taper`.
    detrend: {"linear", "constant", "none"}
        ``"linear"`` removes a plane, see :func:`detrend`.
    min_valid: float
        Minimal fraction of the taper energy over valid points, below which the PSD is missing.
    mask_taper: int
        Width in points of the taper along the coasts and the edges of the gaps, see
        :func:`get_mask_taper`. Without it, the coasts leak energy with a spectrum close to
        ``k**-2``, which hides steeper spectra.
    prewhiten: bool
        Compute the spectra of the differences along x and y, which are flatter by two
        powers of k, and divide their sum by the sum of the transfer functions of the
        differences ``(2 sin(pi k d))**2``. The leakage of the coasts and of the window
        is then much weaker for steep spectra, like ``k**-5``. The detrending applies to
        the data: a plane in the data is a constant in the differences. The grid of the
        differences has one point less along each axis.

    Return
    ------
    numpy.ndarray
        Wavenumbers along y, of size ``ny`` (``ny - 1`` with `prewhiten`), in FFT order.
    numpy.ndarray
        Wavenumbers along x, of size ``nx // 2 + 1`` (``(nx - 1) // 2 + 1`` with
        `prewhiten`), positive.
    numpy.ndarray
        PSD, one-sided along x.
    """
    data = np.asarray(data, dtype="d")
    detrend = _check_detrend_kind(detrend)
    if not prewhiten:
        ny, nx = data.shape[-2:]
        psd = _psd_last_axes(data, (dy, dx), window, detrend, min_valid, mask_taper)
        return np.fft.fftfreq(ny, dy), np.fft.rfftfreq(nx, dx), psd

    ddetrend = _PREWHITEN_DETREND[detrend]
    gradx = np.diff(data, axis=-1)[..., :-1, :]
    grady = np.diff(data, axis=-2)[..., :, :-1]
    ny, nx = gradx.shape[-2:]
    psdx = _psd_last_axes(gradx, (dy, dx), window, ddetrend, min_valid, mask_taper)
    psdy = _psd_last_axes(grady, (dy, dx), window, ddetrend, min_valid, mask_taper)
    ky, kx = np.fft.fftfreq(ny, dy), np.fft.rfftfreq(nx, dx)
    transfer = _diff_transfer(ky, dy)[:, None] + _diff_transfer(kx, dx)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        psd = (psdx + psdy) / transfer
    psd[..., 0, 0] = 0.0
    return ky, kx, psd


def get_isotropic_wavenumbers(ny, nx, dy=1.0, dx=1.0):
    """Wavenumbers of the isotropic spectrum of a ``(ny, nx)`` grid

    The bins are as wide as the coarsest wavenumber step, and stop at the largest
    circle inscribed in the spectral domain, so that all directions are sampled.

    Return
    ------
    numpy.ndarray
        Centers of the bins, multiples of the bin width, the first one excluded.
    """
    dk = max(1.0 / (ny * dy), 1.0 / (nx * dx))
    kmax = min(0.5 / dy, 0.5 / dx)
    nbins = int(np.floor(kmax / dk + 0.5))
    return dk * np.arange(1, nbins + 1)


def isotropic_spectrum(psd, ky, kx, k=None):
    """Integrate a 2D PSD over the directions, by annuli

    Parameters
    ----------
    psd: numpy.ndarray
        PSD of :func:`psd_2d`, one-sided along x, of shape ``(..., ny, nkx)``.
    ky: numpy.ndarray
        Wavenumbers along y, in FFT order.
    kx: numpy.ndarray
        Positive wavenumbers along x.
    k: numpy.ndarray, None
        Centers of regular bins, see :func:`get_isotropic_wavenumbers`.

    Return
    ------
    numpy.ndarray
        Centers of the bins.
    numpy.ndarray
        Isotropic PSD ``E(k)``, of shape ``(..., nk)``, whose integral over `k` is the
        variance of the field in the annuli.
    """
    ny = ky.size
    nx = 2 * (kx.size - 1) if kx.size > 1 else 1
    if k is None:
        dy = 1.0 / (ny * abs(ky[1])) if ny > 1 else 1.0
        dx = 1.0 / (nx * kx[1]) if kx.size > 1 else 1.0
        k = get_isotropic_wavenumbers(ny, nx, dy, dx)
    dk = k[1] - k[0] if k.size > 1 else k[0]
    dky = abs(ky[1] - ky[0]) if ny > 1 else 1.0
    dkx = kx[1] - kx[0] if kx.size > 1 else 1.0

    kk = np.hypot(ky[:, None], kx[None, :]).ravel()
    ibin = np.floor(kk / dk + 0.5).astype(int) - 1  # bin i is centered on k[i]
    inside = (ibin >= 0) & (ibin < k.size)
    weights = np.zeros((kk.size, k.size))
    weights[np.flatnonzero(inside), ibin[inside]] = dkx * dky / dk

    flat = psd.reshape(psd.shape[:-2] + (-1,))
    return k, flat @ weights


def fit_power_law(k, psd, kmin=None, kmax=None):
    """Fit ``psd = a * k ** slope`` by least squares in log-log space along the last axis

    Parameters
    ----------
    k: numpy.ndarray
        Frequencies or wavenumbers, 1D.
    psd: numpy.ndarray
        Spectra, with `k` along their last axis.
    kmin, kmax: float, None
        Range of the fit, inclusive.

    Return
    ------
    numpy.ndarray
        Slopes, missing where fewer than two positive points are in the range.
    numpy.ndarray
        Decimal logarithm of the factors ``a``.
    """
    k = np.asarray(k, dtype="d")
    psd = np.asarray(psd, dtype="d")
    inrange = k > 0
    if kmin is not None:
        inrange &= k >= kmin
    if kmax is not None:
        inrange &= k <= kmax
    with np.errstate(divide="ignore", invalid="ignore"):
        logk = np.where(inrange, np.log10(np.where(k > 0, k, 1.0)), np.nan)
        logp = np.log10(np.where(psd > 0, psd, np.nan))
    valid = np.isfinite(logp) & np.isfinite(logk)
    count = valid.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm = np.where(valid, logk, 0).sum(axis=-1) / count
        ym = np.where(valid, logp, 0).sum(axis=-1) / count
        xa = np.where(valid, logk - xm[..., None], 0)
        ya = np.where(valid, logp - ym[..., None], 0)
        slope = (xa * ya).sum(axis=-1) / (xa**2).sum(axis=-1)
        intercept = ym - slope * xm
    slope = np.where(count >= 2, slope, np.nan)
    intercept = np.where(count >= 2, intercept, np.nan)
    return slope, intercept


class _ignore_mean_of_empty:
    """Silence the warning of :func:`numpy.nanmean` over all-missing slices"""

    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)

    def __exit__(self, *args):
        return self._ctx.__exit__(*args)
