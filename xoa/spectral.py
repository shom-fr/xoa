"""
Spectral analysis of xarray objects

- :func:`frequency_spectrum`: power spectral density in time, or along any regular
  dimension, with the Welch method, like for the currents or temperature of a mooring.
- :func:`wavenumber_spectrum`: isotropic or 2D power spectral density of horizontal
  fields, like the sea surface height of a model or of altimetry.
- :func:`spectral_slope`: slope of a spectrum in log-log space over a range, to diagnose
  the energy cascade (like ``k^-5`` or ``k^-11/3`` for the sea surface height).
- :func:`band_variance`: variance in bands of frequencies or wavenumbers, to compare the
  energy of two datasets at different scales, and :func:`get_bands` to read them back.
- :func:`get_spectral_dim`, :func:`get_sampling_step` and :func:`get_psd_units`: helpers
  to find the spectral dimension, the regular step of a coordinate and the units of
  spectra.

The spectra are normalised so that their integral is the variance of the detrended data.
Missing values, like land points or gaps, are filled with zeros after detrending and
tapering, and the spectra are corrected for the missing energy of the taper. To avoid the
leakage of the discontinuities at the coasts towards the small scales, the data are also
tapered to zero along the coasts (``mask_taper``). The wavenumber spectra are also
prewhitened by default: they are computed from the gradients and corrected for the transfer
function of the differences, which makes the slopes of steep spectra, like ``k**-5``,
robust to coastlines.

See :mod:`xoa.core.spectral` for the numpy engine.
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

import datetime
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from . import coords as xcoords
from . import exceptions
from . import meta as xmeta
from .core import spectral as cspectral

#: Units of the frequencies of time series, and their sampling step in seconds
FREQUENCY_UNITS = {"cpd": 86400.0, "cph": 3600.0, "cps": 1.0}

#: Units of the wavenumbers, and their length in meters
WAVENUMBER_UNITS = {"cpkm": 1000.0, "cpm": 1.0}

#: Relative tolerance on the regularity of a sampling step
STEP_RTOL = 0.01


def _get_dim(obj, dim, getter, what):
    """`dim`, or the dimension that `getter` finds, like :func:`xoa.coords.get_tdim`"""
    dim = dim if dim is not None else getter(obj, errors="ignore")
    if dim is None:
        raise exceptions.XoaError(f"Cannot infer the {what} dimension: please specify it")
    return dim


def get_sampling_step(coord, units=None):
    """Regular sampling step of a 1D coordinate, and the units of its frequencies

    Parameters
    ----------
    coord: xarray.DataArray
        1D coordinate, like time.
    units: str, None
        Units of the frequencies of time coordinates: ``"cpd"`` (cycles per day, the
        default), ``"cph"`` or ``"cps"``, see :data:`FREQUENCY_UNITS`.
        The frequencies of the other coordinates are in cycles per units of the
        coordinate.

    Return
    ------
    float
        The step, in days, hours or seconds for time coordinates depending on `units`,
        and in the units of the coordinate otherwise.
    str
        The units of the frequencies.

    Raises
    ------
    xoa.exceptions.XoaError
        If the coordinate has fewer than two points or is not regular, within
        :data:`STEP_RTOL`: resample it first.

    Example
    -------
    .. ipython:: python

        @suppress
        import xarray as xr
        from xoa.spectral import get_sampling_step
        time = xr.date_range("2024-01-01", periods=48, freq="h")
        get_sampling_step(xr.DataArray(time, dims="time", name="time"), "cph")
    """
    values = coord.values
    if values.size < 2:
        raise exceptions.XoaError(f"Too few points along {coord.name} for a spectrum")
    if np.issubdtype(values.dtype, np.datetime64) or np.issubdtype(values.dtype, np.timedelta64):
        units = units or "cpd"
        if units not in FREQUENCY_UNITS:
            raise ValueError(f"Invalid frequency units {units!r}: {list(FREQUENCY_UNITS)}")
        steps = np.diff(values).astype("m8[ns]").astype("d") * 1e-9 / FREQUENCY_UNITS[units]
    else:
        steps = np.diff(values.astype("d"))
        units = units or ("cycles per " + coord.attrs["units"] if "units" in coord.attrs else "")
    step = float(np.median(steps))
    if step <= 0 or np.any(np.abs(steps - step) > STEP_RTOL * abs(step)):
        raise exceptions.XoaError(
            f"The sampling along {coord.name} is not regular: resample it first"
        )
    return step, units


def get_psd_units(data_units, spectral_units=None):
    """Units of a power spectral density, from those of the data and of the frequencies

    Parameters
    ----------
    data_units: str, None
    spectral_units: str, None
        Units of the frequencies or wavenumbers, like ``"cpd"`` or ``"cpkm"``.

    Return
    ------
    str, None
        CF-like units, or None without `data_units`.

    Example
    -------
    .. ipython:: python

        @suppress
        from xoa.spectral import get_psd_units
        get_psd_units("m", "cpkm")
        get_psd_units("m s-1", "cycles per m")
    """
    return xmeta.units_divide(xmeta.units_power(data_units, 2), spectral_units)


#: Long name of the spectra, followed by that of their data
_PSD_LONG_NAME = "Power spectral density"


def _transformed(obj, dims):
    """Names of the variables of a dataset that have the dimensions `dims`"""
    if isinstance(obj, xr.DataArray):
        return None
    return [name for name, da in obj.data_vars.items() if set(dims) <= set(da.dims)]


def _finalize(out, obj, units, dims):
    """Set the attributes of the spectra along `dims` of `obj`

    See :func:`xoa.meta.assign_derived_attrs`.
    """
    return xmeta.assign_derived_attrs(
        out,
        obj,
        _PSD_LONG_NAME,
        names=_transformed(obj, dims),
        units=lambda u: get_psd_units(u, units),
    )


def _apply(func, obj, dims, out_dims, out_sizes, **kwargs):
    from .parallel import apply_ufunc_over_dims

    return apply_ufunc_over_dims(func, obj, dims, out_dims, out_sizes, dtype="d", **kwargs)


def _as_npoints(length, step, units, name):
    """Number of points of a length, possibly a duration, sampled every `step`"""
    if length is None:
        return None
    # Note that numpy.timedelta64 is a numpy.integer
    if not isinstance(length, (str, np.timedelta64, datetime.timedelta)):
        return int(length)
    if units not in FREQUENCY_UNITS:
        raise exceptions.XoaError(f"{name} can be a duration only along a time coordinate")
    seconds = pd.Timedelta(length).total_seconds()
    return int(round(seconds / (step * FREQUENCY_UNITS[units])))


def frequency_spectrum(
    obj,
    dim=None,
    nperseg=None,
    noverlap=None,
    window="hann",
    detrend="linear",
    min_valid=0.8,
    mask_taper=0,
    prewhiten=False,
    units=None,
    out_dim="frequency",
):
    """Power spectral density along a regular dimension, like time, with the Welch method

    Parameters
    ----------
    obj: xarray.DataArray, xarray.Dataset
        Data regularly sampled along `dim`, possibly with gaps (missing values).
        The variables of a dataset that lack `dim` are copied.
    dim: str, None
        Dimension of the spectrum, which defaults to the time dimension.
    nperseg: int, str, numpy.timedelta64, datetime.timedelta, None
        Length of the Welch segments, which defaults to all the points: a number of
        points, or a duration for time coordinates, like ``"15D"``.
        Shorter segments reduce the noise of the spectrum and its resolution.
    noverlap: int, str, numpy.timedelta64, datetime.timedelta, None
        Overlap of the segments, as a number of points or a duration, which defaults to
        half a segment.
    window: str, tuple, None
        Taper of the segments, see :func:`xoa.core.spectral.get_taper`.
    detrend: {"linear", "constant", "none"}
        Detrending of each segment.
    min_valid: float
        Minimal fraction of valid data in a segment, weighted by the taper.
    mask_taper: int
        Width in points of a taper at the edges of the gaps, see
        :func:`xoa.core.spectral.get_mask_taper`, useful for steep spectra.
    prewhiten: bool
        Compute the spectrum of the differences, then correct it, see
        :func:`xoa.core.spectral.psd_1d`: more robust for steep (red) spectra.
    units: str, None
        Units of the frequencies for time coordinates: ``"cpd"`` (cycles per day,
        the default), ``"cph"`` or ``"cps"``. They follow the units of the
        coordinate otherwise.
    out_dim: str
        Name of the frequency dimension.

    Return
    ------
    xarray.DataArray, xarray.Dataset
        One-sided spectra, whose integral over the frequencies is the variance.
        The zero frequency is excluded.

    Example
    -------
    .. ipython:: python

        @suppress
        import numpy as np, xarray as xr
        from xoa.spectral import frequency_spectrum
        time = xr.date_range("2024-01-01", periods=24 * 60, freq="h")
        t = np.arange(time.size)
        temp = xr.DataArray(np.sin(2 * np.pi * t / 12.42), dims="time", coords={"time": time})
        spec = frequency_spectrum(temp, nperseg="15D")
        float(spec.frequency[spec.argmax("frequency")])  # M2 in cycles per day
    """
    dim = _get_dim(obj, dim, xcoords.get_tdim, "time")
    if dim not in obj.coords:
        raise exceptions.XoaError(f"The dimension {dim} has no coordinate")
    step, units = get_sampling_step(obj[dim], units)
    n = obj.sizes[dim] - bool(prewhiten)
    nperseg = _as_npoints(nperseg, step, units, "nperseg")
    noverlap = _as_npoints(noverlap, step, units, "noverlap")
    nperseg = n if nperseg is None else min(nperseg, n)
    if nperseg < 2:
        raise exceptions.XoaError("The segments must have at least two points")
    freqs = cspectral.get_frequencies(nperseg, step)

    def func(data, **kwargs):
        return cspectral.psd_1d(data, step, **kwargs)[1]

    out = _apply(
        func,
        obj,
        [dim],
        [out_dim],
        (freqs.size,),
        nperseg=nperseg,
        noverlap=noverlap,
        window=window,
        detrend=detrend,
        min_valid=min_valid,
        mask_taper=mask_taper,
        prewhiten=prewhiten,
    )
    out = out.assign_coords(
        {out_dim: (out_dim, freqs, {"long_name": "Frequency", "units": units})}
    ).isel({out_dim: slice(1, None)})
    if units in FREQUENCY_UNITS:
        out = out.assign_coords(
            period=(out_dim, 1.0 / out[out_dim].values, {"long_name": "Period", "units": units[2:]})
        )
    return _finalize(out, obj, units, [dim])


def _get_grid_steps(obj, xdim, ydim, dx, dy, units):
    """Mean grid steps in units of length, from the coordinates if not provided"""
    if dx is None or dy is None:
        from .grid import get_dx_dy

        try:
            gdx, gdy = get_dx_dy(obj)
        except Exception as exc:
            raise exceptions.XoaError(
                "Cannot compute the grid steps from the longitudes and latitudes: "
                "please provide dx and dy"
            ) from exc
        for name, res in (("x", gdx), ("y", gdy)):
            vals = res.values[np.isfinite(res.values)]
            med = np.median(vals)
            if vals.size and (vals.max() - vals.min()) > 0.2 * med:
                warnings.warn(
                    f"The grid step along {name} varies by more than 20%: "
                    "the spectrum assumes its median value",
                    exceptions.XoaWarning,
                    stacklevel=3,
                )
        dx = float(np.median(gdx)) if dx is None else dx
        dy = float(np.median(gdy)) if dy is None else dy
    scale = WAVENUMBER_UNITS[units]
    return dx / scale, dy / scale


def wavenumber_spectrum(
    obj,
    xdim=None,
    ydim=None,
    dx=None,
    dy=None,
    isotropic=True,
    window="hann",
    detrend="linear",
    min_valid=0.5,
    mask_taper=3,
    prewhiten=True,
    units="cpkm",
    out_dim="wavenumber",
):
    """Horizontal power spectral density of fields on a regular grid

    Parameters
    ----------
    obj: xarray.DataArray, xarray.Dataset
        Fields with x and y dimensions, possibly with missing values like land points.
        The other dimensions, like time, are kept: average the spectra over them afterwards.
    xdim, ydim: str, None
        Horizontal dimensions, inferred by default.
    dx, dy: float, None
        Grid steps in meters, which default to the median grid steps computed from the
        longitudes and latitudes. A warning is emitted if they vary by more than 20%.
    isotropic: bool
        Integrate over the directions, see :func:`xoa.core.spectral.isotropic_spectrum`.
        Otherwise, return the 2D spectrum, one-sided along x.
    window: str, tuple, None
        Separable 2D taper, see :func:`xoa.core.spectral.get_taper`.
    detrend: {"linear", "constant", "none"}
        ``"linear"`` removes a plane, like the large scale slope of the sea surface height.
    min_valid: float
        Minimal fraction of valid data in a field, weighted by the taper.
    mask_taper: int
        Width in points of a taper along the coasts and the edges of the gaps, see
        :func:`xoa.core.spectral.get_mask_taper`. Without it (0), the coastlines leak
        energy with a spectrum close to ``k**-2``, which hides steeper spectra, like the
        ``k**-5`` of the quasi-geostrophic sea surface height.
    prewhiten: bool
        Compute the spectra of the gradients, then correct them, see
        :func:`xoa.core.spectral.psd_2d`. It is the most effective protection against the
        leakage of the coasts and of the window for steep spectra. The spectra are then
        computed on a grid of one point less along x and y.
    units: {"cpkm", "cpm"}
        Units of the wavenumbers: cycles per km or per m.
    out_dim: str
        Name of the isotropic wavenumber dimension, or prefix of the 2D ones,
        suffixed with ``_y`` and ``_x``.

    Return
    ------
    xarray.DataArray, xarray.Dataset
        Spectra, whose integral over the wavenumbers is the variance, with a
        ``wavelength`` coordinate when isotropic.
    """
    if units not in WAVENUMBER_UNITS:
        raise ValueError(f"Invalid wavenumber units {units!r}: {list(WAVENUMBER_UNITS)}")
    xdim = _get_dim(obj, xdim, xcoords.get_xdim, "x")
    ydim = _get_dim(obj, ydim, xcoords.get_ydim, "y")
    dx, dy = _get_grid_steps(obj, xdim, ydim, dx, dy, units)
    ny, nx = obj.sizes[ydim] - bool(prewhiten), obj.sizes[xdim] - bool(prewhiten)
    if ny < 2 or nx < 2:
        raise exceptions.XoaError("Too few points along x and y")
    kwargs = dict(
        window=window,
        detrend=detrend,
        min_valid=min_valid,
        mask_taper=mask_taper,
        prewhiten=prewhiten,
    )
    long_units = {"cpkm": "km", "cpm": "m"}[units]

    if isotropic:
        knum = cspectral.get_isotropic_wavenumbers(ny, nx, dy, dx)

        def func(data, **kwargs):
            ky, kx, psd = cspectral.psd_2d(data, dy, dx, **kwargs)
            return cspectral.isotropic_spectrum(psd, ky, kx, knum)[1]

        out = _apply(func, obj, [ydim, xdim], [out_dim], (knum.size,), **kwargs)
        out = out.assign_coords(
            {
                out_dim: (out_dim, knum, {"long_name": "Wavenumber", "units": units}),
                "wavelength": (
                    out_dim,
                    1.0 / knum,
                    {"long_name": "Wavelength", "units": long_units},
                ),
            }
        )
    else:
        ky = np.fft.fftshift(np.fft.fftfreq(ny, dy))
        kx = np.fft.rfftfreq(nx, dx)
        ydim_out, xdim_out = f"{out_dim}_y", f"{out_dim}_x"

        def func(data, **kwargs):
            return np.fft.fftshift(cspectral.psd_2d(data, dy, dx, **kwargs)[2], axes=-2)

        out = _apply(func, obj, [ydim, xdim], [ydim_out, xdim_out], (ny, kx.size), **kwargs)
        out = out.assign_coords(
            {
                ydim_out: (ydim_out, ky, {"long_name": "Wavenumber along y", "units": units}),
                xdim_out: (xdim_out, kx, {"long_name": "Wavenumber along x", "units": units}),
            }
        )
    return _finalize(out, obj, units, [ydim, xdim])


def get_spectral_dim(spec, dim=None):
    """Spectral dimension of spectra

    Parameters
    ----------
    spec: xarray.DataArray, xarray.Dataset
        Spectra, like those of :func:`frequency_spectrum` or :func:`wavenumber_spectrum`.
    dim: str, None
        Returned as is when not None.

    Return
    ------
    str
        `dim`, else ``wavenumber`` or ``frequency``, else the only dimension of a 1D
        array.

    Raises
    ------
    xoa.exceptions.XoaError
        If the dimension cannot be inferred.
    """
    if dim is not None:
        return dim
    for name in ("wavenumber", "frequency"):
        if name in spec.dims:
            return name
    if isinstance(spec, xr.DataArray) and spec.ndim == 1:
        return spec.dims[0]
    raise exceptions.XoaError("Cannot infer the spectral dimension: please specify it")


def spectral_slope(spec, kmin=None, kmax=None, dim=None):
    """Slope of spectra in log-log space, fitted by least squares over a range

    Parameters
    ----------
    spec: xarray.DataArray, xarray.Dataset
        Spectra, like those of :func:`frequency_spectrum` or :func:`wavenumber_spectrum`.
    kmin, kmax: float, None
        Range of the fit, in the units of the spectral coordinate.
    dim: str, None
        Spectral dimension, ``wavenumber`` or ``frequency`` by default.

    Return
    ------
    xarray.DataArray, xarray.Dataset
        Slopes, without the spectral dimension, with the range of the fit in their
        ``kmin`` and ``kmax`` attributes, NaN meaning unbounded.

    Example
    -------
    The surface quasi-geostrophic and interior quasi-geostrophic regimes give slopes of
    about -11/3 and -5 for the sea surface height in the mesoscale range::

        spec = wavenumber_spectrum(ds.ssh).mean("time")
        spectral_slope(spec, kmin=1 / 250, kmax=1 / 70)
    """
    dim = get_spectral_dim(spec, dim)
    k = spec[dim].values

    def func(data):
        return cspectral.fit_power_law(k, data, kmin, kmax)[0]

    from .parallel import apply_ufunc_ctl

    out = apply_ufunc_ctl(
        func,
        spec,
        input_core_dims=[[dim]],
        dask="parallelized",
        output_dtypes=["d"],
        keep_attrs=False,
        on_missing_core_dim="copy",
    )
    names = _transformed(spec, [dim])
    out = xmeta.assign_derived_attrs(out, spec, "Spectral slope", names=names)
    bounds = {
        "kmin": np.nan if kmin is None else float(kmin),
        "kmax": np.nan if kmax is None else float(kmax),
    }
    for da in [out] if names is None else [out[name] for name in names]:
        da.attrs.update(bounds)
    return out


def band_variance(spec, bands, dim=None, band_dim="band"):
    """Integrate spectra over bands of frequencies or wavenumbers

    Parameters
    ----------
    spec: xarray.DataArray, xarray.Dataset
        Spectra on a regular spectral coordinate, like those of :func:`frequency_spectrum`
        or :func:`wavenumber_spectrum`.
    bands: dict, list of tuple
        Bands as a dict of names to ``(kmin, kmax)``, or a list of ``(kmin, kmax)``.
        The bounds are in the units of the spectral coordinate, kmin is inclusive and kmax
        exclusive, and None means unbounded.
    dim: str, None
        Spectral dimension, ``wavenumber`` or ``frequency`` by default.
    band_dim: str
        Name of the band dimension of the result.

    Return
    ------
    xarray.DataArray, xarray.Dataset
        Variance in each band, with ``kmin`` and ``kmax`` coordinates.

    Example
    -------
    ::

        bands = {"large": (None, 1 / 300), "meso": (1 / 300, 1 / 50), "submeso": (1 / 50, None)}
        band_variance(wavenumber_spectrum(ds.ssh).mean("time"), bands)

    See also
    --------
    get_bands
    """
    dim = get_spectral_dim(spec, dim)
    if not isinstance(bands, dict):
        bands = {f"{lo}-{hi}": (lo, hi) for lo, hi in bands}
    names = _transformed(spec, [dim])
    k = spec[dim]
    dk = xr.DataArray(np.gradient(k.values), dims=dim) if k.size > 1 else xr.ones_like(k)
    work = spec if names is None else spec[names]
    out = []
    for lo, hi in bands.values():
        mask = xr.ones_like(k, dtype=bool)
        if lo is not None:
            mask &= k >= lo
        if hi is not None:
            mask &= k < hi
        out.append((work * dk).where(mask).sum(dim, min_count=1, keep_attrs=False))
    out = xr.concat(out, band_dim, coords="minimal", compat="override")
    nan = np.nan
    out = out.assign_coords(
        {
            band_dim: list(bands),
            "kmin": (band_dim, [nan if lo is None else lo for lo, _ in bands.values()]),
            "kmax": (band_dim, [nan if hi is None else hi for _, hi in bands.values()]),
        }
    )
    out = out.drop_vars(
        [c for c in ("wavelength", "period") if c in out.coords and dim in out[c].dims]
    )

    # The variance in a band is the integral of the spectrum over it, a variance of
    # the source of the spectrum
    def get_attrs(da):
        attrs = dict(da.attrs)
        long_name = attrs.get("long_name", "")
        if long_name.startswith(_PSD_LONG_NAME + " of "):
            attrs["long_name"] = long_name[len(_PSD_LONG_NAME + " of ") :]
        attrs.setdefault("long_name", da.name)
        return xmeta.get_derived_attrs(
            attrs,
            "Variance in band",
            units=lambda u: xmeta.units_multiply(u, k.attrs.get("units")),
        )

    if names is None:
        return out.rename(spec.name).assign_attrs(get_attrs(spec))
    for name in names:
        out[name].attrs = get_attrs(spec[name])
    others = {name: da for name, da in spec.data_vars.items() if name not in names}
    return out.assign(others).assign_attrs(spec.attrs)


def get_bands(var, band_dim="band"):
    """Bands of the variances of :func:`band_variance`

    Parameters
    ----------
    var: xarray.DataArray, xarray.Dataset
        Variances with the ``kmin`` and ``kmax`` coordinates along `band_dim`.
    band_dim: str

    Return
    ------
    dict
        Names of the bands mapped to ``(kmin, kmax)``, None meaning unbounded, like the
        `bands` of :func:`band_variance` and of :func:`xoa.plot.add_spectral_bands`.

    Example
    -------
    .. ipython:: python

        @suppress
        import numpy as np, xarray as xr
        from xoa.spectral import band_variance, get_bands
        k = np.linspace(0.01, 1, 100)
        spec = xr.DataArray(k**-3, dims="wavenumber", coords={"wavenumber": k})
        get_bands(band_variance(spec, {"large": (None, 0.1), "small": (0.1, None)}))
    """
    for name in ("kmin", "kmax"):
        if name not in var.coords or var[name].dims != (band_dim,):
            raise exceptions.XoaError(f"The variances have no {name} coordinate along {band_dim}")

    def bound(value):
        return None if np.isnan(value) else float(value)

    return {
        str(name): (bound(lo), bound(hi))
        for name, lo, hi in zip(
            var[band_dim].values, var["kmin"].values, var["kmax"].values, strict=True
        )
    }
