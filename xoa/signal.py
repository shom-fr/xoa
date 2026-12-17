"""
Signal processing of xarray objects

- :func:`detrend`: remove a mean, a line or a plane along dimensions, ignoring the
  missing values, like the gaps of a time series or the land points of a field.

See :mod:`xoa.core.signal` for the numpy engine.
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

import xarray as xr

from . import coords as xcoords
from . import exceptions
from .core import signal as csignal

#: Kinds of detrending, see :func:`detrend`
DETREND_KINDS = csignal.DETREND_KINDS


def detrend(obj, dims=None, kind="linear"):
    """Remove a constant or a linear trend along dimensions, ignoring missing values

    Parameters
    ----------
    obj: xarray.DataArray, xarray.Dataset
        Data, possibly with missing values. The variables of a dataset that lack the
        dimensions `dims` are copied.
    dims: str, list of str, None
        Dimensions of the trend, which default to the time dimension. With two
        dimensions, like y and x, a linear trend is a plane.
    kind: {"linear", "constant", "none"}
        ``"linear"`` removes a line, or a plane over two dimensions, fitted by least
        squares on the valid points; ``"constant"`` (or ``"mean"``) removes the mean.

    Return
    ------
    xarray.DataArray, xarray.Dataset
        Detrended data, with the coordinates and attributes of `obj`, missing where
        `obj` is missing, and where there are fewer valid points than the parameters of
        the trend. Lazy for dask arrays.

    Example
    -------
    .. ipython:: python

        @suppress
        import numpy as np, xarray as xr
        from xoa.signal import detrend
        time = xr.date_range("2024-01-01", periods=6, freq="D")
        temp = xr.DataArray([10.0, 11.0, np.nan, 13.0, 14.5, 15.0], dims="time",
                            coords={"time": time})
        detrend(temp)

    See also
    --------
    xoa.core.signal.detrend
    """
    if dims is None:
        dims = xcoords.get_tdim(obj, errors="ignore")
        if dims is None:
            raise exceptions.XoaError("Cannot infer the time dimension: please specify dims")
    dims = [dims] if isinstance(dims, str) else list(dims)
    missing = [dim for dim in dims if dim not in obj.dims]
    if missing:
        raise exceptions.XoaError(f"Unknown dimensions: {missing}")
    kind = csignal._check_detrend_kind(kind)

    from .parallel import apply_ufunc_over_dims

    out = apply_ufunc_over_dims(
        csignal.detrend,
        obj,
        dims,
        dims,
        tuple(obj.sizes[dim] for dim in dims),
        kind=kind,
        naxes=len(dims),
    )
    out = out.assign_coords(
        {name: coord for name, coord in obj.coords.items() if name not in out.coords}
    )
    if isinstance(out, xr.DataArray):
        out.name = obj.name
        out.attrs.update(obj.attrs)
    else:
        out.attrs.update(obj.attrs)
        for name, da in out.variables.items():
            if name in obj.variables:
                da.attrs.update(obj[name].attrs)
    return out
