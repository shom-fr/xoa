"""Apply numpy functions to xarray objects under the parallel control

:func:`apply_ufunc_ctl` is the only way to call :func:`xarray.apply_ufunc` in xoa.
The :class:`~xoa.core.parallel.ParallelControl` itself, which has no xarray, is in
:mod:`xoa.core.parallel` and re-exported here.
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
import functools

import xarray as xr

from . import exceptions
from .core import num
from .core.parallel import ParallelControl, get_active_control, get_control, wrap_lazy  # noqa

__all__ = ["apply_ufunc_ctl", "apply_along_dims", "ParallelControl", "get_control"]


def apply_ufunc_ctl(func, *args, input_core_dims=None, output_dtypes=None, **kwargs):
    """Apply a numpy function to the blocks of data arrays, under the parallel control

    This is the only way to call :func:`xarray.apply_ufunc` in xoa: when an argument holds
    dask arrays, `func` is wrapped with the active
    :class:`~xoa.core.parallel.ParallelControl` (or the one of the options), which limits the
    number of simultaneous kernels and sets their threads. Without it, each dask worker would
    run its kernel with all the threads.

    The arguments are those of :func:`xarray.apply_ufunc`, with ``dask="parallelized"`` by
    default. `func` gets numpy blocks whose core dimensions are the last ones, in the order of
    `input_core_dims`. A core dimension cannot be chunked: when it is, its chunks are merged
    into one with a warning, which costs a rechunk and memory, so chunk the other dimensions
    instead.

    Parameters
    ----------
    func: callable
        Function of numpy arrays
    args: xarray.DataArray, xarray.Dataset, numpy.ndarray
        Arguments of `func`
    input_core_dims: list of list of str, None
        Core dimensions of each argument, none by default
    output_dtypes: list of numpy.dtype, None
        Type of each output, required when an argument is a dask array
    kwargs: dict
        Other keywords of :func:`xarray.apply_ufunc`, like `output_core_dims`,
        `exclude_dims`, `keep_attrs` or ``dask_gufunc_kwargs={"output_sizes": ...}``

    Return
    ------
    xarray.DataArray, xarray.Dataset, tuple
        As :func:`xarray.apply_ufunc`
    """
    kwargs.setdefault("dask", "parallelized")
    args = list(args)
    input_core_dims = [[]] * len(args) if input_core_dims is None else input_core_dims
    if any(getattr(arg, "chunks", None) for arg in args) and kwargs["dask"] == "parallelized":
        if output_dtypes is None:
            raise exceptions.XoaError(
                "output_dtypes is required to apply a function to dask arrays"
            )
        merged = set()
        for i, (arg, dims) in enumerate(zip(args, input_core_dims)):
            split = [d for d in dims if len(getattr(arg, "chunksizes", {}).get(d, ())) > 1]
            if split:
                args[i] = arg.chunk({d: -1 for d in split})
                merged.update(split)
        if merged:
            exceptions.xoa_warn(
                f"Core dimension(s) {', '.join(sorted(merged))} split in several chunks: they "
                "are merged into one, which costs a rechunk and memory; chunk the other "
                "dimensions instead"
            )
    return xr.apply_ufunc(
        wrap_lazy(func, *args),
        *args,
        input_core_dims=input_core_dims,
        output_dtypes=output_dtypes,
        **kwargs,
    )


def apply_along_dims(func, obj, dims, out_dims, out_sizes, dtype=None, **kwargs):
    """Apply a function along dimensions to the variables of an object that have them

    The variables that have all the dimensions `dims` go through :func:`apply_ufunc_ctl`, the
    other ones being copied. Dask arrays are processed lazily, block by block, with the
    dimensions `dims` merged into a single chunk. The result keeps the floating type of the
    data, float64 for other types, and the order of their dimensions, the dimensions `out_dims`
    replacing those of `dims`.

    Parameters
    ----------
    func: callable
        Function of a numpy array whose last axes are `dims`, that returns an array whose
        last axes are `out_dims`
    obj: xarray.Dataset, xarray.DataArray
    dims: list of str
        Working dimensions, which are the core dimensions of the blocks
    out_dims: list of str
        Output dimensions
    out_sizes: tuple of int
        Sizes of the output dimensions
    dtype: numpy.dtype, None
        Type of the result, which defaults to the floating type of the data
    kwargs: dict
        Passed to `func`

    Return
    ------
    xarray.DataArray, xarray.Dataset
    """
    dims, out_dims = list(dims), list(out_dims)
    if obj.chunks:
        obj = obj.chunk({d: -1 for d in dims if d in obj.dims})
    das = [obj] if isinstance(obj, xr.DataArray) else obj.data_vars.values()
    if dtype is None:
        dtype = num.get_float_dtype(*(da for da in das if set(dims) <= set(da.dims)))
    block = functools.partial(num.call_astype, func, dtype=dtype)
    out = apply_ufunc_ctl(
        block,
        obj,
        input_core_dims=[dims],
        output_core_dims=[out_dims],
        exclude_dims=set(dims),
        kwargs=kwargs,
        vectorize=False,
        keep_attrs=False,
        on_missing_core_dim="copy",
        output_dtypes=[dtype],
        dask_gufunc_kwargs={"output_sizes": dict(zip(out_dims, out_sizes))},
    )

    # The output dimensions take the place of the working ones, in the order of the input
    rename = dict(zip(dims, out_dims))

    def order(dims_in):
        return [rename.get(d, d) for d in dims_in if d not in dims or d in rename] + [...]

    if isinstance(obj, xr.DataArray):
        return out.transpose(*order(obj.dims))
    for name in out.data_vars:
        if name in obj and set(out_dims) <= set(out[name].dims):
            out[name] = out[name].transpose(*order(obj[name].dims))
    return out
