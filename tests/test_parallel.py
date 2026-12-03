"""Test the :mod:`xoa.parallel` module"""

import numpy as np
import pytest
import xarray as xr

import xoa
from xoa import exceptions
from xoa.core.parallel import ParallelControl, get_active_control
from xoa.parallel import apply_ufunc_along_dim, apply_ufunc_ctl, apply_ufunc_over_dims


def _data(dtype="f4"):
    return xr.DataArray(
        np.arange(4 * 6 * 5, dtype=dtype).reshape(4, 6, 5),
        dims=("t", "y", "x"),
        name="v",
        attrs={"units": "m"},
    )


def _double(arr):
    return 2 * arr


class TestApplyUfuncCtl:
    def test_numpy_and_dask_agree(self):
        da = _data()
        kw = dict(input_core_dims=[["x"]], output_core_dims=[["x"]], output_dtypes=[da.dtype])
        eager = apply_ufunc_ctl(_double, da, **kw)
        lazy = apply_ufunc_ctl(_double, da.chunk({"t": 2}), **kw)
        assert lazy.chunks is not None
        xr.testing.assert_identical(lazy.compute(), eager)

    def test_runs_under_the_control(self):
        seen = []

        def func(arr):
            seen.append(get_active_control())
            return arr

        da = _data().chunk({"t": 2})
        with ParallelControl(num_workers=1, num_kernels=1) as control:
            apply_ufunc_ctl(
                func,
                da,
                input_core_dims=[["x"]],
                output_core_dims=[["x"]],
                output_dtypes=[da.dtype],
            ).compute(scheduler="threads")
        assert seen and all(c is control for c in seen)

    def test_output_dtypes_required_for_dask(self):
        da = _data().chunk({"t": 2})
        with pytest.raises(exceptions.XoaError, match="output_dtypes"):
            apply_ufunc_ctl(_double, da, input_core_dims=[["x"]], output_core_dims=[["x"]])

    def test_core_dim_chunks_are_merged_with_a_warning(self):
        da = _data().chunk({"x": 2})
        with pytest.warns(xoa.XoaWarning, match="x"):
            out = apply_ufunc_ctl(
                _double,
                da,
                input_core_dims=[["x"]],
                output_core_dims=[["x"]],
                output_dtypes=[da.dtype],
            )
        np.testing.assert_array_equal(out.compute(), 2 * da.compute())

    def test_without_core_dims(self):
        da = _data().chunk({"t": 2})
        out = apply_ufunc_ctl(_double, da, output_dtypes=[da.dtype])
        np.testing.assert_array_equal(out.compute(), 2 * da.compute())


class TestApplyAlongDims:
    @staticmethod
    def _halve(arr):  # (..., y, x) -> (..., y // 2, x // 2)
        return arr[..., ::2, ::2]

    def test_dataarray_keeps_type_and_dims_order(self):
        da = _data().transpose("y", "t", "x")
        out = apply_ufunc_over_dims(self._halve, da, ["y", "x"], ["j", "i"], (3, 3))
        assert out.dims == ("j", "t", "i") and out.dtype == "f4"
        np.testing.assert_array_equal(out.values, da.values[::2, :, ::2])

    def test_lazy_equals_eager(self):
        da = _data()
        eager = apply_ufunc_over_dims(self._halve, da, ["y", "x"], ["j", "i"], (3, 3))
        lazy = apply_ufunc_over_dims(
            self._halve, da.chunk({"t": 2, "y": 3}), ["y", "x"], ["j", "i"], (3, 3)
        )
        assert lazy.chunks is not None and lazy.dtype == "f4"
        np.testing.assert_array_equal(lazy.compute().values, eager.values)

    def test_dataset_copies_the_other_variables(self):
        ds = xr.Dataset({"a": _data(), "b": ("t", np.arange(4.0))})
        out = apply_ufunc_over_dims(self._halve, ds, ["y", "x"], ["j", "i"], (3, 3))
        assert out.a.dims == ("t", "j", "i") and out.a.dtype == "f4"
        np.testing.assert_array_equal(out.b, ds.b)

    def test_dtype_argument(self):
        out = apply_ufunc_over_dims(
            self._halve, _data(), ["y", "x"], ["j", "i"], (3, 3), dtype="f8"
        )
        assert out.dtype == "f8"


def test_parallel_arguments():
    import argparse

    import xoa
    from xoa.parallel import add_parallel_arguments, get_control_from_args

    parser = argparse.ArgumentParser()
    group = add_parallel_arguments(parser)
    assert group.title == "parallelism"
    assert "--num-kernels" in parser.format_help()

    args = parser.parse_args([])  # the options
    assert (args.num_workers, args.num_kernels, args.num_threads) == tuple(
        xoa.get_option("parallel", name) for name in ("num_workers", "num_kernels", "num_threads")
    )
    with xoa.set_options("parallel", num_workers=3):
        other = argparse.ArgumentParser()
        add_parallel_arguments(other)
        assert other.parse_args([]).num_workers == 3

    args = parser.parse_args(["--num-workers", "1", "--num-kernels", "1", "--num-threads", "2"])
    control = get_control_from_args(args)
    assert isinstance(control, ParallelControl)
    assert (control.num_workers, control.num_threads) == (1, 2)


def _interp_along_axis_(data, zi, zo, axis):
    """Linear interpolation with np.interp, by columns, for apply_ufunc_along_dim"""
    from xoa.core.num import broadcast_along_axis

    (vv, vzi, vzo), outer, inner = broadcast_along_axis(data, zi, zo, axis=axis)
    no, ni = int(np.prod(outer)), int(np.prod(inner))
    out = np.empty((no, vzo.shape[1], ni))
    for io in range(no):
        for p in range(ni):
            out[io, :, p] = np.interp(
                vzo[io % vzo.shape[0], :, p % vzo.shape[2]],
                vzi[io % vzi.shape[0], :, p % vzi.shape[2]],
                vv[io % vv.shape[0], :, p % vv.shape[2]],
                left=np.nan,
                right=np.nan,
            )
    return out.reshape(outer + (vzo.shape[1],) + inner)


@pytest.mark.parametrize(
    "vdims,zidims,zodims,odims",
    [
        (("z", "x"), ("z",), ("depth",), ("depth", "x")),
        (("z", "x"), ("z", "x"), ("depth", "x"), ("depth", "x")),
        (("x", "z"), ("x", "z"), ("depth",), ("x", "depth")),
        (("t", "z", "y", "x"), ("z",), ("depth",), ("t", "depth", "y", "x")),
        (("t", "z", "y", "x"), ("z", "y", "x"), ("depth",), ("t", "depth", "y", "x")),
        (("t", "z", "y", "x"), ("t", "z", "y", "x"), ("depth",), ("t", "depth", "y", "x")),
        (("t", "z", "y", "x"), ("t", "z"), ("depth",), ("t", "depth", "y", "x")),
        (("t", "z", "y", "x"), ("z", "x"), ("depth",), ("t", "depth", "y", "x")),
        (("t", "z", "y", "x"), ("z", "y", "x"), ("depth", "y", "x"), ("t", "depth", "y", "x")),
        (("z", "t", "y", "x"), ("y", "x", "z"), ("depth",), ("depth", "t", "y", "x")),
        (("z", "x"), ("z",), ("depth", "t"), ("t", "depth", "x")),  # extra dim
    ],
)
@pytest.mark.parametrize("use_dask", [False, True])
def test_apply_ufunc_along_dim(vdims, zidims, zodims, odims, use_dask):
    rng = np.random.default_rng(0)
    sizes = {"t": 3, "z": 6, "y": 4, "x": 5, "depth": 8}
    data = xr.DataArray(
        rng.random([sizes[d] for d in vdims]),
        dims=vdims,
        coords={"x": np.arange(sizes["x"])},
        name="temp",
        attrs={"units": "degC"},
    )
    zbase = np.linspace(-100, 0, sizes["z"]).reshape([-1 if d == "z" else 1 for d in zidims])
    zi = xr.DataArray(
        zbase * (1 + 0.3 * rng.random([1 if d == "z" else sizes[d] for d in zidims])), dims=zidims
    ).broadcast_like(xr.DataArray(np.empty([sizes[d] for d in zidims]), dims=zidims))
    zobase = np.linspace(-95, 0, sizes["depth"]).reshape(
        [-1 if d == "depth" else 1 for d in zodims]
    )
    zo = xr.DataArray(
        zobase * (1 + 0.1 * rng.random([1 if d == "depth" else sizes[d] for d in zodims])),
        dims=zodims,
    )
    if use_dask:
        data = data.chunk({d: 2 for d in vdims if d != "z"})

    out = apply_ufunc_along_dim(_interp_along_axis_, data, "z", zi, zo, out_dim="depth")

    assert out.dims == odims
    assert out.name == "temp" and out.attrs == {"units": "degC"}
    assert "x" in out.coords
    if use_dask:
        assert out.chunks is not None
        assert out.chunksizes["depth"] == (sizes["depth"],)
    # Reference with np.interp on each column
    ref = xr.apply_ufunc(
        lambda v, a, b: np.interp(b, a, v, left=np.nan, right=np.nan),
        data.compute(),
        zi,
        zo,
        input_core_dims=[["z"], ["z"], ["depth"]],
        output_core_dims=[["depth"]],
        vectorize=True,
    ).transpose(*odims)
    np.testing.assert_allclose(out.values, ref.values)


def test_apply_ufunc_along_dim_without_dim():
    # An array without the working dimension gets a size of 1 along it, which is the last axis
    da = xr.DataArray(np.ones((4, 2, 3)), dims=("t", "z", "x"))
    factor = xr.DataArray(np.arange(3.0), dims="x")
    shapes = []

    def func(data, factor, axis):
        shapes.append(factor.shape)
        return data * factor

    out = apply_ufunc_along_dim(func, da, "z", factor)
    assert shapes == [(1, 3, 1)]
    np.testing.assert_allclose(out, da * factor)
    out = apply_ufunc_along_dim(func, da.chunk(t=1), "z", factor)
    np.testing.assert_allclose(out, da * factor)


@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize(
    "in_dtype,dtype,expected",
    [("f4", None, "f4"), ("f8", None, "f8"), ("i4", None, "f8"), ("f4", "f8", "f8")],
)
def test_apply_ufunc_along_dim_dtype(in_dtype, dtype, expected, use_dask):
    # The type of the result is the requested one, whatever the function returns
    da = xr.DataArray(np.ones((3, 4, 5), dtype=in_dtype), dims=("t", "z", "x"))
    if use_dask:
        da = da.chunk(t=1)

    def func(data, axis):
        return data.astype("f8") * 2  # always float64

    out = apply_ufunc_along_dim(func, da, "z", dtype=dtype)
    assert out.dtype == expected
    assert out.compute().dtype == expected


def test_apply_ufunc_along_dim_blocks_in_the_order_of_the_output():
    # The data array lacks a dimension of the coordinate: the blocks are contiguous, not strided
    da = xr.DataArray(np.ones((3, 4, 5)), dims=("y", "x", "z"))
    values = xr.DataArray(np.ones((2, 3, 4, 5)), dims=("t", "y", "x", "z"))
    seen = []

    def func(data, values, axis):
        seen.append((data.flags.c_contiguous, values.flags.c_contiguous, data.shape, values.shape))
        return data * values

    out = apply_ufunc_along_dim(func, da, "z", values)
    assert out.dims == ("t", "y", "x", "z")
    assert seen == [(True, True, (1, 3, 4, 5), (2, 3, 4, 5))]


def test_apply_ufunc_along_dim_coord_named_as_dim():
    # An output coordinate along "level" that is also named like the working dimension
    da = xr.DataArray(np.ones((4, 2)), dims=("depth", "member"))
    depth = xr.DataArray(
        np.arange(3.0),
        dims="level",
        name="depth",
        coords={"level": np.arange(3), "depth": ("level", np.arange(3.0))},
    )

    def func(data, depth, axis):
        return np.repeat(data[:3], 1, axis=axis)

    out = apply_ufunc_along_dim(func, da, "depth", depth, out_dim="level")
    assert out.dims == ("level", "member")


def test_apply_ufunc_along_dim_errors():
    da = xr.DataArray(np.ones((2, 3)), dims=("z", "x"))
    with pytest.raises(xoa.exceptions.XoaError):
        apply_ufunc_along_dim(
            lambda *a, axis: a[0],
            da,
            "z",
            xr.DataArray(np.ones((2, 2)), dims=("z", "depth")),
            out_dim="depth",
        )
