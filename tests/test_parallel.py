"""Test the :mod:`xoa.parallel` module"""

import numpy as np
import pytest
import xarray as xr

import xoa
from xoa import exceptions
from xoa.core.parallel import ParallelControl, get_active_control
from xoa.parallel import apply_along_dims, apply_ufunc_ctl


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
        out = apply_along_dims(self._halve, da, ["y", "x"], ["j", "i"], (3, 3))
        assert out.dims == ("j", "t", "i") and out.dtype == "f4"
        np.testing.assert_array_equal(out.values, da.values[::2, :, ::2])

    def test_lazy_equals_eager(self):
        da = _data()
        eager = apply_along_dims(self._halve, da, ["y", "x"], ["j", "i"], (3, 3))
        lazy = apply_along_dims(
            self._halve, da.chunk({"t": 2, "y": 3}), ["y", "x"], ["j", "i"], (3, 3)
        )
        assert lazy.chunks is not None and lazy.dtype == "f4"
        np.testing.assert_array_equal(lazy.compute().values, eager.values)

    def test_dataset_copies_the_other_variables(self):
        ds = xr.Dataset({"a": _data(), "b": ("t", np.arange(4.0))})
        out = apply_along_dims(self._halve, ds, ["y", "x"], ["j", "i"], (3, 3))
        assert out.a.dims == ("t", "j", "i") and out.a.dtype == "f4"
        np.testing.assert_array_equal(out.b, ds.b)

    def test_dtype_argument(self):
        out = apply_along_dims(self._halve, _data(), ["y", "x"], ["j", "i"], (3, 3), dtype="f8")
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
