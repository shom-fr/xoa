"""Test the :mod:`xoa.core.parallel` module"""

import ast
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dask
import numba as nb
import numpy as np
import pytest
import xarray as xr

import xoa
from xoa import exceptions
from xoa.core import parallel as cparallel
from xoa.core.parallel import ParallelControl, get_active_control, get_control
from xoa.parallel import apply_ufunc_along_dim


def test_invalid_settings():
    for kwargs in ({"num_workers": -1}, {"num_kernels": -1}, {"num_threads": -1}):
        with pytest.raises(exceptions.XoaError):
            ParallelControl(**kwargs)


def test_automatic_settings():
    ctl = ParallelControl(0, 0, 0)
    assert 1 <= ctl.num_workers <= cparallel.MAX_AUTO_WORKERS
    assert 1 <= ctl.num_kernels <= ctl.num_workers
    assert 1 <= ctl.threads <= nb.config.NUMBA_NUM_THREADS


def test_kernels_are_lowered_to_workers():
    assert ParallelControl(2, 5).num_kernels == 2
    assert ParallelControl(3, 2).num_kernels == 2


def test_threads_are_lowered_to_numba_threads():
    assert ParallelControl(1, 1, 10**6).threads == nb.config.NUMBA_NUM_THREADS
    assert ParallelControl(1, 1, None).threads is None


def test_context_sets_and_restores():
    before = nb.get_num_threads()
    assert get_active_control() is None
    with ParallelControl(num_workers=2, num_kernels=1, num_threads=1) as ctl:
        assert get_active_control() is ctl
        assert get_control() is ctl
        assert dask.config.get("num_workers") == 2
        assert dask.config.get("scheduler") == "threads"
        assert nb.get_num_threads() == 1
    assert get_active_control() is None
    assert nb.get_num_threads() == before
    assert dask.config.get("num_workers", None) != 2


def test_wrap_limits_the_simultaneous_kernels_and_sets_threads():
    state = {"running": 0, "max": 0, "threads": set()}
    lock = threading.Lock()

    def kernel(x):
        with lock:
            state["running"] += 1
            state["max"] = max(state["max"], state["running"])
            state["threads"].add(nb.get_num_threads())
        time.sleep(0.05)
        with lock:
            state["running"] -= 1
        return x

    func = ParallelControl(num_workers=4, num_kernels=2, num_threads=1).wrap(kernel)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(func, range(8))) == list(range(8))
    assert state["max"] == 2
    assert state["threads"] == {1}


def test_wrapped_function_is_picklable():
    func = pickle.loads(pickle.dumps(ParallelControl(2, 1, 1).wrap(np.sqrt)))
    assert func(4.0) == 2.0
    assert func.control.settings() == (2, 1, 1)


def test_control_from_options():
    with xoa.set_options("parallel", num_workers=3, num_kernels=2, num_threads=1):
        ctl = ParallelControl.from_options()
        assert (ctl.num_workers, ctl.num_kernels, ctl.num_threads) == (3, 2, 1)
        assert ParallelControl.from_options(num_workers=1).num_workers == 1
        assert get_control().settings() == (3, 2, 1)
    assert xoa.get_option("parallel.num_workers") == 2


def test_ensure_uses_the_active_control_or_the_options():
    with ParallelControl(2, 1, 1) as ctl:
        with ParallelControl.ensure() as ensured:
            assert ensured is ctl
    with xoa.set_options("parallel", num_workers=2, num_kernels=1, num_threads=1):
        with ParallelControl.ensure() as ensured:
            assert ensured.num_workers == 2 and get_active_control() is ensured


def test_map_along_dim_blocks_run_under_the_control():
    seen = set()

    def kernel(data, axis):
        seen.add(nb.get_num_threads())
        return data

    da = xr.DataArray(np.ones((6, 4)), dims=("t", "z")).chunk(t=2)
    with ParallelControl(num_workers=2, num_kernels=1, num_threads=1):
        out = apply_ufunc_along_dim(kernel, da, "z")
        out.compute()
    assert seen == {1}
    assert out.dims == da.dims


def test_wrap_lazy_only_wraps_dask_arrays():
    da = xr.DataArray(np.ones((4, 3)), dims=("t", "z"))
    assert cparallel.wrap_lazy(np.sqrt, da, 2.0) is np.sqrt
    assert cparallel.wrap_lazy(np.sqrt, da.chunk(t=2)).func is np.sqrt
    assert cparallel.wrap_lazy(np.sqrt, 1.0, da.chunk(t=2)).control is get_control()


def test_parallel_gufuncs_run_under_the_control():
    from xoa import sigma

    sig = xr.DataArray(np.linspace(-1, 0, 4), dims="sig")
    ssh = xr.DataArray(np.zeros((6, 5)), dims=("t", "x")).chunk(t=2)
    bathy = xr.DataArray(150 * np.ones(5), dims="x")
    with ParallelControl(num_workers=2, num_kernels=1, num_threads=1):
        z = sigma.ocean_sigma_coordinate(sig, ssh, bathy)
        out = z.compute()
    assert z.chunks is not None
    np.testing.assert_allclose(out, sigma.ocean_sigma_coordinate(sig, ssh.compute(), bathy))


def _call_name(node):
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def test_dask_blocks_are_run_under_the_control():
    """Only xoa.parallel calls apply_ufunc, and map_blocks gets a function from wrap_lazy"""
    root = Path(xoa.__file__).parent
    offenders = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            where = f"{path.relative_to(root)}:{node.lineno}"
            if name == "apply_ufunc" and path != root / "parallel.py":
                offenders.append(where)
            elif name == "map_blocks":
                first = node.args[0] if node.args else None
                if not (isinstance(first, ast.Call) and _call_name(first) == "wrap_lazy"):
                    offenders.append(where)
    assert not offenders, (
        "use xoa.parallel.apply_ufunc_ctl instead of apply_ufunc, and "
        f"xoa.core.parallel.wrap_lazy with map_blocks: {offenders}"
    )
