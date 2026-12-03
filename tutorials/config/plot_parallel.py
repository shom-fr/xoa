#!/usr/bin/env python
"""
Process large arrays with a limited memory
==========================================

In this tutorial, we show how to:

* cut an array into dask blocks that are processed by the numba kernels of xoa,
* choose the number of blocks that are processed at the same time, which sets the memory,
* choose the number of threads inside each kernel,
* check the time and the memory of a computation,
* set the same parameters with the options of xoa or the environment.

The concepts are explained in the :ref:`indepth.performance` guide.
"""

# %%
# Initialisations
# ---------------

import threading
import time
import tracemalloc

import dask.array as dsa
import numba
import numpy as np
import xarray as xr

import xoa
from xoa.core.parallel import ParallelControl
from xoa.parallel import apply_ufunc_along_dim
from xoa.regrid import regrid1d

xr.set_options(display_style="text")

# %%
# A temperature on sigma levels
# -----------------------------
#
# The array has 24 times, 30 levels and 200 x 200 points, in ``float32``, and the depths of the
# levels follow a bathymetry. The temperature is created block by block by dask, so that it is
# never fully in memory. **We chunk along the time**, the dimension that the vertical interpolation
# does not work along, and never along the levels.

nt, nz, ny, nx = 24, 30, 200, 200
sigma = np.linspace(-1, 0, nz, dtype="f4")
bathy = (100 + 900 * np.random.default_rng(0).random((ny, nx))).astype("f4")
depth = xr.DataArray(
    sigma[:, None, None] * bathy,
    dims=("s_rho", "y", "x"),
    name="depth",
    attrs={"standard_name": "depth", "positive": "up"},
)
data = dsa.random.default_rng(1).random((nt, nz, ny, nx), chunks=(4, nz, ny, nx), dtype="f4")
temp = xr.DataArray(data, dims=("time", "s_rho", "y", "x"), name="temp").assign_coords(depth=depth)
print(temp.dtype, temp.shape, temp.chunksizes["time"])

# %%
# The interpolation is lazy and keeps the type of the data: 6 blocks of 4 times are created, and
# nothing is computed yet.

levels = xr.DataArray(
    np.linspace(-500, -1, 20, dtype="f4"),
    dims="z",
    name="z",
    attrs={"standard_name": "depth", "positive": "up"},
)
tempz = regrid1d(temp, levels, dim=("s_rho", "z"), coord_in_name="depth", method="cubic")
print(tempz.dtype, tempz.dims, tempz.chunksizes["time"])

# %%
# What the parallel control does
# ------------------------------
#
# The work of a block is done by a numba kernel, which uses several threads. Dask runs several
# blocks at the same time. :class:`~xoa.core.parallel.ParallelControl` sets the number of blocks
# processed at the same time (``num_workers``), the number of kernels that run simultaneously
# (``num_kernels``) and the number of threads inside each one (``num_threads``).
#
# To see it, we apply a function that does nothing but records what happens when it is called
# on the blocks, like a kernel would.


def probe(workers, kernels, threads):
    state = {"running": 0, "max": 0, "threads": set()}
    lock = threading.Lock()

    def kernel(block, axis):
        with lock:
            state["running"] += 1
            state["max"] = max(state["max"], state["running"])
            state["threads"].add(numba.get_num_threads())
        time.sleep(0.05)
        with lock:
            state["running"] -= 1
        return block

    with ParallelControl(num_workers=workers, num_kernels=kernels, num_threads=threads):
        apply_ufunc_along_dim(kernel, temp.isel(x=slice(0, 10)), "s_rho").compute()
    return state["max"], sorted(state["threads"])


for settings in [(1, 1, 4), (4, 2, 2), (4, 4, 1)]:
    print(
        "workers, kernels, threads =",
        settings,
        "-> simultaneous kernels, threads:",
        probe(*settings),
    )

# %%
# Time and memory
# ---------------
#
# The memory is about the number of blocks that are processed at the same time, times the
# size of a block. We compute the mean of the interpolated temperature, which keeps only a small
# result, and measure the time and the peak memory allocated by numpy.
#
# **Look for:** the memory that grows with the number of workers, and the time that
# does not decrease much beyond 2 workers, since the threads of the kernels already use the cpus.


def run(workers, threads):
    tracemalloc.start()
    t0 = time.perf_counter()
    with ParallelControl(num_workers=workers, num_kernels=workers, num_threads=threads):
        tempz.mean(("y", "x")).compute()
    seconds = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    return seconds, peak


run(1, 1)  # compiles the kernels
cpus = numba.config.NUMBA_NUM_THREADS
print(f"{'workers':>8} {'threads':>8} {'seconds':>8} {'peak (MB)':>10}")
for workers in (1, 2, 4):
    threads = max(1, cpus // workers)
    seconds, peak = run(workers, threads)
    print(f"{workers:>8} {threads:>8} {seconds:>8.2f} {peak:>10.0f}")

# %%
# Use the options
# ---------------
#
# Without a context, the control comes from the ``parallel`` options. The default is 2 workers,
# as many kernels as workers, and the cpus shared between the kernels, and ``0`` means automatic.

print(
    {
        name: xoa.get_option("parallel", name)
        for name in ("num_workers", "num_kernels", "num_threads")
    }
)

# %%
# They are changed for a block of code, like the other options:

with xoa.set_options("parallel", num_workers=1, num_threads=0):
    print(ParallelControl.from_options())

# %%
# For the whole session, set them with :func:`xoa.set_options` or in the :doc:`user
# configuration file <../../configure>`. For a job script, the ``XOA_NUM_WORKERS``, ``XOA_NUM_KERNELS``
# and ``XOA_NUM_THREADS`` environment variables are read when xoa loads its options:
#
# .. code-block:: bash
#
#     XOA_NUM_WORKERS=1 XOA_NUM_THREADS=8 python process.py
