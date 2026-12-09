.. _indepth.performance:

Performance with dask and numba
###############################

Introduction
============

Many computations work along a single dimension, like a vertical interpolation, a
mixed layer depth or a tidal analysis, on arrays of dimensions like ``(time, z, y, x)``.
This guide explains how xoa processes them to be fast and to use little memory,
with numpy and dask arrays, and how to choose the dask scheduler.

.. ipython:: python

    @suppress
    import warnings
    @suppress
    warnings.simplefilter("ignore")
    import numpy as np
    import xarray as xr
    from xoa import grid, parallel
    from xoa.core import num

The short version
=================

- Open your data with dask chunks along the dimensions that are **not** the working ones, like
  ``time`` and ``depth``, to get blocks of 100 to 500 MB. Never split the dimension a function works
  along (``z`` for a vertical interpolation, ``time`` for a tidal analysis, the horizontal
  dimensions for a regridding): it is merged into one chunk otherwise, which costs memory.
- The memory is about ``num_workers`` times the size of a block, input and output. The default is
  2 workers: use 1 to save memory, or more only if reading and writing the files dominate.
- The numba and BLAS threads of a kernel are shared among the kernels that run at the same time:
  the defaults need no tuning. Set them with :class:`~xoa.core.parallel.ParallelControl` or the
  ``parallel`` options, see :ref:`indepth.performance.control`.
- The order of the dimensions does not change the results. A working dimension that is already the
  last one, like ``y, x`` for a horizontal regridding, is the fastest: otherwise the blocks are
  transposed and copied, which takes 1.5 to 3.6 times longer for a vertical interpolation or a tidal
  analysis, see :ref:`indepth.performance.measures`. Put the dimension of a function that matters
  last in the data, like ``z`` in ``(time, y, x, z)`` for a vertical interpolation.
- The types are kept: ``float32`` in, ``float32`` out.

The working dimension is the last axis
======================================

The blocks that :func:`xarray.apply_ufunc` gives to a function have the working dimension, also
called the core dimension, as the last axis: a ``(nt, nz, ny, nx)`` array is transposed to
``(nt, ny, nx, nz)``, a view that is copied by the kernels that need contiguous data.
The 1D kernels of :func:`xoa.regrid.regrid1d`, :func:`xoa.regrid.extrap1d` and
:func:`xoa.interp.isoslice` work on any axis: they view the arrays as ``(nouter, n, ninner)`` with
:func:`xoa.core.num.broadcast_along_axis`, ``ninner`` being 1 for the last axis, and a view is
a reshape without a copy when the strides allow it. The kernels then loop in parallel on the
``nouter * ninner`` columns. The other kernels have their own layout: the tidal and signal ones take the
working axis first, which :func:`xoa.core.num.map_last_axis` adapts, and the horizontal ones
work on the flattened horizontal dimensions.

The other arrays, like the coordinates, may have only some of the dimensions.
:func:`xoa.core.num.broadcast_along_axis` views them as ``(mouter, n, minner)``,
where ``mouter`` and ``minner`` are 1 or the full sizes, so that a depth of dimensions
``(z, y, x)`` is not copied for each time step:

.. ipython:: python

    data = np.ones((3, 10, 4, 5))  # (t, z, y, x)
    depth = np.ones((10, 4, 5))  # (z, y, x)
    levels = np.ones((20, 1, 1))  # (zo,)
    views, outer, inner = num.broadcast_along_axis(data, depth, levels, axis=1)
    [view.shape for view in views]

At the xarray level, :func:`xoa.parallel.apply_ufunc_along_dim` gives the arrays to such a function
with the working dimension last and all the other dimensions in the same order, and processes
the dask arrays block by block with :func:`xoa.parallel.apply_ufunc_ctl`:

.. ipython:: python

    def double(data, axis):
        return np.repeat(data, 2, axis=axis)

    da = xr.DataArray(np.ones((3, 4, 5)), dims=("time", "z", "x"))
    parallel.apply_ufunc_along_dim(double, da, "z", out_size=8).dims

This is used by :func:`xoa.regrid.regrid1d`, :func:`xoa.regrid.extrap1d`,
:func:`xoa.interp.isoslice` and :func:`xoa.thermdyn.get_n2`.
The tidal analyses, predictions and diagnostics of :mod:`xoa.tide` use it too.
So do the numba operators of :mod:`xoa.grid`, like :func:`xoa.grid.pad` and :func:`xoa.grid.get_centers`.
The result has the type of the data, ``float32`` for ``float32``, also when the function
returns another type.

Dask arrays
===========

The working dimension is the one along which the kernel computes, like ``z`` for a
vertical interpolation. It must be a single chunk, and the other dimensions keep their
chunks, so chunk your data along the other dimensions. We recommend one block per
time step:

.. code-block:: python

    ds = xr.open_dataset("model.nc", chunks={"time": 1})
    temp = xoa.regrid.regrid1d(ds.temp, levels)

If a single time step does not fit in memory, chunk ``y`` and ``x`` too,
like ``chunks={"time": 1, "y": 500, "x": 500}``, but never ``z`` here.

.. figure:: _static/chunks.png
    :width: 90%
    :alt: Blocks of one time step, or tiles of a time step, that keep the whole z dimension

    The working dimension ``z`` is never split: a block is a time step (left) or a tile of
    a time step (right).

The memory is then about the number of blocks processed at the same time,
times the size of an input block and of an output block.

Which functions work block by block
-----------------------------------

.. list-table::
    :header-rows: 1
    :widths: 40 20 40

    * - Functions
      - Working dimensions
      - Memory of a block
    * - :func:`xoa.regrid.regrid1d`, :func:`xoa.regrid.extrap1d`, :func:`xoa.interp.isoslice`,
        :func:`xoa.thermdyn.get_n2`
      - the vertical one
      - the input and the output, plus a copy of the input when the vertical dimension is not the last one
    * - :meth:`xoa.regrid.Regridder.regrid`, :meth:`xoa.interp.Interpolator.interp`,
        :meth:`xoa.interp.Interpolator.interp_with_time`
      - the horizontal ones
      - the input and the output, plus copies of the block made by the kernels
    * - :func:`xoa.tide.harmonic_analysis` and its variants
      - time
      - the input, plus a copy of it when time is not the last dimension, and the coefficients: the kernels work on slabs of 64 points
    * - :func:`xoa.tide.harmonic_predict` and its variants, :meth:`xoa.tide.TidalPredictor.predict`
      - constituents
      - the output, which is much larger than the coefficients

Threads or processes?
---------------------

Use threads, which is the default scheduler of dask. They share the memory, so the
blocks are not copied, and the numba kernels release the GIL, so the threads
really run in parallel.
With processes, each worker imports numpy, numba and xarray again, and the blocks are
copied between the processes: in our tests, it was slower and used four times more memory.

.. _indepth.performance.control:

Speed or memory
---------------

Three settings share the cpus and the memory, and are gathered in
:class:`xoa.core.parallel.ParallelControl`:

``num_workers``
    The number of dask threads, hence of blocks processed at the same time and of
    input blocks in memory. It is the main memory setting.
``num_kernels``
    The number of numba kernels that run at the same time. It bounds the output and
    temporary arrays of the kernels, and cannot exceed ``num_workers``.
``num_threads``
    The number of threads inside each kernel, for numba (the ``prange`` loops) and for
    the BLAS library of numpy and scipy (the linear algebra of the tidal analysis).
    It is the parallelism within a block.

.. figure:: _static/dask-threads.png
    :width: 70%
    :alt: Dask threads take blocks, and numba threads compute inside each of them

    With ``num_workers=2`` and ``num_threads=4``: 2 dask threads take 2 blocks
    at the same time, and 4 numba threads compute in each of them, so 8 cpus are used.
    The other blocks wait for a free dask thread.

Without a control, each dask worker would run its kernel with all the numba threads,
which oversubscribes the cpus. The blocks of :func:`xoa.parallel.apply_ufunc_ctl` and of the
functions built on it, like :func:`xoa.parallel.apply_ufunc_along_dim` and :func:`xoa.parallel.apply_ufunc_over_dims`,
hence those of the regridding, the interpolations and the tidal analyses, always run under
the active control. The default is 2 workers, as many kernels as workers (automatic) and the cpus divided by
the number of kernels for the threads (automatic). ``0`` means automatic for the workers too:
half of the cpus, at most 4.

.. code-block:: python

    from xoa.core.parallel import ParallelControl

    # Lowest memory: one block at a time, with all the threads inside
    with ParallelControl(num_workers=1, num_kernels=1, num_threads=0):
        temp.to_netcdf("temp.nc")

    # A compromise: 2 blocks at a time, with 4 threads each
    with ParallelControl(num_workers=2, num_kernels=2, num_threads=4):
        temp.to_netcdf("temp.nc")

The number of workers is set with the dask configuration while the context is active,
so the computation must happen inside the ``with`` block. The numbers of kernels and threads
stay attached to the graph. The same settings are the options of the ``parallel`` section,
that are used when no control is active, set in the configuration file or with
:func:`xoa.set_options`:

.. code-block:: python

    xoa.set_options("parallel", num_workers=2, num_kernels=1, num_threads=4)

They are also read from the ``XOA_NUM_WORKERS``, ``XOA_NUM_KERNELS`` and ``XOA_NUM_THREADS``
environment variables when xoa loads its options, which is handy for a job script:

.. code-block:: bash

    XOA_NUM_WORKERS=1 XOA_NUM_THREADS=8 python process.py

A command line script gets the same settings as options with
:func:`xoa.parallel.add_parallel_arguments`, which adds ``--num-workers``, ``--num-kernels``
and ``--num-threads`` to an :class:`argparse.ArgumentParser`, and
:func:`xoa.parallel.get_control_from_args`, which makes the control of the parsed arguments:

.. code-block:: python

    parser = argparse.ArgumentParser()
    add_parallel_arguments(parser)
    args = parser.parse_args()
    with get_control_from_args(args):
        temp.to_netcdf("temp.nc")

More dask workers do not speed up the kernels themselves, since the threads of a kernel
already use the cpus, but they overlap the reading and writing of the files and the Python
parts of some blocks with the computation of others, at the cost of more blocks in memory.
In our tests, 2 workers instead of 1 saved 0 to 40 % of the time depending on the function (the
most for the tidal analysis, the least for the horizontal regridding), and 4 workers saved at most
15 % more, at twice the memory: that is why the default is 2. Use 1 when the memory is the limit.

On a machine with hyper-threading, ``num_kernels * num_threads`` should be about the number
of physical cores, since two threads of a core do not compute twice as fast.

The numba threading layer
-------------------------

Several dask threads may call the parallel numba kernels at the same time.
The ``workqueue`` threading layer of numba does not support it, unlike the ``omp``
and ``tbb`` ones, which are used when OpenMP or TBB are available.
A control that allows several kernels refuses the ``workqueue`` layer.
Check the layer with :func:`numba.threading_layer` after a first computation, and see
the `numba documentation <https://numba.readthedocs.io/en/stable/user/threading-layer.html>`_
to select one.

.. _indepth.performance.measures:

What was measured
=================

All the figures come from a single machine, hot file caches and synthetic data, one
run each: they give orders of magnitude, not guarantees.

The blocks of :func:`xarray.apply_ufunc` have the working dimension last. When it is not the
last one in the data, the block is a transposed view that the kernel copies. Kernels written for
the two layouts, on ``float32`` arrays and dask blocks, show the time with the working dimension
last divided by the time with the working dimension left in place:

.. list-table::
    :header-rows: 1

    * - Working dimension and order
      - Time, small arrays
      - Time, 0.8 to 3.2 GB
    * - ``z`` of ``(t, z, y, x)``, interpolation or running mean
      - 1.6 to 1.8
      - 1.6 to 2.4
    * - time first, tidal analysis
      - 1.0 to 2.7
      - 1.6 to 3.6, with a block of memory in more
    * - ``y, x`` of ``(y, x, t, z)``, horizontal regridding
      - 1.5 to 6
      - 1.6 to 5.7
    * - ``y, x`` of ``(t, z, y, x)``, horizontal regridding
      - 0.5 to 0.9
      - not measured
    * - constituents first, tidal prediction
      - 0.5 to 1.2
      - 0.5 to 1.4

The cost does not depend on the kernel, but on the copy of the block, which grows with its size:
smaller blocks, like tiles of a few lines for the tidal analysis, reduce it. A working dimension that
is already the last one costs nothing.

The depths that don't have the time dimension, like a ``(z, y, x)`` depth for ``(time, z, y, x)``
data, are not broadcasted to the shape of the data in :func:`xoa.interp.isoslice` and
:func:`xoa.regrid.regrid1d`, which saves the memory of a copy of the data.

The tidal analysis of a ``(8760, 302, 302)`` ``float32`` series of 3.2 GB, in blocks of 50 lines
and with 8 cpus, processes the points by slabs of 64 (:func:`xoa.core.tide.analyse_ssh`),
which keeps the temporaries of the kernel in the cache:

Time is the last dimension for 1 worker and 8 threads: 70.9 s before and 12.3 s after, since
the kernel is called once on all the points instead of once per point.

.. list-table::
    :header-rows: 1

    * - Workers
      - Time
      - Memory
    * - 1, before
      - 18.3 s
      - 4.7 GB
    * - 1, slabs
      - 10.7 s
      - 1.0 GB
    * - 2, before
      - 10.5 s
      - 8.9 GB
    * - 2, slabs
      - 7.5 s
      - 2.1 GB

The horizontal regridding of a ``(16, 50, 502, 502)`` ``float32`` array of 800 MB to a
600 x 600 grid with the bilinear method, in blocks of 4 times and 25 levels:

.. list-table::
    :header-rows: 1

    * - Workers and threads
      - Before: loaded as a whole
      - Block by block
    * - 1 and 1
      - 15.1 s, 6.1 GB
      - 13.6 s, 0.9 GB
    * - 2 and 4
      - 9.5 s, 6.2 GB
      - 6.9 s, 1.4 GB

With the dimensions in another order, like ``(y, x, time, z)``, the blocks are 6 to 8 % slower.

Appendix: the paths of a computation
====================================

.. figure:: _static/parallel-stack.png
    :width: 60%
    :alt: The layers between the public functions and the kernels

    The layers: :func:`xoa.parallel.apply_ufunc_along_dim` and :func:`xoa.parallel.apply_ufunc_over_dims`
    are built on :func:`xoa.parallel.apply_ufunc_ctl`, which runs the blocks of
    :func:`xarray.apply_ufunc` under the parallel control.

.. figure:: _static/parallel-paths.png
    :width: 90%
    :alt: From the public functions to the block kernels through the parallel control

    The path of each computation, for a field ``(t, z, y, x)``. The working dimensions (orange)
    are moved last by xarray to make the block, and the kernel reads the block along them:
    the regridding kernels along the last axis, the tidal ones through
    :func:`xoa.core.num.map_last_axis` with the time first. Every entry point runs the
    blocks through :func:`xoa.parallel.apply_ufunc_ctl`. A red arrow is a copy of the block:
    the vertical kernels copy it when ``z`` is not the last axis in memory, as in ``(t, z, y, x)``.

The entry is chosen as explained in :mod:`xoa.parallel`. Use
:func:`xoa.parallel.apply_ufunc_along_dim` for one working dimension and coordinates with some of the
dimensions, :func:`xoa.parallel.apply_ufunc_over_dims` for one or several working dimensions and a
single array, and :func:`xoa.parallel.apply_ufunc_ctl` for anything else.
