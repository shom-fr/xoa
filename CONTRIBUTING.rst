.. _contributing:

Contributing
============

Issues
------

Report bugs and ask for features on the `issue tracker <https://github.com/shom-fr/xoa/issues>`_.
For a bug, give the code that reproduces it and the output of ``xoa info versions``.

Pull requests
-------------

- Branch from ``develop`` and open the pull request against it.
- Install the pre-commit hooks (``pre-commit install``), which run ``ruff`` like the CI.
- Add tests and run ``pytest``.
- Squash feature pull requests into ``develop``: one commit per pull request.
- Document user visible changes in ``CHANGES.rst`` under ``Unreleased``,
  and list new modules in ``api.rst``.
- Follow the ``CODE_OF_CONDUCT.rst``.

Parallel computations
---------------------

The parallelism comes from the numba kernels (``prange``, ``target="parallel"``) and the BLAS
library, which use several threads **inside a block**. Dask only cuts the arrays into blocks and
runs a few of them at the same time, so that the memory is bounded: it is never what speeds up a
kernel. The number of blocks, of simultaneous kernels and of threads in each one are the
``num_workers``, ``num_kernels`` and ``num_threads`` of :class:`xoa.core.parallel.ParallelControl`,
set by the ``parallel`` options or by a ``with ParallelControl(...)`` context, see
:ref:`indepth.performance`.

- Apply a kernel along a dimension with :func:`xoa.grid.map_along_dim`, which keeps the dimension in
  place, and a kernel to the blocks of data arrays or datasets with
  :func:`xoa.parallel.apply_ufunc_ctl`, or :func:`xoa.parallel.apply_along_dims` when the function
  works on the last axes of a block. Never call :func:`xarray.apply_ufunc` yourself: they run
  the kernel of dask blocks under the control, since every dask worker would otherwise run it with
  all the cpus, and do nothing on numpy arrays, which keep all the threads. Only
  ``dask.array.map_blocks`` is called directly, with ``xoa.core.parallel.wrap_lazy(func, *arrays)``.
  ``tests/test_core_parallel.py`` fails otherwise.
- The working dimensions of a block are never chunked: they are merged by these functions, with a
  warning that tells to chunk the other ones.
- Give ``output_dtypes`` for dask arrays, and ``output_sizes`` (in ``dask_gufunc_kwargs``)
  for new dimensions. Library functions take no thread or worker argument.
- Do not allocate temporaries of the size of a block in a kernel: process the points by slabs that
  fit in the cache, like :func:`xoa.core.tide.analyse_ssh`.
- Keep the floating type of the input, ``float32`` in and ``float32`` out, and compute in double
  precision inside the kernels. Use :func:`xoa.core.num.get_float_dtype` and
  :func:`xoa.core.num.cast_scalar`, and give the kernels a ``float32`` signature when they are
  ``numba.guvectorize`` functions.
- Test numpy and dask arrays, ``float32`` and ``float64``, and the order of the dimensions.
- Several kernels called at the same time need the ``omp`` or ``tbb`` threading layer of numba.

How to release
--------------

The version comes from the git tag (``setuptools-scm``) and follows ``YYYY.M.patch``.

#. Title the ``Unreleased`` changes of ``CHANGES.rst`` with the version,
   and leave an empty ``Unreleased`` above.
#. Merge a ``Version YYYY.M.patch`` pull request from ``develop`` to ``main``
   with a **merge commit**, not a squash: a squash would leave ``main`` out of the
   history of ``develop`` and the next release pull request would show conflicts.
#. Tag the merge commit and push the tag::

       git tag -a vYYYY.M.patch -m "Version YYYY.M.patch"
       git push origin vYYYY.M.patch

#. Create a GitHub release from the tag, with the notes of ``CHANGES.rst``: it runs the
   workflow that publishes to PyPI::

       python bin/release_notes.py YYYY.M.patch | gh release create vYYYY.M.patch --notes-file -

#. Check Read the Docs and merge the pull request of the
   `conda-forge feedstock <https://github.com/conda-forge/xoa-feedstock>`_.
#. Merge ``main`` back into ``develop``: a fast-forward, unless ``main`` received
   other commits. It keeps the tag reachable from ``develop`` for the dev versions.
