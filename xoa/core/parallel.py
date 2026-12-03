#!/usr/bin/env python3
"""Control of the parallelism of dask workers and numba threads

Several dask threads (the workers) may call parallel numba kernels at the same
time, each one using as many numba threads as cpus, which oversubscribes the cpus
and may use a lot of memory. :class:`ParallelControl` sets the number of workers,
the number of kernels that run at the same time and the number of threads
inside each kernel, for numba and for the BLAS library.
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
import contextlib
import logging
import sys
import threading

import numba as nb
from threadpoolctl import threadpool_limits

from .. import exceptions

logger = logging.getLogger(__name__)

_ACTIVE = []
_LOCK = threading.Lock()
_DEFAULT = {}
_SHARED = {}

#: Largest automatic number of workers: more only raises the memory, not the speed
MAX_AUTO_WORKERS = 4

#: Names of the options of the ``parallel`` section that build a :class:`ParallelControl`
PARALLEL_OPTIONS = ("num_workers", "num_kernels", "num_threads")


@nb.njit(parallel=True, cache=True)
def _probe(n):
    total = 0
    for i in nb.prange(n):
        total += i
    return total


def get_threading_layer():
    """Get the numba threading layer, which is chosen at the first parallel kernel

    A tiny parallel kernel is run to make the choice if no one has run yet and the
    layer is not forced with ``NUMBA_THREADING_LAYER``.
    """
    try:
        return nb.threading_layer()
    except ValueError:
        pass
    if nb.config.THREADING_LAYER not in ("default", ""):
        return nb.config.THREADING_LAYER
    _probe(8)
    return nb.threading_layer()


def get_auto_workers():
    """Automatic number of workers: half of the cpus numba can use, from 1 to :data:`MAX_AUTO_WORKERS`"""
    return max(1, min(MAX_AUTO_WORKERS, nb.config.NUMBA_NUM_THREADS // 2))


def get_distributed_client():
    """Get the active :class:`distributed.Client`, or None (also without distributed)"""
    if "distributed" not in sys.modules:
        return None
    try:
        return sys.modules["distributed"].get_client()
    except ValueError:
        return None


class ParallelControl:
    """Control the number of workers, simultaneous kernels and threads

    It is a context manager: the functions that build dask graphs of blocks, like
    :func:`xoa.parallel.apply_ufunc_along_dim`, wrap their block function with the control
    that is active when they are called, or with the one of the ``parallel`` options.
    The kernel and thread settings stay attached to the graph, so the computation may
    happen after leaving the context, but the number of workers only applies to the
    computations done inside the context.

    The block functions can be pickled: under a :mod:`distributed` client, which is
    left in charge of the scheduler, each worker process rebuilds the control, so
    `num_kernels` and `num_threads` apply in every process while `num_workers` is not.

    Parameters
    ----------
    num_workers: int
        Number of dask threads, hence of blocks in memory at the same time.
        It bounds the memory, since each worker keeps its input block.
        ``0`` means automatic: half of the cpus numba can use, between 1 and
        :data:`MAX_AUTO_WORKERS`.
    num_kernels: int, None
        Maximal number of kernels that run at the same time, which bounds the
        output and temporary arrays of the kernels. It cannot exceed `num_workers`.
        ``0`` or ``None`` means automatic: as many as `num_workers`, except with the
        numba workqueue threading layer, which needs 1.
    num_threads: int, None
        Number of threads in each kernel, for numba and for the BLAS library that
        numpy and scipy use for the linear algebra (as in the tidal analysis).
        ``0`` means automatic: the cpus numba can use divided by `num_kernels`.
        ``None`` keeps the numba and BLAS defaults. A value above the number of threads
        numba started with (``NUMBA_NUM_THREADS``) is lowered to it.

    Example
    -------
    >>> with ParallelControl(num_workers=4, num_kernels=2, num_threads=4):  # doctest: +SKIP
    ...     out = xoa.regrid.regrid1d(temp, depths)
    ...     out.compute()
    """

    def __init__(self, num_workers=1, num_kernels=1, num_threads=None):
        num_workers, num_kernels = num_workers or 0, num_kernels or 0
        for name, value in dict(num_workers=num_workers, num_kernels=num_kernels).items():
            if value < 0:
                raise exceptions.XoaError(
                    f"{name} must be 0 (automatic) or at least 1, not {value}"
                )
        if num_threads is not None and num_threads < 0:
            raise exceptions.XoaError(
                f"num_threads must be 0 (automatic) or at least 1, not {num_threads}"
            )
        self._requested_workers = num_workers
        self.num_workers = num_workers or get_auto_workers()
        self.num_threads = num_threads
        self._requested_kernels = num_kernels
        self._num_kernels = None
        self._sem = None
        self._dask_config = None
        self._previous_threads = None
        self._blas_limits = None

    @property
    def threads(self):
        """Number of numba threads to set in a kernel, or None to keep the current ones"""
        if self.num_threads is None:
            return None
        available = nb.config.NUMBA_NUM_THREADS
        if self.num_threads == 0:
            return max(1, available // self.num_kernels)
        return min(self.num_threads, available)

    @property
    def num_kernels(self):
        """Number of simultaneous kernels, resolved at the first access"""
        if self._num_kernels is None:
            requested = self._requested_kernels
            if requested == 0:
                layer = get_threading_layer() if self.num_workers > 1 else None
                self._num_kernels = 1 if layer == "workqueue" else self.num_workers
            else:
                self._num_kernels = min(requested, self.num_workers)
        return self._num_kernels

    def _semaphore(self):
        with _LOCK:
            if self._sem is None:
                self._sem = threading.BoundedSemaphore(self.num_kernels)
            return self._sem

    @classmethod
    def from_options(cls, **kwargs):
        """Create a control from the ``parallel`` options of :mod:`xoa.options`

        The keywords override the options.
        """
        from ..options import get_option

        for name in PARALLEL_OPTIONS:
            if kwargs.get(name) is None:
                kwargs[name] = get_option("parallel", name)
        return cls(**kwargs)

    @classmethod
    @contextlib.contextmanager
    def ensure(cls):
        """Context of the active control, or of the one of the options when none is active

        It is meant for the functions that compute dask graphs themselves, like
        when they write a file.
        """
        active = get_active_control()
        if active is not None:
            yield active
        else:
            with cls.from_options() as control:
                yield control

    def __repr__(self):
        kernels = self._num_kernels or self._requested_kernels or "auto"
        return (
            f"ParallelControl(num_workers={self.num_workers}, num_kernels={kernels}, "
            f"num_threads={self.num_threads})"
        )

    def __enter__(self):
        import dask

        self.check()
        if get_distributed_client() is None:
            self._dask_config = dask.config.set(scheduler="threads", num_workers=self.num_workers)
        else:  # the cluster decides of the scheduler and of the number of workers
            self._dask_config = dask.config.set({})
        if self.threads is not None:
            self._previous_threads = nb.get_num_threads()
            nb.set_num_threads(self.threads)
            self._blas_limits = limit_blas_threads(self.threads)
        with _LOCK:
            _ACTIVE.append(self)
        logger.info(
            "Parallel control set: %r, %s thread(s) in each kernel", self, self.threads or "default"
        )
        return self

    def __exit__(self, *exc):
        with _LOCK:
            _ACTIVE.remove(self)
        if self._blas_limits is not None:
            self._blas_limits.restore_original_limits()
            self._blas_limits = None
        if self._previous_threads is not None:
            nb.set_num_threads(self._previous_threads)
            self._previous_threads = None
        self._dask_config.__exit__(*exc)
        self._dask_config = None

    def check(self):
        """Refuse several simultaneous kernels with the numba workqueue layer

        The workqueue layer aborts the whole process when parallel kernels are
        launched from several threads.
        """
        if self.num_kernels > 1 and get_threading_layer() == "workqueue":
            raise exceptions.XoaError(
                "The numba workqueue threading layer does not support parallel kernels "
                "called from several threads: use num_kernels=1 or the omp or tbb layer"
            )

    def settings(self):
        """Arguments that recreate this control, as ``(workers, kernels, threads)``"""
        # The requested values: a process with other cpus resolves the automatic ones itself
        return (self._requested_workers, self._requested_kernels, self.num_threads)

    def wrap(self, func):
        """Return `func` that applies this control when it is called

        The result can be pickled to run in another process.
        """
        self.check()
        return _BlockFunction(self, func)


def limit_blas_threads(num_threads):
    """Limit the threads of the BLAS libraries of the process

    Only the BLAS libraries are limited, not the OpenMP runtime that the numba
    threading layer may use.  The returned object has a ``restore_original_limits`` method.
    """
    return threadpool_limits(limits=num_threads, user_api="blas")


class _BlockFunction:
    """A function that runs under the limits of a :class:`ParallelControl`

    It sets the numba threads for the call, restores them after, and lets only
    `num_kernels` calls run at the same time in a process.
    """

    def __init__(self, control, func):
        self.control = control
        self.func = func
        self.sem = control._semaphore()
        self.__name__ = getattr(func, "__name__", type(func).__name__)

    def __call__(self, *args, **kwargs):
        threads = self.control.threads
        previous = None
        if threads is not None:
            previous = nb.get_num_threads()
            nb.set_num_threads(threads)
        try:
            with self.sem:
                return self.func(*args, **kwargs)
        finally:
            if previous is not None:
                nb.set_num_threads(previous)

    def __reduce__(self):
        # The semaphore stays in the process: the receiving one rebuilds its own
        return _rebuild_block_function, (self.func, self.control.settings())


def _rebuild_block_function(func, settings):
    return _get_shared_control(settings).wrap(func)


def _get_shared_control(settings):
    # One control per settings in a process, so that the kernels of all its blocks share a semaphore
    with _LOCK:
        if settings not in _SHARED:
            control = ParallelControl(*settings)
            if control.threads is not None:
                # A process that rebuilds the control has no context to set the BLAS threads
                limit_blas_threads(control.threads)
            _SHARED[settings] = control
        return _SHARED[settings]


def wrap_lazy(func, *objs):
    """Wrap a block function with the active control when one of the objects holds dask arrays

    A function that is computed at once, with numpy arrays, keeps all the numba threads.
    """
    if any(getattr(obj, "chunks", None) for obj in objs):
        return get_control().wrap(func)
    return func


def get_active_control():
    """Get the innermost active :class:`ParallelControl`, or None"""
    with _LOCK:
        return _ACTIVE[-1] if _ACTIVE else None


def get_control():
    """Get the active :class:`ParallelControl`, or the one of the ``parallel`` options"""
    active = get_active_control()
    if active is not None:
        return active
    from ..options import get_option

    key = tuple(get_option("parallel", name) for name in PARALLEL_OPTIONS)
    if key not in _DEFAULT:
        _DEFAULT[key] = ParallelControl(*key)
    return _DEFAULT[key]
