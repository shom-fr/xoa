"""
Low level numeric utilities

The numerical inputs and outputs of all these routines are of scalar
or numpy.ndarray type.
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
import os

import numba
import numpy as np

NOT_CI = os.environ.get("CI", "false") == "false"
EPSILON = 1e-12


@numba.njit(cache=NOT_CI)
def get_iminmax(data1d):
    """The first and last non nan values for a 1d array

    Parameters
    ----------
    data1d: array_like(n)

    Return
    ------
    int
        Index of the first valid value
    int
        Index of the last valid value
    """
    imin = -1
    imax = -1
    n = len(data1d)
    for i in range(n):
        if imin < 0 and not np.isnan(data1d[i]):
            imin = i
        if imax < 0 and not np.isnan(data1d[n - 1 - i]):
            imax = n - 1 - i
        if imax > 0 and imin > 0:
            break
    return imin, imax


@numba.njit(numba.int64[:](numba.int64, numba.int64[:]), cache=NOT_CI)
def unravel_index(i, shape):

    ir = i
    ndim = len(shape)
    ii = np.zeros(ndim, np.int64)
    for o in range(ndim):
        if o != ndim - 1:
            base = np.prod(shape[o + 1 :])
        else:
            base = 1
        ii[o] = ir // base
        ir -= ii[o] * base
        # print(o, base, ir)
    return ii


@numba.njit(numba.int64(numba.int64[:], numba.int64[:]), cache=NOT_CI)
def ravel_index(ii, shape):
    ir = 0
    ndim = len(shape)
    for o in range(ndim):
        if o != ndim - 1:
            base = np.prod(shape[o + 1 :])
        else:
            base = 1
        # print(ii[o], base)
        ir += ii[o] * base
    return ir


def is_float(arr):
    """Tell if an array, or a dtype, is a single or double precision float"""
    return np.dtype(getattr(arr, "dtype", arr)) in (np.float32, np.float64)


def map_last_axis(func, arrays, n_out=None, dtype=None):
    """Call a function of ``(n, ns)`` arrays, whose working axis is first, on arrays that have it last

    It is the adapter of the kernels that take the working axis first, like those of
    :mod:`xoa.core.tide` and :mod:`xoa.core.signal`, to the blocks of
    :func:`xoa.parallel.apply_ufunc_along_dim`: the points are flattened and the kernel is called once.
    The kernels that take an ``axis``, like those of :mod:`xoa.core.regrid`, do not need it.

    Parameters
    ----------
    func: callable
        Function of 2D arrays ``(n, ns)`` that returns a 2D array of `n_out` rows
    arrays: list of numpy.ndarray
        Arrays that have the same shape, the last axis being the working one
    n_out: int, None
        Size of the result along the last axis, which defaults to the input one
    dtype: numpy.dtype, None
        Type of the result, which defaults to the type of the result of `func`

    Return
    ------
    numpy.ndarray
        Array of the shape of the first one, with `n_out` along the last axis
    """
    flat = (arr.reshape(-1, arr.shape[-1]).T for arr in arrays)  # views when the strides allow it
    out = func(*flat).T
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out.reshape(arrays[0].shape[:-1] + (arrays[0].shape[-1] if n_out is None else n_out,))


def get_float_dtype(*arrays):
    """Get the floating type shared by arrays

    Parameters
    ----------
    arrays: array_like
        Objects that have a ``dtype``. Those that have not, like Python scalars, are ignored.

    Returns
    -------
    numpy.dtype
        Their common type if they are all floating, like ``float32`` if all of them are,
        else ``float64``, which is also the default when there is no array.
    """
    dtypes = [a.dtype for a in arrays if hasattr(a, "dtype")]
    if dtypes and all(np.issubdtype(dtype, np.floating) for dtype in dtypes):
        return np.result_type(*dtypes)
    return np.dtype("d")


def get_kernel_dtype(*arrays):
    """Floating type in which numba kernels get arrays: ``float32`` if all are, else ``float64``

    The kernels accumulate in double precision whatever this type is.
    """
    return (
        np.dtype("f") if all(np.asarray(a).dtype == np.float32 for a in arrays) else np.dtype("d")
    )


def float_signatures(*args):
    """Signatures of a numba gufunc, for single and double precision

    Parameters
    ----------
    args: int, numba type
        Number of dimensions of an array argument, or the type of a scalar argument.
        All the arrays are of the same floating type in a signature.

    Returns
    -------
    list of tuple
        The two signatures, which are ``float32`` and ``float64`` arrays.
    """
    return [
        tuple(dtype[(slice(None),) * arg] if isinstance(arg, int) else arg for arg in args)
        for dtype in (numba.float32, numba.float64)
    ]


def cast_scalar(value, dtype):
    """Cast a scalar to a type, so that it does not promote the arrays it is combined with

    Arrays are returned unchanged.
    """
    return np.dtype(dtype).type(value) if np.ndim(value) == 0 else value


def map_slabs(func, n_out, arrays, slab):
    """Apply a function to slabs of points, converted to double precision

    The temporaries of the function then have the size of a slab and not of the arrays,
    and stay in the cache.

    Parameters
    ----------
    func: callable
        Function of the slabs ``(nt, nslab)`` that returns an array ``(n_out, nslab)``
    n_out: int
        Number of rows of the result of `func`
    arrays: list of array_like
        Arrays ``(nt, ns)`` in any type, that are sliced along their last dimension
    slab: int
        Number of points of a slab

    Returns
    -------
    numpy.ndarray
        Results of the slabs, of shape ``(n_out, ns)`` and double precision
    """
    out = np.empty((n_out, arrays[0].shape[1]))
    for start in range(0, out.shape[1], slab):
        part = slice(start, start + slab)
        out[:, part] = func(*(np.asarray(a[:, part], dtype="d") for a in arrays))
    return out


def call_astype(func, arr, dtype, **kwargs):
    """Call a function on an array, as a numpy one, and convert its result to a type

    It is made for the block functions of dask arrays, with :func:`functools.partial`.
    The conversion copies the result only if its type is different.
    """
    return func(np.asarray(arr), **kwargs).astype(dtype, copy=False)


def as_float_array(arr):
    """Convert input to at least 1D float array, useful for numba accelerated functions

    Parameter
    ---------
    arr: boolean, int, float, datetime64, dask.array

    Returns
    -------
    array
        Array of floats
    """
    arr = np.asarray(arr)
    arr = np.atleast_1d(arr)
    if arr.dtype.type is np.datetime64:
        arr = (arr - np.datetime64("1950-01-01", "us")) / np.timedelta64(1, "us")
    elif arr.dtype.char in 'il?':
        arr = arr.astype("d")
    return arr


def view_along_axis(arr, axis):
    """View an array as a 3D array ``(nouter, n, ninner)`` around an axis

    ``nouter`` is the product of the sizes of the axes before `axis`,
    ``n`` the size along `axis` and ``ninner`` the product of the sizes of the axes
    after it. This is a view whenever the axes before and after `axis` can be merged
    with their strides, as for C-contiguous arrays, transposed ones and broadcasted ones,
    and a copy otherwise. It lets numba kernels work along an axis without moving it.

    Parameters
    ----------
    arr: numpy.ndarray
    axis: int

    Return
    ------
    numpy.ndarray
        3D array

    See also
    --------
    broadcast_along_axis
    """
    arr = np.asarray(arr)
    axis = axis % arr.ndim
    shape = arr.shape
    new_shape = (int(np.prod(shape[:axis])), shape[axis], int(np.prod(shape[axis + 1 :])))
    return arr.reshape(new_shape)  # a view unless the axes cannot be merged with their strides


def broadcast_along_axis(*arrays, axis=-1):
    """Broadcast arrays against each other, except along an axis, and view them in 3D

    The arrays follow the numpy broadcasting rules, except along `axis` where their
    sizes may differ, like the input data, input coordinates and output coordinates
    of an interpolation. Each array is then viewed with :func:`view_along_axis`
    as ``(mouter, n, minner)``, where ``mouter`` and ``minner`` are either 1 or the
    broadcasted sizes ``nouter`` and ``ninner``, except that ``mouter`` is the product of the
    last axes before `axis` for an array that misses only the first ones, like a depth of
    ``(y, x, z)`` for data of ``(t, y, x, z)``. Numba kernels can then loop on
    ``nouter * ninner`` columns and index the arrays with modulos.

    The arrays are not copied when the axes before `axis` can be merged with their strides
    and are either all broadcasted, not at all, or only the first ones, and the same for the
    axes after `axis`, which is the case of C-contiguous and of transposed arrays.
    They are broadcasted with a copy otherwise.

    Parameters
    ----------
    arrays: numpy.ndarray
        Arrays with fewer dimensions are prepended with axes of size 1, like with numpy.
    axis: int
        Working axis, relative to the array of greatest number of dimensions

    Return
    ------
    list of numpy.ndarray
        3D arrays
    tuple
        Broadcasted shape of the axes before `axis`
    tuple
        Broadcasted shape of the axes after `axis`

    Example
    -------
    .. ipython:: python

        @suppress
        import numpy as np
        @suppress
        from xoa.core.num import broadcast_along_axis
        data = np.ones((3, 10, 4, 5))  # (t, z, y, x)
        depth = np.ones((10, 4, 5))  # (z, y, x)
        levels = np.ones((20, 1, 1))  # (zo, 1, 1)
        views, outer, inner = broadcast_along_axis(data, depth, levels, axis=1)
        [view.shape for view in views], outer, inner

    See also
    --------
    view_along_axis
    """
    arrays = [np.asarray(arr) for arr in arrays]
    ndim = max(arr.ndim for arr in arrays)
    axis = axis % ndim
    arrays = [arr.reshape((1,) * (ndim - arr.ndim) + arr.shape) for arr in arrays]
    outer = np.broadcast_shapes(*(arr.shape[:axis] for arr in arrays))
    inner = np.broadcast_shapes(*(arr.shape[axis + 1 :] for arr in arrays))
    views = []
    for arr in arrays:
        shape, ax = arr.shape, axis
        before = shape[:axis]
        if before != outer and np.prod(before) != 1:
            lead = next(i for i, size in enumerate(before) if size != 1)
            if outer[lead:] == before[lead:]:  # broadcasted along the first axes only: no copy
                arr = arr.reshape(before[lead:] + shape[axis:])
                shape, ax = arr.shape, axis - lead
            else:
                shape = outer + shape[axis:]
        if shape[ax + 1 :] != inner and np.prod(shape[ax + 1 :]) != 1:
            shape = shape[: ax + 1] + inner
        if shape != arr.shape:  # partly broadcasted
            arr = np.broadcast_to(arr, shape)
        views.append(view_along_axis(arr, ax))
    return views, outer, inner


EMPTY_OFFSETS = np.empty(0, dtype=np.int64)


class CsrMatrix:
    """Minimal CSR sparse matrix — replaces scipy.sparse.csr_matrix for the regridder."""

    __slots__ = ('indptr', 'indices', 'data', 'shape', 'nnz')

    def __init__(self, indptr, indices, data, shape):
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.data = np.asarray(data, dtype=np.float64)
        self.shape = tuple(shape)
        self.nnz = int(len(self.data))


def coo_to_csr(row_indices, col_indices, weights_data, n_rows, n_cols):
    """Convert COO sparse triplets to a CsrMatrix.

    Parameters
    ----------
    row_indices, col_indices : array-like of int
        Row and column indices of non-zero entries (COO format).
    weights_data : array-like of float
        Non-zero values.
    n_rows, n_cols : int
        Matrix dimensions.

    Returns
    -------
    CsrMatrix
    """
    row = np.asarray(row_indices, dtype=np.int64)
    col = np.asarray(col_indices, dtype=np.int64)
    data = np.asarray(weights_data, dtype=np.float64)
    order = np.argsort(row, kind='stable')
    col_sorted = col[order]
    data_sorted = data[order]
    counts = np.bincount(row[order], minlength=n_rows)
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return CsrMatrix(indptr, col_sorted, data_sorted, (n_rows, n_cols))


@numba.njit(cache=NOT_CI, parallel=True)
def csr_spmm_skipna_unified(
    indptr, indices, full_wdata, core_wdata, core_offsets, X, out, na_thres=1.0
):
    """
    Unified skipna SpMM: out[i,k] = weighted sum of X[stencil, k] with NaN renorm.

    For each output cell (i, k):
      1. Scan the full stencil for NaN.
      2. No NaN  → apply full_wdata (clean interpolation).
      3. NaN found, core_offsets empty → renormalize over all entries (bilinear/conservative).
      4. NaN found, core_offsets set  → renormalize over core entries only (bicubic fallback).

    Parameters
    ----------
    indptr      : int64[n_dst+1]
    indices     : int64[nnz]
    full_wdata  : float64[nnz]   weights for the no-NaN path
    core_wdata  : float64[nnz]   weights for the NaN fallback (same as full_wdata for non-bicubic)
    core_offsets: int64[n_core]  intra-row offsets; EMPTY_OFFSETS → use all entries
    X           : float32 or float64[n_src, K]  C-contiguous
    out         : same type as X, [n_dst, K]  pre-allocated, overwritten in place
    na_thres    : float
    """
    n_dst = indptr.shape[0] - 1
    K = X.shape[1]
    thres = min(max(1.0 - na_thres, EPSILON), 1.0 - EPSILON)
    n_core = core_offsets.shape[0]
    use_all_fallback = n_core == 0

    for i in numba.prange(n_dst):
        p0 = indptr[i]
        p1 = indptr[i + 1]

        if p0 == p1:
            for k in range(K):
                out[i, k] = np.nan
            continue

        for k in range(K):
            has_nan = False
            for p in range(p0, p1):
                if np.isnan(X[indices[p], k]):
                    has_nan = True
                    break

            if not has_nan:
                s = 0.0
                for p in range(p0, p1):
                    s += full_wdata[p] * X[indices[p], k]
                out[i, k] = s

            elif use_all_fallback:
                s = 0.0
                w_valid = 0.0
                for p in range(p0, p1):
                    v = X[indices[p], k]
                    if not np.isnan(v):
                        w = core_wdata[p]
                        s += w * v
                        w_valid += w
                out[i, k] = np.nan if w_valid < thres else s / w_valid

            else:
                s = 0.0
                w_valid = 0.0
                for c in range(n_core):
                    p = p0 + core_offsets[c]
                    v = X[indices[p], k]
                    if not np.isnan(v):
                        w = core_wdata[p]
                        s += w * v
                        w_valid += w
                out[i, k] = np.nan if w_valid < thres else s / w_valid


@numba.njit(cache=NOT_CI, nogil=True)
def sturm_count(d, e2, x):
    """Number of eigenvalues of a symmetric tridiagonal matrix below x, with a Sturm sequence"""
    tiny = 1e-100
    count = 0
    q = d[0] - x
    if q < 0:
        count += 1
    for k in range(1, d.size):
        if q == 0.0:
            q = tiny
        q = d[k] - x - e2[k - 1] / q
        if q < 0:
            count += 1
    return count


@numba.njit(cache=NOT_CI, nogil=True)
def tridisolve(dl, d, du, b):
    """Solve a tridiagonal system in place, with partial pivoting, like LAPACK dgtsv

    The diagonals are modified, and `b` is replaced by the solution.
    """
    tiny = 1e-100
    n = d.size
    du2 = np.zeros(max(n - 2, 1))
    for i in range(n - 1):
        if abs(d[i]) >= abs(dl[i]):
            if d[i] == 0.0:
                d[i] = tiny
            fact = dl[i] / d[i]
            d[i + 1] -= fact * du[i]
            b[i + 1] -= fact * b[i]
        else:
            fact = d[i] / dl[i]
            d[i] = dl[i]
            temp = d[i + 1]
            d[i + 1] = du[i] - fact * temp
            if i < n - 2:
                du2[i] = du[i + 1]
                du[i + 1] = -fact * du2[i]
            du[i] = temp
            temp = b[i]
            b[i] = b[i + 1]
            b[i + 1] = temp - fact * b[i + 1]
    if d[n - 1] == 0.0:
        d[n - 1] = tiny
    b[n - 1] /= d[n - 1]
    if n > 1:
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2]
    for i in range(n - 3, -1, -1):
        b[i] = (b[i] - du[i] * b[i + 1] - du2[i] * b[i + 2]) / d[i]


@numba.njit(cache=NOT_CI, nogil=True)
def trideigh(d, e, nmax):
    """Lowest eigenpairs of a symmetric tridiagonal matrix

    The eigenvalues are found by bisection with Sturm sequences and the eigenvectors by
    inverse iteration, which costs a number of operations proportional to the size
    of the matrix and to the number of eigenpairs.
    """
    m = d.size
    e2 = e * e
    values = np.empty(nmax)
    vectors = np.empty((m, nmax))

    # Bounds of the spectrum, from Gershgorin discs
    lo = np.inf
    hi = -np.inf
    for k in range(m):
        radius = 0.0
        if k > 0:
            radius += abs(e[k - 1])
        if k < m - 1:
            radius += abs(e[k])
        lo = min(lo, d[k] - radius)
        hi = max(hi, d[k] + radius)
    scale = max(abs(lo), abs(hi))
    lower = lo
    for n in range(nmax):
        a = lower
        b = hi
        for _ in range(200):
            mid = 0.5 * (a + b)
            if sturm_count(d, e2, mid) > n:
                b = mid
            else:
                a = mid
            if b - a <= 2.0 * 2.2e-16 * (abs(a) + abs(b)) + 1e-300:
                break
        values[n] = 0.5 * (a + b)
        lower = a

        # Inverse iteration, with a shift that is a hair below the eigenvalue
        shift = values[n] - 1e-12 * scale
        x = np.empty(m)
        for k in range(m):
            x[k] = 1.0 + 0.1 * np.sin(1.7 * (k + 1) * (n + 1))
        for _ in range(3):
            dl = e.copy()
            du = e.copy()
            dd = d - shift
            tridisolve(dl, dd, du, x)
            norm = 0.0
            for k in range(m):
                norm += x[k] * x[k]
            norm = np.sqrt(norm)
            for k in range(m):
                x[k] /= norm
        # Orthogonalize against the previous ones, which matters for close eigenvalues
        for j in range(n):
            dot = 0.0
            for k in range(m):
                dot += x[k] * vectors[k, j]
            for k in range(m):
                x[k] -= dot * vectors[k, j]
        norm = 0.0
        for k in range(m):
            norm += x[k] * x[k]
        norm = np.sqrt(norm)
        for k in range(m):
            vectors[k, n] = x[k] / norm
    return values, vectors
