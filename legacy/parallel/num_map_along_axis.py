"""Former xoa.core.num.map_along_axis, a ``(n, ninner)`` function called around any axis

Replaced by ``map_last_axis``: the blocks of apply_ufunc_ctl have the working dimension last.

To restore: paste this code in xoa/core/num.py, which has ``view_along_axis`` and ``numpy as np``,
and call it with ``axis`` in the block functions of xoa/tide/harmonic.py. Not importable on its own.
"""

def map_along_axis(func, arrays, axis, n_out, dtype=float):
    """Call a ``(n, ninner)`` function on arrays viewed around an axis, without moving it

    The function takes 2D arrays and returns a 2D array of ``n_out`` rows.
    When `axis` is the last one, it is called once on all the columns instead of once
    per outer index.

    Parameters
    ----------
    func: callable
    arrays: list of numpy.ndarray
        Arrays that have the same shape
    axis: int
    n_out: int
        Size of the result along `axis`
    dtype: numpy.dtype
        Type of the result

    Return
    ------
    numpy.ndarray
        Array of the shape of the first one, with `n_out` along `axis`

    See also
    --------
    view_along_axis
    """
    views = [view_along_axis(arr, axis) for arr in arrays]
    shape = list(arrays[0].shape)
    shape[axis] = n_out
    if len(views[0]) == 1:  # no outer axes: no copy
        return func(*(view[0] for view in views)).astype(dtype, copy=False).reshape(shape)
    if views[0].shape[2] == 1:  # the axis is the last one: a single call on all the columns
        out = func(*(view[:, :, 0].T for view in views))
        return out.T.astype(dtype, copy=False).reshape(shape)
    out = np.empty((views[0].shape[0], n_out, views[0].shape[2]), dtype)
    for i in range(len(out)):
        out[i] = func(*(view[i] for view in views))
    return out.reshape(shape)
