"""
Test the :mod:`xoa.core.time` module
"""

import numpy as np

from xoa.core import time as ctime


def test_compute_time_frac_indices():
    it, frac = ctime.compute_time_frac_indices(
        np.array([0.0, 1.0, 3.0]), np.array([0.5, 2.0, 5.0, np.nan])
    )
    np.testing.assert_array_equal(it, [0, 1, -1, -1])
    np.testing.assert_allclose(frac[:2], [0.5, 0.5])


def test_to_seconds():
    t = np.array(["1970-01-02", "1970-01-03"], dtype="datetime64[ns]")
    np.testing.assert_array_equal(ctime.to_seconds(t), [86400.0, 172800.0])
    out = ctime.to_seconds(np.array([1, 2], dtype="f4"))
    assert out.dtype == np.float64 and out[1] == 2.0
