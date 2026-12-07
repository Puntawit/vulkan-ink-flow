import unittest

import numpy as np

from mac import divergence
from walk_on_boundary import project


class WalkOnBoundaryTest(unittest.TestCase):
    def test_sealed_divergence_free_field_is_unchanged(self):
        n = 8
        rng = np.random.default_rng(42)
        stream = np.zeros((n + 1, n + 1))
        stream[1:-1, 1:-1] = rng.integers(-20, 21, size=(n - 1, n - 1)) / 32
        u = n * np.diff(stream, axis=0)
        v = -n * np.diff(stream, axis=1)
        np.testing.assert_array_equal(divergence(u, v), 0)

        raw_u, raw_v = u.copy(), v.copy()
        raw_u[:, 0] = 0.5
        raw_v[-1, :] = -0.25
        result_u, result_v = project(raw_u, raw_v, 64, 64, 2, rng)
        np.testing.assert_array_equal(result_u, u)
        np.testing.assert_array_equal(result_v, v)
