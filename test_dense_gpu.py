import os
import unittest

import numpy as np

from bench_packed import matrix
from dense_gpu import DenseStore
from packed import DENSE_TYPES, PackedMatrix


class TestDenseGPU(unittest.TestCase):
    def test_budget(self):
        self.assertRaises(ValueError, DenseStore, -1)
        self.assertRaises(ValueError, DenseStore, 4097)

    @unittest.skipUnless(os.getenv("EMBER_TEST_DENSE") == "1", "Requires CUDA")
    def test_all(self):
        rng = np.random.default_rng(719)
        store = DenseStore(6)
        try:
            for name, n in DENSE_TYPES.items():
                w = PackedMatrix(matrix(rng, name, n))
                gpu = store.place(w)
                self.assertIsNot(gpu, w)
                for size in (1, 2, 3, 4):
                    x = rng.standard_normal((size, 2048), dtype=np.float32)
                    expected = w.batch(x)
                    actual = gpu.batch(x)
                    self.assertLess(
                        np.linalg.norm(actual - expected) / np.linalg.norm(expected),
                        1e-6,
                        name,
                    )
            self.assertRaises(ValueError, gpu.batch, np.ones((5, 2048)))
            while store.place(w) is not w:
                pass
            self.assertLessEqual(store.used, store.size)
        finally:
            store.close()
        self.assertRaises(ValueError, gpu.batch, x)
