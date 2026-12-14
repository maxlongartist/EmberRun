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

    @unittest.skipUnless(os.getenv("EMBER_TEST_DENSE") == "1", "Requires CUDA")
    def test_groups(self):
        from dense_gpu import group
        from moe import gated, sigmoid

        rng = np.random.default_rng(767)
        store = DenseStore(8)
        self.addCleanup(store.close)

        def put(name, rows):
            tensor = matrix(rng, name, DENSE_TYPES[name])
            tensor.data = tensor.data.reshape(rows, -1)
            return store.place(PackedMatrix(tensor))

        a, b, c = put("Q6_K", 512), put("Q4_K", 512), put("Q5_K", 2048)
        for count in range(1, 5):
            x = rng.standard_normal((count, 2048), dtype=np.float32) / 64
            gx, bx = group((a, b), x)
            np.testing.assert_array_equal(gx, a.batch(x))
            np.testing.assert_array_equal(bx, b.batch(x))
            triple = group((a, b, a), x)
            np.testing.assert_array_equal(triple[2], gx)
            z = gx / 4
            for actual, expected in (
                (group((a, c), x, 1)[0], c.batch(z * sigmoid(z))),
                (
                    group((a, b, c), x, 2)[0],
                    gated(lambda i, v: (a, b, c)[i].batch(v), x),
                ),
            ):
                self.assertLess(
                    np.linalg.norm(actual - expected) / np.linalg.norm(expected), 1e-6
                )
        self.assertIsNone(group((a, np.ones(1)), x))
        self.assertRaises(RuntimeError, group, (a, a), x, 1)

    @unittest.skipUnless(os.getenv("EMBER_TEST_DENSE") == "1", "Requires CUDA")
    def test_mixer(self):
        from dense_gpu import Mixer, group
        from moe import sigmoid
        from qwen import rms

        store = DenseStore(16)
        self.addCleanup(store.close)
        rng = np.random.default_rng(324)

        def put(rows, cols):
            t = matrix(rng, "Q8_0", 34)
            a = rng.integers(0, 256, (rows, cols // 32, 34), dtype="u1")
            a[:, :, :2] = [0, 12]
            t.data = a.reshape(rows, -1)
            return store.place(PackedMatrix(t))

        down, up = put(256, 8192), put(8192, 256)
        norm = rng.standard_normal((4, 2048), dtype="f4")
        inject = rng.standard_normal((4, 8192), dtype="f4") / 64
        extra = (put(512, 2048), put(256, 2048), put(256, 2048))
        for tail in ((), extra[:2], extra):
            mixer = Mixer.place(store, norm, down, up, inject, tail)
            for n in range(1, 5):
                h = rng.standard_normal((n, 4, 2048), dtype="f4")
                z = rms(h) * norm
                flat = z.reshape(n, -1)
                gate = group((down, up), flat, 1)[0]
                x = (sigmoid(gate).reshape(h.shape) * z).mean(axis=1)
                y = 2 * sigmoid(np.stack([inject @ row for row in flat]) / 4)
                actual, scales, projections = mixer(h)
                np.testing.assert_allclose(actual, x, atol=3e-6, rtol=1e-5)
                np.testing.assert_allclose(scales[:, :, 0], y, atol=3e-6)
                for a, w in zip(projections, tail, strict=True):
                    np.testing.assert_array_equal(a, w.batch(actual))
        self.assertIsNone(Mixer.place(store, norm, down, up, inject[:2]))
        store.close()
        self.assertRaises(ValueError, mixer, h)
