import unittest

import gguf
import numpy as np

from packed import LIB, TYPES, product


class Packed(unittest.TestCase):
    def test_reject(self):
        with self.assertRaises(ValueError):
            product(
                np.zeros((1, 66), "u1"), gguf.GGMLQuantizationType.IQ2_XXS, np.ones(255)
            )

    @unittest.skipUnless(LIB.is_file(), "Compile iq.c to test native kernels")
    def test_codes(self):
        rng = np.random.default_rng(14)
        for name, n in TYPES.items():
            kind = gguf.GGMLQuantizationType[name]
            data = rng.integers(0, 256, (96, 8, n), dtype="u1")
            if n == 56:
                for i, b in enumerate((0, 0, 12, 3)):
                    data[:, :, 49 + 2 * i] = (data[:, :, 49 + 2 * i] & 15) | (b << 4)
            else:
                data[:, :, :2] = [0, 60]
            a = data.reshape(96, -1)
            x = rng.standard_normal(2048).astype("f4")
            ref = gguf.dequantize(a, kind) @ x
            np.testing.assert_allclose(
                product(a, kind, x), ref, rtol=2e-4, atol=0.02, err_msg=name
            )
            for j in [0, 7, 8, 15, 31, 32, 63, 128, 245, 255, 2047]:
                x.fill(0)
                x[j] = 1
                np.testing.assert_array_equal(
                    product(a, kind, x), gguf.dequantize(a, kind)[:, j], err_msg=name
                )


@unittest.skipUnless(LIB.is_file(), "Compile iq.c to test native kernels")
class Dense(unittest.TestCase):
    def test_dense(self):
        from types import SimpleNamespace

        from packed import DENSE_TYPES, PackedMatrix

        rng = np.random.default_rng(92)
        for name, n in DENSE_TYPES.items():
            with self.subTest(name=name):
                kind = gguf.GGMLQuantizationType[name]
                a = rng.integers(
                    0, 256, (7, 2048 // (32 if n == 34 else 256), n), dtype="u1"
                )
                off = 208 if n == 210 else 0
                a[:, :, off : off + 2] = [0, 60]
                if n in (144, 176):
                    a[:, :, 2:4] = [0, 56]
                a = a.reshape(7, -1)
                mat = PackedMatrix(SimpleNamespace(data=a, tensor_type=kind))
                ref = gguf.dequantize(a, kind)
                batch = rng.standard_normal((4, 2048)).astype("f4")
                for nrows in range(1, 5):
                    xs = batch[:nrows, ::-1]
                    np.testing.assert_allclose(
                        mat.batch(xs),
                        np.stack([mat @ row for row in xs]),
                        rtol=1e-5,
                        atol=0.01,
                    )
                x = rng.standard_normal(2048).astype("f4")
                np.testing.assert_allclose(mat @ x, ref @ x, rtol=3e-5, atol=0.1)
                for j in [
                    0,
                    15,
                    16,
                    31,
                    32,
                    63,
                    64,
                    95,
                    111,
                    127,
                    128,
                    177,
                    218,
                    255,
                    256,
                    2047,
                ]:
                    x.fill(0)
                    x[j] = 1
                    np.testing.assert_array_equal(mat @ x, ref[:, j])
                with self.assertRaises(ValueError):
                    mat @ x[:-1]

    def test_recurrent(self):
        from packed import recurrent_product
        from qwen import delta_step

        rng = np.random.default_rng(865)
        state = np.zeros((4, 128, 128), "f4")
        ref = state.copy()
        for _ in range(32):
            q, k, v = rng.standard_normal((3, 4, 128), dtype=np.float32)
            args = (q / 12, k / 12, v, *rng.random((2, 4), dtype=np.float32))
            y = recurrent_product(state, *args)
            expected = delta_step(ref, *args)
            np.testing.assert_allclose(y, expected, atol=1e-6)
            np.testing.assert_allclose(state, ref, atol=1e-6)
        with self.assertRaises(ValueError):
            recurrent_product(state[:, ::-1], *args)

    def test_threaded_tail(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace

        from packed import PackedMatrix

        a = np.ones((2049, 64, 34), dtype="u1")
        a[:, :, :2] = [0, 60]
        a[-1, :, 2:] = 2
        with ThreadPoolExecutor(2) as pool:
            w = PackedMatrix(
                SimpleNamespace(
                    data=a.reshape(2049, -1), tensor_type=gguf.GGMLQuantizationType.Q8_0
                ),
                pool,
            )
            y = w @ np.ones(2048, "f4")
            np.testing.assert_array_equal(
                w.batch(np.ones((4, 2048), "f4")), np.tile(y, (4, 1))
            )
        np.testing.assert_array_equal(y[:-1], 2048)
        self.assertEqual(y[-1], 4096)
