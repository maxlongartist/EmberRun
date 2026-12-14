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
