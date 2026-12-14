import os
import unittest
from types import SimpleNamespace

import gguf
import numpy as np

from q6 import SplitHead


class Projection(unittest.TestCase):
    def test_invalid(self):
        for shape in [(3, 210), (0, 1680), (1, 1679)]:
            with self.assertRaises(ValueError):
                SplitHead(
                    SimpleNamespace(
                        data=np.empty(shape, "u1"),
                        tensor_type=gguf.GGMLQuantizationType.Q6_K,
                    ),
                    1,
                    None,
                )

    @unittest.skipUnless(
        os.getenv("EMBER_TEST_CUDA") == "1", "Set EMBER_TEST_CUDA=1 on CUDA host"
    )
    def test_split(self):
        rng = np.random.default_rng(451)
        a = rng.integers(0, 256, (931, 8, 210), dtype="u1")
        a[:, :, 208:] = [0, 60]
        t = SimpleNamespace(
            data=a.reshape(931, -1), tensor_type=gguf.GGMLQuantizationType.Q6_K
        )
        ref = gguf.dequantize(t.data, t.tensor_type)
        for budget in [1, 2]:
            head = SplitHead(t, budget, None)
            try:
                for _ in range(4):
                    x = rng.standard_normal(2048, dtype=np.float32)
                    y = head @ x
                    self.assertLess(
                        np.linalg.norm(y - ref @ x) / np.linalg.norm(ref @ x), 1e-6
                    )
            finally:
                head.close()
