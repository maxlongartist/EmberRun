import os
import unittest
from types import SimpleNamespace

import gguf
import numpy as np

from moe import gated
from packed import TYPES, product
from routed import RoutedGPU


class ExpertGPU(unittest.TestCase):
    def test_bounds(self):
        gpu = RoutedGPU.__new__(RoutedGPU)
        gpu.handle = 1
        with self.assertRaises(ValueError):
            gpu.forward(np.empty((5, 2048)), [], [])
        tensors = [SimpleNamespace(tensor_type=gguf.GGMLQuantizationType.IQ3_S)] * 3
        with self.assertRaises(ValueError):
            gpu.forward(
                np.empty((1, 2048)), tensors, [(None, [np.zeros(1, "u1")] * 3)] * 8
            )

    @unittest.skipUnless(
        os.getenv("EMBER_TEST_ROUTED") == "1", "Build CUDA expert library first"
    )
    def test_all_formats(self):
        rng = np.random.default_rng(123)
        gpu = RoutedGPU()
        try:
            formats = list(TYPES)
            for index, name in enumerate(formats):
                with self.subTest(name=name):
                    parts = []
                    tensors = []
                    for j in range(3):
                        fmt = formats[(index + j) % len(formats)]
                        n = TYPES[fmt]
                        data = rng.integers(0, 256, (4096, n), dtype="u1")
                        if n == 56:
                            for k, b in enumerate((0, 0, 12, 1)):
                                data[:, 49 + 2 * k] = (data[:, 49 + 2 * k] & 15) | (
                                    b << 4
                                )
                        else:
                            data[:, :2] = [0, 28]
                        parts.append(data.reshape(2048 if j == 2 else 512, -1))
                        tensors.append(
                            SimpleNamespace(tensor_type=gguf.GGMLQuantizationType[fmt])
                        )
                    rows = rng.standard_normal(
                        (4 if index == 0 else 1, 2048), dtype=np.float32
                    )
                    jobs = [(x, parts) for x in rows for _ in range(8)]
                    y = gpu.forward(rows, tensors, jobs)
                    for i, x in enumerate(rows):
                        ref = gated(
                            lambda j, v, parts=parts, tensors=tensors: product(
                                parts[j], tensors[j].tensor_type, v
                            ),
                            x,
                        )
                        errors = np.linalg.norm(
                            y[i * 8 : i * 8 + 8] - ref, axis=1
                        ) / np.linalg.norm(ref)
                        self.assertLess(float(errors.max()), 1e-5)
        finally:
            gpu.close()
