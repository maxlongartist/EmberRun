import tempfile
import unittest
from pathlib import Path

import numpy as np

from formats import unpack
from pack import pack
from run import encode, generate, resolve_model, root, tok


class Formats(unittest.TestCase):
    def test_mlx_affine(self):
        for bits in (4, 8):
            codes = np.arange(128, dtype="u4").reshape(2, 64) % (1 << bits)
            words = np.zeros((2, 64 * bits // 32), dtype="u4")
            for j in range(32 // bits):
                words |= codes[:, j :: 32 // bits] << (bits * j)
            scales = np.array([[1, 2], [3, 4]], dtype="f4")
            biases = -scales
            expected = (codes.astype("f4") - 1) * scales.repeat(32, axis=1)
            np.testing.assert_array_equal(
                unpack(words, scales, biases, bits, 32), expected
            )

    def test_failed_conversion_preserves_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "existing.q8"
            target.write_bytes(b"old")
            with self.assertRaises(FileNotFoundError):
                pack(Path(tmp), target, "q8")
            self.assertEqual(target.read_bytes(), b"old")

    def test_real_imports(self):
        paths = [root / "weights/test.gguf", root / "weights/mlx"]
        if not all(p.exists() for p in paths):
            self.skipTest("See README for import fixtures")
        for path in paths:
            with self.subTest(source=path.name):
                model = resolve_model(path, "q8")
                stamp = model.stat().st_mtime_ns
                ids = encode("What is the capital of France?")
                self.assertIn(
                    "Paris", tok.decode(generate(ids, 130, 10, "q8", model)[0])
                )
                self.assertEqual(resolve_model(path, "q8").stat().st_mtime_ns, stamp)
