import os
import unittest
from unittest.mock import patch
from run import generate, encode


class Batch(unittest.TestCase):
    def test_chunk_boundaries_and_mapping(self):
        ids = encode("Explain gravity in one sentence. " * 4)
        for q in ("q8", "q4"):
            with patch.dict(os.environ, EMBER_NO_MAP="1"):
                baseline = generate(ids, 130, 8, q, batch=1)[0]
            for size in (3, 4, 15, 16):
                self.assertEqual(
                    generate(ids, 130, 8, q, threads=4, batch=size)[0], baseline
                )
            self.assertEqual(generate(ids, 0, 8, q, batch=16)[0], baseline)

    def test_speculation(self):
        ids = encode("Write a poem about the sea.")
        for q in ("q8", "q4"):
            baseline = generate(ids, 130, 64, q, threads=4)[0]
            for width in (1, 3, 4):
                out = generate(ids, 130, 64, q, threads=4, draft=width)[0]
                self.assertEqual(baseline, out)
            self.assertEqual(generate(ids, 130, 1, q, draft=4)[0], baseline[:1])

    def test_invalid(self):
        for kwargs in (dict(batch=0), dict(batch=17), dict(draft=5), dict(draft=-1)):
            with self.assertRaises(ValueError):
                generate([1], 130, 10, **kwargs)
