import unittest
import numpy as np
from experts import ExpertCache


class Cache(unittest.TestCase):
    def test_recency_and_byte_limit(self):
        cache = ExpertCache(6)
        a = np.arange(3, dtype="u1")
        for key in (0, 1, 0, 2):
            cache.get(key, (a,))
        self.assertEqual(list(cache.entries), [0, 2])
        self.assertEqual(cache.used, 6)
        a[0] = 99
        self.assertEqual(cache.get(0, (a,))[0][0], 0)
        cache.get(3, (np.arange(16),))
        self.assertEqual(cache.used, 6)
        self.assertEqual(cache.hits, 2)
        self.assertEqual(cache.misses, 4)

    def test_bypass(self):
        cache = ExpertCache(0)
        cache.get(0, (np.ones(1),))
        self.assertFalse(cache.entries)
