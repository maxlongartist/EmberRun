import os
import unittest
from itertools import pairwise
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


class ResidencyTests(unittest.TestCase):
    def test_mixed_slots(self):
        from routed import Residency

        sizes = [246 * 4096, 330 * 4096] * 20
        cache = Residency(4096, sizes)
        self.assertGreater(cache.slots, Residency(4096).slots)
        spans = sorted(
            (base, base + n * count) for n, (base, count, _) in cache.groups.items()
        )
        self.assertEqual(spans[-1][1], cache.bytes)
        self.assertLessEqual(cache.bytes, 4096 << 20)
        for a, b in pairwise(spans):
            self.assertEqual(a[1], b[0])
        for key in (0, 256):
            size = sizes[key // 256]
            load, hit = cache.plan([key, key], size)
            self.assertEqual(-load - 2, hit)
            self.assertLessEqual(int(hit) * 4096 + size, cache.bytes)
        self.assertRaises(ValueError, cache.plan, [0], sizes[1])

    def test_lru_reuses_coldest_unprotected_slot(self):
        from routed import SLOT_BYTES, Residency

        cache = Residency(8)
        self.assertEqual(cache.slots, 6)
        slots = -cache.plan(list(range(6)), SLOT_BYTES) - 2
        # Key 0 was just used. Key 1 is the oldest but needed later in
        # the same launch. A repeated miss must reuse its first upload.
        cache.plan([0], SLOT_BYTES)
        plan = cache.plan([6, 1, 6, 7], SLOT_BYTES)
        self.assertEqual(
            plan.tolist(), [-slots[2] - 2, slots[1], slots[2], -slots[3] - 2]
        )
        self.assertEqual(cache.hits, 3)
        self.assertEqual(cache.transferred, 8 * SLOT_BYTES)
        self.assertEqual(cache.plan([8], SLOT_BYTES)[0], -slots[4] - 2)

    def test_eviction_and_protection(self):
        from routed import SLOT_BYTES, Residency

        c = Residency(2)
        self.assertEqual(c.slots, 1)
        self.assertLessEqual(c.stats()["bytes"], 2 << 20)
        self.assertEqual(c.stats()["bytes"], SLOT_BYTES)
        self.assertEqual(c.plan([1, 1, 2], 5).tolist(), [-2, 0, -1])
        self.assertEqual(c.plan([2, 2, 2, 1], 5).tolist(), [-1, -1, -1, 0])
        self.assertEqual(c.plan([2, 2], 5).tolist(), [-2, 0])
        self.assertEqual(c.transferred, 30)
        self.assertEqual(c.hits, 3)
        self.assertRaises(ValueError, Residency, 1)
        self.assertRaises(ValueError, c.plan, [10240], 1)

    @unittest.skipUnless(os.getenv("EMBER_TEST_ROUTED") == "1", "Requires CUDA")
    def test_cache_consistency(self):
        rng = np.random.default_rng(193)
        names = ["IQ2_XXS", "IQ2_S", "IQ3_S"]
        tensors = [
            SimpleNamespace(tensor_type=gguf.GGMLQuantizationType[n]) for n in names
        ]

        def parts():
            result = []
            for i, n in enumerate(names):
                packed = rng.integers(0, 256, (4096, TYPES[n]), dtype="u1")
                packed[:, :2] = [0, 28]
                result.append(packed.reshape(2048 if i == 2 else 512, -1))
            return result

        data = [parts() for _ in range(8)]
        x = rng.standard_normal((4, 2048), dtype=np.float32)
        gpu = RoutedGPU(48, SimpleNamespace(mats=lambda *_: tensors))
        try:
            for seq in (
                [0, 1, 2, 3, 4, 5, 6, 7],
                [7, 5, 6, 0, 1, 3, 2, 4],
                [7, 6, 5, 4, 3, 2, 1, 0],
            ):
                keys = seq * 4
                jobs = [(row, data[k]) for row in x for k in seq]
                out = gpu.forward(x, tensors, jobs, keys)
                for j, (row, weights) in enumerate(jobs):
                    ref = gated(
                        lambda i, v, w=weights: product(
                            w[i], tensors[i].tensor_type, v
                        ),
                        row,
                    )
                    self.assertLess(
                        np.linalg.norm(ref - out[j]) / np.linalg.norm(ref), 1e-5
                    )
            self.assertGreater(gpu.cache.hits, 0)
        finally:
            gpu.close()


class IndexedExperts(unittest.TestCase):
    def setUp(self):
        self.tensors = [
            SimpleNamespace(
                tensor_type=gguf.GGMLQuantizationType.IQ2_XXS,
                data=np.empty((256, n, 4096 * 66 // n), dtype="u1"),
            )
            for n in (512, 512, 2048)
        ]

    def test_addresses(self):
        from routed import index_layer

        owners, kinds, ptrs = index_layer(self.tensors)
        self.assertEqual(kinds.tolist(), [66] * 3)
        for i, a in enumerate(owners):
            for j in (0, 7, 255):
                self.assertEqual(ptrs[j, i], a[j].ctypes.data)
        self.tensors[0].data = owners[0][::-1]
        self.assertRaises(ValueError, index_layer, self.tensors)

    @unittest.skipUnless(os.getenv("EMBER_TEST_ROUTED") == "1", "Requires CUDA")
    def test_pending_and_mixed_misses(self):
        rng = np.random.default_rng(771)
        ids = np.array([255, 3, 2, 5, 7, 6, 4, 9])
        for t in self.tensors:
            for idx in ids:
                a = t.data[idx].reshape(-1, 66)
                a[:] = rng.integers(0, 256, a.shape, dtype="u1")
                a[:, :2] = [0, 28]
        rows = rng.standard_normal((4, 2048), dtype="f4")
        gpu = RoutedGPU(2)
        self.addCleanup(gpu.close)
        self.assertRaises(RuntimeError, gpu.finish)
        for count in (1, 4, 2, 3):
            x = rows[:count]
            routes = [(np.roll(ids, j), None) for j in range(count)]
            gpu.begin(0, x, self.tensors, routes)
            self.assertRaises(RuntimeError, gpu.begin, 0, x, self.tensors, routes)
            y = gpu.finish()
            for j, (selected, _) in enumerate(routes):
                for k, idx in enumerate(selected):
                    ref = gated(
                        lambda op, v, idx=idx: product(
                            self.tensors[op].data[idx], self.tensors[op].tensor_type, v
                        ),
                        x[j],
                    )
                    self.assertLess(
                        np.linalg.norm(ref - y[8 * j + k]) / np.linalg.norm(ref), 1e-5
                    )
        self.assertRaises(
            ValueError, gpu.begin, 0, rows[:1], self.tensors, [(ids + 1, None)]
        )
        self.assertGreater(gpu.cache.hits, 0)

    def test_failed_shared_path_drains_pending_work(self):
        from unittest.mock import Mock

        from experts import ExpertCache
        from moe import Experts

        model = Experts.__new__(Experts)
        model.cache = ExpertCache(0)
        model.k = 8
        model.gpu = Mock()
        model.shared = {}
        model.t = {
            "blk.0.ffn_gate_inp.weight": SimpleNamespace(data=np.eye(8, dtype="f4"))
        }
        model.mats = Mock(side_effect=[self.tensors, ValueError("bad shared layer")])
        with self.assertRaisesRegex(ValueError, "bad shared layer"):
            model.forward_batch(0, np.ones((1, 8), dtype="f4"))
        model.gpu.begin.assert_called_once()
        model.gpu.finish.assert_called_once()
        self.assertEqual(model.cache.misses, 0)


class CacheMetrics(unittest.TestCase):
    def test_request_counters(self):
        from bench_decode import request_cache

        before = {"hits": 98, "misses": 11, "transferred": 4096, "slots": 8}
        after = {"hits": 104, "misses": 13, "transferred": 12288, "slots": 8}
        self.assertIsNone(request_cache(None, None))
        self.assertIsNone(request_cache(before, before)["hit_rate"])
        self.assertEqual(
            request_cache(before, after),
            {"hits": 6, "misses": 2, "transferred": 8192, "hit_rate": 0.75},
        )
