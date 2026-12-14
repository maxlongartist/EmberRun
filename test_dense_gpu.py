import os
import unittest

import numpy as np

from bench_packed import matrix
from dense_gpu import DenseStore
from packed import DENSE_TYPES, PackedMatrix


class TestDenseGPU(unittest.TestCase):
    def check_pair(self, mixer, ffn, rows):
        self.assertRaises(ValueError, mixer, rows(1), ffn=mixer)
        self.assertRaises(ValueError, ffn, rows(1), ffn=ffn)
        from moe import route, select_routes

        rng = np.random.default_rng(555)
        router = rng.standard_normal((256, 2048), dtype="f4") / 50
        for n in range(1, 5):
            if n == 2:
                ffn.place_router(router)
                self.assertTrue(ffn.router)
            h = rows(n)
            mixer.valid = 0
            _, scale, (y,) = mixer(h)
            residual = h + scale * y[:, None, :]
            x, inject, _ = ffn(residual)
            mixer.valid = 0
            actual, scales, updated, selection = mixer(h, ffn=ffn)
            if n == 1:
                self.assertIsNone(selection)
            else:
                for row, s in zip(x, selection, strict=True):
                    ids, prob = route(router @ row, 8)
                    np.testing.assert_array_equal(s[:8], ids)
                    np.testing.assert_allclose(s[8:16], prob, atol=2e-6)
                    self.assertGreaterEqual(s[16], 0)
                selection[:] = 0
                routes = select_routes(router, x, 8, selection)
                for row, (ids, _) in zip(x, routes, strict=True):
                    np.testing.assert_array_equal(ids, route(router @ row, 8)[0])
            np.testing.assert_array_equal(updated, residual)
            np.testing.assert_array_equal(actual, x)
            np.testing.assert_array_equal(scales, inject)
        mixer.valid = 0
        # All scores tie for a zero input. Exercise the one-row kernel and
        # the stable expert ordering even though the host rechecks this case.
        _, _, _, selection = mixer(np.zeros((1, 4, 2048), "f4"), ffn=ffn)
        np.testing.assert_array_equal(selection[0, :8], np.arange(8))
        np.testing.assert_array_equal(selection[0, 8:16], np.full(8, 0.125))
        self.assertEqual(selection[0, 16], 0)
        mixer.valid = 0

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

    @unittest.skipUnless(os.getenv("EMBER_TEST_DENSE") == "1", "Requires CUDA")
    def test_device_attention(self):
        from dense_gpu import Mixer
        from packed import project
        from qwen import Decoder

        rng = np.random.default_rng(549)
        store = DenseStore(52)
        self.addCleanup(store.close)

        def put(rows, cols):
            t = matrix(rng, "Q8_0", 34)
            a = rng.integers(0, 256, (rows, cols // 32, 34), dtype="u1")
            a[:, :, :2] = [0, 10]
            t.data = a.reshape(rows, -1)
            return store.place(PackedMatrix(t))

        def bf16():
            a = rng.standard_normal((512, 2048), dtype="f4") / 40
            b = (a.view("u4") >> 16).astype("<u2")
            return store.place_bf16(b.view("u1")), (b.astype("u4") << 16).view("f4")

        down, up = put(256, 8192), put(8192, 256)
        norm = np.ones(8192, "f4")
        inject = np.zeros((4, 8192), "f4")
        q, out = put(8192, 2048), put(2048, 4096)
        k, kh = bf16()
        v, vh = bf16()
        qn = rng.standard_normal(256, dtype="f4")
        kn = rng.standard_normal(256, dtype="f4")
        mixer = Mixer.place(store, norm, down, up, inject, (q, k, v), (out, qn, kn))
        self.assertIsNotNone(mixer.cache)
        ref = Decoder.__new__(Decoder)
        ref.reset()
        ref.store = None
        weights = {"q": q, "k": kh, "v": vh, "output": out, "q_norm": qn, "k_norm": kn}
        ref.weight = lambda name: weights[name.split("attn_")[1].split(".")[0]]

        def check(h, pos):
            x, _, (y,) = mixer(h, pos)
            for w, host in ((k, kh), (v, vh)):
                z = project(host, x)
                self.assertLess(
                    np.linalg.norm(w.batch(x) - z) / np.linalg.norm(z), 1e-6
                )
            expected = ref.attention(x, 3, start=pos)
            self.assertLess(
                np.linalg.norm(y - expected) / np.linalg.norm(expected), 2e-5
            )
            return y

        def rows(n):
            return rng.standard_normal((n, 4, 2048), dtype="f4")

        ffn = Mixer.place(
            store, norm, down, up, rng.standard_normal((4, 8192), dtype="f4")
        )
        self.check_pair(mixer, ffn, rows)
        self.assertRaises(ValueError, mixer, rows(1), 1)
        check(rows(4), 0)
        prefix = mixer.snapshot(4)
        continuation = rows(2)
        expected = check(continuation, 4)
        check(rows(3), 4)
        check(rows(1), 0)
        mixer.restore(prefix)
        ref.kv[3][:, :, :4] = prefix
        np.testing.assert_array_equal(check(continuation, 4), expected)
        full = rng.standard_normal((2, 2, 2048, 256), dtype="f4") / 4
        mixer.restore(full)
        ref.kv[3] = full.copy()
        check(rows(4), 2044)
        self.assertRaises(ValueError, mixer, rows(1), 2048)
        # Constrain the remaining budget to just the mixer parameters.
        store.size = store.used + 5 * 8192 * 4
        limited = Mixer.place(store, norm, down, up, inject)
        limited.place_router(np.zeros((256, 2048), "f4"))
        self.assertEqual(limited.router, 0)
        self.assertEqual(store.used, store.size)

        store.size = store.used + 5 * 8192 * 4
        partial = Mixer.place(store, norm, down, up, inject, (q, k, v), (out, qn, kn))
        self.assertIsNone(partial.cache)
        mixed, _, parts = partial(rows(2))
        for w, part in zip((q, k, v), parts, strict=True):
            np.testing.assert_array_equal(part, w.batch(mixed))
        self.assertIsNone(store.place_bf16(np.empty((512, 4096), dtype="u1")))
        self.assertLessEqual(store.used, store.size)

    @unittest.skipUnless(os.getenv("EMBER_TEST_DENSE") == "1", "Requires CUDA")
    def test_device_recurrence(self):
        from dense_gpu import Mixer
        from qwen import Decoder

        rng = np.random.default_rng(339)
        store = DenseStore(64)
        self.addCleanup(store.close)

        def put(rows, cols):
            t = matrix(rng, "Q8_0", 34)
            a = rng.integers(0, 256, (rows, cols // 32, 34), dtype="u1")
            a[:, :, :2] = [0, 10]
            t.data = a.reshape(rows, -1)
            return store.place(PackedMatrix(t))

        def rand(*shape):
            return rng.standard_normal(shape, dtype="f4")

        down, up = put(256, 8192), put(8192, 256)
        q, g, out = put(8192, 2048), put(4096, 2048), put(2048, 4096)
        mixer = Mixer.place(store, np.ones(8192, "f4"), down, up, rand(4, 8192), (q, g))
        params = (
            out,
            rand(8192, 4),
            rand(32, 2048) / 50,
            rand(32, 2048) / 50,
            rand(32),
            -abs(rand(32)),
            rand(128),
        )
        budget = store.size
        store.size = store.used
        self.assertFalse(mixer.enable_recurrent(*params, 3))
        store.size = budget
        self.assertTrue(mixer.enable_recurrent(*params, 3))
        ffn = Mixer.place(store, np.ones(8192, "f4"), down, up, rand(4, 8192))
        self.check_pair(mixer, ffn, lambda n: rand(n, 4, 2048))
        ref = Decoder.__new__(Decoder)
        ref.reset()
        ref.store = None
        ref.compact = True
        weights = dict(
            zip(
                (
                    "ssm_out",
                    "ssm_conv1d",
                    "ssm_beta",
                    "ssm_alpha",
                    "ssm_dt",
                    "ssm_a",
                    "ssm_norm",
                ),
                params,
                strict=True,
            )
        )
        weights.update(attn_qkv=q, attn_gate=g)
        ref.weight = lambda name: weights[name.split(".")[2]]
        model = Decoder.__new__(Decoder)
        model.device_recurrent = {0: mixer}
        model.reset()

        def run(h, keep=None):
            n = len(h)
            pos = len(model.history)
            model.history.extend(range(n))
            if keep:
                model.prepare_verification(n - 1)
                model.last_streams = h
                for c in model.checkpoints:
                    c["ple"] = model.ple.copy()
            x, _, (y,) = mixer(h, pos, len(model.checkpoints))
            if keep:
                model.commit(keep)
            expected = ref.recurrent(x[:keep], 0)
            self.assertLess(
                np.linalg.norm(y[:keep] - expected) / np.linalg.norm(expected), 2e-5
            )
            conv, state = mixer.save_state()
            np.testing.assert_array_equal(conv, ref.conv[0])
            np.testing.assert_allclose(state, ref.state[0], atol=2e-5, rtol=2e-5)
            return y

        run(rand(4, 4, 2048))
        prefix = model.snapshot()
        for keep in (2, 4, 1, 3):
            run(rand(4, 4, 2048), keep)
        continuation = rand(2, 4, 2048)
        run(continuation, 1)

        def replay():
            model.restore(prefix)
            ref.restore(prefix)
            return run(continuation)

        expected = replay()
        model.reset()
        ref.reset()
        run(rand(1, 4, 2048))
        np.testing.assert_array_equal(replay(), expected)
