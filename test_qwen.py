import json
import unittest
from http.client import HTTPConnection
from threading import Thread

import numpy as np

from moe import route
from qwen import delta_step, ple_ids, rotary
from server import QWEN, Chat, LocalServer


class Stub:
    max_tokens = 2049
    stops = frozenset([248044])

    def encode(self, x):
        return list(range(len(x)))

    def message_ids(self, text):
        return self.encode(text)

    def generate(self, ids, n):
        return [3, 248044], 0.03, 12

    def decode(self, ids):
        return " Paris"


class Qwen(unittest.TestCase):
    def test_route(self):
        ids, p = route(np.array([0.0, 2.0, 2.0, 1.0]), 2)
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_array_equal(p, [0.5, 0.5])

    def test_ple(self):
        def rows(xs):
            return ple_ids(xs, [1, 2, 4], list(range(0, 1600, 100)), [100] * 16, 9)

        self.assertEqual(rows([9, 1]), rows([1]))
        self.assertEqual(rows([5, 9, 1]), rows([1]))
        self.assertEqual(rows([3, 2, 1])[8], 800 + (1 ^ 4 ^ 12))

    def test_delta(self):
        state = np.zeros((1, 128, 128), "f4")
        x = np.eye(128, dtype="f4")[:1]
        y = delta_step(state, x, x, x, np.ones(1), np.ones(1))
        np.testing.assert_allclose(y, x / np.sqrt(128))
        z = delta_step(state, x, x, x, np.array([0.5]), np.zeros(1))
        np.testing.assert_allclose(z, y * 0.5)

    def test_rope(self):
        x = np.arange(256, dtype="f4")[None, :]
        y = rotary(x.copy(), 23)
        np.testing.assert_equal(x[:, 64:], y[:, 64:])
        np.testing.assert_allclose(rotary(y, -23), x, atol=1e-5)

    def test_api(self):
        with LocalServer(("127.0.0.1", 0), Chat) as server:
            server.engine = Stub()
            server.draft = server.mtp = 3
            server.engine.accepted = 1
            server.engine.proposed = 3
            server.budget = 0

            def request(path, data=None):
                thread = Thread(target=server.handle_request)
                thread.start()
                c = HTTPConnection(*server.server_address, timeout=3)
                c.request(
                    "POST" if data else "GET",
                    path,
                    json.dumps(data),
                    {"Content-Type": "application/json"},
                )
                r = c.getresponse()
                body = json.loads(r.read())
                c.close()
                thread.join()
                return r.status, body

            data = {"model": QWEN, "prompt": "The capital of France is"}
            self.assertEqual(request("/v1/models")[1]["data"][0]["id"], QWEN)
            status, response = request("/v1/completions", data)
            self.assertEqual(status, 200)
            self.assertEqual(
                response["choices"][0],
                {"text": " Paris", "index": 0, "finish_reason": "stop"},
            )
            self.assertEqual(request("/v1/chat/completions", data)[0], 400)
            chat = {"model": QWEN, "messages": [{"role": "user", "content": "Hi"}]}
            status, reply = request("/v1/chat/completions", chat)
            self.assertEqual(status, 200)
            self.assertEqual(reply["choices"][0]["message"]["content"], " Paris")
            chat["messages"] *= 2
            self.assertEqual(request("/v1/chat/completions", chat)[0], 400)
            self.assertEqual(
                request("/v1/completions", dict(data, prompt="x" * 2049))[0], 400
            )
            stats = request("/stats")[1]
            self.assertNotIn("Paris", json.dumps(stats))
            self.assertTrue(stats["completion"])
            self.assertEqual(stats["mtp"], 3)
            self.assertEqual(stats["history"][-1]["accepted"], 1)
            self.assertEqual(stats["history"][-1]["proposed"], 3)
            self.assertEqual(stats["totals"]["requests"], 2)

    def test_dense_history(self):
        from qwen import MAX_POSITIONS, append_kv

        rng = np.random.default_rng(42)
        layers = {}
        history = rng.standard_normal((2, 2, MAX_POSITIONS, 256), dtype=np.float32)
        for pos in range(MAX_POSITIONS):
            keys, values = append_kv(layers, 3, pos, *history[:, :, pos])
            if pos in (0, 31, 32, 128, 129, 512, 1024, 2047):
                np.testing.assert_array_equal(keys, history[0, :, : pos + 1])
                np.testing.assert_array_equal(values, history[1, :, : pos + 1])
        with self.assertRaises(ValueError):
            append_kv(layers, 3, MAX_POSITIONS, *history[:, :, 0])

    def test_context_budget(self):
        from server import completion

        data = {"model": QWEN, "prompt": "x" * 1985, "max_tokens": 64}
        self.assertEqual(len(completion(data, Stub())[1]), 1985)
        data["prompt"] += "x"
        with self.assertRaises(ValueError):
            completion(data, Stub())

    def test_merged_views(self):
        from types import SimpleNamespace

        from qwen import expose_projections

        for merged, left, right, n, m in [
            ("attn_qkv_gate", "attn_qkv", "attn_gate", 8192, 4096),
            ("ssm_beta_alpha", "ssm_beta", "ssm_alpha", 32, 32),
            ("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject", 256, 4),
            ("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject", 256, 4),
        ]:
            a = np.arange((n + m) * 8).reshape(n + m, 8)
            t = SimpleNamespace(data=a, tensor_type=None, shape=(8, n + m))
            tensors = {f"blk.0.{merged}.weight": t}
            expose_projections(tensors, 1)
            for name, rows in ((left, a[:n]), (right, a[n:])):
                view = tensors[f"blk.0.{name}.weight"]
                self.assertTrue(np.shares_memory(view.data, a))
                np.testing.assert_array_equal(view.data, rows)
                self.assertEqual(view.shape, (8, len(rows)))
            with self.assertRaises(ValueError):
                expose_projections(tensors, 1)

    def test_message_ids(self):
        from qwen import Runtime

        runtime = Runtime.__new__(Runtime)
        runtime.encode = lambda s: [7] if s == "Hi" else [9]
        self.assertEqual(
            runtime.message_ids("Hi"),
            [
                248045,
                8678,
                198,
                9,
                248046,
                198,
                248045,
                846,
                198,
                7,
                248046,
                198,
                248045,
                74455,
                198,
                248068,
                248069,
            ],
        )
        with self.assertRaises(ValueError):
            runtime.message_ids(" ")

    def test_prefix_reuse(self):
        from qwen import Decoder, Runtime

        rt = Runtime.__new__(Runtime)
        rt.pool = None
        rt.stops = set()
        rt.prefix_state = None
        rt.encode = lambda text: [{"one": 42, "two": 47}.get(text, 20)]
        model = rt.model = Decoder.__new__(Decoder)
        calls = []

        def step(t, pool, predict=True):
            calls.append(t)
            model.history.append(t)
            return 7

        model.step = step
        model.reset()
        first = rt.message_ids("one")
        second = rt.message_ids("two")
        rt.generate(first, 2)
        self.assertEqual(rt.prefix_state[0], rt.chat_prefix())
        calls.clear()
        rt.generate(second, 2)
        self.assertEqual(calls, second[len(rt.chat_prefix()) :] + [7])
        self.assertEqual(rt.prefix_state[0], rt.chat_prefix())
        self.assertEqual(model.history, [])
        calls.clear()
        rt.generate([3, 4], 1)
        self.assertEqual(calls, [3, 4])

    def test_prefix_isolation(self):
        from qwen import Decoder

        model = Decoder.__new__(Decoder)
        model.reset()
        model.history = [1, 2]
        model.state[1] = np.ones((2, 4))
        model.kv[1] = np.ones((2, 2, 32, 256))
        snapshot = model.snapshot()
        model.restore(snapshot)
        model.state[1].fill(0)
        model.kv[1].fill(0)
        model.restore(snapshot)
        self.assertEqual(model.kv[1].shape[2], 2)
        np.testing.assert_array_equal(model.state[1], 1)
        np.testing.assert_array_equal(model.kv[1], 1)

    def test_batch_boundaries(self):
        from types import SimpleNamespace

        from qwen import Runtime

        calls = []

        def chunk(ids, pool, predict):
            calls.append((ids, predict))
            return 12 if predict else None

        rt = Runtime.__new__(Runtime)
        rt.pool = None
        rt.batch = 4
        rt.model = SimpleNamespace(chunk=chunk, step=lambda t, p, f: chunk([t], p, f))
        self.assertEqual(rt.prefill(list(range(9)), True), 12)
        self.assertEqual(
            calls, [([0, 1, 2, 3], False), ([4, 5, 6, 7], False), ([8], True)]
        )
        calls.clear()
        self.assertIsNone(rt.prefill([1, 2], False))
        self.assertEqual(calls, [([1, 2], False)])

    def test_batched_experts(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from unittest.mock import patch

        from experts import ExpertCache
        from moe import Experts

        model = Experts.__new__(Experts)
        model.cache = ExpertCache(0)
        model.k = 2
        model.t = {
            "blk.0.ffn_gate_inp.weight": SimpleNamespace(data=np.eye(4, dtype="f4")),
            "blk.0.ffn_gate_inp_shexp.weight": SimpleNamespace(data=np.ones(4, "f4")),
        }
        rng = np.random.default_rng(42)
        model.shared = {0: [rng.normal(size=(4, 4)).astype("f4") for _ in range(3)]}
        tensors = [
            SimpleNamespace(
                data=rng.normal(size=(4, 4, 4)).astype("f4"), tensor_type=None
            )
            for _ in range(3)
        ]
        model.mats = lambda *_: tensors
        x = rng.normal(size=(4, 4)).astype("f4")
        with (
            patch("moe.product", side_effect=lambda a, kind, v: a @ v),
            ThreadPoolExecutor(2) as pool,
        ):
            ref = [model.forward(0, row) for row in x]
            y, indices = model.forward_batch(0, x, pool)
            np.testing.assert_allclose(y, [item[0] for item in ref], atol=1e-6)
            np.testing.assert_array_equal(indices, [item[1] for item in ref])
