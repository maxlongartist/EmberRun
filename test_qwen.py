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
            self.assertEqual(request("/v1/chat/completions", data)[0], 404)
            self.assertEqual(
                request("/v1/completions", dict(data, prompt="x" * 2049))[0], 400
            )
            stats = request("/stats")[1]
            self.assertNotIn("Paris", json.dumps(stats))
            self.assertTrue(stats["completion"])
            self.assertEqual(stats["totals"]["requests"], 1)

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
