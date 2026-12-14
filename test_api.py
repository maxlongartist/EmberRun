import json
import unittest
from http.client import HTTPConnection
from threading import Thread

from server import MODELS, Chat, LocalServer


class Api(unittest.TestCase):
    def test_chat(self):
        with LocalServer(("127.0.0.1", 0), Chat) as server:
            server.budget = 32

            def request(path, data=None, **headers):
                thread = Thread(target=server.handle_request)
                thread.start()
                c = HTTPConnection(*server.server_address, timeout=30)
                c.request(
                    "GET" if data is None else "POST",
                    path,
                    json.dumps(data),
                    {"Content-Type": "application/json", **headers},
                )
                r = c.getresponse()
                body = json.loads(r.read())
                c.close()
                thread.join()
                return r.status, body

            self.assertEqual(request("/v1/models")[0], 200)
            self.assertEqual(request("/v1/models", Origin="null")[0], 403)
            self.assertEqual(request("/stats", Origin="https://example.org")[0], 403)
            origin = f"http://127.0.0.1:{server.server_port}"
            self.assertEqual(request("/stats", Origin=origin)[1]["history"], [])
            path = "/v1/chat/completions"
            for m in MODELS:
                data = dict(
                    model=m,
                    messages=[
                        dict(role="user", content="What is the capital of France?")
                    ],
                    max_tokens=10,
                )
                status, body = request(path, data, Origin=origin)
                self.assertEqual(status, 200)
                self.assertIn("Paris", body["choices"][0]["message"]["content"])
                self.assertEqual(request(path, dict(data, stream=True))[0], 400)
                self.assertEqual(request(path, dict(data, max_tokens=513))[0], 400)
            stats = request("/stats")[1]
            self.assertEqual(stats["totals"]["requests"], len(MODELS))
            self.assertNotIn("Paris", json.dumps(stats))
            self.assertNotIn("France", json.dumps(stats))
            self.assertGreater(stats["history"][-1]["speed"], 0)
            self.assertEqual(
                stats["totals"]["output"], sum(r["output"] for r in stats["history"])
            )
            data["max_tokens"] = 1
            self.assertEqual(request(path, data)[0], 200)
            self.assertIsNone(request("/stats")[1]["history"][-1]["speed"])


if __name__ == "__main__":
    unittest.main()
