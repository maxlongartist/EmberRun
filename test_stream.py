import json
import unittest
from http.client import HTTPConnection
from threading import Event, Thread

from server import QWEN, Chat, LocalServer
from test_qwen import Stub


class Tokens(Stub):
    def __init__(self):
        self.resume = Event()
        self.fail = False

    def generate(self, ids, n, on_tokens, on_progress):
        on_progress(2)
        on_tokens([1])
        if not self.resume.wait(5):
            raise RuntimeError("No acknowledgement")
        if self.fail:
            raise ValueError("private detail")
        on_tokens([1, 2])
        on_tokens([1, 2, 3])
        return [1, 2, 3], 0.021, 11

    def decode(self, ids):
        return ["", "A", "A�", "A🙂"][len(ids)]


class Streaming(unittest.TestCase):
    def setUp(self):
        self.http = LocalServer(("127.0.0.1", 0), Chat)
        self.http.budget = 0
        self.http.engine = Tokens()
        thread = Thread(target=self.http.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        self.addCleanup(self.http.engine.resume.set)

    def open(self, chat=True, **kwargs):
        data = {
            "model": QWEN,
            "max_tokens": 3,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if chat:
            data["messages"] = [{"role": "user", "content": "test"}]
        else:
            data["prompt"] = "test"
        conn = HTTPConnection(*self.http.server_address, timeout=3)
        self.addCleanup(conn.close)
        conn.request(
            "POST",
            "/v1/chat/completions" if chat else "/v1/completions",
            json.dumps({**data, **kwargs}),
            {"Content-Type": "application/json"},
        )
        return conn.getresponse()

    def receive(self, response):
        line = response.readline()
        self.assertTrue(line.startswith(b"data: "))
        self.assertEqual(response.readline(), b"\n")
        return json.loads(line[6:])

    def test_stream(self):
        for chat in (True, False):
            self.http.engine.resume.clear()
            response = self.open(chat)
            self.assertEqual(response.status, 200)
            self.assertTrue(
                response.getheader("Content-Type").startswith("text/event-stream")
            )
            first = self.receive(response)
            if chat:
                self.assertEqual(first["choices"][0]["delta"]["role"], "assistant")
            self.assertEqual(response.readline(), b": prompt 2/4\n")
            self.assertEqual(response.readline(), b"\n")
            a = self.receive(response)
            self.http.engine.resume.set()
            b = self.receive(response)

            def text(frame, chat=chat):
                c = frame["choices"][0]
                return c["delta"]["content"] if chat else c["text"]

            self.assertEqual(text(a), "A")
            self.assertEqual(text(b), "🙂")
            finish = self.receive(response)
            self.assertEqual(finish["choices"][0]["finish_reason"], "length")
            usage = self.receive(response)
            self.assertEqual(usage["usage"]["completion_tokens"], 3)
            self.assertEqual(usage["id"], first["id"])
            self.assertEqual(response.read(), b"data: [DONE]\n\n")
        self.assertEqual(self.http.totals["requests"], 2)
        self.assertNotIn("test", json.dumps(list(self.http.history)))

    def test_error(self):
        self.http.engine.resume.set()
        self.http.engine.fail = True
        response = self.open()
        self.receive(response)
        response.readline()
        response.readline()
        self.receive(response)
        self.assertEqual(
            self.receive(response), {"error": {"message": "Decoder failed"}}
        )
        self.assertEqual(response.read(), b"data: [DONE]\n\n")
        self.assertEqual(self.http.totals["requests"], 0)

    def test_validation(self):
        self.assertEqual(self.open(stream="false").status, 400)
        self.assertEqual(self.open(stream_options=[]).status, 400)
