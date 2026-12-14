"""Optional loopback-only, single-request chat endpoint."""

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

from run import generate, resolve_model, root, tok

MODELS = {
    f"smollm2-135m-{q}": q
    for q in ("q8", "q4")
    if (root / f"weights/model.{q}").is_file()
}


def prepare(data):
    if (
        not isinstance(data, dict)
        or data.get("stream")
        or data.get("temperature", 0) != 0
    ):
        raise ValueError
    model = data.get("model")
    messages = data.get("messages")
    n = data.get("max_tokens", 64)
    if (
        not isinstance(model, str)
        or model not in MODELS
        or type(n) != int
        or not 1 <= n <= 512
    ):
        raise ValueError
    if not isinstance(messages, list) or not messages or len(messages) > 128:
        raise ValueError
    parts = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in (
            "system",
            "user",
            "assistant",
        ):
            raise ValueError
        content = msg.get("content")
        if (
            not isinstance(content, str)
            or "<|im_start|>" in content
            or "<|im_end|>" in content
        ):
            raise ValueError
        parts.append(f"<|im_start|>{msg['role']}\n{content}<|im_end|>\n")
    ids = tok.encode("".join(parts) + "<|im_start|>assistant\n").ids
    if len(ids) + n > 4096:
        raise ValueError
    return model, ids, n


class Chat(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message}})

    def allowed(self):
        if (
            self.headers.get("Host", "").split(":")[0] not in ("localhost", "127.0.0.1")
            or "Origin" in self.headers
        ):
            self.error(403, "Local clients only")
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        if self.path != "/v1/models":
            return self.error(404, "Unknown route")
        self.reply(
            200,
            {
                "object": "list",
                "data": [
                    {"object": "model", "id": m, "owned_by": "local", "created": 0}
                    for m in MODELS
                ],
            },
        )

    def do_POST(self):
        if not self.allowed():
            return
        if self.path != "/v1/chat/completions":
            return self.error(404, "Unknown route")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                self.headers.get_content_type() != "application/json"
                or not 0 < length <= 65536
            ):
                raise ValueError
            model, ids, n = prepare(json.loads(self.rfile.read(length)))
        except (ValueError, RecursionError, TypeError):
            return self.error(
                400,
                "Check model, text messages and context. Only non-streaming greedy generation is supported.",
            )
        try:
            result = generate(
                ids,
                self.server.budget,
                n,
                MODELS[model],
                self.server.model_path,
                self.server.threads,
            )[0]
        except (OSError, RuntimeError):
            return self.error(500, "Decoder failed")
        self.reply(
            200,
            {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "created": int(time.time()),
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": tok.decode(result)},
                        "finish_reason": "stop" if result[-1] == 2 else "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(ids),
                    "completion_tokens": len(result),
                    "total_tokens": len(ids) + len(result),
                },
            },
        )


class LocalServer(HTTPServer):
    model_path = None
    threads = 1

    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(10)
        return conn, address


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--resident", type=int, default=32, choices=range(131), metavar="MiB"
    )
    parser.add_argument("--model")
    parser.add_argument("--quant", choices=["q8", "q4"], default="q8")
    args = parser.parse_args()
    if args.model:
        MODELS = {f"smollm2-135m-{args.quant}": args.quant}
        LocalServer.model_path = resolve_model(args.model, args.quant)
    if not MODELS:
        parser.error("Pack a model first")
    with LocalServer(("127.0.0.1", args.port), Chat) as http:
        http.budget = args.resident
        http.threads = args.threads
        print("Listening on", http.server_address, flush=True)
        http.serve_forever()
