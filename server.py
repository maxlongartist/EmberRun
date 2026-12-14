"""Optional loopback-only, single-request chat endpoint."""

import argparse
import json
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

from run import generate, gpu_exe, resolve_model, root, tok

MODELS = {
    f"smollm2-135m-{q}": q
    for q in ("q8", "q4")
    if (root / f"weights/model.{q}").is_file()
}


QWEN = "qwen4-sc117-iq3"


def completion(data, engine, chat=False):
    name = getattr(engine, "model_id", QWEN)
    if (
        not isinstance(data, dict)
        or data.get("model") != name
        or type(data.get("stream", False)) is not bool
        or data.get("temperature", 0) != 0
    ):
        raise ValueError
    options = data.get("stream_options", {})
    if (
        not isinstance(options, dict)
        or type(options.get("include_usage", False)) is not bool
    ):
        raise ValueError
    prompt = data.get("prompt")
    n = data.get("max_tokens", 8)
    if type(n) != int or not 1 <= n <= 512:
        raise ValueError
    if chat:
        messages = data.get("messages")
        if (
            not isinstance(messages, list)
            or len(messages) != 1
            or not isinstance(messages[0], dict)
            or messages[0].get("role") != "user"
            or data.get("reasoning_effort", "off") != "off"
            or data.get("tools")
        ):
            raise ValueError
        ids = engine.message_ids(messages[0].get("content"))
    else:
        if not isinstance(prompt, str):
            raise ValueError
        ids = engine.encode(prompt)
    if not ids or len(ids) + n > engine.max_tokens:
        raise ValueError
    return name, ids, n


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


class EventStream:
    """Send verified text only, holding incomplete UTF-8 across token boundaries."""

    def __init__(self, handler, model, chat, include_usage):
        self.handler = handler
        self.chat = chat
        self.include_usage = include_usage
        self.sent = ""
        self.base = {
            "id": ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
            "created": int(time.time()),
            "model": model,
            "object": "chat.completion.chunk" if chat else "text_completion",
        }
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("Connection", "close")
        handler.close_connection = True
        handler.end_headers()
        self.chunk("", initial=True)

    def progress(self, processed, total):
        self.handler.wfile.write(f": prompt {processed}/{total}\n\n".encode())
        self.handler.wfile.flush()

    def event(self, data):
        payload = json.dumps(data) if data is not None else "[DONE]"
        self.handler.wfile.write(("data: " + payload + "\n\n").encode())
        self.handler.wfile.flush()

    def chunk(self, text, reason=None, initial=False):
        choice = {"index": 0, "finish_reason": reason}
        if self.chat:
            choice["delta"] = (
                {"role": "assistant"}
                if initial
                else ({"content": text} if text else {})
            )
        else:
            choice["text"] = text
        self.event({**self.base, "choices": [choice]})

    def update(self, ids, final=False):
        text = self.handler.server.engine.decode(ids)
        if not final:
            text = text.rstrip("\ufffd")
        if not text.startswith(self.sent):
            raise ValueError("Unstable decoder output")
        if len(text) > len(self.sent):
            self.chunk(text[len(self.sent) :])
            self.sent = text

    def finish(self, ids, reason, usage):
        self.update(ids, True)
        self.chunk("", reason)
        if self.include_usage:
            self.event({**self.base, "choices": [], "usage": usage})
        self.event(None)


class Chat(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, obj):
        self.send_bytes(status, json.dumps(obj).encode(), "application/json")

    def send_bytes(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message}})

    def allowed(self):
        host = self.headers.get("Host", "")
        allowed = {f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")}
        if self.server.server_port == 80:
            allowed.update(("localhost", "127.0.0.1"))
        if (
            host not in allowed
            or self.headers.get("Origin", "http://" + host) != "http://" + host
            or self.headers.get("Sec-Fetch-Site") == "cross-site"
        ):
            self.error(403, "Local clients only")
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        assets = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
        }
        if self.path in assets:
            name, mime = assets[self.path]
            return self.send_bytes(200, (root / "web" / name).read_bytes(), mime)
        if self.path == "/stats":
            return self.reply(
                200,
                {
                    "models": self.server.names,
                    "completion": self.server.engine is not None,
                    "gpu": self.server.gpu,
                    "gpu_mib": self.server.gpu_mib,
                    "gpu_dense": self.server.gpu_dense,
                    "gpu_experts": self.server.gpu_experts,
                    "gpu_cache": self.server.engine.cache_stats()
                    if self.server.gpu_experts
                    else None,
                    "batch": self.server.batch,
                    "draft": self.server.draft,
                    "mtp": self.server.mtp,
                    "budget": self.server.budget,
                    "threads": self.server.threads,
                    "history": list(self.server.history),
                    "totals": self.server.totals,
                },
            )
        if self.path != "/v1/models":
            return self.error(404, "Unknown route")
        self.reply(
            200,
            {
                "object": "list",
                "data": [
                    {"object": "model", "id": m, "owned_by": "local", "created": 0}
                    for m in self.server.names
                ],
            },
        )

    def do_POST(self):
        if not self.allowed():
            return
        engine = self.server.engine
        chat = self.path == "/v1/chat/completions"
        if not chat and not (engine and self.path == "/v1/completions"):
            return self.error(404, "Unknown route")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                self.headers.get_content_type() != "application/json"
                or not 0 < length <= 65536
            ):
                raise ValueError
            data = json.loads(self.rfile.read(length))
            model, ids, n = completion(data, engine, chat) if engine else prepare(data)
        except (ValueError, RecursionError, TypeError):
            return self.error(
                400,
                "Use a text prompt or one user message with thinking off, 1–512 output tokens and at most 2049 total tokens."
                if engine
                else "Check model, text messages and context. Only non-streaming greedy generation is supported.",
            )
        stream = None
        try:
            if engine and data.get("stream"):
                stream = EventStream(
                    self,
                    model,
                    chat,
                    data.get("stream_options", {}).get("include_usage", False),
                )
                result, first, speed = engine.generate(
                    ids,
                    n,
                    on_tokens=stream.update,
                    on_progress=lambda count: stream.progress(count, len(ids)),
                )
            elif engine:
                result, first, speed = engine.generate(ids, n)
            else:
                result, first, speed = generate(
                    ids,
                    self.server.budget,
                    n,
                    MODELS[model],
                    self.server.model_path,
                    self.server.threads,
                    self.server.gpu,
                    self.server.batch,
                    self.server.draft,
                )
        except (ConnectionError, TimeoutError):
            return
        except (OSError, RuntimeError, ValueError, FloatingPointError):
            if stream:
                try:
                    stream.event({"error": {"message": "Decoder failed"}})
                    stream.event(None)
                except OSError:
                    pass
                return
            return self.error(500, "Decoder failed")
        choice = {
            "index": 0,
            "finish_reason": "stop"
            if result[-1] in (engine.stops if engine else {2})
            else "length",
        }
        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": len(result),
            "total_tokens": len(ids) + len(result),
        }
        if stream:
            try:
                stream.finish(result, choice["finish_reason"], usage)
            except (OSError, ValueError):
                return
        text = engine.decode(result) if engine else tok.decode(result)
        if chat:
            choice["message"] = {"role": "assistant", "content": text}
        else:
            choice["text"] = text
        stats = self.server.totals
        stats["requests"] += 1
        stats["input"] += len(ids)
        stats["output"] += len(result)
        self.server.history.append(
            {
                "id": stats["requests"],
                "at": int(time.time() * 1000),
                "model": model,
                "input": len(ids),
                "output": len(result),
                "speed": round(speed, 2) if len(result) > 1 else None,
                "first": round(first * 1000, 1),
                **(
                    {"accepted": engine.accepted, "proposed": engine.proposed}
                    if engine and self.server.draft
                    else {}
                ),
            }
        )
        if stream:
            return
        self.reply(
            200,
            {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "created": int(time.time()),
                "object": "chat.completion" if chat else "text_completion",
                "model": model,
                "choices": [choice],
                "usage": usage,
            },
        )


class LocalServer(HTTPServer):
    engine = None

    @property
    def names(self):
        return [getattr(self.engine, "model_id", QWEN)] if self.engine else list(MODELS)

    model_path = None
    threads = 1
    gpu = False
    gpu_experts = False
    gpu_mib = 0
    gpu_dense = 0
    batch = 16
    draft = 0
    mtp = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = deque(maxlen=60)
        self.totals = {"requests": 0, "input": 0, "output": 0}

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
    parser.add_argument("--gpu-head", action="store_true")
    parser.add_argument("--batch", type=int, choices=range(1, 17), default=None)
    parser.add_argument("--mtp", type=int, choices=range(4), default=0)
    parser.add_argument("--draft", type=int, choices=range(5), default=0)
    parser.add_argument("--qwen", nargs=3, metavar=("TRUNK", "TABLE", "TOKENIZER_DIR"))
    parser.add_argument("--expert-cache", type=int, default=0)
    parser.add_argument("--gpu-mib", type=int, default=0)
    parser.add_argument("--gpu-experts", action="store_true")
    parser.add_argument("--gpu-cache", type=int, default=0)
    parser.add_argument("--gpu-dense", type=int, default=0)
    args = parser.parse_args()
    if args.mtp and (not args.qwen or args.draft):
        parser.error("--mtp requires Qwen without --draft")
    if args.gpu_dense and not args.qwen:
        parser.error("--gpu-dense requires --qwen")
    if args.gpu_cache:
        args.gpu_experts = True
    if args.gpu_experts and not args.qwen:
        parser.error("--gpu-experts requires --qwen")
    if args.batch is None:
        args.batch = 4 if args.qwen else 16
    if args.qwen and args.draft > 3:
        parser.error("Qwen supports 0–3 draft tokens")
    if args.qwen and args.batch > 4:
        parser.error("Qwen supports 1–4 prompt tokens per batch")
    if not 0 <= args.gpu_mib <= 398 or (args.gpu_mib and not args.qwen):
        parser.error("--gpu-mib requires Qwen and a budget of 0–398 MiB")
    if args.qwen:
        if (
            args.gpu_head
            or args.model
            or args.quant != "q8"
            or not 0 <= args.expert_cache <= 4096
        ):
            parser.error("Use Qwen alone with 0–4096 MiB expert cache")
        from qwen import Runtime

        with LocalServer(("127.0.0.1", args.port), Chat) as http:
            http.threads = args.threads
            http.budget = args.expert_cache
            http.gpu = bool(args.gpu_mib or args.gpu_experts or args.gpu_dense)
            http.gpu_experts = args.gpu_experts
            http.gpu_mib = args.gpu_mib
            http.gpu_dense = args.gpu_dense
            http.batch = args.batch
            http.mtp = args.mtp
            http.draft = args.mtp or args.draft
            http.engine = Runtime(
                *args.qwen,
                args.threads,
                args.expert_cache,
                gpu_mib=args.gpu_mib,
                batch=args.batch,
                gpu_experts=args.gpu_experts,
                gpu_cache=args.gpu_cache,
                gpu_dense=args.gpu_dense,
                draft=args.draft,
                mtp=args.mtp,
            )
            try:
                print("Qwen4 completion server on", http.server_address, flush=True)
                http.serve_forever()
            finally:
                http.engine.close()
        raise SystemExit
    if tok is None:
        parser.error("Install SmolLM2 tokenizer or select --qwen")
    if args.gpu_head:
        if args.quant != "q8" or args.resident < 28 or not gpu_exe.is_file():
            parser.error("Build ember-gpu and use Q8 with at least 28 MiB resident")
        MODELS = {k: v for k, v in MODELS.items() if v == "q8"}
    if args.model:
        MODELS = {f"smollm2-135m-{args.quant}": args.quant}
        LocalServer.model_path = resolve_model(args.model, args.quant)
    if not MODELS:
        parser.error("Pack a model first")
    with LocalServer(("127.0.0.1", args.port), Chat) as http:
        http.gpu = args.gpu_head
        http.batch = args.batch
        http.draft = args.draft
        http.budget = args.resident
        http.threads = args.threads
        print("Listening on", http.server_address, flush=True)
        http.serve_forever()
