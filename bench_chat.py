"""Measure first visible text and whole-response latency on a loopback server."""

import argparse
import http.client
import json
import os
import time

PROMPTS = (
    "Explain how a relational database uses a B-tree index. Give a detailed example with a query and walk through every lookup step.",
    "Write a Python function that merges two sorted linked lists. Include type hints, tests and a detailed explanation of the runtime.",
    "Write a 300-word story about an engineer who discovers an abandoned railway station in a mountain village.",
)


def measure(host, port, model, prompt, limit, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "reasoning_effort": "off",
        "max_tokens": limit,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    conn = http.client.HTTPConnection(host, port, timeout=300)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", json.dumps(request), headers)
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"HTTP {res.status}")
        first = last = None
        usage = None
        text = ""
        events = 0
        for line in res:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            frame = json.loads(data)
            if frame.get("error"):
                raise RuntimeError("Stream error")
            if frame.get("usage"):
                usage = frame["usage"]
            for choice in frame.get("choices", []):
                delta = choice.get("delta", {}).get("content")
                if delta:
                    last = time.perf_counter()
                    first = first or last
                    text += delta
                    events += 1
        else:
            raise RuntimeError("Missing stream terminator")
        end = time.perf_counter()
        if not first or not usage:
            raise RuntimeError(
                f"Missing text or token counts ({events} content events)"
            )
        n = usage["completion_tokens"]
        return {
            "input": usage["prompt_tokens"],
            "output": n,
            "events": events,
            "first_s": round(first - start, 3),
            "total_s": round(end - start, 3),
            "overall_tps": round(n / (end - start), 2),
            "after_first_tps": round((n - 1) / (last - first), 2)
            if last > first
            else None,
            "preview": text[:64],
        }
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--ipv6", action="store_true")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--case", type=int, choices=(1, 2, 3))
    p.add_argument(
        "--auth",
        action="store_true",
        help="Use BENCH_API_KEY only on a trusted loopback server",
    )
    args = p.parse_args()
    for index, prompt in enumerate(PROMPTS, 1):
        if args.case and index != args.case:
            continue
        result = measure(
            "::1" if args.ipv6 else "127.0.0.1",
            args.port,
            args.model,
            prompt,
            args.tokens,
            os.environ["BENCH_API_KEY"] if args.auth else None,
        )
        print(json.dumps({"case": index, **result}), flush=True)
