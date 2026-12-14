"""Measure Qwen4 locally without HTTP and compare token hashes across builds."""

import argparse
import hashlib
import json
import os
import struct
import time

from bench_chat import PROMPTS


def request_cache(before, after):
    """Count expert jobs and packed uploads for one request, including prefill."""
    if after is None:
        return None
    counts = {k: after[k] - before[k] for k in ("hits", "misses", "transferred")}
    jobs = counts["hits"] + counts["misses"]
    counts["hit_rate"] = round(counts["hits"] / jobs, 6) if jobs else None
    return counts


def measure(engine, prompt, tokens):
    ids = engine.message_ids(prompt)
    before = engine.cache_stats()
    start = time.perf_counter()
    out, first, speed = engine.generate(ids, tokens)
    elapsed = time.perf_counter() - start
    after = engine.cache_stats()
    digest = hashlib.sha256(struct.pack(f"<{len(out)}i", *out)).hexdigest()
    return {
        "input": len(ids),
        "output": len(out),
        "token_sha256": digest,
        "first_s": round(first, 3),
        "decode_tps": round(speed, 3),
        "total_s": round(elapsed, 3),
        "overall_tps": round(len(out) / elapsed, 3),
        "accepted": engine.accepted,
        "proposed": engine.proposed,
        "cuda_attention_layers": len(engine.model.device_attention),
        "cuda_recurrent_layers": len(engine.model.device_recurrent),
        "cuda_router_layers": sum(
            bool(m and m.router) for m in engine.model.mixers.values()
        ),
        "request_cache": request_cache(before, after),
        "cumulative_cache": after,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trunk")
    parser.add_argument("table")
    parser.add_argument("tokenizer")
    parser.add_argument("--mtp", type=int, choices=range(4), default=0)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--gpu-dense", type=int, default=0)
    parser.add_argument("--gpu-cache", type=int, default=0)
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from qwen import Runtime

    engine = Runtime(
        args.trunk,
        args.table,
        args.tokenizer,
        threads=args.threads,
        gpu_dense=args.gpu_dense,
        gpu_cache=args.gpu_cache,
        mtp=args.mtp,
    )
    try:
        for i, prompt in enumerate(PROMPTS, 1):
            result = measure(engine, prompt, args.tokens)
            print(json.dumps({"case": i, **result}), flush=True)
    finally:
        engine.close()
