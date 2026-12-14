"""Exercise every dense Qwen4 position with a synthetic retrieval prompt."""

import argparse
import os
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from qwen import MAX_POSITIONS, Runtime


def probe(engine):
    start = engine.encode(
        "The secret color in this story is blue. Remember that color.\n"
    )
    end = engine.encode("\nThe secret color in this story is")
    filler = engine.encode(
        " The old train crossed a bridge and stopped at a quiet station."
    )
    remaining = MAX_POSITIONS - len(start) - len(end)
    ids = start + (filler * (remaining // len(filler) + 1))[:remaining] + end
    assert len(ids) == MAX_POSITIONS
    begin = time.perf_counter()
    try:
        for i in range(0, len(ids), 128):
            last = i + 128 == len(ids)
            token = engine.prefill(ids[i : i + 128], last)
            print(
                len(engine.model.history),
                "positions",
                round(time.perf_counter() - begin, 2),
                "seconds",
                flush=True,
            )
        if len(engine.model.history) != MAX_POSITIONS:
            raise AssertionError("Incomplete prompt")
        text = engine.decode([token])
        print(
            "Final token",
            token,
            repr(text),
            "retrieved blue",
            text.strip().lower() == "blue",
            flush=True,
        )
        try:
            engine.model.step(token, engine.pool)
        except ValueError as exc:
            if str(exc) != "Unsupported context or token":
                raise
            print("Next position correctly rejected", flush=True)
        else:
            raise AssertionError("Accepted position beyond the limit")
    finally:
        engine.model.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trunk")
    parser.add_argument("table")
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--gpu-experts", action="store_true")
    args = parser.parse_args()
    engine = Runtime(
        args.trunk,
        args.table,
        args.tokenizer,
        args.threads,
        gpu_experts=args.gpu_experts,
    )
    try:
        probe(engine)
    finally:
        engine.close()
