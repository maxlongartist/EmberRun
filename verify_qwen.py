"""Optional real-checkpoint parity tests, independent of the unit test suite."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from qwen import Runtime


def check_batch(engine):
    ids = engine.encode("The quick brown fox jumps over")
    ref = None
    model = engine.model
    for width in (1, 2, 3, 4):
        engine.batch = width
        prediction = engine.prefill(ids, True)
        current = model.snapshot()
        if ref is None:
            ref = current
            expected = prediction
        if prediction != expected:
            raise AssertionError(f"Batch {width} changed the next token")
        np.testing.assert_array_equal(current[0], ref[0])
        np.testing.assert_allclose(current[1], ref[1], atol=1e-5, rtol=1e-5)
        for observed, want in zip(current[2:], ref[2:], strict=True):
            if observed.keys() != want.keys():
                raise AssertionError("Missing layer state")
            for layer in want:
                np.testing.assert_allclose(
                    observed[layer], want[layer], atol=1e-5, rtol=1e-5
                )
        print("Batch", width, "state and next token checked", flush=True)
        model.reset()


def check_draft(engine):
    ids = engine.encode("The capital of France is")
    first = engine.prefill(ids, True)
    model = engine.model
    saved = model.snapshot()
    greedy = [first]
    for _ in range(7):
        greedy.append(model.step(greedy[-1], engine.pool))
    if any(t in engine.stops for t in greedy):
        raise ValueError("Reference stopped before the end of the probe")
    engine.draft = 3
    for wrong in (None, 0, 1, 2):
        engine.proposed = engine.accepted = 0
        model.restore(saved)
        out = [first]

        # Feed known-correct drafts, optionally changing one proposed input
        # in the first block. Every output must come from the model itself.
        def proposal(history, limit, wrong=wrong, out=out):
            preds = greedy[len(out) : len(out) + limit]
            if wrong is not None and len(out) == 1:
                preds[wrong] = (preds[wrong] + 1) % 10000
            return preds

        with patch("qwen.lookup_draft", proposal):
            while len(out) < len(greedy):
                out.extend(engine.advance(out[-1], len(greedy) - len(out)))
        if (
            out != greedy
            or engine.proposed == 0
            or (wrong is not None and engine.accepted == engine.proposed)
        ):
            raise AssertionError(f"Failed verification with change at {wrong}")
        print("Checked draft with change at", wrong, flush=True)
    model.reset()


def check_lookup(engine):
    for message in (
        "Repeat exactly: The quick brown fox jumps over the lazy dog.",
        "What is the capital of Japan?",
    ):
        ids = engine.message_ids(message)
        engine.draft = 0
        ref = engine.generate(ids, 13)[0]
        engine.draft = 3
        actual = engine.generate(ids, 13)[0]
        np.testing.assert_array_equal(actual, ref)
        print(
            "Prompt lookup matched greedy",
            engine.accepted,
            "accepted of",
            engine.proposed,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trunk")
    p.add_argument("table")
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    p.add_argument("--gpu-experts", action="store_true")
    args = p.parse_args()
    rt = Runtime(
        args.trunk,
        args.table,
        args.tokenizer,
        args.threads,
        gpu_experts=args.gpu_experts,
    )
    try:
        check_batch(rt)
        check_draft(rt)
        check_lookup(rt)
    finally:
        rt.close()
