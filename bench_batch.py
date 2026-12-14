"""Interleaved process-level measurements with token-for-token comparison."""

import argparse
import statistics
from pathlib import Path
import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("--candidate", type=Path, default=run.exe)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--budgets", type=int, nargs="+", default=[32, 130])
    parser.add_argument(
        "--packs", choices=["q8", "q4"], nargs="+", default=["q8", "q4"]
    )
    args = parser.parse_args()
    ids = run.encode("Explain gravity in one sentence. " * 18)
    print("prompt", len(ids), flush=True)
    for budget in args.budgets:
        for quant in args.packs:
            samples = [[], []]
            expected = None
            for trial in range(args.runs):
                for i in [1, 0] if trial % 2 else [0, 1]:
                    run.exe = (args.reference, args.candidate)[i].resolve()
                    result, first, speed = run.generate(
                        ids, budget, 32, quant, threads=4
                    )
                    if expected is None:
                        expected = result
                    if result != expected:
                        raise RuntimeError(
                            f"Output mismatch for {quant} at {budget} MiB"
                        )
                    samples[i].append((first * 1000, speed))
            print(
                quant,
                budget,
                len(expected),
                [
                    [round(statistics.median(column), 2) for column in zip(*runs)]
                    for runs in samples
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
