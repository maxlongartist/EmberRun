"""Compare resident CPU runs using the same prompt and build settings."""

import argparse
import statistics
from pathlib import Path
import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--resident", type=int, default=130)
    args = parser.parse_args()
    current = args.binary.resolve() if args.binary else run.exe
    ids = run.encode("Explain gravity in one sentence.")
    for quant in ("q8", "q4"):
        reference = None
        configs = [(current, n) for n in args.threads]
        if args.baseline:
            configs.insert(0, (args.baseline.resolve(), 1))
        for binary, n in configs:
            run.exe = binary
            results = [
                run.generate(ids, args.resident, 32, quant, threads=n)
                for _ in range(args.runs)
            ]
            if reference is None:
                reference = results[0][0]
            if any(r[0] != reference for r in results):
                raise RuntimeError(f"{quant} {n} thread output mismatch")
            print(
                quant,
                binary.name,
                n,
                len(reference),
                round(statistics.median(r[1] for r in results) * 1000, 1),
                "ms",
                round(statistics.median(r[2] for r in results), 2),
                "tok/s",
                flush=True,
            )


if __name__ == "__main__":
    main()
