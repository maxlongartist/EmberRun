"""Measure the tradeoff between verification and sequential greedy decode."""

from statistics import median
from run import encode, generate


def main():
    prompts = [
        "Write a poem about the sea.",
        "Continue this pattern: "
        + "one two three four five six seven eight nine ten. " * 5,
    ]
    for q in ("q8", "q4"):
        for i, prompt in enumerate(prompts):
            ids = encode(prompt)
            speeds = [[], []]
            reference = None
            for trial in range(3):
                for j in [1, 0] if trial % 2 else [0, 1]:
                    result, _, rate = generate(ids, 32, 64, q, draft=j * 4)
                    if reference is None:
                        reference = result
                    if result != reference:
                        raise RuntimeError("speculative mismatch")
                    speeds[j].append(rate)
            print(
                q, i, len(reference), [round(median(v), 2) for v in speeds], flush=True
            )


if __name__ == "__main__":
    main()
