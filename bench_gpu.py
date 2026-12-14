"""Verify all Q8 GPU row sums, then measure uninstrumented decode."""

import os
from statistics import median
from run import generate, encode

ids = encode("Explain gravity in one sentence.")
os.environ["EMBER_VERIFY_GPU"] = "1"
reference = generate(ids, 130, 32)[0]
if generate(ids, 130, 32, gpu=True)[0] != reference:
    raise RuntimeError("GPU verification failed")
del os.environ["EMBER_VERIFY_GPU"]
print("GPU integer sums and tokens matched", flush=True)
for gpu in (False, True):
    results = [generate(ids, 130, 32, gpu=gpu) for _ in range(3)]
    if any(r[0] != reference for r in results):
        raise RuntimeError("token mismatch")
    print(
        "GPU head" if gpu else "CPU",
        len(reference),
        round(median(r[1] for r in results) * 1000, 1),
        "ms",
        round(median(r[2] for r in results), 2),
        "tok/s",
        flush=True,
    )
