"""Compare a baseline native library with the current build on synthetic matrices."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import gguf
import numpy as np

import packed


def matrix(rng, name, n):
    kind = gguf.GGMLQuantizationType[name]
    block = 32 if name == "Q8_0" else 256
    a = rng.integers(0, 256, (512, 2048 // block, n), dtype=np.uint8)
    if name == "IQ1_M":
        for i, b in enumerate((0, 0, 12, 3)):
            a[:, :, 49 + 2 * i] = (a[:, :, 49 + 2 * i] & 15) | (b << 4)
    else:
        off = 208 if name == "Q6_K" else 0
        a[:, :, off : off + 2] = [0, 60]
        if name in ("Q4_K", "Q5_K"):
            a[:, :, 2:4] = [0, 56]
    return SimpleNamespace(data=a.reshape(512, -1), tensor_type=kind)


def prepare(lib, tensor, x):
    packed.LIB = lib.resolve(strict=True)
    packed.native.cache_clear()
    packed.dense_native.cache_clear()
    if tensor.tensor_type.name in packed.TYPES:
        return lambda: packed.product(tensor.data, tensor.tensor_type, x[0])
    w = packed.PackedMatrix(tensor)
    return lambda: w.batch(x)


def latency(f):
    start = perf_counter_ns()
    for _ in range(5):
        f()
    return (perf_counter_ns() - start) / 5e6


def main(baseline):
    current = packed.LIB
    rng = np.random.default_rng(77)
    print("format baseline_ms current_ms speedup relative_L2")
    for name, n in (packed.TYPES | packed.DENSE_TYPES).items():
        t = matrix(rng, name, n)
        x = rng.standard_normal((4, 2048), dtype=np.float32)
        timings = [[], []]
        outputs = []
        # Alternate order to reduce bias from clock changes. Each call to
        # prepare selects a shared library for the entire process.
        for i in [0, 1, 1, 0]:
            fn = prepare([baseline, current][i], t, x)
            for _ in range(10):
                fn()
            outputs.append(fn())
            timings[i].extend(latency(fn) for _ in range(7))
        err = np.linalg.norm(outputs[0] - outputs[1]) / np.linalg.norm(outputs[0])
        if not np.isfinite(err) or err > 1e-5:
            raise ValueError((name, err))
        old, new = map(median, timings)
        print(f"{name} {old:.4f} {new:.4f} {old / new:.2f} {err:.2e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    main(p.parse_args().baseline)
