"""SC117 routed and shared expert sublayer, operating on one hidden vector."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter

import gguf
import numpy as np

from dense_gpu import group
from experts import ExpertCache
from packed import DENSE_TYPES, TYPES, PackedMatrix, product, project


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def route(scores, k):
    if scores.ndim != 1 or not 0 < k <= scores.size or not np.isfinite(scores).all():
        raise ValueError("Invalid router scores")
    ids = np.argsort(-scores, kind="stable")[:k]
    prob = np.exp(scores[ids] - scores[ids[0]])
    return ids, prob / prob.sum()


def select_routes(router, rows, k, selection):
    if selection is None:
        return [route(router @ x, k) for x in rows]
    if k != 8 or selection.shape != (len(rows), 17):
        raise ValueError("Invalid device routes")
    # A different FP32 reduction order can swap experts at the cutoff.
    # Recompute close or nonfinite scores with the original host path.
    return [
        (s[:8].astype(np.intp), s[8:16]) if s[16] > 1e-4 else route(router @ x, k)
        for s, x in zip(selection, rows, strict=True)
    ]


def gated(mv, x):
    g = mv(0, x)
    return mv(2, (g * sigmoid(g)) * mv(1, x))


class Experts:
    gpu = None
    store = None

    def __init__(self, reader, mib=16, compact=False):
        self.compact = compact
        if reader.fields["general.architecture"].contents() != "qwen4exp":
            raise ValueError("Expected qwen4exp")
        self.t = {t.name: t for t in reader.tensors}
        self.k = reader.fields["qwen4exp.expert_used_count"].contents()
        self.layers = reader.fields["qwen4exp.block_count"].contents()
        mtp = reader.fields.get("qwen4exp.nextn_predict_layers")
        if mtp is not None:
            self.layers -= int(mtp.contents())
        self.shared = {}
        self.cache = ExpertCache(mib * 1048576)

    def mats(self, layer, suffix):
        return [
            self.t[f"blk.{layer}.ffn_{op}_{suffix}.weight"]
            for op in ("gate", "up", "down")
        ]

    def forward(self, layer, x, pool=None, reference=False):
        y, ids = self.forward_batch(layer, x[None, :], pool, reference)
        return y[0], ids[0]

    def forward_batch(self, layer, rows, pool=None, reference=False, *, selection=None):
        """Schedule all routed products together, preserving each token's route order."""
        prefix = f"blk.{layer}.ffn_gate_inp"
        router = self.t[prefix + ".weight"].data
        routes = select_routes(router, rows, self.k, None if reference else selection)
        tensors = self.mats(layer, "exps")
        direct = self.gpu is not None and not reference and not self.cache.budget
        if direct:
            self.gpu.begin(layer, rows, tensors, routes)
        else:
            jobs = []
            for x, (ids, _) in zip(rows, routes, strict=True):
                for idx in ids:
                    parts = tuple(t.data[idx] for t in tensors)
                    if not reference:
                        parts = self.cache.get((layer, int(idx)), parts)
                    jobs.append((x, parts))

        def expert(job):
            x, parts = job

            def mv(i, v):
                kind = tensors[i].tensor_type
                if reference:
                    return gguf.dequantize(parts[i], kind) @ v
                return product(parts[i], kind, v)

            return gated(mv, x)

        pending = None
        if self.gpu is not None and not reference and not direct:
            keys = [layer * 256 + int(idx) for ids, _ in routes for idx in ids]
            if pool is None:
                outputs = self.gpu.forward(rows, tensors, jobs, keys)
            else:
                pending = pool.submit(self.gpu.forward, rows, tensors, jobs, keys)
        elif not direct:
            outputs = map(expert, jobs) if pool is None else pool.map(expert, jobs)
        try:
            if layer not in self.shared:
                self.shared[layer] = [
                    PackedMatrix(t)
                    if self.compact and t.tensor_type.name in DENSE_TYPES
                    else gguf.dequantize(t.data, t.tensor_type)
                    for t in self.mats(layer, "shexp")
                ]
                if self.store is not None:
                    self.shared[layer] = [
                        self.store.place(w) for w in self.shared[layer]
                    ]
            fused = group(self.shared[layer], rows, 2) if self.store else None
            shared = (
                fused[0]
                if fused
                else gated(lambda i, v: project(self.shared[layer][i], v), rows)
            )
            gate = self.t[prefix + "_shexp.weight"].data
        finally:
            if direct:
                outputs = self.gpu.finish()
            elif pending is not None:
                outputs = pending.result()
        if not isinstance(outputs, np.ndarray):
            outputs = np.stack(list(outputs))
        values = outputs.reshape(len(rows), self.k, -1)
        y = np.stack(
            [
                prob @ values[i] + sigmoid(gate @ rows[i]) * shared[i]
                for i, (_, prob) in enumerate(routes)
            ]
        )
        return y, [ids for ids, _ in routes]


def benchmark(reader, threads, mib, repeat):
    model = Experts(reader, mib)
    x = np.random.default_rng(42).standard_normal(2048).astype("f4")
    seen = set()
    representatives = []
    for i in range(model.layers):
        names = {t.tensor_type.name for t in model.mats(i, "exps")}
        if names - seen:
            representatives.append(i)
        seen.update(names)
    if not seen <= TYPES.keys():
        raise ValueError(seen - TYPES.keys())
    print("Formats", sorted(seen), "layers", representatives, flush=True)
    with ThreadPoolExecutor(max_workers=threads) as pool:

        def run(i, ref):
            start = perf_counter()
            y, ids = model.forward(i, x, None if ref else pool, ref)
            return y, ids, (perf_counter() - start) * 1000

        for i in representatives:
            ref, ids, base = run(i, True)
            fast, actual, _ = run(i, False)
            np.testing.assert_array_equal(actual, ids)
            err = np.linalg.norm(ref - fast) / max(np.linalg.norm(ref), 1e-12)
            if not np.isfinite(err) or err > 1e-4:
                raise ValueError((i, err))
            print(
                "Layer",
                i,
                "relative L2",
                float(err),
                "reference ms",
                round(base, 2),
                flush=True,
            )
        for ref in (True, False):
            run(0, ref)
            times = [run(0, ref)[2] for _ in range(repeat)]
            print(
                "Reference" if ref else "Packed",
                "layer 0 median ms",
                round(median(times), 3),
                flush=True,
            )
        for i in range(model.layers):
            y, _, _ = run(i, False)
            if not np.isfinite(y).all():
                raise ValueError(i)
        print(
            "Finite outputs",
            model.layers,
            "cache payload bytes",
            model.cache.used,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    p.add_argument("--mib", type=int, default=16)
    p.add_argument("--repeat", type=int, default=5)
    a = p.parse_args()
    benchmark(gguf.GGUFReader(a.model), a.threads, a.mib, a.repeat)
