"""Qwen4 GGUF expert-cache experiment. No tokenizer or full model execution."""

import argparse
from collections import OrderedDict
import numpy as np


class ExpertCache:
    """Bound retained packed payloads. Caller-owned arrays and scratch are extra."""

    def __init__(self, budget):
        if budget < 0:
            raise ValueError("Negative budget")
        self.budget = budget
        self.entries = OrderedDict()
        self.used = self.hits = self.misses = self.loaded = 0

    def get(self, key, parts):
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][0]
        self.misses += 1
        n = sum(a.nbytes for a in parts)
        self.loaded += n
        if n > self.budget:
            return parts
        while self.used + n > self.budget:
            _, (_, size) = self.entries.popitem(last=False)
            self.used -= size
        result = tuple(np.array(a, copy=True) for a in parts)
        self.entries[key] = (result, n)
        self.used += n
        return result


def probe(path, budget, layer):
    import gguf

    gg = gguf.GGUFReader(path)
    if gg.fields["general.architecture"].contents() != "qwen4exp":
        raise ValueError("Expected qwen4exp GGUF")
    t = {a.name: a for a in gg.tensors}
    layers = gg.fields["qwen4exp.block_count"].contents()
    count = gg.fields["qwen4exp.expert_count"].contents()
    k = gg.fields["qwen4exp.expert_used_count"].contents()
    if not 0 <= layer < layers or not 0 < k <= count:
        raise ValueError("Invalid layer or router shape")

    def matrices(i):
        return [t[f"blk.{i}.ffn_{op}_exps.weight"] for op in ("gate", "up", "down")]

    sizes = [sum(a.data[0].nbytes for a in matrices(i)) for i in range(layers)]
    print(
        f"{layers} layers, {count} experts, top {k}; packed expert bytes {sum(sizes) * count}, selected bytes per full pass {sum(sizes) * k}",
        flush=True,
    )
    weights = matrices(layer)
    router = t[f"blk.{layer}.ffn_gate_inp.weight"].data
    if (
        router.dtype != np.float32
        or router.shape[0] != count
        or any(a.data.shape[0] != count for a in weights)
    ):
        raise ValueError("Unsupported router or expert layout")
    x = np.random.default_rng(42).standard_normal(router.shape[1]).astype("f4")
    # Synthetic probe: rank by raw linear score, without model-specific corrections.
    selected = np.argsort(-(router @ x))[:k]
    print(
        "Layer",
        layer,
        "types",
        [a.tensor_type.name for a in weights],
        "working set",
        sizes[layer] * k,
        flush=True,
    )

    def evaluate(cache):
        outputs = []
        for expert in selected:
            parts = tuple(a.data[expert] for a in weights)
            payload = cache.get((layer, int(expert)), parts)
            gate, up, down = (
                gguf.dequantize(part, a.tensor_type)
                for part, a in zip(payload, weights)
            )
            g = gate @ x
            outputs.append(down @ ((g / (1 + np.exp(-np.clip(g, -80, 80)))) * (up @ x)))
        return np.stack(outputs)

    reference = evaluate(ExpertCache(0))
    cache = ExpertCache(budget)
    for _ in range(2):
        output = evaluate(cache)
        if not np.isfinite(output).all() or not np.array_equal(reference, output):
            raise RuntimeError("Cached expert mismatch")
    print(
        "Matched uncached outputs. Hits",
        cache.hits,
        "misses",
        cache.misses,
        "resident payload bytes",
        cache.used,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--mib", type=int, default=16)
    args = parser.parse_args()
    probe(args.model, args.mib * 1048576, args.layer)
