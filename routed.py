"""Optional CUDA evaluation of the eight selected Qwen4 experts per token."""

import ctypes as ct
from pathlib import Path

import numpy as np

from packed import SIGNS, TYPES, table

SLOT_BYTES = 3 * 4096 * 110
EXPERTS = 40 * 256


class Residency:
    """Four-way frequency cache. Never replace a row used by this launch."""

    def __init__(self, mib, sizes=None):
        if type(mib) != int or mib < 0 or mib == 1 or mib > 12288:
            raise ValueError("Use zero or 2–12288 MiB of GPU expert cache")
        # Group layers by packed footprint. Give each layer the same
        # number of seats before distributing leftover space.
        self.sizes = tuple(sizes or [SLOT_BYTES] * 40)
        if len(self.sizes) != 40 or any(
            not 150 * 4096 <= n <= SLOT_BYTES or n % 4096 for n in self.sizes
        ):
            raise ValueError("Invalid layer sizes")
        budget = mib << 20
        if budget < sum(self.sizes):
            self.sizes = (SLOT_BYTES,) * 40
        rounds = min(256, budget // sum(self.sizes))
        left = budget - rounds * sum(self.sizes)
        counts = {}
        for n in self.sizes:
            extra = int(rounds < 256 and left >= n)
            counts[n] = counts.get(n, 0) + rounds + extra
            left -= extra * n
        self.slots = sum(counts.values())
        self.bytes = budget - left
        self.groups = {}
        offset = 0
        for n, count in counts.items():
            self.groups[n] = [
                (offset + i * n, min(4, count - i), {})
                for i in range(0, count, 4)
            ]
            offset += n * count
        self.frequency = [0] * EXPERTS
        self.calls = self.hits = self.misses = self.transferred = 0

    def plan(self, keys, size):
        if not self.slots:
            self.misses += len(keys)
            self.transferred += len(keys) * size
            return np.full(len(keys), -1, dtype=np.int32)
        if any(not 0 <= k < EXPERTS for k in keys):
            raise ValueError("Expert identity out of bounds")
        stride = self.sizes[keys[0] // 256]
        if size > stride or any(self.sizes[k // 256] != stride for k in keys):
            raise ValueError("Expert does not fit its cache pool")
        buckets = self.groups[stride]
        self.calls += 1
        if self.calls % 2048 == 0:
            self.frequency = [x // 2 for x in self.frequency]
        protected = set(keys)
        plan = []
        for key in keys:
            self.frequency[key] += 1
            group = ((key * 2654435761) & 0xFFFFFFFF) % len(buckets)
            base, capacity, members = buckets[group]
            if key in members:
                self.hits += 1
                plan.append(members[key])
                continue
            self.misses += 1
            self.transferred += size
            if len(members) < capacity:
                slot = (base + len(members) * stride) // 4096
            else:
                victim = min(
                    (k for k in members if k not in protected),
                    key=self.frequency.__getitem__,
                    default=None,
                )
                if victim is None or self.frequency[victim] >= self.frequency[key]:
                    plan.append(-1)
                    continue
                slot = members.pop(victim)
            members[key] = slot
            plan.append(-slot - 2)
        return np.array(plan, dtype=np.int32)

    def stats(self):
        return {
            "slots": self.slots,
            "bytes": self.bytes,
            "hits": self.hits,
            "misses": self.misses,
            "transferred": self.transferred,
        }


class RoutedGPU:
    def __init__(self, mib=0, moe=None):
        sizes = None
        if mib and moe is not None:
            sizes = [
                4096 * sum(TYPES[t.tensor_type.name] for t in moe.mats(i, "exps"))
                for i in range(40)
            ]
        self.cache = Residency(mib, sizes)
        self.lib = lib = ct.CDLL(str(Path(__file__).with_name("ember_routed.dll")))
        lib.routed_new_v3.argtypes = [ct.c_void_p] * 2 + [ct.c_int]
        lib.routed_new_v3.restype = ct.c_void_p
        lib.routed_run_v3.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 5
        lib.routed_run_v3.restype = ct.c_int
        lib.routed_free.argtypes = [ct.c_void_p]
        lib.routed_free.restype = None
        grids = np.zeros((7, 16384), dtype="f4")
        for row, name in zip(grids, sorted(TYPES, key=TYPES.get), strict=True):
            grid = table(name).ravel()
            row[: grid.size] = grid
        self.handle = lib.routed_new_v3(
            grids.ctypes.data, SIGNS.ctypes.data, self.cache.bytes // 4096
        )
        if not self.handle:
            raise RuntimeError("Unable to allocate CUDA expert staging buffers")

    def close(self):
        if self.handle:
            self.lib.routed_free(self.handle)
            self.handle = None

    def forward(self, rows, tensors, jobs, keys=None):
        if (
            not self.handle
            or rows.ndim != 2
            or rows.shape[1] != 2048
            or not 1 <= len(rows) <= 4
            or len(tensors) != 3
            or len(jobs) != len(rows) * 8
        ):
            raise ValueError("Expected eight experts per 2048-element row")
        kinds = np.array([TYPES[t.tensor_type.name] for t in tensors], dtype=np.int32)
        shapes = [
            (512, int(kinds[0]) * 8),
            (512, int(kinds[1]) * 8),
            (2048, int(kinds[2]) * 2),
        ]
        ptrs = []
        for _, parts in jobs:
            for a, shape in zip(parts, shapes, strict=True):
                if a.dtype != np.uint8 or a.shape != shape or not a.flags.c_contiguous:
                    raise ValueError("Expected contiguous Qwen4 packed expert matrices")
                ptrs.append(a.ctypes.data)
        src = np.asarray(ptrs, dtype=np.uintp)
        x = np.require(rows, dtype=np.float32, requirements=["A", "C"])
        out = np.empty((len(jobs), 2048), dtype=np.float32)
        if keys is None and not self.cache.slots:
            keys = [0] * len(jobs)
        if keys is None or len(keys) != len(jobs):
            raise ValueError("Expected a model-local key for each expert")
        plan = self.cache.plan(keys, int(kinds.sum()) * 4096)
        if not self.lib.routed_run_v3(
            self.handle,
            len(x),
            kinds.ctypes.data,
            src.ctypes.data,
            x.ctypes.data,
            out.ctypes.data,
            plan.ctypes.data,
        ):
            self.close()
            raise RuntimeError("CUDA expert calculation failed")
        return out
