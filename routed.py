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
                (offset + i * n, min(4, count - i), {}) for i in range(0, count, 4)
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
        lib.routed_new_v4.argtypes = [ct.c_void_p] * 2 + [ct.c_int]
        lib.routed_new_v4.restype = ct.c_void_p
        lib.routed_begin_v4.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
        lib.routed_begin_v4.restype = ct.c_int
        lib.routed_finish_v4.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
        lib.routed_finish_v4.restype = ct.c_int
        self.layers = {}
        self.pending = None
        lib.routed_free.argtypes = [ct.c_void_p]
        lib.routed_free.restype = None
        grids = np.zeros((7, 16384), dtype="f4")
        for row, name in zip(grids, sorted(TYPES, key=TYPES.get), strict=True):
            grid = table(name).ravel()
            row[: grid.size] = grid
        self.handle = lib.routed_new_v4(
            grids.ctypes.data, SIGNS.ctypes.data, self.cache.bytes // 4096
        )
        if not self.handle:
            raise RuntimeError("Unable to allocate CUDA expert staging buffers")

    def close(self):
        if self.handle:
            self.lib.routed_free(self.handle)
            self.handle = None
            self.pending = None
            self.layers.clear()

    def begin(self, layer, rows, tensors, routes):
        """Index the mapped weights once per layer and enqueue one CUDA batch."""
        if not self.handle or self.pending is not None:
            raise RuntimeError("Expected an idle CUDA expert stream")
        if (
            not 0 <= layer < 40
            or rows.ndim != 2
            or rows.shape[1] != 2048
            or not 1 <= len(rows) <= 4
            or len(routes) != len(rows)
        ):
            raise ValueError("Invalid routed batch")
        if layer not in self.layers:
            self.layers[layer] = index_layer(tensors)
        owners, kinds, pointers = self.layers[layer]
        if len(tensors) != 3 or any(t.data is not a for t, a in zip(tensors, owners)):
            raise ValueError("Cannot reuse expert cache with different weights")
        if any(selected.shape != (8,) for selected, _ in routes):
            raise ValueError("Expected eight expert IDs per row")
        ids = [i for selected, _ in routes for i in selected.tolist()]
        if any(type(i) is not int or not 0 <= i < 256 for i in ids):
            raise ValueError("Expected eight valid expert IDs per row")
        keys = [layer * 256 + i for i in ids]
        self._submit(rows, kinds, pointers[ids], keys)

    def finish(self):
        out = self.pending
        if out is None:
            raise RuntimeError("No pending expert batch")
        if not self.lib.routed_finish_v4(self.handle, out.ctypes.data, len(out)):
            self.close()
            raise RuntimeError("CUDA expert synchronization failed")
        self.pending = None
        return out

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
        if keys is None and not self.cache.slots:
            keys = [0] * len(jobs)
        if keys is None or len(keys) != len(jobs):
            raise ValueError("Expected a model-local key for each expert")
        self._submit(rows, kinds, src, keys)
        return self.finish()

    def _submit(self, rows, kinds, src, keys):
        if self.pending is not None:
            raise RuntimeError("Finish the pending expert batch first")
        x = np.ascontiguousarray(rows, dtype=np.float32)
        out = np.empty((len(keys), 2048), dtype=np.float32)
        plan = self.cache.plan(keys, int(kinds.sum()) * 4096)
        if not self.lib.routed_begin_v4(
            self.handle,
            len(x),
            kinds.ctypes.data,
            src.ctypes.data,
            x.ctypes.data,
            plan.ctypes.data,
        ):
            self.close()
            raise RuntimeError("CUDA expert calculation failed")
        self.pending = out


def index_layer(tensors):
    """Keep the mapped arrays alive for as long as their addresses are used."""
    if len(tensors) != 3:
        raise ValueError("Expected gate, up and down")
    kinds = np.array([TYPES[t.tensor_type.name] for t in tensors], dtype=np.int32)
    owners = tuple(t.data for t in tensors)
    pointers = np.empty((256, 3), dtype=np.uintp)
    for i, (a, width) in enumerate(zip(owners, (512, 512, 2048))):
        shape = (256, width, int(kinds[i]) * 4096 // width)
        if a.dtype != np.uint8 or a.shape != shape or not a.flags.c_contiguous:
            raise ValueError("Expected contiguous packed layer weights")
        pointers[:, i] = a.ctypes.data + np.arange(256, dtype=np.uintp) * a.strides[0]
    return owners, kinds, pointers
