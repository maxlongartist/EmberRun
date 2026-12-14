"""Optional CUDA evaluation of the eight selected Qwen4 experts per token."""

import ctypes as ct
from pathlib import Path

import numpy as np

from packed import SIGNS, TYPES, table


class RoutedGPU:
    def __init__(self):
        self.lib = lib = ct.CDLL(str(Path(__file__).with_name("ember_routed.dll")))
        lib.routed_new.argtypes = [ct.c_void_p] * 2
        lib.routed_new.restype = ct.c_void_p
        lib.routed_run.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 4
        lib.routed_run.restype = ct.c_int
        lib.routed_free.argtypes = [ct.c_void_p]
        lib.routed_free.restype = None
        grids = np.zeros((7, 16384), dtype="f4")
        for row, name in zip(grids, sorted(TYPES, key=TYPES.get), strict=True):
            grid = table(name).ravel()
            row[: grid.size] = grid
        self.handle = lib.routed_new(grids.ctypes.data, SIGNS.ctypes.data)
        if not self.handle:
            raise RuntimeError("Unable to allocate CUDA expert staging buffers")

    def close(self):
        if self.handle:
            self.lib.routed_free(self.handle)
            self.handle = None

    def forward(self, rows, tensors, jobs):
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
        if not self.lib.routed_run(
            self.handle,
            len(x),
            kinds.ctypes.data,
            src.ctypes.data,
            x.ctypes.data,
            out.ctypes.data,
        ):
            raise RuntimeError("CUDA expert calculation failed")
        return out
