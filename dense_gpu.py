"""GPU-resident packed dense matrices with an explicit weight budget."""

import ctypes as ct
from pathlib import Path

import numpy as np

from packed import PackedMatrix


class DenseStore:
    def __init__(self, mib):
        if type(mib) != int or not 1 <= mib <= 4096:
            raise ValueError("Use a dense GPU weight budget of 1–4096 MiB")
        self.size = mib << 20
        self.used = 0
        self.lib = lib = ct.CDLL(str(Path(__file__).with_name("ember_dense.dll")))
        lib.dense_new.argtypes = [ct.c_size_t]
        lib.dense_new.restype = ct.c_void_p
        lib.dense_free.argtypes = [ct.c_void_p]
        lib.dense_free.restype = None
        lib.dense_upload.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_void_p]
        lib.dense_upload.restype = ct.c_int
        lib.dense_run.argtypes = (
            [ct.c_void_p, ct.c_size_t] + [ct.c_int] * 4 + [ct.c_void_p] * 2
        )
        lib.dense_run.restype = ct.c_int
        self.handle = lib.dense_new(self.size)
        if not self.handle:
            raise RuntimeError("Insufficient GPU memory for dense store")

    def place(self, w):
        if (
            not isinstance(w, PackedMatrix)
            or w.rows > 248320
            or w.cols > 8192
            or w.data.nbytes > self.size - self.used
        ):
            return w
        if not self.handle or not self.lib.dense_upload(
            self.handle, self.used, w.data.nbytes, w.data.ctypes.data
        ):
            raise RuntimeError("Dense GPU upload failed")
        result = DeviceMatrix(self, self.used, w)
        self.used += w.data.nbytes
        return result

    def close(self):
        if self.handle:
            self.lib.dense_free(self.handle)
            self.handle = None


class DeviceMatrix:
    nbytes = 0

    def __init__(self, store, offset, w):
        self.store = store
        self.offset = offset
        self.rows = w.rows
        self.cols = w.cols
        self.kind = w.kind

    def __matmul__(self, x):
        if x.shape != (self.cols,):
            raise ValueError("Wrong vector size")
        return self.batch(x[None, :])[0]

    def batch(self, rows):
        if (
            not self.store.handle
            or rows.ndim != 2
            or not 1 <= len(rows) <= 4
            or rows.shape[1] != self.cols
        ):
            raise ValueError("Expected 1–4 rows and open GPU store")
        x = np.require(rows, dtype=np.float32, requirements=["A", "C"])
        out = np.empty((len(x), self.rows), dtype="f4")
        if not self.store.lib.dense_run(
            self.store.handle,
            self.offset,
            self.kind,
            self.rows,
            self.cols,
            len(x),
            x.ctypes.data,
            out.ctypes.data,
        ):
            raise RuntimeError("Dense CUDA projection failed")
        return out
