"""GPU-resident packed dense matrices with an explicit weight budget."""

import ctypes as ct
from pathlib import Path

import numpy as np

from packed import PackedMatrix


class _Matrix(ct.Structure):
    _fields_ = [
        ("offset", ct.c_size_t),
        ("kind", ct.c_int),
        ("rows", ct.c_int),
        ("cols", ct.c_int),
    ]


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
        lib.dense_group.argtypes = (
            [ct.c_void_p, ct.POINTER(_Matrix)] + [ct.c_int] * 3 + [ct.c_void_p] * 2
        )
        lib.dense_group.restype = ct.c_int
        lib.dense_mixer.argtypes = [
            ct.c_void_p,
            ct.POINTER(_Matrix),
            ct.c_int,
            ct.c_size_t,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
        ]
        lib.dense_mixer.restype = ct.c_int
        self.groups = {}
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
        return group((self,), rows)[0]


def group(weights, rows, mode=0):
    """Return None for CPU or split storage so callers can use ordinary products."""
    if (
        not 1 <= len(weights) <= 3
        or mode not in (0, 1, 2)
        or (mode and len(weights) != mode + 1)
    ):
        raise ValueError("Invalid projection group")
    if not all(isinstance(w, DeviceMatrix) for w in weights):
        return None
    store = weights[0].store
    if any(w.store is not store for w in weights):
        return None
    if (
        not store.handle
        or rows.ndim != 2
        or not 1 <= len(rows) <= 4
        or rows.shape[1] != weights[0].cols
    ):
        raise ValueError("Expected 1–4 rows and open GPU store")
    key = tuple(weights)
    desc = store.groups.get(key)
    if desc is None:
        desc = (_Matrix * len(weights))(
            *(_Matrix(w.offset, w.kind, w.rows, w.cols) for w in weights)
        )
        store.groups[key] = desc
    widths = [weights[-1].rows] if mode else [w.rows for w in weights]
    x = np.ascontiguousarray(rows, dtype=np.float32)
    out = np.empty(len(x) * sum(widths), dtype=np.float32)
    if not store.lib.dense_group(
        store.handle, desc, len(weights), mode, len(x), x.ctypes.data, out.ctypes.data
    ):
        raise RuntimeError("Dense CUDA projection failed")
    parts = []
    start = 0
    for width in widths:
        end = start + len(x) * width
        parts.append(out[start:end].reshape(len(x), width))
        start = end
    return parts


class Mixer:
    """One resident hyper-connection, optionally followed by QKV projections."""

    @classmethod
    def place(cls, store, norm, down, up, inject, following=()):
        if not all(
            isinstance(w, DeviceMatrix) and w.store is store for w in (down, up)
        ):
            return None
        if not all(isinstance(w, DeviceMatrix) and w.store is store for w in following):
            following = ()
        if (down.rows, down.cols, up.rows, up.cols) != (256, 8192, 8192, 256):
            return None
        if (
            not isinstance(inject, np.ndarray)
            or inject.shape != (4, 8192)
            or norm.size != 8192
        ):
            return None
        start = (store.used + 3) & ~3
        if store.size - start < 5 * 8192 * 4:
            return None
        data = np.concatenate((norm.reshape(1, -1), inject), dtype=np.float32)
        if not store.handle or not store.lib.dense_upload(
            store.handle, start, data.nbytes, data.ctypes.data
        ):
            raise RuntimeError("Mixer parameter upload failed")
        store.used = start + data.nbytes
        return cls(store, start, (down, up, *following))

    def __init__(self, store, start, weights):
        self.store = store
        self.start = start
        self.desc = (_Matrix * len(weights))(
            *(_Matrix(w.offset, w.kind, w.rows, w.cols) for w in weights)
        )
        self.widths = [w.rows for w in weights[2:]]

    def __call__(self, h):
        if (
            not self.store.handle
            or h.ndim != 3
            or h.shape[1:] != (4, 2048)
            or not 1 <= len(h) <= 4
        ):
            raise ValueError("Expected one to four residual rows and an open store")
        h = np.ascontiguousarray(h, dtype=np.float32)
        n = len(h)
        out = np.empty(n * (2052 + sum(self.widths)), dtype=np.float32)
        if not self.store.lib.dense_mixer(
            self.store.handle,
            self.desc,
            len(self.desc),
            self.start,
            n,
            h.ctypes.data,
            out.ctypes.data,
        ):
            raise RuntimeError("CUDA mixer failed")
        x = out[: n * 2048].reshape(n, 2048)
        inject = out[n * 2048 : n * 2052].reshape(n, 4, 1)
        pos = n * 2052
        extra = []
        for width in self.widths:
            extra.append(out[pos : pos + n * width].reshape(n, width))
            pos += n * width
        return x, inject, extra
