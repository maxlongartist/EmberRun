"""GPU-resident packed dense matrices with an explicit weight budget."""

import ctypes as ct
from pathlib import Path
from types import SimpleNamespace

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
        lib.dense_mixer_v5.argtypes = [
            ct.c_void_p,
            ct.POINTER(_Matrix),
            ct.c_int,
            ct.c_size_t,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(_Matrix),
            ct.c_size_t,
            ct.c_size_t,
        ]
        lib.dense_download.argtypes = lib.dense_upload.argtypes
        lib.dense_download.restype = ct.c_int
        lib.dense_mixer_v5.restype = ct.c_int
        self.groups = {}
        self.handle = lib.dense_new(self.size)
        if not self.handle:
            raise RuntimeError("Insufficient GPU memory for dense store")

    def place_bf16(self, data):
        if (
            data.shape != (512, 4096)
            or data.dtype != np.uint8
            or not data.flags.c_contiguous
        ):
            raise ValueError("Expected BF16 attention weights")
        if data.nbytes > self.size - self.used:
            return None
        return self._upload(SimpleNamespace(rows=512, cols=2048, kind=512, data=data))

    def place(self, w):
        if (
            not isinstance(w, PackedMatrix)
            or w.rows > 248320
            or w.cols > 8192
            or w.data.nbytes > self.size - self.used
        ):
            return w
        return self._upload(w)

    def _upload(self, w):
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
    def place(cls, store, norm, down, up, inject, following=(), attention=None):
        if len(following) > 3:
            raise ValueError("Too many mixer projections")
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
        cache = None
        if attention is not None and len(following) == 3:
            out, qnorm, knorm = attention
            if (
                isinstance(out, DeviceMatrix)
                and out.store is store
                and store.size - store.used >= 8192 * 1024 + 2048
            ):
                if qnorm.shape != (256,) or knorm.shape != (256,):
                    raise ValueError("Expected attention normalization vectors")
                params = np.concatenate((qnorm, knorm), dtype=np.float32)
                cache = store.used
                if not store.lib.dense_upload(
                    store.handle, cache, params.nbytes, params.ctypes.data
                ):
                    raise RuntimeError("Attention parameter upload failed")
                store.used += params.nbytes + 8192 * 1024
                following = (*following, out)
        return cls(store, start, (down, up, *following), cache)

    def __init__(self, store, start, weights, cache):
        self.router = None
        self.cache = cache
        self.rec = self.slots = self.current = 0
        self.valid = 0
        self.store = store
        self.start = start
        self.desc = (_Matrix * len(weights))(
            *(_Matrix(w.offset, w.kind, w.rows, w.cols) for w in weights)
        )
        self.widths = [2048] if cache is not None else [w.rows for w in weights[2:]]

    def place_router(self, weights):
        """Try once after the trunk has claimed its dense weight budget."""
        if self.router is not None:
            return
        store = self.store
        start = (store.used + 3) & ~3
        if (
            len(self.desc) != 2
            or weights.shape != (256, 2048)
            or weights.dtype != np.float32
            or store.size - start < weights.nbytes
        ):
            self.router = 0
            return
        data = np.ascontiguousarray(weights)
        if not store.handle or not store.lib.dense_upload(
            store.handle, start, data.nbytes, data.ctypes.data
        ):
            raise RuntimeError("Router upload failed")
        store.used = start + data.nbytes
        self.router = start

    def snapshot(self, count):
        if self.cache is None or not self.store.handle or not 0 <= count <= self.valid:
            raise ValueError("Invalid attention snapshot")
        data = np.empty((count, 2, 2, 256), dtype="f4")
        if count and not self.store.lib.dense_download(
            self.store.handle, self.cache + 2048, data.nbytes, data.ctypes.data
        ):
            raise RuntimeError("Could not save attention cache")
        return data.transpose(1, 2, 0, 3)

    def restore(self, data):
        if (
            self.cache is None
            or not self.store.handle
            or data.ndim != 4
            or data.shape[:2] != (2, 2)
            or data.shape[3] != 256
            or data.shape[2] > 2048
        ):
            raise ValueError("Invalid attention snapshot")
        rows = np.ascontiguousarray(data.transpose(2, 0, 1, 3), dtype="f4")
        if len(rows) and not self.store.lib.dense_upload(
            self.store.handle, self.cache + 2048, rows.nbytes, rows.ctypes.data
        ):
            raise RuntimeError("Could not restore attention cache")
        self.valid = len(rows)

    slot_size = 4 * 8192 + 32 * 128 * 128

    def enable_recurrent(self, output, conv, beta, alpha, dt, a, norm, width):
        store = self.store
        if (
            self.widths != [8192, 4096]
            or not isinstance(output, DeviceMatrix)
            or output.store is not store
        ):
            return False
        arrays = (conv, beta, alpha, dt, a, norm)
        if width not in range(4) or [x.shape for x in arrays] != [
            (8192, 4),
            (32, 2048),
            (32, 2048),
            (32,),
            (32,),
            (128,),
        ]:
            raise ValueError("Invalid recurrent parameters")
        params = np.concatenate([x.ravel() for x in arrays], dtype="f4")
        start = (store.used + 3) & ~3
        end = start + params.nbytes + 4 * (width + 1) * self.slot_size
        if end > store.size:
            return False
        if not store.handle or not store.lib.dense_upload(
            store.handle, start, params.nbytes, params.ctypes.data
        ):
            raise RuntimeError("Recurrent parameter upload failed")
        self.desc = (_Matrix * 5)(
            *self.desc, _Matrix(output.offset, output.kind, output.rows, output.cols)
        )
        self.widths = [2048]
        self.slots = width + 1
        self.rec = start
        self.states = start + params.nbytes
        store.used = end
        return True

    def save_state(self):
        if not self.slots or not self.valid or not self.store.handle:
            raise ValueError("Missing recurrent state")
        data = np.empty(self.slot_size, "f4")
        if not self.store.lib.dense_download(
            self.store.handle,
            self.states + self.current * data.nbytes,
            data.nbytes,
            data.ctypes.data,
        ):
            raise RuntimeError("Recurrent snapshot failed")
        return data[:32768].reshape(4, 8192), data[32768:].reshape(32, 128, 128)

    def load_state(self, conv, state, size):
        if (
            not self.slots
            or not self.store.handle
            or conv.shape != (4, 8192)
            or state.shape != (32, 128, 128)
            or size < 1
        ):
            raise ValueError("Invalid recurrent snapshot")
        data = np.concatenate((conv.ravel(), state.ravel()), dtype="f4")
        if not self.store.lib.dense_upload(
            self.store.handle, self.states, data.nbytes, data.ctypes.data
        ):
            raise RuntimeError("Recurrent restore failed")
        self.current = 0
        self.valid = size

    def commit(self, keep):
        if not 1 <= keep <= self.slots:
            raise ValueError("Invalid recurrent prefix")
        self.current = (self.current + keep - 1) % self.slots
        self.valid += keep

    def __call__(self, h, position=0, checkpoints=0, *, ffn=None):
        if (
            not self.store.handle
            or h.ndim != 3
            or h.shape[1:] != (4, 2048)
            or not 1 <= len(h) <= 4
        ):
            raise ValueError("Expected one to four residual rows and an open store")
        h = np.ascontiguousarray(h, dtype=np.float32)
        n = len(h)
        if self.cache is not None and (
            not 0 <= position <= self.valid or position + n > 2048
        ):
            raise ValueError("Invalid attention position")
        if self.slots and (
            position != self.valid
            or (checkpoints and (checkpoints != n - 1 or n > self.slots))
        ):
            raise ValueError("Invalid recurrent window")
        if ffn is not None and (
            (self.cache is None and not self.slots)
            or ffn.store is not self.store
            or len(ffn.desc) != 2
        ):
            raise ValueError(
                "Expected a resident attention or recurrent mixer and a plain FFN mixer in the same store"
            )
        width = 8192 if ffn is not None else sum(self.widths)
        router = (ffn.router or 0) if ffn is not None else 0
        out = np.empty(n * (2052 + width + (17 if router else 0)), dtype=np.float32)
        if not self.store.lib.dense_mixer_v5(
            self.store.handle,
            self.desc,
            len(self.desc),
            self.start,
            n,
            h.ctypes.data,
            out.ctypes.data,
            self.cache or self.rec,
            position,
            self.slots,
            self.current,
            int(bool(checkpoints)),
            ffn.desc if ffn is not None else None,
            ffn.start if ffn is not None else 0,
            router,
        ):
            raise RuntimeError("CUDA mixer failed")
        if self.cache is not None or (self.slots and not checkpoints):
            self.valid = position + n
        x = out[: n * 2048].reshape(n, 2048)
        inject = out[n * 2048 : n * 2052].reshape(n, 4, 1)
        pos = n * 2052
        if ffn is not None:
            end = pos + n * 8192
            selection = out[end:].reshape(n, 17) if router else None
            return x, inject, out[pos:end].reshape(n, 4, 2048), selection
        extra = []
        for width in self.widths:
            extra.append(out[pos : pos + n * width].reshape(n, width))
            pos += n * width
        return x, inject, extra
