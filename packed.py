"""Native, one-vector IQ products using gguf-py's canonical codebooks."""

import ctypes as ct
import sys
from functools import lru_cache
from pathlib import Path

import gguf
import numpy as np

TYPES = {
    "IQ1_S": 50,
    "IQ1_M": 56,
    "IQ2_XXS": 66,
    "IQ2_XS": 74,
    "IQ2_S": 82,
    "IQ3_XXS": 98,
    "IQ3_S": 110,
}
LIB = Path(__file__).with_name(
    "iq" + {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
)
SIGNS = np.frombuffer(gguf.quants.IQ2_XXS.ksigns, dtype=np.uint8)


@lru_cache
def native():
    func = ct.CDLL(str(LIB)).iq_mv
    func.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5
    func.restype = ct.c_int
    return func


@lru_cache
def table(name):
    cls = getattr(gguf.quants, name)
    cls.init_grid()
    grid = np.ascontiguousarray(cls.grid, dtype=np.float32)
    size = {
        "IQ1_S": 16384,
        "IQ1_M": 16384,
        "IQ2_XXS": 2048,
        "IQ2_XS": 4096,
        "IQ2_S": 8192,
        "IQ3_XXS": 1024,
        "IQ3_S": 2048,
    }
    if grid.size != size[name] or cls.type_size != TYPES[name] or SIGNS.size != 128:
        raise ValueError("Unexpected gguf codebook")
    return grid


def product(a, kind, x):
    n = TYPES[kind.name]
    if (
        a.dtype != np.uint8
        or a.ndim != 2
        or not a.flags.c_contiguous
        or sys.byteorder != "little"
    ):
        raise ValueError("Expected a contiguous packed byte matrix on little endian")
    rows, width = a.shape
    if (
        not (0 < rows <= 65536 and 0 < width <= 65536)
        or width % n
        or x.shape != (width // n * 256,)
    ):
        raise ValueError("IQ matrix shape mismatch")
    x = np.require(x, dtype=np.float32, requirements=["C", "A"])
    y = np.empty(rows, dtype=np.float32)
    grid = table(kind.name)
    if not native()(
        n,
        rows,
        x.size,
        a.ctypes.data,
        x.ctypes.data,
        grid.ctypes.data,
        SIGNS.ctypes.data,
        y.ctypes.data,
    ):
        raise RuntimeError("Invalid native product")
    return y


DENSE_TYPES = {"Q8_0": 34, "IQ4_XS": 136, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}


@lru_cache
def dense_native(four=False):
    lib = ct.CDLL(str(LIB))
    func = lib.dense_four if four else lib.dense_mv
    func.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 3
    func.restype = ct.c_int
    return func


class PackedMatrix:
    """Read-only view. nbytes counts additional expanded storage only."""

    nbytes = 0

    def __init__(self, tensor, pool=None):
        self.data = a = tensor.data
        self.kind = DENSE_TYPES[tensor.tensor_type.name]
        block = 32 if self.kind == 34 else 256
        if (
            a.dtype != np.uint8
            or a.ndim != 2
            or not a.flags.c_contiguous
            or sys.byteorder != "little"
            or a.shape[1] % self.kind
        ):
            raise ValueError("Invalid packed dense matrix")
        self.rows = a.shape[0]
        self.cols = a.shape[1] // self.kind * block
        if not (0 < self.rows <= 1_000_000 and 0 < self.cols <= 65536):
            raise ValueError("Invalid packed dense dimensions")
        self.pool = pool
        self.fn = dense_native()

    def __matmul__(self, x):
        if x.shape != (self.cols,):
            raise ValueError("Dense vector shape mismatch")
        return self._apply(x, 1)

    def batch(self, x):
        if x.ndim != 2 or x.shape[1] != self.cols or not 1 <= len(x) <= 4:
            raise ValueError("Expected one to four dense vectors")
        if len(x) == 1:
            return (self @ x[0])[None, :]
        block = x if len(x) == 4 else np.pad(x, ((0, 4 - len(x)), (0, 0)))
        return self._apply(block, 4).reshape(self.rows, 4).T[: len(x)].copy()

    def _apply(self, x, count):
        x = np.require(x, dtype=np.float32, requirements=["C", "A"])
        out = np.empty(self.rows * count, dtype=np.float32)
        fn = self.fn if count == 1 else dense_native(True)

        def run(start):
            if not fn(
                self.kind,
                min(chunk, self.rows - start),
                self.cols,
                self.data.ctypes.data + start * self.data.strides[0],
                x.ctypes.data,
                out.ctypes.data + start * out.itemsize * count,
            ):
                raise RuntimeError("Invalid dense product")

        chunk = self.rows
        if self.pool and self.data.nbytes >= 4 * 1024 * 1024:
            chunk = max(1, self.rows // 4)
            list(self.pool.map(run, range(0, self.rows, chunk)))
        else:
            run(0)
        return out


@lru_cache
def delta_native():
    func = ct.CDLL(str(LIB)).delta128
    func.argtypes = [ct.c_int] + [ct.c_void_p] * 7
    func.restype = None
    return func


def recurrent_product(state, q, k, v, decay, beta):
    heads = len(state)
    if (
        state.shape != (heads, 128, 128)
        or not 1 <= heads <= 256
        or state.dtype != np.float32
        or not state.flags.carray
        or any(t.shape != (heads, 128) for t in (q, k, v))
        or any(t.shape != (heads,) for t in (decay, beta))
    ):
        raise ValueError("Invalid recurrent state or vectors")
    inputs = [
        np.require(t, dtype=np.float32, requirements=["A", "C"])
        for t in (q, k, v, decay, beta)
    ]
    if any(np.may_share_memory(state, t) for t in inputs):
        raise ValueError("Recurrent state must not overlap inputs")
    out = np.empty((heads, 128), dtype=np.float32)
    delta_native()(
        heads, state.ctypes.data, *(t.ctypes.data for t in inputs), out.ctypes.data
    )
    return out


def project(weight, rows):
    """Apply a matrix to prompt rows without changing per-token reduction order."""
    if isinstance(weight, PackedMatrix):
        return weight.batch(rows)
    return np.stack([weight @ row for row in rows])
