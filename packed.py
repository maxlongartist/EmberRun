"""Native, one-vector IQ products using gguf-py's canonical codebooks."""

import ctypes as ct
import sys
from functools import lru_cache
from pathlib import Path

import gguf
import numpy as np

TYPES = {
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
