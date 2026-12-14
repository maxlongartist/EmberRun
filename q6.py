"""Optional CUDA prefix of the SC117 vocabulary projection."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from packed import PackedMatrix


class SplitHead:
    nbytes = 0

    def __init__(self, tensor, mib, pool):
        a = tensor.data
        if (
            tensor.tensor_type.name != "Q6_K"
            or a.dtype != np.uint8
            or not a.flags.c_contiguous
            or a.ndim != 2
            or a.shape[1] != 1680
            or not 0 < a.shape[0] <= 248320
            or type(mib) != int
            or not 1 <= mib <= 398
        ):
            raise ValueError("Expected SC117 Q6_K output and 1–398 MiB")
        self.rows = min(len(a), (mib << 20) // 1680)
        self.cpu = None
        if self.rows < len(a):
            self.cpu = PackedMatrix(
                SimpleNamespace(data=a[self.rows :], tensor_type=tensor.tensor_type),
                pool,
            )
        self.lib = lib = ct.CDLL(str(Path(__file__).with_name("ember_q6.dll")))
        lib.q6_open.argtypes = [ct.c_void_p, ct.c_int]
        lib.q6_open.restype = ct.c_void_p
        lib.q6_run.argtypes = [ct.c_void_p] * 3
        lib.q6_run.restype = ct.c_int
        lib.q6_close.argtypes = [ct.c_void_p]
        lib.q6_close.restype = None
        self.worker = ThreadPoolExecutor(1)
        self.handle = lib.q6_open(a.ctypes.data, self.rows)
        if not self.handle:
            self.worker.shutdown()
            raise RuntimeError(
                "CUDA Q6 allocation failed. Reduce --gpu-mib or run on CPU."
            )

    def close(self):
        self.worker.shutdown()
        if self.handle:
            self.lib.q6_close(self.handle)
            self.handle = None

    def __matmul__(self, x):
        if x.shape != (2048,) or not self.handle:
            raise ValueError("Expected an open projection and a 2048-element vector")
        x = np.require(x, dtype=np.float32, requirements=["C", "A"])
        y = np.empty(self.rows, dtype=np.float32)

        def project():
            if not self.lib.q6_run(self.handle, x.ctypes.data, y.ctypes.data):
                raise RuntimeError("CUDA projection failed")

        if self.cpu is None:
            project()
            return y
        future = self.worker.submit(project)
        try:
            tail = self.cpu @ x
        finally:
            future.result()
        return np.concatenate((y, tail))
