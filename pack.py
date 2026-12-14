"""Pack SmolLM2 into EmberRun Q8 or Q4."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from formats import rows


def pack(source, target, quant):
    if quant not in ("q4", "q8"):
        raise ValueError(quant)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        with temp.open("wb") as out:
            out.write(b"EMBER004" if quant == "q4" else b"EMBER001")
            for x in rows(source):
                if not np.isfinite(x).all():
                    raise ValueError("Non-finite tensor")
                if x.ndim == 1:
                    x.tofile(out)
                elif quant == "q4":
                    blocks = x.reshape(-1, 32)
                    scales = np.maximum(
                        np.abs(blocks).max(axis=1, keepdims=True) / 7, 1e-30
                    )
                    codes = (8 + np.rint(blocks / scales)).astype("u1")
                    packed = codes[:, :16] | (codes[:, 16:] << 4)
                    np.concatenate([scales.view("u1"), packed], axis=1).tofile(out)
                else:
                    scales = np.maximum(
                        np.abs(x).max(axis=1, keepdims=True) / 127, 1e-30
                    )
                    q = np.rint(x / scales).astype("i1")
                    np.concatenate([scales.view("u1"), q.view("u1")], axis=1).tofile(
                        out
                    )

        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quant", choices=["q8", "q4"], default="q8")
    parser.add_argument("--source", type=Path, default=Path("weights"))
    a = parser.parse_args()
    pack(a.source, Path("weights") / f"model.{a.quant}", a.quant)
