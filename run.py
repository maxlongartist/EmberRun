import argparse
import os
import statistics
import subprocess
import time
from pathlib import Path

from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
tok = (
    Tokenizer.from_file(str(root / "weights/tokenizer.json"))
    if (root / "weights/tokenizer.json").is_file()
    else None
)
exe = root / ("ember.exe" if os.name == "nt" else "ember")


gpu_exe = root / ("ember-gpu.exe" if os.name == "nt" else "ember-gpu")


def encode(prompt):
    return tok.encode(
        f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    ).ids


def resolve_model(source, quant):
    if source is None:
        return root / f"weights/model.{quant}"
    import hashlib

    from pack import pack

    source = Path(source)
    if source.is_dir():
        source = source / "model.safetensors"
    paths = [source]
    if source.suffix.lower() == ".safetensors":
        paths.append(source.parent / "config.json")
    elif source.suffix.lower() != ".gguf":
        raise ValueError(
            "Expected GGUF or a single Safetensors checkpoint with config.json"
        )
    key = hashlib.sha256(b"ember-import-v1")
    for path in paths:
        with path.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                key.update(chunk)
    target = root / "weights" / "cache" / f"{key.hexdigest()}.{quant}"
    if not target.is_file():
        pack(source, target, quant)
    return target


def generate(
    ids, budget, count, quant="q8", model=None, threads=1, gpu=False, batch=16, draft=0
):
    if quant not in ("q4", "q8") or count < 1 or not ids or len(ids) + count - 1 > 8192:
        raise ValueError("invalid quant or context")
    if not 1 <= batch <= 16 or not 0 <= draft <= 4:
        raise ValueError("batch must be 1–16 and draft 0–4")
    if not 1 <= threads <= 8:
        raise ValueError("threads must be 1 to 8")
    if gpu and (quant != "q8" or budget < 28):
        raise ValueError("GPU projection requires Q8 and at least 28 MiB resident")
    start = time.perf_counter()
    cmd = [
        str(gpu_exe if gpu else exe),
        str(model or resolve_model(None, quant)),
        str(budget),
        str(count),
        "--stdin",
        str(len(ids)),
    ]
    with subprocess.Popen(
        cmd,
        env={
            **os.environ,
            "EMBER_THREADS": str(threads),
            "EMBER_BATCH": str(batch),
            "EMBER_DRAFT": str(draft),
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        proc.stdin.writelines(f"{token}\n" for token in ids)
        proc.stdin.close()
        result = []
        stamps = []
        for token in proc.stdout:
            stamps.append(time.perf_counter())
            result.append(int(token))
        if proc.wait() or not result:
            raise RuntimeError("decoder failed")
    return (
        result,
        stamps[0] - start,
        (len(result) - 1) / (stamps[-1] - stamps[0]) if len(result) > 1 else 0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", default="What is the capital of France?")
    p.add_argument("--resident", type=int, default=32)
    p.add_argument(
        "--threads",
        type=int,
        default=1,
        choices=range(1, 9),
        help="Total CPU threads, applied only when all weights are resident",
    )
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--quant", choices=["q8", "q4"], default="q8")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--model", type=Path, help="GGUF file or MLX/HF directory")
    p.add_argument(
        "--gpu-head", action="store_true", help="Experimental Q8 GPU projection"
    )
    p.add_argument(
        "--batch",
        type=int,
        choices=range(1, 17),
        default=16,
        help="Prompt tokens per weight pass",
    )
    p.add_argument(
        "--draft",
        type=int,
        choices=range(5),
        default=0,
        help="Prompt lookup candidates per verification step",
    )
    a = p.parse_args()
    if a.gpu_head and (a.quant != "q8" or a.resident < 28 or not gpu_exe.is_file()):
        p.error("Build ember-gpu and use Q8 with at least 28 MiB resident")
    model = resolve_model(a.model, a.quant)
    ids = encode(a.prompt)
    baseline = None
    for budget in (
        ([32, 130] if a.gpu_head else [0, 32, 130]) if a.bench else [a.resident]
    ):
        runs = [
            generate(
                ids,
                budget,
                a.tokens,
                a.quant,
                model,
                a.threads,
                a.gpu_head,
                a.batch,
                a.draft,
            )
            for _ in range(3 if a.bench else 1)
        ]
        if baseline is None:
            baseline = runs[0][0]
            print(tok.decode(baseline))
        if any(r[0] != baseline for r in runs):
            raise RuntimeError("token mismatch")
        print(
            f"{budget} MiB, {len(ids)} in, {len(baseline)} out, "
            f"TTFT {statistics.median(r[1] for r in runs):.3f}s, "
            f"decode {statistics.median(r[2] for r in runs):.2f} tok/s"
        )
