"""Import trusted SmolLM2-135M checkpoints in bounded row chunks."""

import json
import math
from pathlib import Path

import numpy as np


def layout():
    yield "embed_tokens", "token_embd", (49152, 576)
    for i in range(30):
        p, b = f"layers.{i}.", f"blk.{i}."
        yield p + "input_layernorm", b + "attn_norm", (576,)
        for k, d in zip("qkvo", [576, 192, 192, 576]):
            yield (
                p + "self_attn." + k + "_proj",
                b + "attn_" + ("output" if k == "o" else k),
                (d, 576),
            )
        yield p + "post_attention_layernorm", b + "ffn_norm", (576,)
        for k in ("gate", "up", "down"):
            yield (
                p + "mlp." + k + "_proj",
                b + "ffn_" + k,
                (576, 1536) if k == "down" else (1536, 576),
            )
    yield "norm", "output_norm", (576,)


def validate(config, expected):
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported SmolLM2 configuration at {key}")


def gguf_rows(path):
    import gguf

    reader = gguf.GGUFReader(path)
    expected = {
        "general.architecture": "llama",
        "llama.block_count": 30,
        "llama.embedding_length": 576,
        "llama.attention.head_count": 9,
        "llama.attention.head_count_kv": 3,
        "llama.rope.freq_base": 100000,
        "llama.feed_forward_length": 1536,
    }
    validate({k: reader.fields[k].contents() for k in expected}, expected)
    tensors = {t.name: t for t in reader.tensors}
    if "output.weight" in tensors:
        raise ValueError("Expected tied output weights")
    for _, name, shape in layout():
        t = tensors[name + ".weight"]
        if tuple(t.shape[::-1]) != shape:
            raise ValueError(name)
        for i in range(0, shape[0], 512):
            x = gguf.dequantize(t.data[i : i + 512], t.tensor_type).astype("<f4")
            # llama.cpp interleaves the two rotary halves within each head.
            if name.endswith(("attn_q", "attn_k")):
                x = x.reshape(-1, 32, 2, 576).transpose(0, 2, 1, 3).reshape(-1, 576)
            yield x


def unpack(words, scales, biases, bits, group):
    if bits not in (4, 8) or group not in (32, 64, 128):
        raise ValueError("Expected affine 4/8 bit groups")
    shifts = np.arange(0, 32, bits, dtype="u4")
    codes = (words[..., None] >> shifts) & ((1 << bits) - 1)
    codes = codes.reshape(*scales.shape, group).astype("<f4")
    return (codes * scales[..., None] + biases[..., None]).reshape(len(words), -1)


def safe_rows(path):
    src = path / "model.safetensors" if path.is_dir() else path
    config = json.loads((src.parent / "config.json").read_text())
    validate(
        config,
        dict(
            model_type="llama",
            hidden_size=576,
            num_hidden_layers=30,
            num_attention_heads=9,
            num_key_value_heads=3,
            rope_theta=100000,
            tie_word_embeddings=True,
            vocab_size=49152,
            intermediate_size=1536,
        ),
    )
    if config.get("rope_scaling") or config.get("rope_interleaved"):
        raise ValueError("Unsupported RoPE")
    quant = config.get("quantization") or config.get("quantization_config") or {}
    if quant.get("mode", "affine") != "affine":
        raise ValueError("Only MLX affine quantization is supported")
    with src.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 16 * 1024**2:
            raise ValueError("Invalid header")
        meta = json.loads(f.read(size))

    def array(key, shape):
        info = meta[key]
        dtype = {"BF16": "<u2", "U32": "<u4", "F16": "<f2", "F32": "<f4"}[info["dtype"]]
        a, b = info["data_offsets"]
        if (
            tuple(info["shape"]) != shape
            or a < 0
            or b - a != math.prod(shape) * np.dtype(dtype).itemsize
            or b + 8 + size > src.stat().st_size
        ):
            raise ValueError(key)
        return np.memmap(src, dtype, "r", offset=8 + size + a, shape=shape)

    def fp(x):
        if x.dtype == np.uint16:
            return (x.astype("<u4") << 16).view("<f4")
        return x.astype("<f4")

    for name, _, shape in layout():
        key = "model." + name
        packed = meta[key + ".weight"]["dtype"] == "U32"
        if packed:
            bits, group = quant["bits"], quant["group_size"]
            if (
                bits not in (4, 8)
                or group not in (32, 64, 128)
                or len(shape) != 2
                or shape[1] % group
            ):
                raise ValueError("Invalid MLX layout")
            aux = (shape[0], shape[1] // group)
            scales = array(key + ".scales", aux)
            biases = array(key + ".biases", aux)
            w = array(key + ".weight", (shape[0], shape[1] * bits // 32))
        else:
            w = array(key + ".weight", shape)
        for i in range(0, shape[0], 512):
            s = slice(i, i + 512)
            yield (
                unpack(w[s], fp(scales[s]), fp(biases[s]), bits, group)
                if packed
                else fp(w[s])
            )


def rows(source):
    path = Path(source)
    yield from (gguf_rows(path) if path.suffix.lower() == ".gguf" else safe_rows(path))
