"""Experimental short-context decoder for Qwen4 35B-A3B GGUF."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
import gguf
import numpy as np
from tokenizers import Tokenizer

from dense_gpu import Mixer, group
from moe import Experts, sigmoid
from packed import DENSE_TYPES, PackedMatrix, conv_window, delta_window, project

MAX_POSITIONS = 2048


def rms(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def ple_ids(ids, mult, offsets, sizes, eos):
    prev = [ids[-1]]
    for token in reversed(ids[:-1][-2:]):
        if token == eos:
            break
        prev.append(token)
    prev.extend([eos] * (3 - len(prev)))
    key = prev[0] * mult[0]
    rows = []
    for level in (1, 2):
        key ^= prev[level] * mult[level]
        for h in range(8 * (level - 1), 8 * level):
            rows.append(offsets[h] + key % sizes[h])
    return rows


def rotary(x, pos):
    theta = pos * 10000000.0 ** (-np.arange(32, dtype="f4") / 32)
    s, c = np.sin(theta), np.cos(theta)
    a, b = x[:, :32].copy(), x[:, 32:64].copy()
    x[:, :32] = a * c - b * s
    x[:, 32:64] = a * s + b * c
    return x


def delta_step(state, q, k, v, decay, beta):
    state *= decay[:, None, None]
    error = (v - np.einsum("hij,hi->hj", state, k)) * beta[:, None]
    state += k[:, :, None] * error[:, None, :]
    return np.einsum("hij,hi->hj", state, q) * np.float32(128**-0.5)


def append_kv(layers, layer, pos, key, value):
    if not 0 <= pos < MAX_POSITIONS:
        raise ValueError("Position outside dense attention range")
    cache = layers.get(layer)
    if cache is None or pos >= cache.shape[2]:
        capacity = min(MAX_POSITIONS, max(32, 1 << pos.bit_length()))
        grown = np.empty((2, 2, capacity, 256), dtype=np.float32)
        if cache is not None:
            grown[:, :, :pos] = cache
        layers[layer] = cache = grown
    cache[0, :, pos] = key
    cache[1, :, pos] = value
    return cache[:, :, : pos + 1]


def expose_projections(tensors, layers, start=0):
    """Make row views for merged qwen4exp projections without repacking files."""
    for i in range(start, layers):
        prefix = f"blk.{i}."
        for left, right, n, m in (
            ("attn_qkv", "gate", 8192, 4096),
            ("ssm_beta", "alpha", 32, 32),
            ("hc_attn_down", "inject", 256, 4),
            ("hc_ffn_down", "inject", 256, 4),
        ):
            merged = prefix + left + "_" + right + ".weight"
            if merged not in tensors:
                continue
            t = tensors[merged]
            if t.data.ndim != 2 or len(t.data) != n + m:
                raise ValueError(f"Unexpected row count for {merged}")
            for suffix, rows in [
                (left, t.data[:n]),
                (left.rsplit("_", 1)[0] + "_" + right, t.data[n:]),
            ]:
                key = prefix + suffix + ".weight"
                if key in tensors:
                    raise ValueError(f"Ambiguous tensor {key}")
                tensors[key] = SimpleNamespace(
                    data=rows, tensor_type=t.tensor_type, shape=(t.shape[0], len(rows))
                )


class Decoder:
    def __init__(self, trunk, table, mib=128, compact=True):
        self.compact = compact
        self.store = None
        self.pool = None
        self.reader = gguf.GGUFReader(trunk)
        self.moe = Experts(self.reader, mib, compact)
        self.t = self.moe.t

        def meta(k):
            return self.reader.fields["qwen4exp." + k].contents()

        for name, value in [
            ("embedding_length", 2048),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("attention.head_count", 16),
            ("full_attention_interval", 4),
            ("hyper_connection.count", 4),
            ("attention.indexer.top_k", MAX_POSITIONS),
        ]:
            if meta(name) != value:
                raise ValueError(name)
        if self.moe.layers != 40:
            raise ValueError("Expected 40 trunk layers")
        expose_projections(self.t, self.moe.layers)
        self.side = gguf.GGUFReader(table)
        self.table = next(
            t for t in self.side.tensors if t.name == "per_layer_token_embd.weight"
        )
        self.keys = [
            meta("ple." + s)
            for s in [
                "layer_multipliers",
                "head_offsets",
                "head_vocab_sizes",
                "eos_token_id",
            ]
        ]
        self.dense = {}
        self.mixers = {}
        self.device_attention = {}
        self.device_recurrent = {}
        self.mtp_width = 0
        self.reset()

    def reset(self):
        for mixer in getattr(self, "device_attention", {}).values():
            mixer.valid = 0
        for mixer in getattr(self, "device_recurrent", {}).values():
            mixer.current = mixer.valid = 0
        self.history = []
        self.last_streams = None
        self.checkpoints = []
        self.spare = []
        self.ple = np.zeros((10, 8192), "f4")
        self.conv = {}
        self.state = {}
        self.kv = {}

    def snapshot(self):
        # Omit unused KV slots. Speculative snapshots live only within a step.
        size = len(self.history)
        keys = {i: a[:, :, :size].copy() for i, a in self.kv.items()}
        for i, mixer in getattr(self, "device_attention", {}).items():
            keys[i] = mixer.snapshot(size)
        conv, state = deepcopy(self.conv), deepcopy(self.state)
        if size:
            for i, mixer in getattr(self, "device_recurrent", {}).items():
                conv[i], state[i] = mixer.save_state()
        return (
            self.history.copy(),
            self.ple.copy(),
            conv,
            state,
            keys,
        )

    def restore(self, prefix):
        self.history, self.ple, self.conv, self.state, self.kv = deepcopy(prefix)
        for i, mixer in getattr(self, "device_attention", {}).items():
            if self.history:
                mixer.restore(self.kv.pop(i))
            else:
                mixer.valid = 0

        for i, mixer in getattr(self, "device_recurrent", {}).items():
            if self.history:
                mixer.load_state(self.conv.pop(i), self.state.pop(i), len(self.history))
            else:
                mixer.current = mixer.valid = 0

    def weight(self, name):
        if name not in self.dense:
            t = self.t[name]
            if (
                self.store
                and name.endswith((".attn_k.weight", ".attn_v.weight"))
                and t.tensor_type.name == "BF16"
            ):
                matrix = self.store.place_bf16(t.data)
                if matrix is not None:
                    self.dense[name] = matrix
                    return matrix
            if (
                self.compact
                and t.data.ndim == 2
                and t.tensor_type.name in DENSE_TYPES
                and t.data.nbytes >= 65536
            ):
                a = PackedMatrix(t, self.pool)
                if self.store is not None:
                    a = self.store.place(a)
            elif t.data.ndim == 2 and len(t.data) > 4096:
                a = np.empty(tuple(map(int, t.shape[::-1])), dtype="f4")
                for i in range(0, len(a), 2048):
                    a[i : i + 2048] = gguf.dequantize(
                        t.data[i : i + 2048], t.tensor_type
                    )
            else:
                a = gguf.dequantize(t.data, t.tensor_type).astype("f4", copy=False)
            self.dense[name] = a
        return self.dense[name]

    def mix(self, h, p):
        w = lambda k: self.weight(p + k + ".weight")
        z = rms(h) * w("norm").reshape(4, -1)
        flat = z.reshape(len(h), -1)
        down, up = w("down"), w("up")
        fused = group((down, up), flat, 1) if self.store else None
        if fused is None:
            low = project(down, flat) / 4
            logits = project(up, low * sigmoid(low))
        else:
            logits = fused[0]
        mask = sigmoid(logits).reshape(z.shape)
        x = (mask * z).mean(axis=1)
        if p in ("output_hc_", "blk.40.nextn.hc_head_"):
            return x, None
        return x, 2 * sigmoid(project(w("inject"), flat) / 4)[:, :, None]

    def lookup(self, h, pos):
        rows = ple_ids(self.history[max(0, pos - 2) : pos + 1], *self.keys)
        vec = gguf.dequantize(self.table.data[rows], self.table.tensor_type).ravel()
        w = lambda k: self.weight("blk.1.ple_" + k + ".weight")
        key = rms((w("key") @ vec).reshape(4, -1)) * w("norm_key").reshape(4, -1)
        query = rms(h) * w("norm_query").reshape(4, -1)
        s = (key * query).sum(axis=1) * np.float32(2048**-0.5)
        gated = sigmoid(np.sign(s) * np.sqrt(np.maximum(abs(s), 1e-6)))[:, None] * (
            w("value") @ vec
        )
        self.ple[:-1] = self.ple[1:]
        self.ple[-1] = rms(gated).ravel() * w("norm_conv")
        conv = (self.ple[::3].T * w("conv1d")).sum(axis=1)
        return h + gated + (conv * sigmoid(conv)).reshape(4, -1)

    def layer_mix(self, h, i, attention):
        key = (i, attention)
        prefix = f"blk.{i}."
        p = prefix + ("hc_attn_" if attention else "hc_ffn_")
        if self.store:
            if key not in self.mixers:
                names = ()
                if attention:
                    names = ("q", "k", "v") if i % 4 == 3 else ("qkv", "gate")
                self.mixers[key] = Mixer.place(
                    self.store,
                    *(
                        self.weight(p + name + ".weight")
                        for name in ("norm", "down", "up", "inject")
                    ),
                    following=tuple(
                        self.weight(prefix + "attn_" + name + ".weight")
                        for name in names
                    ),
                    attention=tuple(
                        self.weight(prefix + "attn_" + name + ".weight")
                        for name in ("output", "q_norm", "k_norm")
                    )
                    if len(names) == 3
                    else None,
                )
                if self.mixers[key] and self.mixers[key].cache is not None:
                    self.device_attention[i] = self.mixers[key]
                mixer = self.mixers[key]
                if (
                    mixer
                    and len(names) == 2
                    and mixer.enable_recurrent(
                        *(
                            self.weight(prefix + "ssm_" + name)
                            for name in (
                                "out.weight",
                                "conv1d.weight",
                                "beta.weight",
                                "alpha.weight",
                                "dt.bias",
                                "a",
                                "norm.weight",
                            )
                        ),
                        self.mtp_width,
                    )
                ):
                    self.device_recurrent[i] = mixer
            if self.mixers[key]:
                return self.mixers[key](
                    h, len(self.history) - len(h), len(self.checkpoints)
                )
        return (*self.mix(h, p), None)

    def recurrent(self, x, i, projected=None):
        w = lambda k: self.weight(f"blk.{i}." + k)
        if i not in self.conv:
            self.conv[i] = np.zeros((4, 8192), "f4")
            self.state[i] = np.zeros((32, 128, 128), "f4")
        conv = self.conv[i]
        results = []
        pair = w("attn_qkv.weight"), w("attn_gate.weight")
        both = projected or (group(pair, x) if self.store else None)
        vectors = both[0] if both else project(pair[0], x)
        if self.compact:
            for checkpoint in self.checkpoints:
                if i not in checkpoint["state"]:
                    checkpoint["conv"][i] = np.empty_like(conv)
                    checkpoint["state"][i] = np.empty_like(self.state[i])
            a = conv_window(
                conv,
                vectors,
                w("ssm_conv1d.weight"),
                [c["conv"][i] for c in self.checkpoints],
            )
            qkv = (a * sigmoid(a)).reshape(len(x), 64, 128)
            qk = qkv[:, :32]
            qk /= np.sqrt((qk * qk).sum(axis=-1, keepdims=True) + 1e-6)
            # Keep the original per-row BLAS reduction order.
            bw, aw = w("ssm_beta.weight"), w("ssm_alpha.weight")
            beta = sigmoid(np.array([bw @ row for row in x]))
            alpha = np.array([aw @ row for row in x]) + w("ssm_dt.bias")
            decay = np.exp(w("ssm_a") * np.logaddexp(0, alpha))
            y = delta_window(
                self.state[i],
                qkv,
                decay,
                beta,
                [c["state"][i] for c in self.checkpoints],
            )
            values = (rms(y) * w("ssm_norm.weight")).reshape(len(x), -1)
            gate = sigmoid(both[1] if both else project(pair[1], x))
            return project(w("ssm_out.weight"), values * gate)
        for row, qkv in zip(x, vectors, strict=True):
            conv[:-1] = conv[1:]
            conv[-1] = qkv
            a = (conv.T * w("ssm_conv1d.weight")).sum(axis=1)
            qk, v = np.split((a * sigmoid(a)).reshape(64, 128), [32])
            qk /= np.sqrt((qk * qk).sum(axis=1, keepdims=True) + 1e-6)
            q, k = np.split(qk, 2)
            beta = sigmoid(w("ssm_beta.weight") @ row)
            alpha = w("ssm_alpha.weight") @ row + w("ssm_dt.bias")
            decay = np.exp(w("ssm_a") * np.logaddexp(0, alpha))
            y = delta_step(
                self.state[i], np.tile(q, (2, 1)), np.tile(k, (2, 1)), v, decay, beta
            )
            results.append((rms(y) * w("ssm_norm.weight")).ravel())
        gate = sigmoid(both[1] if both else project(pair[1], x))
        return project(w("ssm_out.weight"), np.stack(results) * gate)

    def attention(self, x, i, start=None, projected=None):
        w = lambda k: self.weight(f"blk.{i}.attn_{k}.weight")
        weights = w("q"), w("k"), w("v")
        grouped = projected or (group(weights, x) if self.store else None)
        queries, keys, values = grouped or [project(t, x) for t in weights]
        results = []
        for pos, (query, key, value) in enumerate(
            zip(queries, keys, values, strict=True),
            len(self.history) - len(x) if start is None else start,
        ):
            q, g = np.split(query.reshape(16, 512), 2, axis=1)
            q = rotary(rms(q) * w("q_norm"), pos)
            k = rotary(rms(key.reshape(2, 256)) * w("k_norm"), pos)
            past_k, past_v = append_kv(self.kv, i, pos, k, value.reshape(2, 256))
            logits = q.reshape(2, 8, 256) @ past_k.transpose(0, 2, 1) / 16
            prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
            prob /= prob.sum(axis=-1, keepdims=True)
            results.append(((prob @ past_v).reshape(16, 256) * sigmoid(g)).ravel())
        return project(w("output"), np.stack(results))

    def remember_lookup(self, row, pos, index):
        result = self.lookup(row, pos)
        if index < len(self.checkpoints):
            self.checkpoints[index]["ple"] = self.ple.copy()
        return result

    def prepare_verification(self, width):
        while len(self.spare) < width:
            self.spare.append({"conv": {}, "state": {}})
        self.checkpoints = self.spare[:width]

    def commit(self, keep):
        # The next attention writes at the new history length, so stale KV
        # rows past the commit point are never visible to a future query.
        if not 1 <= keep <= len(self.checkpoints) + 1:
            raise ValueError("Invalid verification prefix")
        if self.checkpoints:
            for mixer in getattr(self, "device_recurrent", {}).values():
                mixer.commit(keep)
        if keep <= len(self.checkpoints):
            saved = self.checkpoints[keep - 1]
            self.conv, saved["conv"] = saved["conv"], self.conv
            self.state, saved["state"] = saved["state"], self.state
            self.ple = saved.pop("ple")
            del self.history[-(len(self.checkpoints) + 1 - keep) :]
            self.last_streams = self.last_streams[:keep]
        self.checkpoints = []

    def step(self, token, pool, predict=True):
        return self.chunk([token], pool, predict)

    def chunk(self, ids, pool, predict=True, *, verify=False):
        start = len(self.history)
        if (
            not 1 <= len(ids) <= 4
            or start + len(ids) > MAX_POSITIONS
            or any(not 0 <= t < 248320 for t in ids)
        ):
            raise ValueError("Unsupported context or token")
        self.pool = pool
        self.history.extend(ids)
        t = self.t["token_embd.weight"]
        embed = gguf.dequantize(t.data[ids], t.tensor_type)
        h = np.repeat(embed[:, None, :], 4, axis=1)
        for i in range(self.moe.layers):
            if i == 1:
                h = np.stack(
                    [self.remember_lookup(row, start + j, j) for j, row in enumerate(h)]
                )
            # Placement is lazy. After the first chunk an eligible layer can
            # keep the attention residual on device through the FFN mixer.
            selection = None
            ffn = self.mixers.get((i, False))
            if ffn and (i in self.device_attention or i in self.device_recurrent):
                if ffn.router is None and self.moe.k == 8:
                    ffn.place_router(self.moe.t[f"blk.{i}.ffn_gate_inp.weight"].data)
                x, inject, h, selection = self.mixers[i, True](
                    h, start, len(self.checkpoints), ffn=ffn
                )
            else:
                x, inject, projected = self.layer_mix(h, i, True)
                if i in self.device_attention or i in self.device_recurrent:
                    y = projected[0]
                elif i % 4 == 3:
                    y = self.attention(x, i, projected=projected)
                else:
                    y = self.recurrent(x, i, projected)
                h += inject * y[:, None, :]
                x, inject, _ = self.layer_mix(h, i, False)
            y, _ = self.moe.forward_batch(i, x, pool, selection=selection)
            h += inject * y[:, None, :]
            if not np.isfinite(h).all():
                raise FloatingPointError(i)
        self.last_streams = h
        if predict:
            z, _ = self.mix(h if verify else h[-1:], "output_hc_")
            head = self.weight("output.weight")
            if not verify:
                logits = head @ z[0]
                if not np.isfinite(logits).all():
                    raise FloatingPointError("logits")
                return int(logits.argmax())
            logits = project(head, z)
            if not np.isfinite(logits).all():
                raise FloatingPointError("logits")
            return logits.argmax(axis=1).tolist()


def tokenizer(path):
    from tokenizers import decoders, models, pre_tokenizers

    path = Path(path)
    if path.is_file():
        path = path.parent
    tok = Tokenizer(
        models.BPE.from_file(str(path / "vocab.json"), str(path / "merges.txt"))
    )
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    if tok.get_vocab_size() != 248320 or tok.token_to_id("ĠParis") != 11751:
        raise ValueError("Expected the SC117 byte-level BPE vocabulary")
    return tok


def lookup_draft(history, limit):
    """Copy the most recent continuation of the longest matching suffix."""
    if limit <= 0:
        return []
    for size in range(min(12, len(history) - 1), 2, -1):
        suffix = history[-size:]
        for end in range(len(history) - 1, size - 1, -1):
            if history[end - size : end] == suffix:
                period = history[end:]
                return (period * ((limit + len(period) - 1) // len(period)))[:limit]
    return []


class Runtime:
    max_tokens = MAX_POSITIONS + 1

    def __init__(
        self,
        trunk,
        table,
        vocab,
        threads=4,
        mib=0,
        compact=True,
        gpu_mib=0,
        batch=4,
        gpu_experts=False,
        gpu_cache=0,
        gpu_dense=0,
        draft=0,
        mtp=0,
    ):
        from packed import dense_native, native, window_native

        try:
            native()
            if compact:
                dense_native()
                dense_native(True)
                window_native()
        except (AttributeError, OSError) as exc:
            raise RuntimeError("Rebuild iq.c as described in QWEN.md") from exc
        if batch not in (1, 2, 3, 4):
            raise ValueError("Expected 1–4 prompt tokens")
        self.batch = batch
        if draft not in (0, 1, 2, 3):
            raise ValueError("Expected 0–3 draft tokens")
        if mtp not in (0, 1, 2, 3) or (mtp and (draft or not compact)):
            raise ValueError("Use MTP width 1–3 in packed mode without lookup")
        self.draft = mtp or draft
        self.tok = tokenizer(vocab)
        self.model = Decoder(trunk, table, mib, compact)
        self.model.mtp_width = mtp
        if mtp:
            from mtp import Predictor

            self.predictor = Predictor(self.model)
            expose_projections(self.model.t, 41, start=40)
        self.model_id = (
            "qwen4-merged-iq3"
            if "blk.0.attn_qkv_gate.weight" in self.model.t
            else "qwen4-sc117-iq3"
        )
        self.pool = ThreadPoolExecutor(threads)
        self.stops = {248044, 248046}
        self.prefix_state = None
        self.head = None
        if gpu_mib:
            from q6 import SplitHead

            if not compact:
                raise ValueError("GPU projection requires packed mode")
            self.head = SplitHead(self.model.t["output.weight"], gpu_mib, self.pool)
            self.model.dense["output.weight"] = self.head

        if gpu_experts or gpu_cache:
            from routed import RoutedGPU

            try:
                self.model.moe.gpu = RoutedGPU(gpu_cache, self.model.moe)
            except (OSError, RuntimeError, AttributeError):
                self.close()
                raise

        if gpu_dense:
            from dense_gpu import DenseStore

            try:
                if not compact:
                    raise ValueError("Dense CUDA requires packed mode")
                self.model.store = DenseStore(gpu_dense)
                self.model.moe.store = self.model.store
                # Prioritize the projection used at every decode step.
                self.model.weight("output.weight")
            except (OSError, ValueError, RuntimeError, AttributeError):
                self.close()
                raise

    def close(self):
        self.pool.shutdown()
        if self.model.store is not None:
            self.model.store.close()
        if self.model.moe.gpu is not None:
            self.model.moe.gpu.close()
        if self.head is not None:
            self.head.close()

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def chat_prefix(self):
        return [
            248045,
            8678,
            198,
            *self.encode("Reasoning effort is set to off."),
            248046,
            198,
            248045,
            846,
            198,
        ]

    def message_ids(self, text):
        """One Qwen4 user turn with thinking disabled. Encode prose separately."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected one nonempty message")
        return [
            *self.chat_prefix(),
            *self.encode(text),
            248046,
            198,
            248045,
            74455,
            198,
            248068,
            248069,
        ]

    batch = 1
    draft = 0
    predictor = None

    def advance(self, last, remaining):
        model = self.model
        if self.predictor and remaining > 1:
            draft = self.predictor.propose(
                last, min(self.draft, remaining - 1), self.stops
            )
            self.proposed += len(draft)
            model.prepare_verification(len(draft))
            predictions = model.chunk([last, *draft], self.pool, verify=True)
            keep = 1
            for proposal, actual in zip(draft, predictions):
                if proposal == actual:
                    self.accepted += 1
                if proposal != actual or actual in self.stops:
                    break
                keep += 1
            model.commit(keep)
            return predictions[:keep]
        draft = (
            lookup_draft(model.history + [last], min(self.draft, remaining - 1))
            if self.draft
            else []
        )
        if not draft:
            return [model.step(last, self.pool)]
        self.proposed += len(draft)
        saved = model.snapshot()
        block = [last, *draft]
        predictions = model.chunk(block, self.pool, verify=True)
        for i, proposal in enumerate(draft):
            actual = predictions[i]
            if actual == proposal:
                self.accepted += 1
            if actual in self.stops:
                # Request ends immediately and generate() clears all state.
                return predictions[: i + 1]
            if actual != proposal:
                model.restore(saved)
                # Consume only the seed token and verified inputs. The correction
                # becomes the seed of the next step.
                self.prefill(block[: i + 1], False)
                return predictions[: i + 1]
        return predictions

    def prefill(self, ids, predict, on_progress=None):
        for start in range(0, len(ids), self.batch):
            part = ids[start : start + self.batch]
            last = predict and start + len(part) == len(ids)
            if len(part) == 1:
                token = self.model.step(part[0], self.pool, last)
            else:
                token = self.model.chunk(part, self.pool, last)
            if self.predictor:
                following = ids[start + 1 : start + len(part) + 1]
                self.predictor.prime(
                    self.model.last_streams[: len(following)],
                    following,
                    len(self.model.history) - len(part),
                )
                if last:
                    self.model.last_streams = self.model.last_streams[-1:]
            if on_progress:
                on_progress(len(self.model.history))
        return token

    def cache_stats(self):
        gpu = self.model.moe.gpu
        return gpu.cache.stats() if gpu else None

    def generate(self, ids, n, on_tokens=None, on_progress=None):
        if not ids or n < 1 or len(ids) + n > self.max_tokens:
            raise ValueError("Input plus output exceeds the short-context limit")
        model = self.model
        self.proposed = self.accepted = 0
        start = time.perf_counter()
        try:
            prefix = self.chat_prefix() if ids[0] == 248045 else []
            if prefix and len(ids) > len(prefix) and ids[: len(prefix)] == prefix:
                if self.prefix_state is None:
                    self.prefill(prefix, False, on_progress)
                    if self.predictor:
                        self.prefix_residual = model.last_streams[-1:].copy()
                    self.prefix_state = model.snapshot()
                else:
                    model.restore(self.prefix_state)
                ids = ids[len(prefix) :]
                if self.predictor:
                    self.predictor.prime(self.prefix_residual, ids[:1], len(prefix) - 1)
            token = self.prefill(ids, True, on_progress)
            first = time.perf_counter()
            out = [token]
            if on_tokens:
                on_tokens(out)
            while len(out) < n and out[-1] not in self.stops:
                out.extend(self.advance(out[-1], n - len(out)))
                if on_tokens:
                    on_tokens(out)
            elapsed = time.perf_counter() - first
            return out, first - start, (len(out) - 1) / max(elapsed, 1e-9)
        finally:
            model.reset()

    def decode(self, ids):
        return self.tok.decode(
            [i for i in ids if i not in self.stops], skip_special_tokens=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trunk")
    p.add_argument("table")
    p.add_argument("tokenizer", type=Path)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--prompt", action="append")
    inputs.add_argument(
        "--message", action="append", help="Single user turn with thinking off"
    )
    p.add_argument("--tokens", type=int, default=4)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    p.add_argument("--cache-mib", type=int, default=0)
    p.add_argument(
        "--expanded",
        action="store_true",
        help="Use expanded dense weights and NumPy recurrence for comparison",
    )
    p.add_argument("--show-ids", action="store_true")
    p.add_argument(
        "--gpu-mib",
        type=int,
        default=0,
        help="Windows CUDA Q6 output weight budget, 0–398 MiB",
    )
    p.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    p.add_argument("--gpu-experts", action="store_true")
    p.add_argument("--mtp", type=int, choices=range(4), default=0)
    p.add_argument("--draft", type=int, choices=range(4), default=0)
    p.add_argument(
        "--gpu-cache",
        type=int,
        default=0,
        help="MiB of resident routed experts, enables CUDA experts",
    )
    p.add_argument(
        "--gpu-dense",
        type=int,
        default=0,
        help="MiB reserved for packed CUDA dense weights",
    )
    args = p.parse_args()
    if not 0 <= args.gpu_mib <= 398 or (args.gpu_mib and args.expanded):
        p.error("Use 0–398 MiB for packed mode or 0 for expanded")
    engine = Runtime(
        args.trunk,
        args.table,
        args.tokenizer,
        args.threads,
        args.cache_mib,
        not args.expanded,
        args.gpu_mib,
        args.batch,
        args.gpu_experts,
        args.gpu_cache,
        args.gpu_dense,
        args.draft,
        args.mtp,
    )
    print("Loaded", flush=True)
    try:
        for prompt in args.message or args.prompt or ["The capital of France is"]:
            ids = engine.message_ids(prompt) if args.message else engine.encode(prompt)
            out, first, rate = engine.generate(ids, args.tokens)
            if engine.model.moe.gpu:
                print("GPU expert cache", engine.model.moe.gpu.cache.stats())
            if args.draft or args.mtp:
                print("Draft accepted", engine.accepted, "proposed", engine.proposed)
            if args.show_ids:
                print("Prompt tokens", len(ids), "Generated IDs", out)
            print(
                repr(engine.decode(out)),
                len(out),
                round(first, 3),
                "s to first token",
                round(rate, 3),
                "tok/s",
                flush=True,
            )
        print(
            "Dense cache MiB",
            round(
                sum(
                    v.nbytes
                    for v in [
                        *engine.model.dense.values(),
                        *(t for mats in engine.model.moe.shared.values() for t in mats),
                    ]
                )
                / 2**20
            ),
        )
    finally:
        engine.close()
