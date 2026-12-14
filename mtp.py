"""Qwen4 GGUF block 40. Only the target model can commit tokens."""

from types import SimpleNamespace

import gguf
import numpy as np

from dense_gpu import group
from moe import gated, route, sigmoid
from packed import PackedMatrix, project

PREFIX = "blk.40."


class Predictor:
    def __init__(self, model):
        self.model = model
        self.experts = {}
        tensors = model.t
        for name in (
            "eh_proj",
            "enorm",
            "hnorm",
            "hc_head_norm",
            "hc_head_up",
            "hc_head_down",
        ):
            if PREFIX + "nextn." + name + ".weight" not in tensors:
                raise ValueError("MTP requires an embedded Qwen4 prediction layer")
        self.packed = model.moe.mats(40, "exps")
        for t, shape in zip(
            self.packed,
            ((256, 512, 1152), (256, 512, 1152), (256, 2048, 288)),
            strict=True,
        ):
            if t.tensor_type.name != "Q4_K" or t.data.shape != shape:
                raise ValueError("Expected Q4_K prediction experts")

    def weight(self, name):
        return self.model.weight(PREFIX + name + ".weight")

    def inputs(self, residuals, ids):
        from qwen import rms

        token = self.model.t["token_embd.weight"]
        e = rms(gguf.dequantize(token.data[ids], token.tensor_type)) * self.weight(
            "nextn.enorm"
        )
        h = rms(residuals) * self.weight("nextn.hnorm").reshape(4, -1)
        pairs = np.concatenate((np.broadcast_to(e[:, None, :], h.shape), h), axis=2)
        fc = self.weight("nextn.eh_proj")
        return np.stack([project(fc, row) for row in pairs])

    def prime(self, residuals, ids, start):
        """Refresh only the keys and values needed for future drafts."""
        from qwen import append_kv, rms, rotary

        if not ids:
            return
        m = self.model
        h = self.inputs(residuals, ids)
        x, _ = m.mix(h, PREFIX + "hc_attn_")
        weights = self.weight("attn_k"), self.weight("attn_v")
        k, v = group(weights, x) or [project(w, x) for w in weights]
        for i, (key, value) in enumerate(zip(k, v, strict=True), start):
            key = rotary(rms(key.reshape(2, 256)) * self.weight("attn_k_norm"), i)
            append_kv(m.kv, 40, i, key, value.reshape(2, 256))

    def expert(self, idx, x):
        if idx not in self.experts:
            mats = []
            for t in self.packed:
                w = PackedMatrix(
                    SimpleNamespace(data=t.data[idx], tensor_type=t.tensor_type)
                )
                if self.model.store:
                    w = self.model.store.place(w)
                mats.append(w)
            self.experts[idx] = mats
        return self.apply(self.experts[idx], x)

    @staticmethod
    def apply(weights, x):
        result = group(weights, x, 2)
        return result[0] if result else gated(lambda i, v: project(weights[i], v), x)

    def step(self, residual, token, pos):
        m = self.model
        h = self.inputs(residual, [token])
        x, inject = m.mix(h, PREFIX + "hc_attn_")
        h += inject * m.attention(x, 40, start=pos)[:, None, :]
        x, inject = m.mix(h, PREFIX + "hc_ffn_")
        ids, prob = route(self.weight("ffn_gate_inp") @ x[0], 8)
        values = np.concatenate([self.expert(int(i), x) for i in ids])
        shared = self.apply(
            [self.weight("ffn_" + op + "_shexp") for op in ("gate", "up", "down")], x
        )
        y = prob @ values + sigmoid(self.weight("ffn_gate_inp_shexp") @ x[0]) * shared
        h += inject * y[:, None, :]
        z, _ = m.mix(h, PREFIX + "nextn.hc_head_")
        scores = m.weight("output.weight") @ z[0]
        if not np.isfinite(scores).all():
            raise FloatingPointError("Invalid MTP logits")
        return h, int(scores.argmax())

    def propose(self, last, limit, stops):
        m = self.model
        kept = m.last_streams
        end = len(m.history)
        if len(kept) > 1:
            self.prime(kept[:-1], m.history[end - len(kept) + 1 :], end - len(kept))
        h = kept[-1:]
        tokens = []
        for i in range(limit):
            h, last = self.step(h, last, end - 1 + i)
            tokens.append(last)
            if last in stops:
                break
        return tokens
