import unittest

import numpy as np

from moe import sigmoid
from packed import LIB, conv_window, delta_window, recurrent_product
from qwen import Decoder, rms


@unittest.skipUnless(LIB.is_file(), "Build iq.c first")
class Windows(unittest.TestCase):
    def test_every_prefix(self):
        rng = np.random.default_rng(327)

        def data(*shape):
            return rng.standard_normal(shape, dtype="f4") * np.float32(0.15)

        weights = {
            k: data(*shape)
            for k, shape in {
                "ssm_conv1d.weight": (8192, 4),
                "ssm_norm.weight": (128,),
                "ssm_a": (32,),
                "ssm_dt.bias": (32,),
                "ssm_alpha.weight": (32, 2048),
                "ssm_beta.weight": (32, 2048),
            }.items()
        }
        for count in range(1, 5):
            x = data(count, 2048)
            vectors = data(count, 8192)
            gates = data(count, 4096)
            model = Decoder.__new__(Decoder)
            model.reset()
            model.compact = True
            model.store = None
            model.conv[0] = conv = data(4, 8192)
            model.state[0] = state = data(32, 128, 128)
            conv, state = conv.copy(), state.copy()
            model.prepare_verification(count - 1)

            class Fixed:
                def __init__(self, result):
                    self.result = result

                def batch(self, x):
                    return x if self.result is None else self.result

            weights.update(
                {
                    "attn_qkv.weight": Fixed(vectors),
                    "attn_gate.weight": Fixed(gates),
                    "ssm_out.weight": Fixed(None),
                }
            )
            model.weight = lambda name: weights[name.removeprefix("blk.0.")]
            out = model.recurrent(x, 0)
            for j, row in enumerate(x):
                conv[:-1] = conv[1:]
                conv[-1] = vectors[j]
                a = (conv.T * weights["ssm_conv1d.weight"]).sum(axis=1)
                qk, v = np.split((a * sigmoid(a)).reshape(64, 128), [32])
                qk /= np.sqrt((qk * qk).sum(axis=1, keepdims=True) + 1e-6)
                q, k = np.split(qk, 2)
                beta = sigmoid(weights["ssm_beta.weight"] @ row)
                alpha = weights["ssm_alpha.weight"] @ row + weights["ssm_dt.bias"]
                decay = np.exp(weights["ssm_a"] * np.logaddexp(0, alpha))
                y = recurrent_product(
                    state, np.tile(q, (2, 1)), np.tile(k, (2, 1)), v, decay, beta
                )
                expected = (rms(y) * weights["ssm_norm.weight"]).ravel() * sigmoid(
                    gates[j]
                )
                if j + 1 < count:
                    target = model.checkpoints[j]
                else:
                    target = vars(model)
                np.testing.assert_array_equal(target["conv"][0], conv)
                np.testing.assert_array_equal(target["state"][0], state)
                np.testing.assert_array_equal(out[j], expected)

    def test_shapes(self):
        h = np.zeros((4, 8192), "f4")
        weights = np.zeros((8192, 4), "f4")
        self.assertRaises(ValueError, conv_window, h, h[:2], weights)
        self.assertRaises(ValueError, conv_window, h, h.copy(), weights, [h.copy()])
        self.assertRaises(ValueError, conv_window, h, h.copy(), weights[::-1])
        self.assertRaises(ValueError, delta_window, h, h.copy(), weights, weights)
        self.assertRaises(ValueError, conv_window, h, h[:2].copy(), weights, [h])
        saved = h.copy()
        self.assertRaises(
            ValueError, conv_window, h, h[:3].copy(), weights, [saved, saved]
        )
        state = np.zeros((32, 128, 128), "f4")
        qkv = np.zeros((2, 64, 128), "f4")
        control = np.zeros((2, 32), "f4")
        self.assertRaises(
            ValueError, delta_window, state, qkv, control, control, [state]
        )
        np.testing.assert_array_equal(state, 0)
