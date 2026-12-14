import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from mtp import Predictor
from qwen import Decoder, Runtime


class VerifyModel:
    commit = Decoder.commit
    prepare_verification = Decoder.prepare_verification

    def __init__(self, target):
        self.spare = []
        self.history = [7, 8]
        self.target = target
        self.kv = {40: object()}

    def chunk(self, ids, pool, *, verify):
        assert verify
        self.history.extend(ids)
        self.last_streams = np.array(ids)
        for i, checkpoint in enumerate(self.checkpoints, 1):
            checkpoint.update(state=i, conv=i, ple=i)
        self.state = self.conv = self.ple = len(ids)
        return self.target[: len(ids)]


class MTPTests(unittest.TestCase):
    def test_every_commit_boundary(self):
        for width in (1, 2, 3):
            for accepted in range(width + 1):
                for stop in (False, True):
                    draft = [11, 12, 13][:width]
                    target = draft + [14]
                    target[accepted] = 0 if stop else 91
                    r = Runtime.__new__(Runtime)
                    r.pool = None
                    r.model = VerifyModel(target)
                    r.predictor = Mock()
                    r.predictor.propose.return_value = draft
                    r.draft = width
                    r.stops = {0}
                    r.proposed = r.accepted = 0
                    self.assertEqual(r.advance(10, 4), target[: accepted + 1])
                    self.assertEqual(r.accepted, accepted)
                    self.assertEqual(r.model.history, [7, 8, 10, *draft[:accepted]])
                    self.assertEqual(len(r.model.last_streams), accepted + 1)
                    self.assertEqual(r.model.checkpoints, [])
                    for v in (r.model.ple, r.model.state, r.model.conv):
                        self.assertEqual(v, accepted + 1)

    def test_refresh_and_early_stop(self):
        p = Predictor.__new__(Predictor)
        p.model = SimpleNamespace(history=[1, 2, 3, 4, 5], last_streams=[30, 40, 50])
        p.prime = Mock()
        p.step = Mock(side_effect=[([60], 7), ([70], 0)])
        self.assertEqual(p.propose(6, 3, {0}), [7, 0])
        p.prime.assert_called_once_with([30, 40], [4, 5], 2)
        self.assertEqual(
            [c.args for c in p.step.call_args_list], [([50], 6, 4), ([60], 7, 5)]
        )

    def test_prefill_pairs_cross_batch_edges(self):
        for width in (1, 2, 3, 4):
            r = Runtime.__new__(Runtime)
            r.model = SimpleNamespace(history=[])
            r.pool = None
            r.batch = width
            r.predictor = Mock()

            def chunk(ids, pool, last, model=r.model):
                model.history.extend(ids)
                model.last_streams = ids
                return 12 if last else None

            r.model.chunk = chunk
            r.model.step = lambda token, pool, last, fn=chunk: fn([token], pool, last)
            self.assertEqual(r.prefill(list(range(11)), True), 12)
            pairs = [
                (a, b, start + i)
                for args in r.predictor.prime.call_args_list
                for xs, ys, start in [args.args]
                for i, (a, b) in enumerate(zip(xs, ys, strict=True))
            ]
            self.assertEqual(pairs, [(i, i + 1, i) for i in range(10)])
            self.assertEqual(r.model.last_streams, [10])

    def test_missing_prediction_layer(self):
        with self.assertRaisesRegex(ValueError, "embedded"):
            Predictor(SimpleNamespace(t={}))

    def test_private_prefix_boundary(self):
        class PromptModel(Decoder):
            def __init__(self):
                self.reset()

            def chunk(self, ids, pool, predict=True, *, verify=False):
                self.history.extend(ids)
                self.last_streams = np.array(ids)
                return 42 if predict else None

        rt = Runtime.__new__(Runtime)
        rt.model = PromptModel()
        rt.prefix_state = None
        rt.pool = None
        rt.stops = set()
        rt.batch = 4
        rt.predictor = Mock()
        prefix = [248045, 4, 5, 6, 7]
        rt.chat_prefix = lambda: prefix
        for first in (89, 32):
            rt.predictor.prime.reset_mock()
            result, _, _ = rt.generate([*prefix, first, 20], 1)
            self.assertEqual(result, [42])
            self.assertEqual(rt.prefix_state[0], prefix)
            self.assertEqual(rt.prefix_residual.tolist(), [7])
            self.assertEqual(
                [
                    (a.tolist(), b, i)
                    for call in rt.predictor.prime.call_args_list
                    for a, b, i in [call.args]
                    if i >= 4 and b
                ],
                [([7], [first], 4), ([first], [20], 5)],
            )

    def test_reused_state_does_not_alias_active_state(self):
        model = Decoder.__new__(Decoder)
        model.reset()
        model.history = [1, 2, 3]
        model.last_streams = [1, 2, 3]
        model.state[0] = np.ones(3)
        model.prepare_verification(2)
        model.checkpoints[0].update(ple=np.zeros(2), state={0: np.zeros(3)})
        model.commit(1)
        model.prepare_verification(2)
        model.checkpoints[0]["state"][0].fill(9)
        np.testing.assert_array_equal(model.state[0], 0)
        self.assertEqual(model.history, [1])
        model.reset()
        self.assertFalse(model.spare)
