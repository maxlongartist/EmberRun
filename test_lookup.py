import unittest

from qwen import Runtime, lookup_draft


class Sequence:
    """A causal test decoder whose predictions depend on all consumed tokens."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.reset()

    def snapshot(self):
        return self.history.copy()

    def restore(self, snapshot):
        self.history = snapshot.copy()

    def reset(self):
        self.history = []

    def step(self, token, pool, predict=True):
        self.history.append(token)
        if predict:
            if self.history != self.tokens[: len(self.history)]:
                return 99
            return self.tokens[len(self.history)]

    def chunk(self, ids, pool, predict=True, *, verify=False):
        out = [self.step(t, pool, predict) for t in ids]
        return out if verify else out[-1]


class Lookup(unittest.TestCase):
    def run_sequence(self, expected, draft, limit):
        runtime = Runtime.__new__(Runtime)
        runtime.pool = None
        runtime.model = Sequence(expected)
        runtime.stops = {0}
        runtime.batch = 4
        runtime.draft = draft
        tokens, _, _ = runtime.generate(expected[:5], limit)
        self.assertFalse(runtime.model.history)
        self.assertLessEqual(runtime.accepted, runtime.proposed)
        return tokens, runtime.accepted, runtime.proposed

    def test_lookup(self):
        self.assertEqual(lookup_draft([1, 2, 3, 4, 1, 2, 3], 3), [4, 1, 2])
        self.assertEqual(lookup_draft([1, 2, 3, 4, 1, 2], 3), [])
        self.assertEqual(lookup_draft([1, 2, 3, 4, 1, 2, 3, 8, 1, 2, 3], 2), [8, 1])
        self.assertEqual(lookup_draft([1, 2, 3, 4, 1, 2, 3, 8, 4, 1, 2, 3], 1), [8])

    def test_repetition(self):
        tokens = [1, 2, 3] * 10
        actual, accepted, proposed = self.run_sequence(tokens, 3, 18)
        self.assertEqual(actual, tokens[5:23])
        self.assertGreater(accepted, 0)
        self.assertEqual(accepted, proposed)

    def test_partial_rejections_and_stops(self):
        for index in range(6, 14):
            for special in (0, 7):
                seq = [1, 2, 3] * 9
                seq[index] = special
                for n in range(1, 16):
                    expected = self.run_sequence(seq, 0, n)[0]
                    for width in (1, 2, 3):
                        self.assertEqual(self.run_sequence(seq, width, n)[0], expected)
