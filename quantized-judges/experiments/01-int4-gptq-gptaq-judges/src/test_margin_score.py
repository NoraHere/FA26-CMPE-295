import copy, math, sys, types, unittest
from unittest import mock
import margin_score as ms


class FT:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) == 3:
                batch, sl, _ = key
                return FT(self.data[batch][sl])
            if key[1] is None:
                return FT([[value] for value in self.data[key[0]]])
        return self.data[key]

    def float(self):
        return self

    def gather(self, dim, index):
        return FT([[row[index.data[i][0]]] for i, row in enumerate(self.data)])

    def squeeze(self, dim):
        return FT([row[0] for row in self.data])

    def detach(self):
        return self

    def cpu(self):
        return self

    def clone(self):
        return FT(copy.deepcopy(self.data))

    def tolist(self):
        return self.data


def _ones(value):
    return [_ones(item) for item in value] if isinstance(value, list) else 1


def _log_softmax(tensor, dim=-1):
    out = []
    for row in tensor.data:
        maximum = max(row)
        logsumexp = maximum + math.log(sum(math.exp(value - maximum) for value in row))
        out.append([value - logsumexp for value in row])
    return FT(out)


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


fake_torch = types.SimpleNamespace(
    tensor=lambda data, device=None: FT(copy.deepcopy(data)),
    ones_like=lambda tensor: FT(_ones(tensor.data)),
    log_softmax=_log_softmax,
    no_grad=lambda: _NoGrad(),
)


class FakeModel:
    def __init__(self, training=False, fail_on=None):
        self.training = training
        self.calls = []
        self.fail_on = fail_on

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise RuntimeError("fake failure")
        seq = len(kwargs["input_ids"].data[0])
        return types.SimpleNamespace(logits=FT([[[0.0] * 3 for _ in range(seq)]]))


class T(unittest.TestCase):
    def test_alignment_shifted_predictors_and_eos(self):
        logits = [[0.0, 0.0], [0.0, 0.0], [math.log(3.0), 0.0]]
        logprobs, total = ms.score_from_logits(logits, 2, [1, 0])
        self.assertEqual(len(logprobs), 2)
        self.assertAlmostEqual(logprobs[0], -math.log(2))
        self.assertAlmostEqual(logprobs[1], math.log(3.0 / 4.0))
        self.assertAlmostEqual(total, math.log(3.0 / 8.0))

    def test_logits_additive_invariance(self):
        logits = [[0.0, 0.0], [0.0, 0.0], [math.log(3.0), 0.0]]
        first, first_total = ms.score_from_logits(logits, 2, [1, 0])
        shifted = [[value + 7.5 for value in row] for row in logits]
        second, second_total = ms.score_from_logits(shifted, 2, [1, 0])
        for left, right in zip(first, second):
            self.assertAlmostEqual(left, right)
        self.assertAlmostEqual(first_total, second_total)

    def test_different_lengths_not_normalized(self):
        logits = [[0.0, 0.0]] * 5
        _, one = ms.score_from_logits(logits, 1, [0])
        _, two = ms.score_from_logits(logits, 1, [0, 1])
        self.assertAlmostEqual(one, -math.log(2))
        self.assertAlmostEqual(two, -2 * math.log(2))
        self.assertAlmostEqual(two, 2 * one)

    def test_kernel_rejects_bad_inputs(self):
        cases = [([], 1, [0]), ([[0.0, 0.0]], 0, [0]), ([[0.0, 0.0]], 1, []),
                 ([[0.0, 0.0]], 1, [0, 1]), ([[0.0, 0.0]], 1, [2]),
                 ([[0.0, 0.0]], 1, [True]), ([[0.0, 0.0]], 1, [-1]),
                 ([[0.0, 0.0]], 1, [0.0]), ([[0.0, 0.0], [0.0]], 1, [0]),
                 ([[0.0, float("nan")]], 1, [0]), ([[0.0, float("inf")]], 1, [0]),
                 ([[True, 0.0]], 1, [0]), ([[0.0, 0.0]], True, [0]),
                 ([0.0, 0.0], 1, [0]), ([[]], 1, [0])]
        for logits, prompt_length, continuation in cases:
            with self.subTest(prompt_length=prompt_length):
                with self.assertRaises(ValueError):
                    ms.score_from_logits(logits, prompt_length, continuation)

    def test_kernel_does_not_mutate_inputs(self):
        logits = [[0.0, 0.0], [0.0, 0.0], [math.log(3.0), 0.0]]
        continuation = [1, 0]
        original_logits = copy.deepcopy(logits)
        original_continuation = continuation[:]
        ms.score_from_logits(logits, 2, continuation)
        self.assertEqual(logits, original_logits)
        self.assertEqual(continuation, original_continuation)

    def test_threshold_strict_and_tiebreak(self):
        threshold, counts, balanced, nfit = ms.fit_threshold(
            [0.0, 1.0, 2.0, 3.0], [False, False, True, True])
        self.assertTrue(1.0 < threshold < 2.0)
        self.assertEqual(counts, {"correct_accept": 2, "wrong_accept": 0,
                                  "correct_fail": 0, "wrong_fail": 2})
        self.assertAlmostEqual(balanced, 1.0)
        self.assertEqual(nfit, 4)
        threshold, counts, balanced, nfit = ms.fit_threshold([0.0, 1.0], [True, False])
        self.assertGreater(threshold, 1.0)
        self.assertEqual((counts["wrong_accept"], counts["correct_fail"],
                          counts["correct_accept"], counts["wrong_fail"]), (0, 1, 0, 1))
        self.assertAlmostEqual(balanced, 0.5)
        self.assertEqual(nfit, 2)

    def test_threshold_rejects_malformed_and_overflow(self):
        cases = [([], []), ([0.0], []), ([0.0, 1.0], [True]),
                 ([0.0, 1.0], [1, 0]), ([0.0, 1.0], [True, True]),
                 ([0.0, 1.0], [False, False]), ([float("nan"), 1.0], [True, False]),
                 ([float("inf"), 1.0], [True, False]), ([True, 1.0], [True, False])]
        for margins, labels in cases:
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    ms.fit_threshold(margins, labels)
        with self.assertRaises(ValueError):
            ms.fit_threshold([-sys.float_info.max, sys.float_info.max], [True, False])
        with self.assertRaises(ValueError):
            ms.fit_threshold([1.0, math.nextafter(1.0, math.inf)], [True, False])

    def test_torch_wrapper_alignment_observer_and_eval_guard(self):
        model = FakeModel()
        events = []
        observer = lambda label, ids, positions, phase: events.append((label, positions, phase))
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            result = ms.score_pair(model, [7, 8],
                                   {"CORRECT": [1, 2, 0], "INCORRECT": [2, 1, 0, 0]},
                                   "cpu", observer)
        self.assertEqual([call["input_ids"].data[0] for call in model.calls],
                         [[7, 8, 1, 2], [7, 8, 2, 1, 0]])
        for call in model.calls:
            self.assertEqual(call["attention_mask"].data, [[1] * len(call["input_ids"].data[0])])
            self.assertFalse(call["use_cache"])
            self.assertTrue(call["return_dict"])
            self.assertNotIn("past_key_values", call)
            self.assertNotIn("labels", call)
        self.assertAlmostEqual(result["CORRECT"]["sum"], -3 * math.log(3))
        self.assertAlmostEqual(result["INCORRECT"]["sum"], -4 * math.log(3))
        self.assertAlmostEqual(result["margin"], math.log(3))
        self.assertEqual(result["zero_threshold_verdict"], "CORRECT")
        self.assertEqual([event[0] for event in events],
                         ["CORRECT", "CORRECT", "INCORRECT", "INCORRECT"])
        self.assertEqual([event[2] for event in events],
                         ["before", "after", "before", "after"])
        self.assertEqual(events[0][1], [1, 2, 3])
        self.assertEqual(events[2][1], [1, 2, 3, 4])
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(ValueError):
                ms.score_pair(FakeModel(training=True), [7],
                              ([1, 2, 0], [2, 1, 0, 0]), "cpu")

    def test_torch_wrapper_observer_cleanup_on_exception(self):
        events = []
        observer = lambda label, ids, positions, phase: events.append((label, phase))
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(RuntimeError):
                ms.score_pair(FakeModel(fail_on=2), [7],
                              ([1, 2, 0], [2, 1, 0, 0]), "cpu", observer)
        self.assertEqual(events, [("CORRECT", "before"), ("CORRECT", "after"),
                                  ("INCORRECT", "before"), ("INCORRECT", "after")])


if __name__ == "__main__":
    unittest.main()
