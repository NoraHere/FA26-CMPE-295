import copy
import math
import unittest
from unittest import mock

import j2_statistics as s


def qids(n):
    return [f"q{i}" for i in range(n)]


def labels(n, total_correct):
    """Fill truth indicators in frozen row-major order to hit an exact total."""
    truth = ["CORRECT"] * 3 + ["INCORRECT"] * 3
    wrong = ["INCORRECT"] * 3 + ["CORRECT"] * 3
    out, left = [], total_correct
    for _ in range(n):
        row = []
        for want in truth:
            if left > 0:
                row.append(want)
                left -= 1
            else:
                row.append("INCORRECT" if want == "CORRECT" else "CORRECT")
        out.append(row)
    if left:
        raise ValueError("total_correct too large")
    return out


def jp(n, total):
    return {"question_ids": qids(n), "labels": labels(n, total)}


def mp(n, total):
    return {"question_ids": qids(n), "correct": [i < total for i in range(n)]}


def all_correct(n):
    return {"question_ids": qids(n), "labels": [["CORRECT"] * 3 + ["INCORRECT"] * 3] * n}


def all_math(n, total=None):
    total = n if total is None else total
    return mp(n, total)


class CountsTest(unittest.TestCase):
    def test_counts_and_wilson_extremes(self):
        c = s.judge_counts(jp(10, 30), 10)
        self.assertEqual(c["total_correct"], 30)
        self.assertEqual(c["native_accuracy"], 0.5)
        self.assertEqual(c["total_invalid"], 0)
        self.assertEqual(len(c["correct_fail"]), 3)
        for count in (0, 10):
            w = s.wilson95(count, 10)
            self.assertTrue(math.isfinite(w["low"]) and math.isfinite(w["high"]))
            self.assertTrue(0.0 <= w["low"] <= w["high"] <= 1.0)
        with self.assertRaises(ValueError):
            s.wilson95(1, 0)

    def test_per_template_correct_failure_cannot_be_compensated(self):
        a = {"question_ids": ["a", "b"], "labels": [
            ["CORRECT"] * 3 + ["INCORRECT"] * 3,
            ["CORRECT", "CORRECT", "INCORRECT", "INCORRECT", "INCORRECT", "INCORRECT"]]}
        b = {"question_ids": ["a", "b"], "labels": [
            ["CORRECT"] * 3 + ["INCORRECT"] * 3,
            ["INCORRECT", "CORRECT", "CORRECT", "INCORRECT", "INCORRECT", "INCORRECT"]]}
        ca, cb = s.judge_counts(a, 2), s.judge_counts(b, 2)
        self.assertEqual(ca["total_correct"], cb["total_correct"])
        guard = s._judge_preservation(ca, cb)
        self.assertTrue(guard["correct_fail"][0])
        self.assertFalse(guard["correct_fail"][2])

    def test_wrong_correct_to_invalid_reduces_false_accept_but_fails_invalid(self):
        a = {"question_ids": ["a"], "labels": [
            ["CORRECT"] * 3 + ["CORRECT", "INCORRECT", "INCORRECT"]]}
        b = {"question_ids": ["a"], "labels": [
            ["CORRECT"] * 3 + ["INVALID", "INCORRECT", "INCORRECT"]]}
        ca, cb = s.judge_counts(a, 1), s.judge_counts(b, 1)
        self.assertLess(cb["wrong_false_accept"][0], ca["wrong_false_accept"][0])
        guard = s._judge_preservation(cb, ca)
        self.assertTrue(guard["wrong_fail_including_invalid"][0])
        self.assertFalse(guard["total_invalid"])

    def test_all_six_group_worse_with_equal_item_accuracy(self):
        a = {"question_ids": ["a", "b"], "labels": [
            ["CORRECT"] * 3 + ["INCORRECT"] * 3,
            ["CORRECT"] * 3 + ["INCORRECT", "CORRECT", "CORRECT"]]}
        # a has 6 + 4 = 10 correct; b has 5 + 5 = 10 correct.
        b = {"question_ids": ["a", "b"], "labels": [
            ["CORRECT"] * 3 + ["INCORRECT", "INCORRECT", "CORRECT"],
            ["CORRECT"] * 3 + ["INCORRECT", "INCORRECT", "CORRECT"]]}
        ca, cb = s.judge_counts(a, 2), s.judge_counts(b, 2)
        self.assertEqual(ca["total_correct"], cb["total_correct"])
        self.assertGreater(ca["all_six_correct_groups"], cb["all_six_correct_groups"])
        self.assertFalse(s._judge_preservation(cb, ca)["all_six_correct_groups"])


class MathAndSummaryTest(unittest.TestCase):
    def test_math_point_inclusive_and_lower_strict(self):
        ref = all_math(200)
        self.assertTrue(s.math_guard(mp(200, 196), ref)["passed"])       # -4/200
        self.assertFalse(s.math_guard(mp(200, 195), ref)["passed"])      # -5/200
        self.assertFalse(s.math_guard(mp(200, 190), ref)["passed"])      # -10/200
        self.assertFalse(s.math_guard(mp(200, 191), ref)["passed"])      # -9 point, lower <= -10
        self.assertTrue(s.math_guard(mp(200, 200), ref)["lower_strict_gt_minus_10"])
        # Isolate the strict lower endpoint from the point clause.
        with mock.patch.object(s.np, "percentile", return_value=(-10.0, 0.0)):
            self.assertFalse(s.math_guard(mp(200, 200), ref)["passed"])
        with mock.patch.object(s.np, "percentile", return_value=(-9.999, 0.0)):
            self.assertTrue(s.math_guard(mp(200, 200), ref)["passed"])

    def test_judge_draws_are_repeatable_and_order_is_closed(self):
        a, b = jp(20, 80), jp(20, 60)
        one = s.paired_judge(a, b, 20)
        two = s.paired_judge(a, b, 20)
        self.assertEqual(one, two)
        rev = {"question_ids": list(reversed(b["question_ids"])),
               "labels": list(reversed(b["labels"]))}
        with self.assertRaises(ValueError):
            s.paired_judge(a, rev, 20)

    def test_identical_all_correct_has_zero_ci_and_passes(self):
        a = all_correct(100)
        m = all_math(200)
        out = s.summarize_j2(a, a, a, a, m, m, m)
        ci = out["paired_judge_ci"]["judge_mix_vs_wiki_replay"]
        self.assertEqual((ci["count_diff"], ci["ci_lower"], ci["ci_upper"]), (0, 0.0, 0.0))
        self.assertTrue(out["preservation_vs_wiki_replay"]["passed"])
        self.assertFalse(out["calibration_only_eligible"])
        self.assertEqual(out["common_parent_if_direct_search"], "WIKI_REPLAY")

    def test_exact_recovery_and_zero_negative_denominator(self):
        b, w, j = jp(100, 600), jp(100, 500), jp(100, 580)
        m = all_math(200)
        out = s.summarize_j2(b, w, w, j, m, m, m)
        self.assertTrue(out["recovery"]["ge_80_exact"])
        self.assertEqual(out["recovery"]["ratio"], 0.8)
        self.assertTrue(out["calibration_only_eligible"])
        self.assertEqual(out["common_parent_if_direct_search"], "JUDGE_MIX")
        out = s.summarize_j2(jp(100, 500), w, w, jp(100, 580), m, m, m)
        self.assertFalse(out["recovery"]["defined"])
        self.assertFalse(out["recovery"]["ge_80_exact"])
        self.assertIsNone(out["recovery"]["ratio"])
        out = s.summarize_j2(jp(100, 400), w, w, jp(100, 580), m, m, m)
        self.assertFalse(out["recovery"]["defined"])
        self.assertFalse(out["calibration_only_eligible"])

    def test_validation_rejects_missing_duplicate_unknown_and_bool(self):
        bad = {"question_ids": ["a", "a"], "labels": [["CORRECT"] * 6] * 2}
        with self.assertRaises(ValueError):
            s.judge_counts(bad)
        bad = {"question_ids": ["a"], "labels": [["MAYBE"] * 6]}
        with self.assertRaises(ValueError):
            s.judge_counts(bad)
        with self.assertRaises(ValueError):
            s.judge_counts({"question_ids": ["a"]})
        with self.assertRaises(ValueError):
            s.math_counts({"question_ids": ["a"], "correct": [1]})
        with self.assertRaises(ValueError):
            s.summarize_j2(jp(100, 600), jp(99, 500), jp(100, 500),
                           jp(100, 580), all_math(200), all_math(200), all_math(200))


if __name__ == "__main__":
    unittest.main()
