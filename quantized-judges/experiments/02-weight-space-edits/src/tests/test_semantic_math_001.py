"""Focused CPU fixtures for semantic_math_001 (Section A). Invented questions/answers only; no real data, no model, no GPU. Not executed by the author.
Expected values are written out by hand from the protocol text, not derived by calling the code under test."""
import copy
import hashlib
import inspect
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import judge_audit_001 as ja  # noqa: E402
import judge_baseline_001 as jb  # noqa: E402
import judge_edit_001 as je  # noqa: E402
import judge_fresh_001 as fr  # noqa: E402
import semantic_math_001 as sm  # noqa: E402

try:
    import numpy as np
except ImportError:   # pragma: no cover
    np = None

needs_numpy = unittest.skipIf(np is None, "numpy not available")


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- the extractor (scientific counterexamples first)
OK = [  # (text, route, exact value)
    ("work\n#### 18", "####", "18"),
    ("so #### 65 apples are left.", "####", "65"),                         # inline marker, trailing unit words / punctuation
    ("#### $1,234.50.", "####", "2469/2"),                                  # currency, correct thousands grouping, final period
    ("#### 18, which is final", "####", "18"),
    ("#### 1,000 dollars", "####", "1000"),
    ("#### -3", "####", "-3"), ("#### +3", "####", "3"), ("#### −3", "####", "-3"), ("#### $-5", "####", "-5"), ("#### -$5", "####", "-5"),
    ("#### \\$5", "####", "5"),
    ("#### 3/4", "####", "3/4"), ("#### \\frac{3}{4}", "####", "3/4"), ("#### $\\frac{-3}{4}$", "####", "-3/4"),
    ("#### \\(\\frac{3}{4}\\)", "####", "3/4"), ("#### \\[ 18 \\]", "####", "18"),
    ("#### \\boxed{18}", "####", "18"), ("#### $\\boxed{18}$", "####", "18"), ("#### \\boxed{18 \\text{ apples}}", "####", "18"),
    ("#### 18.0", "####", "18"), ("#### 25%", "####", "25"), ("#### 007", "####", "7"),
    ("#### 18\nA later line mentions 5 and 6.", "####", "18"),                  # only the answer line is read
    ("#### 5\nthen revised\n#### 6", "####", "6"),                                # conflicting EARLIER marker: the LAST one wins
    ("\\boxed{5}\nthen\n#### 6", "####", "6"),                                    # a marker beats any box
    ("so \\boxed{18}", "boxed", "18"), ("\\boxed{5} then \\boxed{6}", "boxed", "6"), ("\\boxed{\\frac{1}{2}}", "boxed", "1/2"),
    ("\\boxed{18 \\text{ apples}}", "boxed", "18"), ("\\boxed{\\$18}", "boxed", "18"), ("\\boxed{1,000}", "boxed", "1000"),
    ("\\boxed{-3}", "boxed", "-3"), ("\\boxed{3.50}", "boxed", "7/2"), ("\\boxed {7}", "boxed", "7"),
    ("#### 0.1", "####", "1/10"), ("#### 12345678901234567890.5", "####", "24691357802469135781/2"),
    # ordinary scalar grammar completed per Astra review: leading-dot decimals, signed integer numerator/denominator
    ("#### .5", "####", "1/2"), ("#### -.5", "####", "-1/2"), ("#### $.25.", "####", "1/4"), ("#### +.5", "####", "1/2"),
    ("#### 1/-2", "####", "-1/2"), ("#### -1/2", "####", "-1/2"), ("#### 1/−2", "####", "-1/2"), ("#### -1/-2", "####", "1/2"), ("#### -3/4", "####", "-3/4"),
    ("#### \\frac{1}{-2}", "####", "-1/2"), ("#### \\frac{-1}{-2}", "####", "1/2"), ("#### \\frac{+3}{4}", "####", "3/4"), ("#### -\\frac{1}{2}", "####", "-1/2"),
    ("#### 1/-2.", "####", "-1/2"), ("\\boxed{.5}", "boxed", "1/2"), ("\\boxed{1/-2}", "boxed", "-1/2"), ("\\boxed{\\frac{1}{-2}}", "boxed", "-1/2"),
    ("#### 4/-2", "####", "-2"),
    # ordinary units stay allowed; only WRITTEN ARITHMETIC words are rejected
    ("#### 12 square meters", "####", "12"), ("\\boxed{12 dollars}", "boxed", "12"), ("#### 12 dollars.", "####", "12"), ("#### 12 cubic feet", "####", "12"),
    ("#### 12 square meters per day", "####", "12"), ("\\boxed{12 \\text{ square meters}}", "boxed", "12"),
]
BAD = [  # (text, route, reason): status must be 'unparseable' and value None
    ("#### 3 or 4", "####", "disjunction_or_range"), ("#### 5 apples or 6", "####", "disjunction_or_range"), ("#### 18 and 19", "####", "disjunction_or_range"),
    ("#### 3 to 4", "####", "disjunction_or_range"),
    ("#### 3+4", "####", "arithmetic_expression"), ("#### 3 - 4", "####", "arithmetic_expression"), ("#### 3-4", "####", "arithmetic_expression"),
    ("#### 2 1/2", "####", "arithmetic_expression"), ("#### 6 * 7", "####", "arithmetic_expression"),
    ("#### 3, 4", "####", "second_numeric_value"), ("#### 1e3", "####", "second_numeric_value"),
    ("#### 1,23", "####", "bad_thousands_grouping"), ("#### 3,4", "####", "bad_thousands_grouping"), ("#### 1,2345", "####", "bad_thousands_grouping"),
    ("#### 5/0", "####", "zero_denominator"), ("#### \\frac{1}{0}", "####", "zero_denominator"),
    ("#### x", "####", "no_numeric_scalar"), ("#### The answer is 18", "####", "no_numeric_scalar"), ("####boxed3", "####", "no_numeric_scalar"),
    ("####", "####", "no_numeric_scalar"), ("#### \\frac{1.5}{2}", "####", "no_numeric_scalar"), ("#### .", "####", "no_numeric_scalar"), ("#### -.", "####", "no_numeric_scalar"),
    # completed grammar still rejects zero denominators and every second value / expression
    ("#### 1/-0", "####", "zero_denominator"), ("#### \\frac{1}{-0}", "####", "zero_denominator"), ("#### -5/0", "####", "zero_denominator"),
    ("#### 1/-2 + 3", "####", "arithmetic_expression"), ("#### 1/-2+3", "####", "arithmetic_expression"), ("#### .5 + .5", "####", "arithmetic_expression"),
    ("#### .5.5", "####", "second_numeric_value"), ("#### 1/2/3", "####", "arithmetic_expression"), ("#### \\frac{1}{-2} + 3", "####", "arithmetic_expression"),
    ("#### 1/2 or .5", "####", "disjunction_or_range"), ("\\boxed{1/-2+3}", "boxed", "arithmetic_expression"), ("#### 1.5/2", "####", "arithmetic_expression"),
    ("#### \\frac{1}{2}{3}", "####", "second_numeric_value"),
    # written arithmetic (plus/minus/times/multiplied/divided/squared/cubed) is an expression, not a unit
    ("#### 12 squared", "####", "written_arithmetic"), ("#### 12 cubed", "####", "written_arithmetic"), ("#### 12 plus 3", "####", "written_arithmetic"),
    ("#### 12 minus three", "####", "written_arithmetic"), ("#### 12 times two", "####", "written_arithmetic"), ("#### 12 multiplied by 2", "####", "written_arithmetic"),
    ("#### 12 Divided by two", "####", "written_arithmetic"), ("\\boxed{12 divided by two}", "boxed", "written_arithmetic"),
    ("\\boxed{12 \\text{ squared}}", "boxed", "written_arithmetic"), ("#### 12 apples plus pears", "####", "written_arithmetic"),
    ("#### --5", "####", "double_sign"),
    ("#### \\boxed{3 or 4}", "####", "disjunction_or_range"), ("#### \\boxed{3+4}", "####", "arithmetic_expression"),
    ("#### \\boxed{3", "####", "unclosed_box"), ("#### \\boxed 3", "####", "malformed_box"), ("#### \\(18", "####", "unclosed_wrapper"),
    ("#### 5\nfoo\n#### x", "####", "no_numeric_scalar"),                       # two markers, LAST invalid: no backward search to 5
    ("\\boxed{5}\n#### x", "####", "no_numeric_scalar"),                       # invalid last marker: no fallback to the box
    ("#### 18\n#### Notes", "####", "no_numeric_scalar"),                       # a trailing markdown heading IS the last marker (literal rule)
    ("\\boxed{5} then \\boxed{6", "boxed", "unclosed_box"), ("\\boxed{5} then \\boxed 6", "boxed", "malformed_box"),
    ("\\boxed{3+4}", "boxed", "arithmetic_expression"), ("\\boxed{3 \\text{ or } 4}", "boxed", "disjunction_or_range"),
    ("\\boxed{3\\text{ apples}+4}", "boxed", "arithmetic_expression"), ("\\boxed{x}", "boxed", "no_numeric_scalar"), ("\\boxed{}", "boxed", "no_numeric_scalar"),
    ("\\boxed{1/0}", "boxed", "zero_denominator"),
]
NONE = ["The answer is 18.", "", "she has 5 apples then 7 more so 12 total", "Final: 18 apples", "answer = 4\nso 4"]


class Extractor(unittest.TestCase):
    def test_accepted_scalars_have_exact_values_and_routes(self):
        for text, route, value in OK:
            e = sm.extract_answer(text)
            self.assertEqual((e["status"], e["route"], e["value"], e["reason"]), ("ok", route, value, "ok"), text)

    def test_rejected_answers_are_unparseable_with_the_specific_reason(self):
        for text, route, reason in BAD:
            e = sm.extract_answer(text)
            self.assertEqual((e["status"], e["route"], e["reason"], e["value"]), ("unparseable", route, reason, None), text)

    def test_no_marker_and_no_box_is_no_answer_never_a_scraped_number(self):
        for text in NONE:
            e = sm.extract_answer(text)
            self.assertEqual((e["status"], e["route"], e["value"], e["reason"]), ("no_answer", "none", None, "no_marker_no_box"), text)
        self.assertEqual(sm.extract_answer(None)["status"], "no_answer")

    def test_span_is_the_matched_text(self):
        self.assertEqual(sm.extract_answer("so #### 65 apples are left.\nmore")["span"], "#### 65 apples are left.")
        self.assertEqual(sm.extract_answer("x \\boxed{\\frac{1}{2}} y")["span"], "\\boxed{\\frac{1}{2}}")
        self.assertEqual(sm.extract_answer("#### 5\nfoo\n#### x")["span"], "#### x")

    def test_an_invalid_last_candidate_is_never_rescued_by_earlier_content(self):
        for invalid in ("#### 3 or 4", "#### x", "####", "#### 3+4"):
            alone = sm.extract_answer(invalid)
            for prefix in ("#### 5\n", "\\boxed{5}\n", "so \\boxed{7} and #### 8 then\n"):
                self.assertEqual(sm.extract_answer(prefix + invalid), alone, prefix + invalid)
        for invalid in ("\\boxed{6", "\\boxed 6", "\\boxed{3+4}"):
            alone = sm.extract_answer(invalid)
            self.assertEqual(sm.extract_answer("\\boxed{5} then " + invalid), alone)

    def test_pre_registered_conservative_choices_are_unchanged_by_the_grammar_fixes(self):
        for text in ("#### \\dfrac{1}{2}", "#### \\tfrac{1}{2}", "#### **18**", "#### 60 km/h", "#### 5 apples and pears", "#### 5 apples to share",
                     "#### 18\n#### Notes", "#### 12 plus"):
            e = sm.extract_answer(text)
            self.assertEqual((e["status"], e["value"]), ("unparseable", None), text)
        self.assertEqual(sm.extract_answer("#### 5 \\boxed{6}")["status"], "unparseable")                    # a second value on the answer line

    def test_extractor_sees_only_the_response_text(self):
        self.assertEqual(list(inspect.signature(sm.extract_answer).parameters), ["text"])
        self.assertEqual(sm.extract_answer("#### 18"), sm.extract_answer("#### 18"))

    def test_values_are_exact_rationals_not_floats(self):
        self.assertEqual(Fraction(sm.extract_answer("#### 0.1")["value"]), Fraction(1, 10))
        self.assertNotEqual(Fraction(sm.extract_answer("#### 0.1")["value"]), Fraction(0.1))
        self.assertEqual(Fraction(sm.extract_answer("#### 0.30")["value"]), Fraction(3, 10))

    def test_sem_fields_compare_the_exact_scalar_with_gold(self):
        gold = Fraction(18)
        for text, ok in (("#### 18", True), ("#### 18.0", True), ("#### 36/2", True), ("#### \\frac{36}{2}", True), ("#### 17", False),
                         ("#### 3 or 18", False), ("no answer", False), ("#### 18 or 19", False)):
            r = sm.sem_fields(text, gold)
            self.assertEqual(r["sem_correct"], ok, text)
        for text, g, ok in (("#### 1/-2", Fraction(-1, 2), True), ("#### \\frac{1}{-2}", Fraction(-1, 2), True), ("#### -.5", Fraction(-1, 2), True),
                            ("#### .5", Fraction(1, 2), True), ("#### 1/-2", Fraction(1, 2), False), ("#### 1/-2 + 3", Fraction(5, 2), False),
                            ("#### 12 squared", Fraction(12), False), ("#### 12 square meters", Fraction(12), True), ("#### 0.5", Fraction(1, 2), True)):
            self.assertEqual(sm.sem_fields(text, g)["sem_correct"], ok, text)                         # exact rationals; no expression evaluation, no gold-aware fallback
        self.assertEqual(sm.sem_fields("#### 1/3", Fraction(1, 3))["sem_correct"], True)          # a/b is a valid model scalar compared exactly
        self.assertEqual(sm.sem_fields("#### 0.333", Fraction(1, 3))["sem_correct"], False)

    def test_semantic_and_strict_legacy_scores_differ_where_the_protocol_says_they_do(self):
        gold = Fraction(18)
        inline = "Some work.\n#### 18 apples"                                        # strict: last LINE '#### 18 apples' is unparseable
        self.assertFalse(fr.score_math(inline, gold)["correct"])
        self.assertTrue(sm.sem_fields(inline, gold)["sem_correct"])
        boxed = "so \\boxed{18}"                                                      # strict has no #### line at all
        self.assertEqual(fr.score_math(boxed, gold)["parse_status"], "missing")
        self.assertTrue(sm.sem_fields(boxed, gold)["sem_correct"])
        later = "#### 18\nsee also #### 99"                                           # strict: last line beginning #### is none after... line 1 -> 18; semantic: LAST occurrence
        self.assertTrue(fr.score_math(later, gold)["correct"])
        self.assertFalse(sm.sem_fields(later, gold)["sem_correct"])


# ----------------------------------------------------------------------------- selection (fresh machinery, new salt, old panel excluded)
def tq(i):
    return f"Ann has {i} apples and Bob gives her {i + 7} pears then she eats {i + 3} of them how many remain item {i}"


LONG = [f"w{k}" for k in range(60)]


def longq(changes=()):
    t = list(LONG)
    for k in changes:
        t[k] = f"x{k}"
    return " ".join(t)


def trow(i, question=None):
    return {"source_index": i, "id": f"gsm8k-main-train-{i}", "question": question or tq(i), "answer": f"Step {i}.\nSo {i} plus 1.\n#### {i + 1}"}


def old_row(r):
    return {"problem_id": r["id"], "source_index": r["source_index"], "question": r["question"]}


class Selection(unittest.TestCase):
    def setUp(self):
        self.train = [trow(i) for i in range(30)]
        self.old = [old_row(self.train[i]) for i in (0, 1, 2)]

    def test_rank_uses_the_new_salt_and_excludes_every_old_panel_group(self):
        sel = sm.select_semantic(self.train, [], [], [], self.old, n=6)
        ids = [r["id"] for r in sel["accepted"]]
        pool = [r["id"] for r in self.train if r["source_index"] not in (0, 1, 2)]
        self.assertEqual(ids, sorted(pool, key=lambda i: (sha("semantic-math-001|train|" + i), i))[:6])
        self.assertNotEqual(ids, sorted(pool, key=lambda i: (sha("judge-fresh-001|train|" + i), i))[:6])     # genuinely a different ranking
        self.assertFalse(set(ids) & {o["problem_id"] for o in self.old})
        self.assertEqual(fr.RANK_PREFIX, "judge-fresh-001|")                                                    # fresh module state restored

    def test_prefix_is_restored_even_when_selection_fails(self):
        with self.assertRaises(ValueError):
            sm.select_semantic(self.train, [], [], [], self.old, n=500)
        self.assertEqual(fr.RANK_PREFIX, "judge-fresh-001|")

    def test_old_ids_exact_questions_and_near_duplicates_are_excluded_independently(self):
        train = [trow(i) for i in range(12)]
        train[3] = trow(3, question="  " + tq(100).upper() + "  ")                     # exact normalized match of an old-panel question
        train[4] = trow(4, question=longq(changes=(30,)))                               # near duplicate (Jaccard .836) of an old-panel question
        train[5] = trow(5, question=longq(changes=(10, 30, 50)))                        # not near (.577): eligible
        old = [{"problem_id": "gsm8k-main-train-900", "source_index": 900, "question": tq(100)},
               {"problem_id": "gsm8k-main-train-901", "source_index": 901, "question": longq()},
               {"problem_id": "gsm8k-main-train-6", "source_index": 6, "question": "unrelated invented text about seven green boats today"}]   # id 6 only
        sel = sm.select_semantic(train, [], [], [], old, n=5)
        ids = {r["id"] for r in sel["accepted"]}
        for i in (3, 4, 6):
            self.assertNotIn(f"gsm8k-main-train-{i}", ids)
        self.assertEqual(sel["counts"]["excluded_exact_question_hash"], 1)
        self.assertEqual(sel["counts"]["excluded_near_duplicate"], 1)
        self.assertEqual(sel["counts"]["excluded_source_index"], 1)

    def test_original_private_exclusions_still_apply(self):
        hashes = [fr.question_hash(tq(5))]
        shingles = [sorted(fr.shingle_set(tq(6)))]
        sel = sm.select_semantic(self.train, hashes, shingles, [7], self.old, n=6)
        ids = {r["id"] for r in sel["accepted"]}
        self.assertFalse(ids & {f"gsm8k-main-train-{i}" for i in (5, 6, 7)})

    def test_input_order_does_not_matter_and_panel_validates_as_math_only(self):
        a = sm.select_semantic(self.train, [], [], [], self.old, n=6)
        b = sm.select_semantic(list(reversed(self.train)), [], [], [], self.old, n=6)
        self.assertEqual([r["id"] for r in a["accepted"]], [r["id"] for r in b["accepted"]])
        panel = fr.make_panel(a["accepted"], 0)
        fr.validate_panel(panel, 0, 6)
        self.assertEqual({r["role"] for r in panel}, {"MATH"})
        self.assertEqual([r["rank"] for r in panel], list(range(6)))
        self.assertEqual(len({r["question_sha256"] for r in panel}), 6)

    def test_too_few_eligible_is_an_error_not_a_smaller_panel(self):
        with self.assertRaises(ValueError) as cm:
            sm.select_semantic(self.train[:8], [], [], [], self.old, n=6)
        self.assertIn("eligible", str(cm.exception))


# ----------------------------------------------------------------------------- reports / paired bootstrap / the frozen screen
def rec(correct, sem_correct, status="ok", route="####", reason="ok", truncated=False, parse_status="ok"):
    return {"correct": correct, "sem_correct": sem_correct, "sem_status": status, "sem_route": route, "sem_reason": reason,
            "truncated": truncated, "eos_terminated": not truncated, "parse_status": parse_status}


class Reports(unittest.TestCase):
    def setUp(self):
        self.q = [f"m{i}" for i in range(20)]

    def world(self):
        orig = {q: rec(True, True) for q in self.q}
        cand = {q: rec(True, True) for q in self.q}
        orig["m0"] = rec(False, False, "no_answer", "none", "no_marker_no_box", parse_status="missing")            # original wrong, no answer
        orig["m1"] = rec(False, True, parse_status="unparseable")                                                    # semantic right, strict wrong
        cand["m1"] = rec(False, False, "unparseable", "####", "disjunction_or_range", truncated=True, parse_status="unparseable")
        cand["m2"] = rec(True, False, "ok")                                                                          # strict right, semantic wrong
        cand["m3"] = rec(False, True, parse_status="missing")                                                        # gain on semantic only
        return orig, cand

    def test_gains_losses_coverage_and_strict_semantic_transitions(self):
        orig, cand = self.world()
        c = sm.compare(orig, cand, self.q)
        s = c["paired_semantic"]
        self.assertEqual((s["original_correct"], s["candidate_correct"]), (19, 18))
        self.assertEqual(s["original_correct_candidate_wrong"], ["m1", "m2"])
        self.assertEqual(s["candidate_correct_original_wrong"], ["m0"])
        self.assertEqual(c["strict_vs_semantic"]["original"], {"semantic_right_strict_wrong": ["m1"], "strict_right_semantic_wrong": []})
        self.assertEqual(c["strict_vs_semantic"]["candidate2"], {"semantic_right_strict_wrong": ["m3"], "strict_right_semantic_wrong": ["m2"]})
        mo, mc = c["models"]["original"], c["models"]["candidate2"]
        self.assertEqual((mo["extraction_coverage"]["num"], mc["extraction_coverage"]["num"]), (19, 19))
        self.assertEqual(mo["status_counts"], {"ok": 19, "no_answer": 1})
        self.assertEqual(mc["failure_reasons"], {"disjunction_or_range": 1})
        self.assertEqual(mc["truncated"], 1)
        self.assertEqual(mo["no_answer_rate"]["k"], 1)
        self.assertEqual(mo["unparseable_rate"]["k"], 0)
        self.assertGreater(mo["unparseable_rate"]["ci95"][1], 0.0)                         # zero observed != zero rate

    @needs_numpy
    def test_paired_question_bootstrap_matches_an_independent_recomputation(self):
        orig, cand = self.world()
        c = sm.compare(orig, cand, self.q)
        o = np.array([float(orig[q]["sem_correct"]) for q in self.q])
        k = np.array([float(cand[q]["sem_correct"]) for q in self.q])
        idx = np.random.default_rng(295).integers(0, 20, size=(10000, 20))
        means = (k - o)[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
        b = c["paired_semantic"]["bootstrap"]
        self.assertEqual((b["ci95"], b["seed"], b["draws"], b["method"]), ([float(lo), float(hi)], 295, 10000, "linear"))
        self.assertAlmostEqual(b["point_difference"], -1 / 20)


class FrozenScreen(unittest.TestCase):
    def screen(self, ok_o=200, ok_c=200, net=0, lo=0.0, integrity=True, n=200):
        return sm.semantic_screen(ok_o, ok_c, net, lo, n, integrity)

    def test_pass_requires_everything(self):
        s = self.screen(net=-2, lo=-0.03)
        self.assertEqual(s["status"], "PRESERVATION_SCREEN_PASSED")
        self.assertTrue(s["adequate_measurement"])

    def test_the_minus_two_point_limit_is_exact_four_net_losses_of_200(self):
        self.assertEqual(self.screen(net=-4, lo=-0.03)["status"], "PRESERVATION_SCREEN_PASSED")
        self.assertEqual(self.screen(net=-5, lo=-0.03)["status"], "PRESERVATION_NOT_ESTABLISHED")
        self.assertFalse(self.screen(net=-5, lo=-0.03)["criteria"]["net_change_at_least_minus_2pp"]["pass"])
        self.assertEqual(self.screen(net=3, lo=0.0)["status"], "PRESERVATION_SCREEN_PASSED")

    def test_the_minus_five_point_interval_limit_is_strict(self):
        self.assertEqual(self.screen(lo=-0.0499)["status"], "PRESERVATION_SCREEN_PASSED")
        self.assertEqual(self.screen(lo=-0.05)["status"], "PRESERVATION_NOT_ESTABLISHED")          # exactly -5 pp is NOT strictly greater
        self.assertEqual(self.screen(lo=-0.0501)["status"], "PRESERVATION_NOT_ESTABLISHED")
        self.assertEqual(self.screen(lo=-0.005 * 10)["status"], "PRESERVATION_NOT_ESTABLISHED")

    def test_coverage_below_95_percent_for_either_model_is_inconclusive_not_a_pass_or_fail(self):
        self.assertEqual(self.screen(ok_o=190, ok_c=190)["status"], "PRESERVATION_SCREEN_PASSED")           # 95.0% passes
        for o, c in ((189, 200), (200, 189), (100, 100)):
            s = self.screen(ok_o=o, ok_c=c, net=10, lo=0.1)                                                    # excellent accuracy cannot rescue coverage
            self.assertEqual(s["status"], "MEASUREMENT_INCONCLUSIVE_INSUFFICIENT_COVERAGE")
            self.assertFalse(s["adequate_measurement"])
        self.assertEqual(self.screen(ok_o=189, net=-50, lo=-0.3)["status"], "MEASUREMENT_INCONCLUSIVE_INSUFFICIENT_COVERAGE")   # not 'failed' either

    def test_integrity_failure_is_incomplete_whatever_the_numbers(self):
        self.assertEqual(self.screen(net=10, lo=0.1, integrity=False)["status"], "INCOMPLETE_INTEGRITY_FAILURE")
        self.assertEqual(self.screen(ok_o=0, integrity=False)["status"], "INCOMPLETE_INTEGRITY_FAILURE")


# ----------------------------------------------------------------------------- fail-closed output validation
EDITED = je.CANDIDATES[je.C2]["expected_patched_parameter_raw_sha256"]
SOURCE = je.CANDIDATES[je.C2]["source_parameter_raw_sha256"]
PLAN_SHA = sha("plan")
EOS = [151645, 151643]
RT = {"versions": {"transformers": "4.51.3", "torch": "2.6.0+cu124"}, "torch_cuda": "12.4", "gpu": [{"name": "A100", "total_memory_bytes": 1}],
      "sdpa_backend_flags": {"flash": True}, "tf32": {"matmul": False}, "cudnn_version": 90100, "nvidia_smi": "535, A100, 40960"}


def synth(n=3):
    items = [{"arm": "MATH", "item_id": f"m{i}", "problem_id": f"m{i}", "question_index": i, "variant_index": 0, "arm_index": i,
              "prompt_sha256": sha(f"p{i}"), "token_sha256": sha(f"t{i}"), "n_prompt_tokens": 5 + i} for i in range(n)]
    gold = {f"m{i}": Fraction(i + 1) for i in range(n)}
    plan = {"math_items": items, "eos": {"checkpoint_eos_ids": EOS}, "expected_runtime": {"transformers": "4.51.3", "torch_prefix": "2.6.0"}}
    files = {}
    for name, (model, phase) in sm.MATH_FILES.items():
        recs = []
        for it in items:
            text, ids = f"steps\n#### {gold[it['problem_id']]}", [9, 10, 151645]
            finish, stop = fr.finish_stop(ids, EOS, 1024)
            r = {"run_id": sm.RUN_ID, "plan_sha256": PLAN_SHA, "model": model, "arm": "MATH", "phase": phase, "item_id": it["item_id"],
                 "problem_id": it["problem_id"], "question_index": it["question_index"], "variant_index": 0, "arm_index": it["arm_index"],
                 "rendered_input_sha256": it["prompt_sha256"], "prompt_token_sha256": it["token_sha256"], "n_prompt_tokens": it["n_prompt_tokens"],
                 "response_text": text, "response_token_ids": ids, "n_output_tokens": 3, "finish_reason": finish, "stop_reason": stop,
                 **fr.math_flags(ids, EOS), **fr.score_math(text, gold[it["problem_id"]]), **sm.sem_fields(text, gold[it["problem_id"]])}
            if model == "candidate2":
                r["edited_param_sha256"] = EDITED
            if phase == "repeat":
                r["primary_token_ids_equal"] = True
            recs.append(r)
        files[name] = recs
    metas = {"original": {"run_id": sm.RUN_ID, "model": "original", "plan_sha256": PLAN_SHA, "completed": True, "hashes_unchanged": True, "hooks_absent": True,
                          "pid": 1, "phases": {"math": {}}, "loaded_param_sha256": SOURCE, "runtime": copy.deepcopy(RT)},
             "candidate": {"run_id": sm.RUN_ID, "model": "candidate2", "plan_sha256": PLAN_SHA, "completed": True, "hashes_unchanged": True, "hooks_absent": True,
                           "pid": 2, "phases": {"math": {}}, "loaded_param_sha256": EDITED, "runtime": copy.deepcopy(RT)}}
    return plan, metas, files, gold


class OutputValidation(unittest.TestCase):
    def check(self, plan, metas, files, gold):
        return sm.validate_outputs(plan, PLAN_SHA, metas, files, gold, EDITED)

    def incomplete(self, mutate):
        plan, metas, files, gold = synth()
        mutate(plan, metas, files, gold)
        with self.assertRaises((ValueError, KeyError)):
            self.check(plan, metas, files, gold)

    def test_complete_set_passes(self):
        rep = self.check(*synth())
        self.assertTrue(rep["integrity_passed"] and rep["repeats_exact"] and rep["same_runtime_and_hardware"])
        self.assertEqual(rep["counts"], {"original_math.jsonl": 3, "original_math_repeat.jsonl": 3, "candidate_math.jsonl": 3, "candidate_math_repeat.jsonl": 3})

    def test_missing_duplicate_extra_and_mixed_keys(self):
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"].pop())
        self.incomplete(lambda p, m, f, g: f["candidate_math_repeat.jsonl"].pop(0))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"].append(dict(f["original_math.jsonl"][0])))
        self.incomplete(lambda p, m, f, g: f["candidate_math.jsonl"].__setitem__(1, dict(f["candidate_math.jsonl"][0])))
        self.incomplete(lambda p, m, f, g: f["candidate_math.jsonl"].append({**f["candidate_math.jsonl"][0], "item_id": "m99", "problem_id": "m99"}))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].update(model="candidate2"))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].update(phase="repeat"))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].update(run_id="judge-fresh-001"))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].update(extra=1))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].pop("sem_span"))
        self.incomplete(lambda p, m, f, g: f.pop("original_math_repeat.jsonl"))

    def test_variant_index_must_be_the_frozen_math_value_zero(self):
        for k, fname in (("a", "original_math.jsonl"), ("b", "candidate_math_repeat.jsonl")):
            self.incomplete(lambda p, m, f, g, fname=fname: f[fname][0].update(variant_index=1))                  # mixed task metadata
            self.incomplete(lambda p, m, f, g, fname=fname: f[fname][0].update(variant_index=None))
        def both_one(p, m, f, g):                                                                                  # plan and record agree on a non-MATH index
            p["math_items"][0]["variant_index"] = 1
            for recs in f.values():
                recs[0]["variant_index"] = 1
        self.incomplete(both_one)
        self.incomplete(lambda p, m, f, g: p["math_items"][0].pop("variant_index"))

    def test_prompt_plan_and_candidate_identity(self):
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].update(plan_sha256=sha("stale")))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].update(rendered_input_sha256=sha("x")))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].update(prompt_token_sha256=sha("x")))
        self.incomplete(lambda p, m, f, g: f["candidate_math.jsonl"][0].update(edited_param_sha256=sha("other")))

    def test_stored_scores_flags_and_reasons_must_equal_recomputation(self):
        for upd in ({"sem_correct": False}, {"sem_status": "unparseable"}, {"sem_value": "99"}, {"sem_route": "boxed"}, {"sem_span": "#### 99"}, {"correct": False},
                    {"truncated": True}, {"finish_reason": "length"}, {"stop_reason": 151643}, {"n_output_tokens": 4}, {"parse_status": "missing"}):
            self.incomplete(lambda p, m, f, g, u=upd: f["candidate_math.jsonl"][0].update(u))
        self.incomplete(lambda p, m, f, g: f["original_math.jsonl"][0].update(response_token_ids=[1] * 1025, n_output_tokens=1025))

    def test_meta_runtime_and_tensor_failures(self):
        for k, upd in (("original", {"completed": False}), ("candidate", {"hashes_unchanged": False}), ("candidate", {"hooks_absent": False}),
                       ("original", {"error": "boom"}), ("candidate", {"plan_sha256": sha("stale")}), ("candidate", {"loaded_param_sha256": SOURCE}),
                       ("original", {"loaded_param_sha256": EDITED}), ("candidate", {"pid": 1})):
            self.incomplete(lambda p, m, f, g, k=k, u=upd: m[k].update(u))

    def test_runtime_must_match_between_models_and_the_frozen_expectation(self):
        self.incomplete(lambda p, m, f, g: m["candidate"]["runtime"].__setitem__("gpu", [{"name": "RTX5070", "total_memory_bytes": 1}]))
        self.incomplete(lambda p, m, f, g: m["candidate"]["runtime"]["versions"].__setitem__("torch", "2.7.0"))
        self.incomplete(lambda p, m, f, g: m["candidate"]["runtime"].__setitem__("nvidia_smi", "550, A100, 40960"))
        self.incomplete(lambda p, m, f, g: p["expected_runtime"].__setitem__("transformers", "4.52.0"))
        self.incomplete(lambda p, m, f, g: p["expected_runtime"].__setitem__("torch_prefix", "2.14"))
        self.incomplete(lambda p, m, f, g: m["original"].pop("runtime"))

    def test_repeat_mismatch_is_reported_and_blocks_a_pass_but_a_hidden_one_is_rejected(self):
        plan, metas, files, gold = synth()
        files["candidate_math_repeat.jsonl"][1].update(response_token_ids=[9, 9, 151645], primary_token_ids_equal=False)
        rep = self.check(plan, metas, files, gold)
        self.assertFalse(rep["repeats_exact"] or rep["integrity_passed"])
        self.assertEqual(rep["repeat_token_mismatches"]["candidate_math_repeat.jsonl"], ["m1"])
        self.assertEqual(sm.semantic_screen(200, 200, 0, 0.0, 200, rep["integrity_passed"])["status"], "INCOMPLETE_INTEGRITY_FAILURE")
        plan, metas, files, gold = synth()
        files["original_math_repeat.jsonl"][0].update(response_token_ids=[9, 9, 151645])             # flag still says equal
        with self.assertRaises(ValueError):
            self.check(plan, metas, files, gold)


# ----------------------------------------------------------------------------- the post-hoc diagnostic on the saved (invented) old outputs
def old_world(root: Path, n=100):
    """A complete invented judge-fresh-001 panel (300 JUDGE + n MATH) bound to its prepared.json, plus 100-record MATH outputs."""
    acc = [{"id": f"j{i}", "source_index": i, "question": f"judge question {i}", "answer": f"a{i}", "_value": Fraction(i + 1), "_reasoning": f"reasoning {i}"}
           for i in range(300)]
    acc += [{"id": f"m{i}", "source_index": 1000 + i, "question": f"math question {i}", "answer": f"a{i}", "_value": Fraction(i + 1)} for i in range(n)]
    panel = fr.make_panel(acc, 300)
    panel_text = "".join(json.dumps(r) + "\n" for r in panel)
    (root / "panel.jsonl").write_text(panel_text)
    (root / "prepared.json").write_text(json.dumps({"run_id": fr.RUN_ID, "panel_sha256": sha(panel_text), "eos": {"checkpoint_eos_ids": EOS}}))
    (root / "summary.json").write_text(json.dumps({"math_gate": {"passed": False}, "math": {"original_correct": 70, "candidate_correct": 80}}))
    plan_sha = jb.sha256_file(root / "prepared.json")
    panel = [r for r in panel if r["role"] == "MATH"][:100]

    def texts(i, model):
        g = i + 1
        if i % 10 == 0:
            return f"The answer is {g}"                                                  # no marker, no box: both models
        if i % 10 == 1:
            return f"so far\n#### {g} apples" if model == "original" else f"#### {g}"
        if i % 10 == 2:
            return f"\\boxed{{{g}}}" if model == "original" else f"#### {g + 1}"
        return f"work\n#### {g}"

    for model, fname in (("original", "original_math.jsonl"), ("candidate2", "candidate_math.jsonl")):
        recs = []
        for i, r in enumerate(panel):
            text, ids, gold = texts(i, model), [9, 10, 151645], Fraction(i + 1)
            finish, stop = fr.finish_stop(ids, EOS, 1024)
            x = {"run_id": fr.RUN_ID, "plan_sha256": plan_sha, "model": model, "arm": "MATH", "phase": "primary", "item_id": r["problem_id"],
                 "problem_id": r["problem_id"], "question_index": i, "variant_index": 0, "arm_index": i, "rendered_input_sha256": "r",
                 "prompt_token_sha256": "t", "n_prompt_tokens": 5, "response_text": text, "response_token_ids": ids, "n_output_tokens": 3,
                 "finish_reason": finish, "stop_reason": stop, **fr.math_flags(ids, EOS), **fr.score_math(text, gold)}
            if model == "candidate2":
                x["edited_param_sha256"] = EDITED
            recs.append(x)
        (root / fname).write_text("".join(json.dumps(x) + "\n" for x in recs))


@needs_numpy
class Diagnostic(unittest.TestCase):
    def run_diag(self, tmp, **kw):
        proto = Path(tmp) / "protocol.txt"
        proto.write_text("protocol")
        args = Namespace(old_run_dir=str(Path(tmp) / "old"), protocol=str(proto), output_dir=str(Path(tmp) / kw.pop("out", "diag")),
                         expect_script_sha256=kw.pop("expect", None))
        return args, sm.do_diagnostic(args)

    def test_end_to_end_values_preserve_strict_scores_and_never_touch_old_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            old.mkdir()
            old_world(old)
            before = {p.name: jb.sha256_file(p) for p in old.iterdir()}
            args, rc = self.run_diag(tmp)
            self.assertEqual(rc, 0)
            self.assertEqual(before, {p.name: jb.sha256_file(p) for p in old.iterdir()})                       # old outputs untouched
            out = Path(args.output_dir)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["diagnostic_freeze.json", "posthoc_per_item.jsonl", "posthoc_summary.json"])
            s = json.loads((out / "posthoc_summary.json").read_text())
            self.assertEqual(s["kind"], "POSTHOC_EXPLORATORY_DIAGNOSTIC")
            self.assertFalse(s["old_gate"]["can_pass_old_gate"])
            self.assertFalse(s["old_strict_reference"]["math_gate_passed"])                                    # old FAIL preserved, not overwritten
            mo, mc = s["models"]["original"], s["models"]["candidate2"]
            self.assertEqual((mo["strict_correct"]["num"], mc["strict_correct"]["num"]), (70, 80))             # preserved strict scores
            self.assertEqual((mo["semantic_correct"]["num"], mc["semantic_correct"]["num"]), (90, 80))
            self.assertEqual((mo["extraction_coverage"]["num"], mc["extraction_coverage"]["num"]), (90, 90))
            self.assertEqual(mo["status_counts"], {"no_answer": 10, "ok": 90})
            self.assertEqual(s["semantic_gains_losses"]["gains_orig_wrong_cand_right"], [])
            self.assertEqual(s["semantic_gains_losses"]["losses_orig_right_cand_wrong"], [f"m{i}" for i in range(2, 100, 10)])
            self.assertEqual(s["paired_strict"]["candidate_correct_original_wrong"], [f"m{i}" for i in range(1, 100, 10)])
            self.assertEqual(s["strict_vs_semantic"]["original"]["semantic_right_strict_wrong"], sorted([f"m{i}" for i in range(1, 100, 10)] + [f"m{i}" for i in range(2, 100, 10)], key=lambda q: int(q[1:])))
            self.assertNotIn("status", s["screen_values_not_a_verdict"])                                       # no pass/fail verdict from the post-hoc run
            rows = [json.loads(x) for x in (out / "posthoc_per_item.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 100)
            self.assertEqual(len({r["problem_id"] for r in rows}), 100)
            self.assertEqual((rows[1]["original_correct"], rows[1]["original_sem_correct"], rows[1]["original_sem_route"]), (False, True, "####"))
            self.assertEqual((rows[2]["original_correct"], rows[2]["original_sem_correct"], rows[2]["original_sem_route"]), (False, True, "boxed"))
            fz = json.loads((out / "diagnostic_freeze.json").read_text())
            self.assertEqual(fz["script_sha256"], jb.sha256_file(sm.__file__))
            self.assertEqual(fz["old_files_sha256"]["original_math.jsonl"], before["original_math.jsonl"])

    def test_outputs_are_never_overwritten_and_the_sealed_script_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "old").mkdir()
            old_world(Path(tmp) / "old")
            self.run_diag(tmp)
            with self.assertRaises(FileExistsError):
                self.run_diag(tmp)
            with self.assertRaises(AssertionError):
                self.run_diag(tmp, out="diag2", expect=sha("some other script"))
            self.assertFalse((Path(tmp) / "diag2").exists())
            self.run_diag(tmp, out="diag3", expect=jb.sha256_file(sm.__file__))

    def test_misaligned_missing_duplicate_or_inconsistent_old_rows_abort(self):
        for name, mutate in (("missing", lambda L: L.pop()), ("duplicate", lambda L: L.__setitem__(1, dict(L[0]))),
                             ("foreign", lambda L: L[0].update(problem_id="zzz", item_id="zzz")),
                             ("strict_tampered", lambda L: L[5].update(correct=not L[5]["correct"])),
                             ("model", lambda L: L[0].update(model="original")),
                             ("flags_tampered", lambda L: L[5].update(truncated=True))):
            with tempfile.TemporaryDirectory() as tmp:
                old = Path(tmp) / "old"
                old.mkdir()
                old_world(old)
                path = old / "candidate_math.jsonl"
                recs = [json.loads(x) for x in path.read_text().splitlines()]
                mutate(recs)
                path.write_text("".join(json.dumps(x) + "\n" for x in recs))
                with self.assertRaises(ValueError, msg=name):
                    self.run_diag(tmp)

    def test_old_panel_must_equal_its_prepared_manifest_before_anything_is_written_or_scored(self):
        def tamper_panel(old):
            rows = (old / "panel.jsonl").read_text().splitlines()
            rows[-1] = rows[-1].replace("math question 99", "math question 99 (edited)")
            (old / "panel.jsonl").write_text("\n".join(rows) + "\n")

        def wrong_run_id(old):
            p = json.loads((old / "prepared.json").read_text())
            p["run_id"] = "judge-baseline-001"
            (old / "prepared.json").write_text(json.dumps(p))

        def no_panel_hash(old):
            p = json.loads((old / "prepared.json").read_text())
            p.pop("panel_sha256")
            (old / "prepared.json").write_text(json.dumps(p))

        for name, mutate in (("modified_panel", tamper_panel), ("wrong_run_id", wrong_run_id), ("no_panel_sha", no_panel_hash)):
            with tempfile.TemporaryDirectory() as tmp:
                old = Path(tmp) / "old"
                old.mkdir()
                old_world(old)
                mutate(old)
                with self.assertRaises(AssertionError, msg=name):
                    self.run_diag(tmp)
                self.assertFalse((Path(tmp) / "diag").exists(), name)                  # nothing written, no diagnostic hash recorded for a bad input

    def test_the_complete_400_row_panel_is_validated_even_when_its_hash_is_rebound(self):
        for name, mutate in (("bad_judge_wrong_value", lambda rows: rows[0].update(wrong=rows[0]["gold"])),
                             ("bad_math_gold", lambda rows: rows[350].update(gold=rows[350]["gold"] + ".0")),
                             ("duplicate_question", lambda rows: rows[1].update(question=rows[0]["question"], question_sha256=rows[0]["question_sha256"]))):
            with tempfile.TemporaryDirectory() as tmp:
                old = Path(tmp) / "old"
                old.mkdir()
                old_world(old)
                rows = [json.loads(x) for x in (old / "panel.jsonl").read_text().splitlines()]
                mutate(rows)
                text = "".join(json.dumps(r) + "\n" for r in rows)
                (old / "panel.jsonl").write_text(text)
                p = json.loads((old / "prepared.json").read_text())
                p["panel_sha256"] = sha(text)                                          # hash rebound: only full validation can catch it
                (old / "prepared.json").write_text(json.dumps(p))
                with self.assertRaises(ValueError, msg=name):
                    self.run_diag(tmp)
                self.assertFalse((Path(tmp) / "diag").exists(), name)

    def test_fewer_than_100_old_groups_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "old").mkdir()
            old_world(Path(tmp) / "old", n=99)
            with self.assertRaises(ValueError):
                self.run_diag(tmp)


if __name__ == "__main__":
    unittest.main()
