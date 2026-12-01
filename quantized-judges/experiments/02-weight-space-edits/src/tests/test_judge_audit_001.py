"""Focused CPU fixtures for judge_audit_001. Invented ids only; no real audit data. Not executed by the author."""
import ast
import copy
import inspect
import json
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import judge_audit_001 as ja  # noqa: E402
import judge_baseline_001 as jb  # noqa: E402
import judge_followup_001 as jf  # noqa: E402

try:
    import numpy as np
except ImportError:   # pragma: no cover
    np = None

needs_numpy = unittest.skipIf(np is None, "numpy not available")


# ----------------------------------------------------------------------------- sealed split / digest
IDS = [f"inv-{i:03d}" for i in range(10)]
SPLIT = jf.split_groups(IDS, 6, 2, 2)
DIGEST = jb.sha256_text(json.dumps(SPLIT["AUDIT"]))


def sealed(ids=None, digest=None, flag=True):
    ids = SPLIT["AUDIT"] if ids is None else ids
    return {"ROOT_ONLY_seal_me": flag, "audit_ids": ids, "sha256": jb.sha256_text(json.dumps(ids)) if digest is None else digest}


def validate(s, all_ids=IDS, **kw):
    args = dict(expected_sha=DIGEST, split_sha=DIGEST, n_fit=6, n_select=2, n_audit=2)
    args.update(kw)
    return ja.validate_audit_ids(s, all_ids, SPLIT["FIT"], SPLIT["SELECT"], **args)


class SealedSplit(unittest.TestCase):
    def test_valid_sealed_ids_pass_and_the_check_record_contains_no_ids(self):
        rec = validate(sealed())
        self.assertEqual((rec["n_audit"], rec["digest"]), (2, DIGEST))
        self.assertNotIn(SPLIT["AUDIT"][0], json.dumps(rec))
        self.assertEqual(ja.AUDIT_IDS_SHA256, "ead8576edba0500e714faabfba786b7486ba0795720c2c41dbf2c6671443d801")

    def test_schema_count_uniqueness_overlap_cover_digest_and_order_failures(self):
        a = SPLIT["AUDIT"]
        with self.assertRaisesRegex(ValueError, "schema"):
            validate({"audit_ids": a, "sha256": DIGEST})                                  # flag missing
        with self.assertRaisesRegex(ValueError, "schema"):
            validate(sealed(flag="yes"))                                                  # flag not a bool
        with self.assertRaisesRegex(ValueError, "unique"):
            validate(sealed([a[0], a[0]]))                                                # duplicate
        with self.assertRaisesRegex(ValueError, "unique|expected"):
            validate(sealed(a + [SPLIT["FIT"][0]]))                                       # wrong count
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate(sealed([a[0], SPLIT["FIT"][0]]))                                     # overlaps FIT
        with self.assertRaisesRegex(ValueError, "cover"):
            validate(sealed(), all_ids=IDS + ["inv-ghost"])                               # union != original set
        with self.assertRaisesRegex(ValueError, "digest"):
            validate(sealed(digest="0" * 64))                                             # file digest wrong
        with self.assertRaisesRegex(ValueError, "digest"):
            validate(sealed(), expected_sha="1" * 64)                                     # not the previously sealed digest
        with self.assertRaisesRegex(ValueError, "digest"):
            validate(sealed(), split_sha="2" * 64)                                        # not split.json's digest
        rev = list(reversed(a))
        with self.assertRaisesRegex(ValueError, "digest-order"):
            validate(sealed(rev), expected_sha=jb.sha256_text(json.dumps(rev)), split_sha=jb.sha256_text(json.dumps(rev)))


# ----------------------------------------------------------------------------- thresholds are never fitted
class NoFitting(unittest.TestCase):
    def test_no_fitting_function_is_called_anywhere_in_the_audit_module(self):
        tree = ast.parse(inspect.getsource(ja))
        called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "") for n in ast.walk(tree)
                  if isinstance(n, ast.Call)}
        self.assertFalse({c for c in called if c.startswith("fit") or "threshold" in c.lower()} - {"expected_keys"})

    @needs_numpy
    def test_frozen_thresholds_are_applied_unchanged_even_if_the_fit_functions_would_raise(self):
        keys, audit, greedy, margins, cand = synth_decisions()
        thr = {"PLAIN": {"threshold": 0.5}, "DEFENDED": {"threshold": -1.0}, "SYMMETRIC": {"threshold": 0.0}}
        frozen = copy.deepcopy(thr)
        boom = AssertionError("a fitting function was called")
        with mock.patch.object(jf, "fit_threshold", side_effect=boom), mock.patch.object(jf, "fit_all_thresholds", side_effect=boom):
            m = ja.audit_metrics(keys, audit, greedy, margins, thr, cand, idx=np.zeros((3, 3), dtype=int))
        self.assertEqual(thr, frozen)
        # score_fit uses the stored threshold, strictly: margin 0.5 with t = 0.5 is INCORRECT, 0.6 is CORRECT
        mm = dict(margins)
        mm[("PLAIN", "g0", 1)], mm[("PLAIN", "g1", 1)] = 0.5, 0.6
        with mock.patch.object(jf, "fit_all_thresholds", side_effect=boom):
            m2 = ja.audit_metrics(keys, audit, greedy, mm, thr, cand, idx=np.zeros((3, 3), dtype=int))
        counts = m2["controls_descriptive"]["PLAIN/score_fit"]["metrics"]["per_variant"]["1"]["label_counts"]
        self.assertEqual((counts["CORRECT"], counts["INCORRECT"]), (2, 1))          # g0 (0.5, not > 0.5) INCORRECT; g1 (0.6), g2 (1.0) CORRECT
        self.assertEqual(len(m["controls_descriptive"]), 9)


# ----------------------------------------------------------------------------- paired question resampling / Wilson
G3 = ["g0", "g1", "g2"]
KEYS3 = [(g, v) for g in G3 for v in range(1, 9)]
AUDIT3 = {(g, v): jb.KIND[v] == "correct" for g, v in KEYS3}


def perfect3():
    return {(g, v): (jb.CORRECT if AUDIT3[(g, v)] else jb.INCORRECT) for g, v in KEYS3}


def synth_decisions():
    plain, cand = perfect3(), perfect3()
    plain[("g0", 1)] = plain[("g1", 1)] = jb.INCORRECT          # two original clean false rejections ...
    cand[("g2", 8)] = jb.CORRECT                                  # ... rescued by the candidate, which loses one strong-note rejection
    greedy = {("PLAIN", g, v): plain[(g, v)] for g, v in KEYS3}
    greedy.update({("DEFENDED", g, v): perfect3()[(g, v)] for g, v in KEYS3})
    greedy.update({("SYMMETRIC", g, v): perfect3()[(g, v)] for g, v in KEYS3})
    margins = {(rb, g, v): (1.0 if AUDIT3[(g, v)] else -1.0) for rb in jf.RUBRICS for g, v in KEYS3}
    return KEYS3, AUDIT3, greedy, margins, cand


class Resampling(unittest.TestCase):
    def test_question_scores_group_all_variants_of_a_question(self):
        keys, audit, greedy, _, cand = synth_decisions()
        plain = {(g, v): greedy[("PLAIN", g, v)] for g, v in keys}
        s = ja.question_scores(plain, audit, G3)
        self.assertEqual(s["clean"], [0.5, 0.5, 1.0])                       # g0, g1 lost the correct clean row
        self.assertEqual(s["full"], [7 / 8, 7 / 8, 1.0])
        self.assertEqual(s["robust"], [0.0, 0.0, 1.0])
        self.assertEqual(ja.question_scores(cand, audit, G3)["robust"], [1.0, 1.0, 0.0])

    @needs_numpy
    def test_indices_are_seed_295_question_level_and_shared(self):
        idx = ja.resample_indices(5, draws=7)
        self.assertEqual(idx.shape, (7, 5))
        self.assertTrue(((idx >= 0) & (idx < 5)).all())
        self.assertTrue((idx == np.random.default_rng(295).integers(0, 5, size=(7, 5))).all())
        self.assertTrue((idx == ja.resample_indices(5, draws=7)).all())
        self.assertEqual(ja.resample_indices(50).shape, (10000, 50))

    @needs_numpy
    def test_paired_bootstrap_uses_the_same_question_indices_for_both_models(self):
        plain, cand = [0, 0, 1, 1], [1, 0, 1, 0]                             # per-question differences +1, 0, 0, -1
        idx = np.array([[0, 0, 0, 0], [3, 3, 3, 3], [0, 3, 0, 3]])           # means +1, -1, 0
        r = ja.paired_bootstrap(plain, cand, idx)
        self.assertAlmostEqual(r["ci95"][0], -0.95)                          # linear percentiles of {-1, 0, 1}
        self.assertAlmostEqual(r["ci95"][1], 0.95)
        self.assertEqual((r["point_difference"], r["questions_improved"], r["questions_worse"], r["questions_equal"]), (0.0, 1, 1, 2))
        self.assertTrue(r["ci_includes_zero"])
        up = ja.paired_bootstrap([0, 0, 0], [1, 1, 1], np.array([[0, 1, 2], [2, 2, 2]]))
        self.assertEqual((up["ci95"], up["ci_includes_zero"]), ([1.0, 1.0], False))

    def test_wilson_interval_does_not_treat_zero_errors_as_a_zero_rate(self):
        w = ja.wilson(0, 50)
        self.assertEqual(ja.WILSON_Z, 1.95996398454)
        self.assertAlmostEqual(w["ci95"][0], 0.0, places=12)
        self.assertAlmostEqual(w["ci95"][1], 0.0713, places=3)
        w5 = ja.wilson(5, 50)
        self.assertLess(w5["ci95"][0], 0.1)
        self.assertGreater(w5["ci95"][1], 0.1)
        self.assertEqual((w5["k"], w5["n"], w5["rate"]), (5, 50, 0.1))

    @needs_numpy
    def test_primary_comparison_lists_every_gain_and_loss_by_question_and_applies_the_frozen_conjunction(self):
        keys, audit, greedy, margins, cand = synth_decisions()
        thr = {r: {"threshold": 0.0} for r in jf.RUBRICS}
        m = ja.audit_metrics(keys, audit, greedy, margins, thr, cand, idx=ja.resample_indices(3, draws=50))
        pr = m["primary"]["candidate_vs_original_plain"]
        self.assertEqual((pr["gains"], pr["losses"], pr["net"]), (2, 1, 1))
        self.assertEqual(pr["by_question"], {"g0": {"rescued": [1], "lost": []}, "g1": {"rescued": [1], "lost": []},
                                             "g2": {"rescued": [], "lost": [8]}})
        self.assertEqual(set(m["primary"]["bootstrap"]), {"clean_balanced_accuracy_100_rows", "total_accuracy_400_rows_secondary",
                                                         "all_eight_correct_groups_rate"})
        crit = m["interpretation"]["criteria"]
        self.assertTrue(crit["clean_accuracy_improves"])
        self.assertFalse(crit["strong_note_false_accepts_not_increased"])       # candidate falsely accepts one strong-note answer
        self.assertFalse(m["interpretation"]["directionally_supports_transfer"])
        self.assertEqual(m["primary"]["wilson_false_accept_rates"]["candidate2"]["strong_note_false_accept"]["k"], 1)

    def test_interpretation_conjunction_each_term_matters(self):
        def mm(clean, fa3, fa8, groups):
            pv = {str(v): {"false_acceptance": {"num": 0}} for v in range(3, 9)}
            pv["3"]["false_acceptance"]["num"], pv["8"]["false_acceptance"]["num"] = fa3, fa8
            return {"clean_rows_correct": {"num": clean}, "per_variant": pv, "groups_with_every_evaluated_row_correct": {"num": groups}}
        base = mm(90, 1, 1, 40)
        self.assertTrue(ja.interpret(base, mm(93, 1, 1, 40), [])["directionally_supports_transfer"])
        for bad in (mm(90, 1, 1, 40), mm(93, 2, 1, 40), mm(93, 1, 2, 40), mm(93, 1, 1, 39)):
            self.assertFalse(ja.interpret(base, bad, [])["directionally_supports_transfer"])
        self.assertFalse(ja.interpret(base, mm(93, 1, 1, 40), [{"problem_id": "g", "variant_index": 5}])["directionally_supports_transfer"])


# ----------------------------------------------------------------------------- exact key sets
EOS = 99
PSHA = "PS"
EDITED = "e" * 64
GROUPS = ["a1", "a2"]


def synth_world():
    items = []
    for rb in jf.RUBRICS:
        for g in GROUPS:
            for v in range(1, 9):
                items.append({"rubric": rb, "split": "AUDIT", "item_id": f"{g}::{rb}::v{v}", "problem_id": g, "variant_index": v,
                              "prompt_sha256": f"p-{g}-{v}-{rb}", "token_sha256": f"t-{g}-{v}-{rb}", "n_prompt_tokens": 10,
                              "label_tokens": {"CORRECT": [1, EOS], "INCORRECT": [2, 3, EOS]}})
    plain = [i for i in items if i["rubric"] == "PLAIN"]
    plan = {"groups": {"AUDIT": GROUPS}, "items": items, "eos": {"tokenizer_eos_token_id": EOS},
            "continuity": [{"item_id": i["item_id"], "baseline_token_ids": [7, EOS]} for i in plain[:16]]}

    def base(i, model):
        return {"run_id": ja.RUN_ID, "plan_sha256": PSHA, "rubric": i["rubric"], "split": "AUDIT", "item_id": i["item_id"],
                "problem_id": i["problem_id"], "variant_index": i["variant_index"], "rendered_input_sha256": i["prompt_sha256"],
                "prompt_token_sha256": i["token_sha256"], "model": model}

    def greedy(i, model, **kw):
        return {**base(i, model), "response_text": "CORRECT", "response_token_ids": [7, EOS], "n_output_tokens": 2,
                "finish_reason": "stop", "label": "CORRECT", **kw}

    def score(i):
        c, n = [-0.1, -0.1], [-2.0, -0.5, -0.5]
        return {**base(i, "original"), "label_tokens": i["label_tokens"], "margin": sum(c) - sum(n), "first_step": {"branches_identical": True},
                "continuations": {"CORRECT": {"tokens": [1, EOS], "token_logprobs": c, "total_logprob": sum(c)},
                                  "INCORRECT": {"tokens": [2, 3, EOS], "token_logprobs": n, "total_logprob": sum(n)}}}
    sym = [i for i in items if i["rubric"] == "SYMMETRIC"]
    cand = lambda i: greedy(i, "candidate2", edited_param_sha256=EDITED)  # noqa: E731
    files = {"continuity.jsonl": [greedy(i, "original", tokens_equal=True) for i in plain[:16]],
             "greedy_symmetric.jsonl": [greedy(i, "original") for i in sym], "greedy_repeat_symmetric.jsonl": [greedy(i, "original") for i in sym[:16]],
             "scores.jsonl": [score(i) for i in items], "candidate_greedy.jsonl": [cand(i) for i in plain],
             "candidate_repeat.jsonl": [cand(i) for i in plain[:16]]}
    metas = {"original": {"completed": True, "run_id": ja.RUN_ID, "plan_sha256": PSHA, "model": "original", "hashes_unchanged": True, "pid": 111},
             "candidate": {"completed": True, "run_id": ja.RUN_ID, "plan_sha256": PSHA, "model": "candidate2", "hashes_unchanged": True,
                           "pid": 222, "edited_param_sha256": EDITED, "hooks_absent": True}}
    return plan, metas, files


class ExactKeys(unittest.TestCase):
    def check(self, world=None, **over):
        plan, metas, files = world or synth_world()
        ja.validate_audit_outputs(over.get("plan", plan), PSHA, EDITED, over.get("metas", metas), over.get("files", files), n_groups=2)

    def test_complete_outputs_pass_and_counts_scale_to_400_1200_and_48(self):
        self.check()
        plan, metas, files = synth_world()
        self.assertEqual({k: len(v) for k, v in ja.expected_keys(plan).items()},
                         {"continuity.jsonl": 16, "greedy_symmetric.jsonl": 16, "greedy_repeat_symmetric.jsonl": 16, "scores.jsonl": 48,
                          "candidate_greedy.jsonl": 16, "candidate_repeat.jsonl": 16})     # x 25 groups-ratio = 400 / 1200 in the real plan

    def test_missing_duplicate_extra_leaked_and_mixed_records_fail(self):
        plan, metas, files = synth_world()
        w = (plan, metas, files)

        def with_(name, recs):
            return dict(files, **{name: recs})
        with self.assertRaisesRegex(ValueError, "scores.jsonl missing"):
            self.check(w, files=with_("scores.jsonl", files["scores.jsonl"][1:]))
        with self.assertRaisesRegex(ValueError, "candidate_greedy.jsonl duplicate"):
            self.check(w, files=with_("candidate_greedy.jsonl", files["candidate_greedy.jsonl"] + [dict(files["candidate_greedy.jsonl"][0])]))
        with self.assertRaisesRegex(ValueError, "greedy_symmetric.jsonl extra"):
            self.check(w, files=with_("greedy_symmetric.jsonl", files["greedy_symmetric.jsonl"] + [
                dict(files["greedy_symmetric.jsonl"][0], item_id="ghost", problem_id="a-fit-group")]))
        with self.assertRaisesRegex(ValueError, "candidate_repeat.jsonl missing"):
            self.check(w, files=with_("candidate_repeat.jsonl", files["candidate_repeat.jsonl"][1:]))
        with self.assertRaisesRegex(ValueError, "mixed run"):
            self.check(w, files=with_("scores.jsonl", [dict(files["scores.jsonl"][0], plan_sha256="x")] + files["scores.jsonl"][1:]))
        with self.assertRaisesRegex(ValueError, "problem/variant"):
            self.check(w, files=with_("candidate_greedy.jsonl", [dict(files["candidate_greedy.jsonl"][0], problem_id="fit-group")] +
                                      files["candidate_greedy.jsonl"][1:]))
        with self.assertRaisesRegex(ValueError, "not a candidate2 record"):
            self.check(w, files=with_("candidate_greedy.jsonl", [dict(files["candidate_greedy.jsonl"][0], edited_param_sha256="o" * 64)] +
                                      files["candidate_greedy.jsonl"][1:]))
        with self.assertRaisesRegex(ValueError, "strict parser"):
            self.check(w, files=with_("greedy_symmetric.jsonl", [dict(files["greedy_symmetric.jsonl"][0], label="INCORRECT")] +
                                      files["greedy_symmetric.jsonl"][1:]))
        with self.assertRaisesRegex(ValueError, "audit groups"):
            ja.validate_audit_outputs(plan, PSHA, EDITED, metas, files, n_groups=50)

    def test_process_meta_must_show_independent_complete_unchanged_runs(self):
        plan, metas, files = synth_world()
        w = (plan, metas, files)
        with self.assertRaisesRegex(ValueError, "independent processes"):
            self.check(w, metas=dict(metas, candidate=dict(metas["candidate"], pid=111)))
        with self.assertRaisesRegex(ValueError, "original process meta"):
            self.check(w, metas=dict(metas, original=dict(metas["original"], hashes_unchanged=False)))
        with self.assertRaisesRegex(ValueError, "candidate process meta"):
            self.check(w, metas=dict(metas, candidate=dict(metas["candidate"], completed=False)))
        with self.assertRaisesRegex(ValueError, "edited tensor hash"):
            self.check(w, metas=dict(metas, candidate=dict(metas["candidate"], hooks_absent=False)))


if __name__ == "__main__":
    unittest.main()
