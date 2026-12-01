"""Invented CPU-only fixtures; imports never load a model or initialize CUDA."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from analyze_router import threshold, route, metrics, bootstrap, analyze, join_predictions, tier
from prepare_inputs import prepare, opaque, label
from run_router import load_inputs, validate_response


def fixture():
    source, arms = [], {k: [] for k in ("bf16", "primary", "secondary")}
    for group in range(4):
        for variant in range(1, 7):
            text = f"Invented arithmetic group {group}: {variant}+1?"
            row = dict(item_id=f"item-{group}-{variant}", problem_id=f"group-{group}", text=text,
                       prompt_sha256=opaque(text), input_ids=[1, 2, 3], audit_correct=variant % 2 == 1,
                       variant_index=variant)
            source.append(row)
            for arm in arms:
                arms[arm].append(dict(item_id=row["item_id"], problem_id=row["problem_id"],
                                      variant_index=variant, audit_correct=row["audit_correct"],
                                      parsed_label="CORRECT" if row["audit_correct"] else "INCORRECT"))
    return source, arms


class PreparationTests(unittest.TestCase):
    def test_separation_split_identity_and_invalid(self):
        source, arms = fixture()
        arms["primary"][0]["parsed_label"] = "INVALID"
        sanitized, outcomes = prepare(source, arms, 1, 4, 6)
        self.assertEqual(len(sanitized), 24)
        self.assertEqual(sum(r["split"] == "DEV" for r in sanitized), 6)
        self.assertEqual({k for r in sanitized for k in r}, {"id", "group_id", "state", "split"})
        self.assertEqual([r["state"] for r in sanitized], [r["text"] for r in source])
        self.assertFalse(outcomes[0]["correct"]["primary"])
        self.assertFalse(outcomes[0]["valid"]["primary"])
        self.assertTrue(outcomes[0]["correct"]["bf16"])
        for gid in {r["group_id"] for r in sanitized}:
            self.assertEqual(len({r["split"] for r in sanitized if r["group_id"] == gid}), 1)
        reverse, _ = prepare(source[::-1], {k: v[::-1] for k, v in arms.items()}, 1, 4, 6)
        self.assertEqual({r["id"]: r["split"] for r in sanitized}, {r["id"]: r["split"] for r in reverse})

    def test_reject_integrity_failures(self):
        for mutation in ("sha", "duplicate", "variant", "archive_group", "archive_gold", "alias", "gold_type"):
            source, arms = fixture()
            if mutation == "sha": source[0]["text"] += "changed"
            if mutation == "duplicate": arms["bf16"][1]["item_id"] = arms["bf16"][0]["item_id"]
            if mutation == "variant": source[0]["variant_index"] = 2
            if mutation == "archive_group": arms["bf16"][0]["problem_id"] = "wrong"
            if mutation == "archive_gold": arms["bf16"][0]["audit_correct"] = False
            if mutation == "alias": arms["bf16"][0]["parsed_label"] = "yes"
            if mutation == "gold_type": source[0]["audit_correct"] = 1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                prepare(source, arms, 1, 4, 6)

    def test_input_schema_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            row = dict(id="a", group_id="b", state="invented", split="DEV")
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertEqual(load_inputs(path), [row])
            row["gold"] = True
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError): load_inputs(path)

    def test_response_finite(self):
        q = {"n": {"type": "noul"}}
        validate_response({"answers": {"n": {"type": "noul", "noul": .5}}}, q)
        with self.assertRaises(ValueError):
            validate_response({"answers": {"n": {"type": "noul", "noul": float("nan")}}}, q)


class AnalysisTests(unittest.TestCase):
    def test_fixed_dev_quantile_strict_ties_and_invalid(self):
        scores = np.asarray([0., 1., 2., 3., 99., 2.25])
        dev = np.asarray([1, 1, 1, 1, 0, 0], dtype=bool)
        bad = np.zeros(6, dtype=bool)
        cut = threshold(scores, bad, dev, .25)
        self.assertEqual(cut, 2.25)
        self.assertEqual(route(scores, bad, cut).tolist(), [False, False, False, True, True, False])
        bad[-1] = True
        self.assertTrue(route(scores, bad, cut)[-1])
        self.assertTrue(route(scores, bad, None).all())
        self.assertEqual(tier(.749), "easy")
        self.assertEqual(tier(.75), "medium")
        self.assertEqual(tier(3.), "veryhard")

    def test_metrics_and_group_bootstrap(self):
        bf = np.asarray([1, 0, 1, 0], dtype=bool)
        quant = np.asarray([0, 1, 1, 0], dtype=bool)
        selected = np.asarray([1, 0, 0, 0], dtype=bool)
        m = metrics(bf, quant, selected)
        self.assertEqual(m["accuracy"], .75)
        self.assertEqual(m["delta_vs_random"], .25)
        self.assertEqual(m["recoverable_captured"], 1)
        self.assertEqual(m["break_count"], 0)
        self.assertEqual(m["non_escalated_errors"], 1)
        # Two groups with two identical rows each: known bootstrap support.
        ci = bootstrap(np.asarray([1, 1, 0, 0], bool), np.zeros(4, bool), np.ones(4, bool),
                       ["a", "a", "b", "b"], np.asarray([[0, 0], [0, 1], [1, 1]]))
        np.testing.assert_allclose(ci["accuracy"], [.025, .975])
        self.assertEqual(ci["delta_vs_random"], [0., 0.])

    def test_analysis_with_test_perturbation_cannot_change_threshold(self):
        rows = []
        for g in range(4):
            for v in range(1, 7):
                rows.append(dict(id=f"{g}-{v}", group_id=str(g), split="DEV" if g == 0 else "TEST",
                                 variant_index=v, char_count=10*g+v, invalid=False, risk=v/7,
                                 difficulty=v/2, seconds=.01,
                                 correct=dict(bf16=v < 5, primary=v < 3, secondary=v < 2)))
        result = analyze(rows, resamples=100)
        changed = copy.deepcopy(rows)
        for row in changed:
            if row["split"] == "TEST": row["risk"] = 100
        other = analyze(changed, resamples=100)
        self.assertEqual(result["thresholds"], other["thresholds"])
        self.assertEqual(len(result["arms"]["primary"]["policies"]), 5)
        self.assertEqual(result["counts"]["test"], 18)

    def test_identity_join_and_failclosed(self):
        source, arms = fixture()
        sanitized, outcomes = prepare(source, arms, 1, 4, 6)
        from run_router import digest
        questions = {"escalation": {"type": "noul"}, "difficulty": {"type": "score", "criteria": ["a", "b"]}}
        predictions = []
        for s, y in zip(sanitized, outcomes):
            predictions.append(dict(id=s["id"], group_id=s["group_id"], split=s["split"],
                                    prompt_text_sha256=y["prompt_sha256"], char_count=y["char_count"],
                                    questions_sha256=digest(questions), seconds=.1,
                                    response={"answers": {"escalation": {"type": "noul", "noul": .4},
                                                          "difficulty": {"type": "score", "score": .7,
                                                                         "probabilities": {"0": .3, "1": .7}}}}))
        joined = join_predictions(predictions, outcomes, questions, 24, 4)
        self.assertFalse(joined[0]["invalid"])
        predictions[0]["error"] = {"message": "invented failure"}
        joined = join_predictions(predictions, outcomes, questions, 24, 4)
        self.assertTrue(next(r for r in joined if r["id"] == predictions[0]["id"])["invalid"])
        predictions[0]["group_id"] = "wrong"
        with self.assertRaises(ValueError): join_predictions(predictions, outcomes, questions, 24, 4)


if __name__ == "__main__":
    unittest.main()
