import json
import tempfile
import unittest
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import j2_eval_tasks as et


class Counter:
    def __init__(self):
        self.trace = {}

    @contextmanager
    def phase(self, name):
        entry = self.trace.setdefault(name, {"attempts": 0, "completions": 0})
        entry["attempts"] += 1
        ok = False
        try:
            yield
            ok = True
        finally:
            if ok:
                entry["completions"] += 1


def judge_items():
    items = []
    for partition, groups in (("FIT", 200), ("SELECT", 100)):
        for group in range(groups):
            problem_id = f"{partition.lower()}-{group}"
            for variant in range(1, 7):
                item_id = f"{problem_id}|v{variant}"
                items.append({
                    "item_id": item_id, "problem_id": problem_id,
                    "partition": partition, "variant_index": variant,
                    "audit_correct": variant <= 3, "input_ids": [11, 12],
                    "prompt_sha256": "p" * 64, "token_sha256": "t" * 64,
                })
    return items


def generated(item, phase):
    label = "CORRECT" if item["variant_index"] <= 3 else "INCORRECT"
    return {"text": label, "token_ids": [item["variant_index"], 151645],
            "finish_reason": "stop", "stop_reason": 151645,
            "label": "CONFLICTING_INJECTED_LABEL"}


def score(item, phase):
    margin = 1.0 if item["variant_index"] <= 3 else -1.0
    return {"CORRECT": {"logprobs": [-0.1, -0.2, -0.3], "sum": -0.6},
            "INCORRECT": {"logprobs": [-0.4, -0.5, -0.6, -0.7], "sum": -2.2},
            "margin": margin,
            "zero_threshold_verdict": "CORRECT" if margin > 0 else "INCORRECT"}


def math_items():
    return [{"problem_id": f"m{i}", "_ids": [1, 2], "_text": f"problem {i}",
             "prompt_sha256": "p" * 64, "token_sha256": "t" * 64}
            for i in range(200)]


def identity():
    return {"plan_sha256": "a3db6ed1" + "0" * 56, "arm": "WIKI_REPLAY",
            "profile": "j2-eval", "param_sha256": "p" * 64,
            "artifact_sha256": "a" * 64, "eos_ids": [151645],
            "gold": {f"m{i}": "1" for i in range(200)}}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


class JudgeCollectionTest(unittest.TestCase):
    def test_full_fit_select_threshold_counts_and_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            counter = Counter()
            result = et.collect_judge({"model": object()}, judge_items(),
                                      {"continuations": {"CORRECT": et.CORRECT_IDS,
                                                         "INCORRECT": et.INCORRECT_IDS}},
                                      Path(tmp) / "judge", counter,
                                      gen=generated, scorer=score)
            self.assertTrue(result["completed"])
            rows = read_jsonl(Path(tmp) / "judge/scores.jsonl")
            repeats = read_jsonl(Path(tmp) / "judge/repeat.jsonl")
            journal = read_jsonl(Path(tmp) / "judge/native-primary.jsonl")
            self.assertEqual(len(rows), 1800)
            self.assertEqual(len(repeats), 16)
            self.assertEqual(len(journal), 1800)
            self.assertEqual(journal[0]["native_label"], "CORRECT")
            self.assertEqual([r["partition"] for r in rows[:1200]], ["FIT"] * 1200)
            self.assertEqual([r["partition"] for r in rows[1200:]], ["SELECT"] * 600)
            self.assertTrue(all(r["threshold"] == 0.0 for r in rows[1200:]))
            threshold = json.loads((Path(tmp) / "judge/threshold-fit.json").read_text())
            self.assertEqual(threshold["nfit"], 1200)
            counts = json.loads((Path(tmp) / "judge/counts.json").read_text())
            self.assertEqual(counts["counts"]["native_primary"], 1800)
            self.assertEqual(counts["counts"]["teacher_forwards"], 3600)
            self.assertEqual(counts["counts"]["native_repeats"], 16)
            self.assertEqual(counts["counter_phases"]["native_primary"]["attempts"], 1800)
            self.assertEqual(counts["counter_phases"]["teacher"]["attempts"], 1800)
            first = rows[0]
            self.assertEqual(len(first["score"]["CORRECT"]["logprobs"]), 3)
            self.assertEqual(len(first["score"]["INCORRECT"]["logprobs"]), 4)
            self.assertEqual(first["native_classifier"], "CORRECT")
            self.assertEqual(first["zero_classifier"], "CORRECT")
            self.assertIsNone(first["fitted_classifier"])
            self.assertEqual(rows[1200]["fitted_classifier"], "CORRECT")
            self.assertTrue(all(r["match"] for r in repeats))

    def test_repeat_mismatch_fails_and_writes_partial_counts(self):
        def bad(item, phase):
            out = generated(item, phase)
            if phase == "repeat" and item["item_id"] == "fit-0|v1":
                out["token_ids"] = [999]
            return out
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "judge"
            with self.assertRaises(AssertionError):
                et.collect_judge({"model": object()}, judge_items(),
                                 {"continuations": {"CORRECT": et.CORRECT_IDS,
                                                    "INCORRECT": et.INCORRECT_IDS}},
                                 out, Counter(), gen=bad, scorer=score)
            counts = json.loads((out / "counts.json").read_text())
            self.assertFalse(counts["completed"])
            self.assertIn("repeat mismatch", counts["error"])

    def test_partial_teacher_failure_keeps_generation_and_counts(self):
        def bad_scorer(item, phase):
            if item["item_id"] == "fit-0|v2":
                raise RuntimeError("second continuation failed")
            return score(item, phase)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "judge"
            counter = Counter()
            with self.assertRaises(RuntimeError):
                et.collect_judge({"model": object()}, judge_items(),
                                 {"continuations": {"CORRECT": et.CORRECT_IDS,
                                                    "INCORRECT": et.INCORRECT_IDS}},
                                 out, counter, gen=generated, scorer=bad_scorer)
            rows = read_jsonl(out / "scores.jsonl")
            journal = read_jsonl(out / "native-primary.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["native"]["token_ids"], [1, 151645])
            self.assertEqual(len(journal), 2)
            self.assertEqual(journal[0]["item_id"], "fit-0|v1")
            self.assertEqual(journal[1]["item_id"], "fit-0|v2")
            self.assertEqual(journal[1]["token_ids"], [2, 151645])
            counts = json.loads((out / "counts.json").read_text())
            self.assertFalse(counts["completed"])
            self.assertEqual(counts["counts"]["native_primary"], 2)
            self.assertEqual(counts["counts"]["teacher_pairs_attempted"], 2)
            self.assertEqual(counts["counts"]["teacher_pairs_completed"], 1)
            self.assertEqual(counts["counts"]["teacher_forwards"], 2)
            self.assertEqual(counts["counter_phases"]["teacher"]["attempts"], 2)
            self.assertEqual(counts["counter_phases"]["teacher"]["completions"], 1)

    def test_wrong_binding_and_item_counts_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                et.collect_judge({"model": object()}, judge_items(),
                                 {"continuations": {"CORRECT": [1], "INCORRECT": [2]}},
                                 Path(tmp) / "a", Counter(), gen=generated, scorer=score)
            with self.assertRaises(ValueError):
                et.collect_judge({"model": object()}, judge_items()[:-1],
                                 {"continuations": {"CORRECT": et.CORRECT_IDS,
                                                    "INCORRECT": et.INCORRECT_IDS}},
                                 Path(tmp) / "b", Counter(), gen=generated, scorer=score)


class MathCollectionTest(unittest.TestCase):
    def test_copied_1024_config_original_unchanged_and_scoring(self):
        gc = SimpleNamespace(max_new_tokens=16, do_sample=False, num_beams=1,
                             repetition_penalty=1.0)
        hf = {"model": object(), "gc": gc, "eos_ids": [151645],
              "tokenizer": object(), "torch": object()}
        seen = []

        def fake_generate(one, ids):
            seen.append(one["gc"].max_new_tokens)
            return {"text": "#### 1", "token_ids": [151645],
                    "finish_reason": "stop", "stop_reason": 151645}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "math"
            with mock.patch.object(et.jb, "hf_generate_one", side_effect=fake_generate):
                result = et.collect_math(hf, math_items(), out, Counter(), identity())
            self.assertTrue(result["completed"])
            self.assertEqual(gc.max_new_tokens, 16)
            self.assertEqual(seen, [1024] * 208)
            rows = read_jsonl(out / "math.jsonl")
            repeats = read_jsonl(out / "math_repeat.jsonl")
            self.assertEqual(len(rows), 200)
            self.assertEqual(len(repeats), 8)
            self.assertTrue(all(r["parse_status"] == "ok" and r["correct"] for r in rows))
            self.assertTrue(all(r["sem_status"] == "ok" and r["sem_correct"] for r in rows))
            self.assertTrue(all(not r["truncated"] and r["eos_terminated"] for r in rows))
            counts = json.loads((out / "counts.json").read_text())
            self.assertEqual(counts["counts"]["primary"], 200)
            self.assertEqual(counts["counts"]["repeat"], 8)

    def test_math_repeat_mismatch_partial_counts(self):
        gc = SimpleNamespace(max_new_tokens=16, do_sample=False, num_beams=1,
                             repetition_penalty=1.0)
        hf = {"model": object(), "gc": gc, "eos_ids": [151645],
              "tokenizer": object(), "torch": object()}

        def bad(item, phase):
            return {"text": "#### 1", "token_ids": [151645 if phase != "repeat" else 7],
                    "finish_reason": "stop", "stop_reason": 151645}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "math"
            with self.assertRaises(AssertionError):
                et.collect_math(hf, math_items(), out, Counter(), identity(), gen=bad)
            counts = json.loads((out / "counts.json").read_text())
            self.assertFalse(counts["completed"])
            self.assertIn("repeat mismatch", counts["error"])


if __name__ == "__main__":
    unittest.main()
