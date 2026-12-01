"""Invented CPU fixtures. No real ProcessBench questions, model loading, CUDA, packages or jobs."""
import contextlib
import copy
import inspect
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import process_verifier_001 as p


class Tokenizer:
    model_max_length = 10**30
    chat_template = "fixture S/U/A/E"
    def __len__(self):
        return 50000
    def convert_tokens_to_ids(self, values):
        return [12 if s == "-" else 10 for s in values]
    def decode(self, ids):
        return "".join({12: "-", 10: "+", 1802: "и"}.get(i, chr(i - 3000) if i >= 3000 else "?") for i in ids)
    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + [1802 if c == "и" else ord(c) + 3000 for c in text]
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        assert add_generation_prompt is False
        rendered = "S:" + messages[0]["content"] + "\nU:" + messages[1]["content"] + "\nA:" + messages[2]["content"] + "E"
        return self.encode(rendered, False) if tokenize else rendered
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        assert add_special_tokens is False
        return {"input_ids": self.encode(text, False), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


CARD = {"instruction": "Solve carefully.", "step_tag": " ки"}


def row(identity="a", problem="Invented problem", steps=None, label=1):
    return {"id": identity, "problem": problem, "steps": steps or ["First fact.", "Second fact.", "Unused later claim."], "label": label, "final_answer_correct": True}


def prepared(subset, index, label=1):
    r = row(f"{subset}-{index}", f"Invented problem {subset} {index}", label=label)
    t = p.format_row(Tokenizer(), CARD, r, 1802, 8192)
    t.update(subset=subset, group_hash=p.normalized_group(r["problem"]), source_row_index=index, trajectory_id=f"{subset}:{index}:{r['id']}")
    return t


def tiny_plan():
    groups = []
    for subset in p.SUBSETS:
        for index, label in ((0, 1), (1, -1)):
            t = prepared(subset, index, label)
            groups.append({"subset": subset, "group_hash": t["group_hash"], "known_steps": len(t["known_labels"]), "trajectories": [t]})
    return {"development_groups": groups, "model_manifest_sha256": "a" * 64}


def raw_fixture():
    plan = tiny_plan()
    primary, repeat = [], []
    for phase, target in (("primary", primary), ("repeat", repeat)):
        for t in p.trajectories(plan):
            logits = [[0.0, 2.0] if label else [0.0, -2.0] for label in t["known_labels"]]
            target.extend(p.step_records(t, logits, "plan", plan["model_manifest_sha256"], phase))
    return plan, primary, repeat


class PrefixAndFormatTests(unittest.TestCase):
    def test_known_prefix_has_one_negative_no_post_error_labels(self):
        r = row(steps=["Fact", "Wrong", "ки omitted later"], label=1)
        steps, labels = p.known_prefix(r)
        self.assertEqual(steps, ["Fact", "Wrong"])
        self.assertEqual(labels, [True, False])
        self.assertEqual(p.format_row(Tokenizer(), CARD, r, 1802, 8192)["known_steps"], steps)
        r["final_answer_correct"] = False
        self.assertEqual(p.known_prefix(r), (steps, labels))
        r["label"] = -1
        self.assertEqual(p.known_prefix(r)[1], [True, True, True])

    def test_adversarial_label_and_empty_schema_rejected(self):
        for changes in ({"label": True}, {"label": -2}, {"label": 3}, {"steps": ["", "wrong"], "label": 1}, {"problem": " "}, {"id": ""}, {"steps": ["okay", 7]}):
            with self.assertRaises(ValueError):
                p.known_prefix({**row(), **changes})

    def test_native_offsets_positions_and_no_external_special_tokens(self):
        t = p.format_row(Tokenizer(), CARD, row(), 1802, 8192)
        self.assertEqual(len(t["tag_positions"]), 2)
        self.assertNotIn(1, t["input_ids"])
        for pos, proof in zip(t["tag_positions"], t["tag_boundary_proof"]):
            self.assertEqual(t["input_ids"][pos], 1802)
            self.assertEqual(proof["token_offset"][1], proof["intended_span"][1])
            self.assertEqual(proof["prefix_token_sha256"], p.token_sha(t["input_ids"][:pos + 1]))

    def test_delimiter_collisions_system_question_known_steps_and_template(self):
        for card, r in (({**CARD, "instruction": "reserved ки"}, row()), (CARD, row(problem="reserved ки")), (CARD, row(steps=["has ки", "wrong"]))):
            with self.assertRaises(ValueError):
                p.format_row(Tokenizer(), card, r, 1802, 8192)
        class CollidingTemplate(Tokenizer):
            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                text = super().apply_chat_template(messages, False, False) + "и"
                return self.encode(text, False) if tokenize else text
        with self.assertRaisesRegex(ValueError, "delimiter count"):
            p.format_row(CollidingTemplate(), CARD, row(), 1802, 8192)

    def test_count_equality_does_not_replace_boundary_proof(self):
        class WrongOffsets(Tokenizer):
            def __call__(self, *args, **kwargs):
                result = super().__call__(*args, **kwargs)
                result["offset_mapping"] = [(a - 1, b - 1) for a, b in result["offset_mapping"]]
                return result
        with self.assertRaisesRegex(ValueError, "offset/prefix"):
            p.format_row(WrongOffsets(), CARD, row(), 1802, 8192)

    def test_exact_context_cap_no_truncation_or_rope_extension(self):
        tok = Tokenizer()
        self.assertEqual(p.context_cap({"max_position_embeddings": 32768}, tok), 8192)
        tok.model_max_length = 400
        self.assertEqual(p.context_cap({"max_position_embeddings": 600}, tok), 400)
        t = p.format_row(tok, CARD, row(), 1802, 8192)
        self.assertEqual(p.format_row(tok, CARD, row(), 1802, t["n_tokens"])["input_ids"], t["input_ids"])
        with self.assertRaisesRegex(ValueError, "no truncation"):
            p.format_row(tok, CARD, row(), 1802, t["n_tokens"] - 1)

    def test_native_ids_match_published_token_contract(self):
        self.assertEqual(p.native_ids(Tokenizer()), ([12, 10], 1802))
        with patch.object(Tokenizer, "convert_tokens_to_ids", return_value=[10, 12]):
            with self.assertRaises(AssertionError):
                p.native_ids(Tokenizer())


class GroupSelectionTests(unittest.TestCase):
    def test_nfkc_whitespace_case_grouping_and_cross_subset_exclusion(self):
        self.assertEqual(p.normalized_group("  Ａ\n B  "), p.normalized_group("a b"))
        sources = {"olympiadbench": [row("a", "  Ａ\n B  "), row("b", "a b")], "omnimath": [row("c", "A B")]}
        eligible, exclusions = p.group_sources(sources, Tokenizer(), CARD, 1802, 8192)
        self.assertEqual(sum(map(len, eligible.values())), 0)
        self.assertEqual(exclusions["excluded_group_count"], 2)
        self.assertEqual(exclusions["excluded_trajectories"], 3)

    def test_one_bad_member_rejects_entire_multi_trajectory_group(self):
        sources = {"olympiadbench": [row("a"), {**row("b"), "label": 55}], "omnimath": []}
        eligible, exclusions = p.group_sources(sources, Tokenizer(), CARD, 1802, 8192)
        self.assertEqual(eligible["olympiadbench"], [])
        self.assertEqual(exclusions["excluded_trajectories"], 2)

    def test_confirmation_first_deterministic_fill_and_whole_group_overflow(self):
        eligible = {}
        for subset in p.SUBSETS:
            eligible[subset] = [{"subset": subset, "group_hash": str(j) * 64, "known_steps": 2,
                                 "trajectories": [{"identity": f"{j}a"}, {"identity": f"{j}b"}]} for j in range(4)]
            # Ensure overflow occurs BEFORE the group-count cap; hash order is intentionally not numeric order.
            first = min(eligible[subset], key=lambda g: (p.sha_bytes(f"{p.RUN_ID}|pool|{subset}|{g['group_hash']}".encode()), g["group_hash"]))
            first["known_steps"] = 1001
        pools, audit = p.select_pools(eligible, group_budget=1, step_budget=3)
        self.assertEqual(len(pools["confirmation"]), 2)
        self.assertEqual(len(pools["development"]), 2)
        self.assertFalse({(g["subset"], g["group_hash"]) for g in pools["confirmation"]} & {(g["subset"], g["group_hash"]) for g in pools["development"]})
        self.assertTrue(all(len(g["trajectories"]) == 2 and g["known_steps"] == 2 for pool in pools.values() for g in pool))
        reverse = {s: list(reversed(gs)) for s, gs in eligible.items()}
        self.assertEqual(p.select_pools(reverse, 1, 3), (pools, audit))
        self.assertTrue(any(r["reason"] == "step_budget_overflow" for r in audit))

    def test_sufficiency_floors_are_failure_not_adaptive_refill(self):
        groups = tiny_plan()["development_groups"]
        stats, errors = p.sufficiency({"development": groups, "confirmation": groups})
        self.assertTrue(errors)
        self.assertEqual(stats["development"]["total"]["known_negative"], 2)
        self.assertTrue(any("confirmation:negative_groups" in s for s in errors))


class NativeLogitTests(unittest.TestCase):
    def test_fp32_margin_softmax_exact_tie_is_negative(self):
        tied = p.score_logits(5.0, 5.0)
        self.assertEqual((tied["margin"], tied["probability_plus"], tied["positive"]), (0.0, 0.5, False))
        near = p.score_logits(0.0, 1e-8)
        self.assertTrue(near["positive"])
        self.assertEqual(near["probability_plus"], 0.5)  # margin avoids rounded sigmoid/softmax comparison.
        for a, b in ((math.nan, 0), (0, math.inf), (True, 1), ("0", 1)):
            with self.assertRaises(ValueError):
                p.score_logits(a, b)

    def test_selected_forward_uses_delimiter_itself_and_one_causal_call(self):
        class Tensor:
            def __init__(self, value):
                self.a = np.asarray(value)
                self.device, self.dtype = "cuda:0", "bf16-fixture"
            @property
            def shape(self):
                return self.a.shape
            def __getitem__(self, key):
                key = tuple(k.a if isinstance(k, Tensor) else k for k in key) if isinstance(key, tuple) else key
                return Tensor(self.a[key])
            def float(self):
                return self
            def cpu(self):
                return self
            def tolist(self):
                return self.a.tolist()
        calls = []
        def model(x, **kwargs):
            positions = kwargs.get("logits_to_keep")
            calls.append(None if positions is None else positions.tolist())
            positions = list(range(x.shape[1])) if positions is None else positions.tolist()
            out = np.zeros((1, len(positions), 16))
            for j, pos in enumerate(positions):
                out[0, j, 12], out[0, j, 10] = 2 * pos, 2 * pos + 1
            return SimpleNamespace(logits=Tensor(out))
        torch = SimpleNamespace(tensor=lambda data, **kw: Tensor(data), inference_mode=contextlib.nullcontext, long="long", bfloat16="bf16-fixture")
        result = p.selected_logits(model, [0] * 7, [2, 5], [12, 10], torch)
        self.assertEqual(calls, [[2, 5]])
        self.assertEqual(result, [[4, 5], [10, 11]])

    def test_no_generation_or_activation_collection_path(self):
        self.assertNotIn(".generate(", inspect.getsource(p))
        self.assertNotIn("register_forward_hook", inspect.getsource(p))
        self.assertIn("full=True", inspect.getsource(p.preflight))
        self.assertNotIn("full=True", inspect.getsource(p.run_dev))

    def test_preflight_requires_both_examples_and_recomputes_strict_parity(self):
        proof = {"run_id": p.RUN_ID, "kind": "native_preflight", "completed": True, "plan_sha256": "plan", "script_sha256": p.file_sha(p.__file__),
                 "tolerance": 1e-5, "source_unchanged": True, "runtime": {"fixture": True}, "examples": {}}
        for name, n in (("correct_generation", 3), ("incorrect_generation", 2)):
            proof["examples"][name] = {"selected_logits": [[0.0, 2.0]] * n, "full_logits": [[0.0, 2.0]] * n,
                                       "tag_positions": list(range(n)), "max_absolute_fp32_logit_difference": 0.0}
        p.require_preflight(proof, "plan")
        for mutate in (lambda v: v.update(tolerance=0.1), lambda v: v.update(plan_sha256="other"),
                       lambda v: v["examples"].pop("incorrect_generation"),
                       lambda v: v["examples"]["correct_generation"].update(selected_logits=[[0.0, 2.1]] * 3)):
            bad = copy.deepcopy(proof)
            mutate(bad)
            with self.assertRaises(AssertionError):
                p.require_preflight(bad, "plan")


class IntegrityAndMetricTests(unittest.TestCase):
    def test_complete_exact_raw_and_repeat_validation(self):
        plan, primary, repeat = raw_fixture()
        self.assertTrue(p.validate_raw(plan, "plan", primary, repeat)["passed"])
        self.assertEqual(p.validate_raw(plan, "plan", primary, repeat)["primary_steps"], 10)

    def test_duplicate_missing_nonfinite_bad_provenance_and_repeat_fail(self):
        for mutate in (lambda a, b: a.append(copy.deepcopy(a[0])), lambda a, b: a.pop(),
                       lambda a, b: a[0].update(logit_plus=math.nan), lambda a, b: a[0].update(known_positive=1),
                       lambda a, b: a[0].update(source_label=0), lambda a, b: b[0].update(logit_plus=3.0),
                       lambda a, b: a[0].update(tag_position=a[0]["tag_position"] - 1)):
            plan, primary, repeat = raw_fixture()
            mutate(primary, repeat)
            self.assertFalse(p.validate_raw(plan, "plan", primary, repeat)["passed"])

    def test_first_error_and_wholly_correct_rates_are_separate(self):
        _, primary, _ = raw_fixture()
        correct = p.metrics(primary)
        self.assertEqual(correct["balanced_step_accuracy"], 1.0)
        self.assertEqual(correct["truncated_first_error"]["n"], 2)
        self.assertEqual(correct["wholly_correct_no_false_flag"]["n"], 2)
        primary[0]["positive"] = False
        primary[-1]["positive"] = False
        report = p.metrics(primary)
        self.assertEqual(report["truncated_first_error"]["rate"], 0.5)
        self.assertEqual(report["wholly_correct_no_false_flag"]["rate"], 0.5)
        self.assertEqual(report["truncated_metric_macro_mean"], 0.5)

    def test_threshold_exact_search_strict_tie_and_smaller_signed_threshold(self):
        rows = [{"margin": m, "known_positive": label} for m, label in ((0.0, True), (2.0, True), (-1.0, False), (1.0, False))]
        fit = p.threshold_search(rows)
        self.assertEqual(fit["tau"], -1.0)
        self.assertEqual(fit["exact_balanced_accuracy"], "3/4")
        self.assertEqual(fit["search_count"], 6)
        self.assertFalse(p.classify([{"margin": -1.0}], -1.0)[0]["positive"])
        fit = p.threshold_search([{"margin": 2.0, "known_positive": True}, {"margin": 2.0, "known_positive": False}])
        self.assertEqual(fit["tau"], 0.0)
        self.assertEqual(p.encode_threshold(math.inf), {"kind": "positive_infinity"})

    def test_cluster_bootstrap_same_indices_for_thresholds_and_reproducible(self):
        _, primary, _ = raw_fixture()
        first = p.cluster_bootstrap(primary, p.classify(primary), draws=100)
        self.assertEqual(first["canonical_ci95"], first["threshold_ci95"])
        self.assertEqual(first, p.cluster_bootstrap(primary, p.classify(primary), draws=100))
        self.assertEqual(first["status"], "COMPLETE")
        self.assertEqual(first["canonical_ci95"], [1.0, 1.0])

    def test_bootstrap_missing_class_redraws_and_attempt_cap(self):
        rows = []
        for subset in p.SUBSETS:
            for index, label in enumerate((True, False)):
                rows.append({"subset": subset, "group_hash": str(index), "known_positive": label, "positive": label, "margin": 1 if label else -1})
        result = p.cluster_bootstrap(rows, rows, draws=100)
        self.assertGreater(result["redraws_missing_class"], 0)
        self.assertEqual(p.cluster_bootstrap(rows, rows, draws=100, max_attempts=1)["status"], "UNAVAILABLE_MAX_ATTEMPTS")

    def test_confirmation_command_disabled_and_new_files_only(self):
        with self.assertRaises(SystemExit):
            p.main(["run-confirmation"])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "record.json"
            p.write_json(path, {"threshold": p.encode_threshold(-math.inf)})
            with self.assertRaises(FileExistsError):
                p.write_json(path, {})


if __name__ == "__main__":
    unittest.main()
