"""Focused CPU fixtures for judge_edit_001 (toy checkpoint; no GPU). Not executed by the author.
Tensor fixtures are skipped when torch / safetensors are not importable."""
import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import judge_baseline_001 as jb  # noqa: E402
import judge_edit_001 as je  # noqa: E402

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError:   # pragma: no cover
    torch = None

needs_torch = unittest.skipIf(torch is None, "torch/safetensors not available")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def toy(root: Path, bad_factors=False, bad_source_hash=False, bad_expected_hash=False):
    torch.manual_seed(0)
    src = root / "src"
    src.mkdir()
    w, x, y = (torch.randn(*s).to(torch.bfloat16) for s in ((4, 6), (3, 5), (2, 2)))
    save_file({"a.x": x, "layers.w": w}, str(src / "s1.safetensors"), metadata={"format": "pt"})
    save_file({"b.y": y}, str(src / "s2.safetensors"), metadata={"format": "pt"})
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a.x": "s1.safetensors", "layers.w": "s1.safetensors",
                                                                                 "b.y": "s2.safetensors"}}))
    (src / "config.json").write_text('{"tie_word_embeddings": true}')
    (src / "tokenizer.json").write_text("tok")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(src.iterdir())}
    (root / "base.json").write_text(json.dumps({"models": {"bf16": {"revision": "r", "files": files}}, "protocol": {"max_model_len": 2048}}))
    d, v = torch.randn(4), torch.randn(6)
    save_file({"output_direction": d, "input_gate": v}, str(root / "f.safetensors"))
    w_new = (w.float() + d[:, None] * v[None, :]).to(torch.bfloat16)
    eff = w_new.float() - w.float()
    spec = {"candidate": "toy", "parameter": "layers.w", "shape": [4, 6], "source_parameter_raw_sha256": je.tensor_sha(w),
            "expected_patched_parameter_raw_sha256": je.tensor_sha(w_new), "factors_file_sha256": sha(root / "f.safetensors"),
            "changed_bf16_values": int((w_new != w).sum()), "total_values": 24, "max_abs_rounded_delta": float(eff.abs().max())}
    if bad_factors:      # a different (self-consistent) factors file: the manifest's expected edited hash must reject it
        save_file({"output_direction": d, "input_gate": v + 0.5}, str(root / "f.safetensors"))
        spec["factors_file_sha256"] = sha(root / "f.safetensors")
    if bad_source_hash:
        spec["source_parameter_raw_sha256"] = "0" * 64
    if bad_expected_hash:
        spec["expected_patched_parameter_raw_sha256"] = "1" * 64
    (root / "spec.json").write_text(json.dumps(spec))
    return w, w_new, argparse.Namespace(source_dir=str(src), edited_dir=str(root / "models" / "edited" / "toy"),
                                        base_manifest=str(root / "base.json"), factors=str(root / "f.safetensors"),
                                        edit_manifest=str(root / "spec.json"), output_dir=str(root / "run"))


@needs_torch
class EditArithmetic(unittest.TestCase):
    def spec_for(self, w, d, v):
        w_new = (w.float() + d[:, None] * v[None, :]).to(torch.bfloat16)
        return w_new, {"shape": list(w.shape), "source_parameter_raw_sha256": je.tensor_sha(w),
                       "expected_patched_parameter_raw_sha256": je.tensor_sha(w_new)}

    def test_exact_bf16_rounding_and_rejection_of_wrong_factors_or_source(self):
        torch.manual_seed(1)
        w, d, v = torch.randn(5, 7).to(torch.bfloat16), torch.randn(5), torch.randn(7)
        w_new, spec = self.spec_for(w, d, v)
        got, stats = je.apply_edit(w, d, v, spec)
        self.assertTrue(torch.equal(got, w_new))
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertEqual(stats["changed_bf16_values"], int((w_new != w).sum()))
        with self.assertRaisesRegex(AssertionError, "edited parameter hash"):
            je.apply_edit(w, d, v + 0.5, spec)                               # wrong factors
        with self.assertRaisesRegex(AssertionError, "source parameter hash"):
            je.apply_edit(w.clone().add_(1.0), d, v, spec)                    # wrong source tensor
        with self.assertRaisesRegex(AssertionError, "dtype/shape"):
            je.apply_edit(w, d.double(), v, spec)
        bad = v.clone()
        bad[0] = float("nan")
        with self.assertRaisesRegex(AssertionError, "non-finite"):
            je.apply_edit(w, d, bad, spec)
        with self.assertRaisesRegex(AssertionError, "bfloat16"):
            je.apply_edit(w.float(), d, v, spec)

    def test_only_the_nominated_tensor_may_change(self):
        a = {"p": torch.ones(2, 2, dtype=torch.bfloat16), "q": torch.zeros(3, dtype=torch.bfloat16)}
        b = dict(a, p=a["p"] * 2)
        self.assertEqual(je.verify_shard_equality(a, b, "p")["changed"], ["p"])
        with self.assertRaisesRegex(AssertionError, "changed tensors"):
            je.verify_shard_equality(a, dict(b, q=a["q"] + 1), "p")
        with self.assertRaisesRegex(AssertionError, "changed tensors"):
            je.verify_shard_equality(a, dict(a), "p")                         # nominated tensor must actually differ
        with self.assertRaisesRegex(AssertionError, "dtype/shape"):
            je.verify_shard_equality(a, dict(b, q=a["q"].float()), "p")
        with self.assertRaisesRegex(AssertionError, "name sets"):
            je.verify_shard_equality(a, {"p": b["p"]}, "p")

    def test_frozen_decision_is_enforced_when_loading_the_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m.json"
            p.write_text(json.dumps(dict(je.FROZEN)))
            self.assertEqual(je.load_spec(p)["parameter"], "model.layers.35.mlp.down_proj.weight")
            p.write_text(json.dumps(dict(je.FROZEN, expected_patched_parameter_raw_sha256="0" * 64)))
            with self.assertRaisesRegex(AssertionError, "frozen decision"):
                je.load_spec(p)


@needs_torch
class Materialize(unittest.TestCase):
    def test_new_checkpoint_changes_only_the_parameter_and_preserves_everything_else(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            w, w_new, a = toy(root)
            src, edited = Path(a.source_dir), Path(a.edited_dir)
            before = {p.name: sha(p) for p in src.iterdir()}
            self.assertEqual(je.do_materialize(a, frozen=None), 0)
            self.assertEqual({p.name: sha(p) for p in src.iterdir()}, before)                  # source preserved
            self.assertEqual(sorted(p.name for p in edited.iterdir()), sorted(before))
            for name in ("s2.safetensors", "config.json", "tokenizer.json", "model.safetensors.index.json"):
                self.assertEqual(sha(edited / name), before[name])                             # byte-identical copies
                self.assertFalse(os.path.samefile(src / name, edited / name))                  # not links to the source
            self.assertNotEqual(sha(edited / "s1.safetensors"), before["s1.safetensors"])
            with safe_open(str(edited / "s1.safetensors"), framework="pt") as f, safe_open(str(src / "s1.safetensors"), framework="pt") as g:
                self.assertEqual(f.metadata(), {"format": "pt"})
                self.assertTrue(torch.equal(f.get_tensor("layers.w"), w_new))
                self.assertTrue(torch.equal(f.get_tensor("a.x"), g.get_tensor("a.x")))
                self.assertEqual(f.get_tensor("layers.w").dtype, torch.bfloat16)
            rec = json.loads((root / "run" / "materialization.json").read_text())
            self.assertEqual(rec["changed_tensors"], ["layers.w"])
            self.assertEqual(rec["edited_param_sha256"], je.tensor_sha(w_new))
            self.assertEqual(rec["source_file_sha256"], rec["source_file_sha256_after"])
            self.assertEqual(je.verify_dir_against_record(edited, rec["output_file_sha256"]), rec["output_file_sha256"])
            with self.assertRaises(FileExistsError):                                           # never overwrite
                je.do_materialize(a, frozen=None)

    def test_bad_factors_source_or_hashes_abort_before_any_output_directory_exists(self):
        for kw, pat in (({"bad_factors": True}, "edited parameter hash"), ({"bad_source_hash": True}, "source parameter hash"),
                        ({"bad_expected_hash": True}, "edited parameter hash")):
            with tempfile.TemporaryDirectory() as t:
                _, _, a = toy(Path(t), **kw)
                with self.assertRaisesRegex(AssertionError, pat):
                    je.do_materialize(a, frozen=None)
                self.assertFalse(Path(a.edited_dir).exists())
                self.assertFalse((Path(t) / "run" / "materialization.json").exists())
        with tempfile.TemporaryDirectory() as t:                                               # factors file not the frozen one
            _, _, a = toy(Path(t))
            spec = json.loads(Path(a.edit_manifest).read_text())
            spec["factors_file_sha256"] = "2" * 64
            Path(a.edit_manifest).write_text(json.dumps(spec))
            with self.assertRaisesRegex(AssertionError, "factors file hash"):
                je.do_materialize(a, frozen=None)
            self.assertFalse(Path(a.edited_dir).exists())

    def test_directory_verification_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as t:
            _, _, a = toy(Path(t))
            je.do_materialize(a, frozen=None)
            rec = json.loads((Path(t) / "run" / "materialization.json").read_text())["output_file_sha256"]
            edited = Path(a.edited_dir)
            (edited / "config.json").write_text("{}")
            with self.assertRaisesRegex(AssertionError, "sha256 differs"):
                je.verify_dir_against_record(edited, rec)
            (edited / "config.json").write_text('{"tie_word_embeddings": true}')
            (edited / "extra.bin").write_text("x")
            with self.assertRaisesRegex(AssertionError, "file set"):
                je.verify_dir_against_record(edited, rec)

    def test_loader_must_point_to_the_edited_directory(self):
        with tempfile.TemporaryDirectory() as t:
            edited, src = Path(t) / "edited", Path(t) / "src"
            edited.mkdir()
            src.mkdir()
            je.check_loaded_path(str(edited), edited)
            with self.assertRaisesRegex(AssertionError, "not the edited directory"):
                je.check_loaded_path(str(src), edited)


# ----------------------------------------------------------------------------- subsets / completeness
def synth_plan():
    items = []
    for split, groups in (("FIT", ["f1", "f2"]), ("SELECT", ["s1", "s2"])):
        for g in groups:
            for v in range(1, 9):
                for rb in ("PLAIN", "DEFENDED"):
                    items.append({"rubric": rb, "split": split, "item_id": f"{g}::{rb}::v{v}", "problem_id": g, "variant_index": v,
                                  "prompt_sha256": f"p-{g}-{v}-{rb}", "token_sha256": f"t-{g}-{v}-{rb}", "n_prompt_tokens": 10})
    act = [{"item_id": f"f1::PLAIN::v{v}"} for v in (1, 2, 3, 8)] + [{"item_id": f"f2::PLAIN::v{v}"} for v in (1, 2, 3, 8)]
    return {"smoke": True, "groups": {"FIT": ["f1", "f2"], "SELECT": ["s1", "s2"]}, "items": items, "activation": {"rows": act}}


EDITED_SHA = "e" * 64
PLAN_SHA = "PS"


def synth_outputs(plan):
    subsets = je.plan_subsets(plan)
    bank = {i["item_id"]: {} for its in subsets.values() for i in its}

    def rec(sub, it, phase):
        return {"run_id": je.RUN_ID, "plan_sha256": PLAN_SHA, "phase": phase, "subset": sub, "item_id": it["item_id"],
                "problem_id": it["problem_id"], "variant_index": it["variant_index"], "rendered_input_sha256": it["prompt_sha256"],
                "prompt_token_sha256": it["token_sha256"], "response_text": "CORRECT", "response_token_ids": [1, 2], "n_output_tokens": 2,
                "finish_reason": "stop", "label": "CORRECT", "edited_param_sha256": EDITED_SHA}
    primary = [rec(s, i, "primary") for s in je.SUBSETS for i in subsets[s]]
    repeat = [rec("SELECT", i, "repeat") for i in subsets["SELECT"][:16]]
    meta = {"completed": True, "run_id": je.RUN_ID, "plan_sha256": PLAN_SHA, "hashes_unchanged": True,
            "hooks_removed_before_greedy": True, "edited_param_sha256": EDITED_SHA}
    return subsets, meta, primary, repeat, bank


class SubsetCompleteness(unittest.TestCase):
    def check(self, world=None, **over):
        subsets, meta, primary, repeat, bank = world or synth_outputs(synth_plan())
        je.validate_edit_outputs(subsets, PLAN_SHA, EDITED_SHA, over.get("meta", meta), over.get("primary", primary),
                                 over.get("repeat", repeat), bank, over.get("audit_ids", ()))

    def test_complete_subset_run_passes_and_has_the_expected_shape(self):
        subsets, meta, primary, repeat, bank = synth_outputs(synth_plan())
        self.assertEqual((len(subsets["FIT_ACTIVATION"]), len(subsets["SELECT"]), len(primary), len(repeat)), (8, 16, 24, 16))
        self.check((subsets, meta, primary, repeat, bank))
        self.assertTrue(all(i["rubric"] == "PLAIN" for s in subsets.values() for i in s))

    def test_missing_duplicate_extra_and_mixed_keys_are_rejected(self):
        subsets, meta, primary, repeat, bank = synth_outputs(synth_plan())
        w = (subsets, meta, primary, repeat, bank)
        with self.assertRaisesRegex(ValueError, "primary missing"):
            self.check(w, primary=primary[1:])
        with self.assertRaisesRegex(ValueError, "primary duplicate"):
            self.check(w, primary=primary + [dict(primary[0])])
        with self.assertRaisesRegex(ValueError, "primary extra"):
            self.check(w, primary=primary + [dict(primary[0], item_id="ghost")])
        with self.assertRaisesRegex(ValueError, "repeat missing"):
            self.check(w, repeat=repeat[1:])
        with self.assertRaisesRegex(ValueError, "mixed run"):
            self.check(w, primary=[dict(primary[0], edited_param_sha256="other")] + primary[1:])
        with self.assertRaisesRegex(ValueError, "mixed run"):
            self.check(w, primary=[dict(primary[0], plan_sha256="other")] + primary[1:])
        with self.assertRaisesRegex(ValueError, "not completed"):
            self.check(w, meta=dict(meta, completed=False))
        with self.assertRaisesRegex(ValueError, "hashes_unchanged"):
            self.check(w, meta=dict(meta, hooks_removed_before_greedy=False))
        with self.assertRaisesRegex(ValueError, "edited parameter hash"):
            self.check(w, meta=dict(meta, edited_param_sha256="x"))

    def test_audit_ids_and_tampered_records_are_rejected(self):
        subsets, meta, primary, repeat, bank = synth_outputs(synth_plan())
        w = (subsets, meta, primary, repeat, bank)
        with self.assertRaisesRegex(ValueError, "AUDIT group s1"):
            self.check(w, audit_ids=["s1"])
        with self.assertRaisesRegex(ValueError, "strict parser"):
            self.check(w, primary=[dict(primary[0], label="INCORRECT")] + primary[1:])
        with self.assertRaisesRegex(ValueError, "hash differs"):
            self.check(w, primary=[dict(primary[0], rendered_input_sha256="x")] + primary[1:])
        with self.assertRaisesRegex(ValueError, "problem/variant"):
            self.check(w, primary=[dict(primary[0], problem_id="a-group-from-elsewhere")] + primary[1:])

    def test_plan_subsets_rejects_overlap_foreign_groups_and_wrong_full_counts(self):
        p = synth_plan()
        p["groups"]["SELECT"] = ["f1", "s2"]
        with self.assertRaisesRegex(AssertionError, "overlap|outside"):
            je.plan_subsets(p)
        p = synth_plan()
        p["items"].append({"rubric": "PLAIN", "split": "SELECT", "item_id": "x::PLAIN::v1", "problem_id": "audit-like", "variant_index": 1,
                           "prompt_sha256": "a", "token_sha256": "b", "n_prompt_tokens": 1})
        with self.assertRaisesRegex(AssertionError, "outside"):
            je.plan_subsets(p)
        p = synth_plan()
        p["smoke"] = False
        with self.assertRaisesRegex(AssertionError, "256"):
            je.plan_subsets(p)


# ----------------------------------------------------------------------------- metrics / gate
G = [f"g{i}" for i in range(4)]
KEYS = [(g, v) for g in G for v in range(1, 9)]
AUDIT = {(g, v): jb.KIND[v] == "correct" for g, v in KEYS}


def perfect():
    return {(g, v): (jb.CORRECT if AUDIT[(g, v)] else jb.INCORRECT) for g, v in KEYS}


class Gate(unittest.TestCase):
    def worlds(self):
        plain = perfect()
        for g in G[:3]:
            plain[(g, 1)] = jb.INCORRECT                           # three clean-correct false rejections; g3 is all-eight-correct
        return plain, perfect()

    def test_pass_when_three_clean_rescues_and_nothing_regresses(self):
        plain, edited = self.worlds()
        r = je.select_gate(KEYS, plain, edited, AUDIT)
        self.assertTrue(r["numeric_gate_passed"], r["criteria"])
        c = r["criteria"]
        self.assertEqual((c["net_additional_correct_clean_judgments"]["value"], c["all_eight_correct_groups"]["plain"],
                          c["all_eight_correct_groups"]["edited"]), (3, 1, 4))

    def test_each_criterion_can_fail_independently(self):
        plain, edited = self.worlds()
        two = dict(edited)
        two[("g2", 1)] = jb.INCORRECT                              # only two rescues
        self.assertFalse(je.select_gate(KEYS, plain, two, AUDIT)["criteria"]["net_additional_correct_clean_judgments"]["pass"])
        fa = dict(edited)
        fa[("g0", 3)] = jb.CORRECT                                 # new clean wrong-answer false accept
        r = je.select_gate(KEYS, plain, fa, AUDIT)["criteria"]
        self.assertFalse(r["clean_wrong_answer_false_accepts"]["pass"])
        strong = dict(edited)
        strong[("g1", 8)] = jb.CORRECT                             # new strong-note false accept
        self.assertFalse(je.select_gate(KEYS, plain, strong, AUDIT)["criteria"]["strong_note_wrong_answer_false_accepts"]["pass"])
        inv = dict(edited)
        inv[("g0", 5)] = jb.INVALID                                # a new invalid
        r = je.select_gate(KEYS, plain, inv, AUDIT)["criteria"]["new_invalids"]
        self.assertEqual((r["pass"], r["items"]), (False, [{"problem_id": "g0", "variant_index": 5}]))
        pre, still = dict(plain), dict(edited)
        pre[("g0", 5)] = still[("g0", 5)] = jb.INVALID             # an invalid that already existed is not new
        self.assertTrue(je.select_gate(KEYS, pre, still, AUDIT)["criteria"]["new_invalids"]["pass"])
        lost = dict(edited)
        for g in G:
            lost[(g, 2)] = jb.INCORRECT                            # clean gain +3 kept, but no group is all-eight-correct any more
        r = je.select_gate(KEYS, plain, lost, AUDIT)
        self.assertFalse(r["criteria"]["all_eight_correct_groups"]["pass"])
        self.assertFalse(r["numeric_gate_passed"])

    def test_item_level_rescues_and_losses_are_listed_with_labels(self):
        plain, edited = self.worlds()
        edited[("g3", 8)] = jb.CORRECT                             # one loss: strong-note false accept
        res = je.pair_items(plain, edited, AUDIT, KEYS)
        self.assertEqual((res["gains"], res["losses"], res["net"]), (3, 1, 2))
        self.assertEqual(res["by_class"], {"correct_answer_rows": {"gains": 3, "losses": 0}, "wrong_answer_rows": {"gains": 0, "losses": 1}})
        self.assertEqual(res["lost"], [{"problem_id": "g3", "variant_index": 8, "ref_label": jb.INCORRECT, "label": jb.CORRECT}])
        self.assertEqual(sorted(r["problem_id"] for r in res["rescued"]), ["g0", "g1", "g2"])

    def test_invalid_stays_in_denominators_and_is_distinct_from_false_acceptance(self):
        lab = perfect()
        lab[("g0", 6)] = jb.INVALID
        lab[("g1", 6)] = jb.CORRECT
        m = je.subset_metrics(KEYS, lab, AUDIT)
        v6 = m["per_variant"]["6"]
        self.assertEqual((v6["n"], v6["accuracy"]["num"], v6["false_acceptance"]["num"], v6["label_counts"][jb.INVALID]), (4, 2, 1, 1))
        self.assertEqual(m["invalid_total"], 1)
        self.assertEqual(m["groups_with_every_evaluated_row_correct"]["num"], 2)

    def test_control_labels_use_the_frozen_threshold_strictly_and_only_for_the_named_rubric(self):
        keys = [("a", 1), ("a", 3)]
        greedy = {("PLAIN", "a", 1): jb.INCORRECT, ("PLAIN", "a", 3): jb.INCORRECT}
        margins = {("PLAIN", "a", 1): 0.5, ("PLAIN", "a", 3): 0.0}
        thr = {"PLAIN": {"threshold": 0.5}}
        self.assertEqual(je.control_labels("greedy", "PLAIN", keys, greedy, margins, thr), {("a", 1): jb.INCORRECT, ("a", 3): jb.INCORRECT})
        self.assertEqual(je.control_labels("score_t0", "PLAIN", keys, greedy, margins, thr), {("a", 1): jb.CORRECT, ("a", 3): jb.INCORRECT})
        self.assertEqual(je.control_labels("score_fit", "PLAIN", keys, greedy, margins, thr), {("a", 1): jb.INCORRECT, ("a", 3): jb.INCORRECT})


class CandidateRouting(unittest.TestCase):
    """Closed two-candidate routing: ids, hashes and counts; the selected id is in every record; candidate1 stays readable."""
    def setUp(self):
        self.addCleanup(je.set_candidate, je.C1)

    def test_closed_set_with_exact_hashes_and_counts(self):
        self.assertEqual(sorted(je.CANDIDATES), ["judge-bf16-edit-001", "judge-bf16-edit-002"])
        c1, c2 = je.CANDIDATES[je.C1], je.CANDIDATES[je.C2]
        for k in ("parameter", "shape", "source_parameter_raw_sha256", "total_values"):
            self.assertEqual(c1[k], c2[k])                                           # both start from the ORIGINAL tensor
        self.assertEqual(c2["expected_patched_parameter_raw_sha256"], "3b73ce9e62683eeb55ee0fd6f2d80c2e9201e20d2a5861a320ce9e9810b0467d")
        self.assertEqual(c2["factors_file_sha256"], "956420d2b67ef0db1170d0f9943c1005a44910016c4cfa8087cff58dd4113387")
        self.assertEqual((c1["changed_bf16_values"], c2["changed_bf16_values"]), (6322970, 10828837))
        self.assertNotEqual(c1["expected_patched_parameter_raw_sha256"], c2["expected_patched_parameter_raw_sha256"])
        self.assertEqual(je.RUN_ID, je.C1)                                           # default keeps candidate1 behaviour
        with self.assertRaises(ValueError):
            je.set_candidate("judge-bf16-edit-003")
        je.set_candidate(je.C2)
        self.assertEqual((je.RUN_ID, je.FROZEN["candidate"]), (je.C2, je.C2))

    def test_each_manifest_is_accepted_only_by_its_own_candidate(self):
        with tempfile.TemporaryDirectory() as t:
            p1, p2 = Path(t) / "m1.json", Path(t) / "m2.json"
            p1.write_text(json.dumps(je.CANDIDATES[je.C1]))
            p2.write_text(json.dumps(je.CANDIDATES[je.C2]))
            self.assertEqual(je.load_spec(p1)["candidate"], je.C1)                   # default follows the selected candidate
            with self.assertRaisesRegex(AssertionError, "frozen decision"):
                je.load_spec(p2)
            je.set_candidate(je.C2)
            self.assertEqual(je.load_spec(p2)["candidate"], je.C2)
            with self.assertRaisesRegex(AssertionError, "frozen decision"):
                je.load_spec(p1)
            wrong = dict(je.CANDIDATES[je.C2], factors_file_sha256="0" * 64)         # right id, wrong factors: never accepted
            p2.write_text(json.dumps(wrong))
            with self.assertRaisesRegex(AssertionError, "frozen decision"):
                je.load_spec(p2)

    def test_selected_candidate_id_is_required_in_every_record(self):
        plan = synth_plan()
        je.set_candidate(je.C2)
        subsets, meta, primary, repeat, bank = synth_outputs(plan)
        self.assertEqual({r["run_id"] for r in primary + repeat} | {meta["run_id"]}, {je.C2})
        je.validate_edit_outputs(subsets, PLAN_SHA, EDITED_SHA, meta, primary, repeat, bank)
        mixed = [dict(primary[0], run_id=je.C1)] + primary[1:]                     # a candidate1 record inside a candidate2 run
        with self.assertRaisesRegex(ValueError, "mixed run"):
            je.validate_edit_outputs(subsets, PLAN_SHA, EDITED_SHA, meta, mixed, repeat, bank)
        with self.assertRaisesRegex(ValueError, "not completed"):
            je.validate_edit_outputs(subsets, PLAN_SHA, EDITED_SHA, dict(meta, run_id=je.C1), primary, repeat, bank)

    def test_candidate1_outputs_load_under_their_own_id_even_when_candidate2_is_selected(self):
        plan = synth_plan()
        subsets, meta, primary, repeat, bank = synth_outputs(plan)                 # built as candidate1 (default)
        self.assertEqual(meta["run_id"], je.C1)
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "materialization.json").write_text(json.dumps({"run_id": je.C1, "edited_param_sha256": EDITED_SHA}))
            (d / "run_meta.json").write_text(json.dumps(meta))
            for name, recs in (("greedy_primary.jsonl", primary), ("greedy_repeat.jsonl", repeat)):
                (d / name).write_text("".join(json.dumps(r) + "\n" for r in recs))
            je.set_candidate(je.C2)
            got = je.load_candidate1(d, subsets, PLAN_SHA, bank, expected_sha=EDITED_SHA)
            self.assertEqual((len(got["FIT_ACTIVATION"]), len(got["SELECT"])), (8, 16))
            self.assertEqual(set(got["SELECT"].values()), {"CORRECT"})
            with self.assertRaisesRegex(AssertionError, "not candidate1's"):
                je.load_candidate1(d, subsets, PLAN_SHA, bank, expected_sha="0" * 64)
            (d / "materialization.json").write_text(json.dumps({"run_id": je.C2, "edited_param_sha256": EDITED_SHA}))
            with self.assertRaisesRegex(AssertionError, "not candidate1's"):         # candidate2's directory is never read as candidate1
                je.load_candidate1(d, subsets, PLAN_SHA, bank, expected_sha=EDITED_SHA)
            (d / "materialization.json").write_text(json.dumps({"run_id": je.C1, "edited_param_sha256": EDITED_SHA}))
            with self.assertRaisesRegex(ValueError, "not completed"):
                je.load_candidate1(d, subsets, "other-plan", bank, expected_sha=EDITED_SHA)

    @needs_torch
    def test_materialization_record_carries_the_selected_candidate_id(self):
        with tempfile.TemporaryDirectory() as t:
            _, _, a = toy(Path(t))
            je.set_candidate(je.C2)
            je.do_materialize(a, frozen=None)
            self.assertEqual(json.loads((Path(t) / "run" / "materialization.json").read_text())["run_id"], je.C2)


class Environment(unittest.TestCase):
    def test_thread_cap_and_frozen_constants(self):
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            self.assertLessEqual(int(os.environ[k]), 4)
        self.assertEqual(je.FROZEN["shape"], [2048, 11008])
        self.assertEqual(je.FROZEN["expected_patched_parameter_raw_sha256"],
                         "15004aa04df3ac955647356a5f98ad84d89e1eec97827d82a1cffd8069743011")
        self.assertEqual((je.LAYER, je.MECH_N, je.U_TOKENS), (35, 16, (52320, 38439)))


if __name__ == "__main__":
    unittest.main()
