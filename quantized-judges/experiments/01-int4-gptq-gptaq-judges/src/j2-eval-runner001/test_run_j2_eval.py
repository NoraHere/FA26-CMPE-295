import builtins
import copy
import json
import os
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import run_j2_eval as r


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(path):
    return r._sha(path)


def ref(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def binding():
    return {"CORRECT": list(r.CORRECT_IDS), "INCORRECT": list(r.INCORRECT_IDS)}


class SchemaTest(unittest.TestCase):
    def test_binding_and_math_bundle_shape(self):
        self.assertEqual(r.validate_binding(binding()), {
            "canonical_terminal_eos_id": 151645,
            "continuations": binding()})
        with self.assertRaises(ValueError):
            r.validate_binding({"CORRECT": [1], "INCORRECT": [2]})
        items = [{"problem_id": f"m{i}", "_ids": [1], "_text": f"p{i}"}
                 for i in range(200)]
        old = {"math_items": r.fr.frozen(items)}
        bundle = {"kind": "j2-math-prepared-v1", "old_plan_sha256": r.PINNED["old_plan"],
                  "semantic_panel_sha256": "s" * 64, "parser_sha256": r.PARSER_SHA,
                  "items": items, "gold": {f"m{i}": "1" for i in range(200)},
                  "max_new_tokens": 1024, "exact_repeats": 8,
                  "selection_or_new_questions": False}
        got, gold = r.validate_math_bundle(bundle, old)
        self.assertEqual(len(got["items"]), 200)
        self.assertEqual(gold["m0"], Fraction(1))
        bad = copy.deepcopy(bundle)
        bad["max_new_tokens"] = 16
        with self.assertRaises(ValueError):
            r.validate_math_bundle(bad, old)
        bad = copy.deepcopy(bundle)
        bad["gold"].pop("m0")
        with self.assertRaises(ValueError):
            r.validate_math_bundle(bad, old)

    def test_packet_refs_and_missing_arm_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {}
            for key in r.REF_KEYS:
                path = root / f"{key}.json"
                write(path, {})
                paths[key] = ref(path)
            packet = {"schema": r.SCHEMA, "arm": "WIKI_REPLAY",
                      **paths, "binding": binding(), "code": {"x": "0" * 64}}
            with mock.patch.object(r, "PINNED", {}), \
                    mock.patch.object(r, "validate_code", return_value=True):
                got, got_binding = r.validate_packet(packet, "a" * 64)
                self.assertEqual(got["registry"], Path(paths["registry"]["path"]).resolve())
                self.assertEqual(got_binding, {
                    "canonical_terminal_eos_id": 151645,
                    "continuations": binding()})
                bad = copy.deepcopy(packet)
                bad["arm"] = "OTHER"
                with self.assertRaises(ValueError):
                    r.validate_packet(bad)
                bad = copy.deepcopy(packet)
                bad["registry"]["sha256"] = "b" * 64
                with self.assertRaises(ValueError):
                    r.validate_packet(bad)
                bad = copy.deepcopy(packet)
                bad.pop("math_prepared")
                with self.assertRaises(ValueError):
                    r.validate_packet(bad)

    def test_input_join_wrong_case_fails(self):
        class Tok:
            def encode(self, text, add_special_tokens=False):
                return [1, 2] if text == "ok" else [9]

            def decode(self, ids, skip_special_tokens=False):
                return "ok"

        judge = [{"text": "ok", "input_ids": [1, 2],
                  "prompt_sha256": r.jb.sha256_text("ok"),
                  "token_sha256": r.jb.token_hash([1, 2])}]
        math = [{"_text": "ok", "_ids": [1, 2]}]
        self.assertTrue(r.check_input_joins(Tok(), judge, math))
        bad = copy.deepcopy(judge)
        bad[0]["prompt_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            r.check_input_joins(Tok(), bad, math)

    def test_load_data_uses_canonical_binding_without_mocking_validate_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            fit_groups = [f"fit{i}" for i in range(200)]
            select_groups = [f"sel{i}" for i in range(100)]
            capture = set(fit_groups[:32])
            for partition, groups in (("FIT", fit_groups), ("SELECT", select_groups)):
                for group in groups:
                    for variant in range(1, 7):
                        text = f"{group}|v{variant}"
                        items.append({
                            "item_id": f"{group}|v{variant}", "problem_id": group,
                            "partition": partition, "variant_index": variant,
                            "audit_correct": variant <= 3, "text": text,
                            "input_ids": [1, 2],
                            "prompt_sha256": r.jb.sha256_text(text),
                            "token_sha256": r.jb.token_hash([1, 2]),
                            "capture_fit": partition == "FIT" and group in capture,
                        })
            math_items = [{"problem_id": f"m{i}", "_ids": [1],
                           "_text": f"p{i}"} for i in range(200)]
            old = {"module_sha256": r.ce.helper_hashes(),
                   "script_sha256": r.jb.sha256_file(r.ce.__file__),
                   "artifacts": {"original": {"file_sha256": {"a": "0" * 64},
                                               "exact_file_set": True}},
                   "tokenizer": {"files_sha256": {"b": "1" * 64}},
                   "math_items": r.fr.frozen(math_items)}
            bundle = {"kind": "bundle", "old_plan_sha256": r.PINNED["old_plan"],
                      "semantic_panel_sha256": "s" * 64,
                      "parser_sha256": r.PARSER_SHA, "items": math_items,
                      "gold": {f"m{i}": "1" for i in range(200)},
                      "max_new_tokens": 1024, "exact_repeats": 8,
                      "selection_or_new_questions": False}
            paths = {}
            for key, value in (("development_items", items), ("old_plan", old),
                               ("math_prepared", bundle), ("profile_spec", {})):
                path = root / f"{key}.json"
                write(path, value)
                paths[key] = path
            got, plan, got_bundle, gold, profile = r.load_data(
                paths, r.validate_binding(binding()))
            self.assertEqual(len(got), 1800)
            self.assertEqual(len(got_bundle["items"]), 200)
            self.assertEqual(gold["m0"], Fraction(1))
            self.assertEqual(profile, {})

    def test_registry_requires_both_arms_and_rebuild_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arms = {}
            entries = []
            for arm in r.ARMS:
                paths = {}
                for name in ("packet", "native_proof", "acceptance"):
                    path = root / f"{arm}.{name}.json"
                    write(path, {})
                    paths[name] = ref(path)
                entries.append(paths)
                arms[arm] = {"packet_sha256": paths["packet"]["sha256"],
                             "refs": paths}
            registry = {"kind": "j2_two_control_registry",
                        "ready_for_quality": True, "quality_accepted": False,
                        "arms": arms, "native_proof_pending": False}
            path = root / "registry.json"
            write(path, registry)
            with mock.patch.object(r.n, "build_registry", return_value=registry):
                self.assertEqual(r.verify_registry(path, sha(path)), registry)
                missing = copy.deepcopy(registry)
                missing["arms"].pop("JUDGE_MIX")
                write(path, missing)
                with self.assertRaises(ValueError):
                    r.verify_registry(path, sha(path))

    def test_guard_rejects_before_torch_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=True), \
                    mock.patch.object(builtins, "__import__",
                                      side_effect=AssertionError("torch imported")):
                with self.assertRaises(RuntimeError):
                    r.run_gpu({"arm": "WIKI_REPLAY"}, "a" * 64, {}, binding(),
                              {}, Path(tmp) / "out")
            process = json.loads((Path(tmp) / "out/process.json").read_text())
            self.assertFalse(process["completed"])
            self.assertIn("SLURM", process["error"])

    def test_source_tokenizer_uses_source_nine_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            names = [f"f{i}" for i in range(9)]
            for name in names:
                (source / name).write_text(name, encoding="utf-8")
            profile = {"expect": {"tokenizer_files_sha256":
                                  {name: sha(source / name) for name in names}}}
            self.assertEqual(set(r._source_tokenizer_hashes(source, profile)),
                             set(names))
            quantized = Path(tmp) / "quantized"
            quantized.mkdir()
            for name in names[:-1]:
                (quantized / name).write_text(name, encoding="utf-8")
            with self.assertRaises(ValueError):
                r._source_tokenizer_hashes(quantized, profile)

    def test_native_facts_require_passed_and_accepted_identity(self):
        identity = {"loaded_binary_sha256": {"lib": r.n.EXPECTED_BINARY_SHA},
                    "source_sha256": {"marlin.py": "a" * 64}}
        accepted = {"native_identity": copy.deepcopy(identity)}
        events = [
            {"name": "gptq_marlin_gemm", "device_type": "CPU",
             "count": r.q.PROFILE_MIN_CALLS, "device_time_us": 0},
            {"name": "marlin_kernel", "device_type": "CUDA",
             "count": 1, "device_time_us": 5.0},
        ]
        proof = r.q.analyze_profile(events)
        facts = {"execution_proof": proof,
                 "native_identity": copy.deepcopy(identity)}
        self.assertTrue(r._check_native_facts(facts, accepted)["passed"])
        bad = copy.deepcopy(facts)
        bad["execution_proof"]["passed"] = False
        with self.assertRaises(ValueError):
            r._check_native_facts(bad, accepted)
        bad = copy.deepcopy(facts)
        bad["execution_proof"]["marlin_op_calls"] = 1
        with self.assertRaises(ValueError):
            r._check_native_facts(bad, accepted)
        bad = copy.deepcopy(facts)
        bad["native_identity"]["source_sha256"]["marlin.py"] = "b" * 64
        with self.assertRaises(ValueError):
            r._check_native_facts(bad, accepted)

    def test_early_failure_writes_partial_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with mock.patch.object(r.n.rec, "_check_slurm"), \
                    mock.patch.object(builtins, "__import__",
                                      side_effect=RuntimeError("no torch")):
                with self.assertRaises(RuntimeError):
                    r.run_gpu({"arm": "WIKI_REPLAY"}, "a" * 64, {}, binding(),
                              {}, out)
            process = json.loads((out / "process.json").read_text())
            self.assertFalse(process["completed"])
            self.assertIn("no torch", process["error"])
            self.assertEqual(process["counter_trace"], {})


if __name__ == "__main__":
    unittest.main()
