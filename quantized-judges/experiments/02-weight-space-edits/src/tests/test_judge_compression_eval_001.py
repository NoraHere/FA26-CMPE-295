"""Invented CPU fixtures only. No models, CUDA, private panels or installed GPTQModel import."""
import copy
import inspect
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import judge_compression_eval_001 as e
import judge_int4_001 as q


def profile(w4=False):
    gc = e.jb.hf_generation_kwargs([99], 99, None)
    gc.pop("max_new_tokens")
    p = {"python": "3.12.fixture", "torch": "2.fixture", "transformers": "4.fixture", "torch_cuda": "12.fixture",
         "gpu": [{"name": "invented GPU", "capability": [8, 0], "total_memory_bytes": 100}], "cudnn_version": 1, "nvidia_smi": "fixture driver",
         "sdpa_backend_flags": {k: False for k in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled")},
         "tf32": {"cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False, "float32_matmul_precision": "highest"},
         "attn_implementation": "sdpa", "dtype": "bfloat16", "cache": {"class": "DynamicCache", "key_dtypes": ["torch.bfloat16"], "value_dtypes": ["torch.bfloat16"]},
         "generation_config": gc, "tokenizer_files_sha256": {"tokenizer.json": "a" * 64}, "tokenizer_chat_template_sha256": "b" * 64,
         "batch_size": 1, "seed": 295, "torch_deterministic_algorithms": False}
    if w4:
        p.update(w4_gptqmodel="fixture", w4_package_sources_sha256={"marlin.py": "c" * 64},
                 w4_kernel_build_sha256=["d" * 64], w4_native_source_sha256={"marlin.py": "c" * 64})
    return p


def spec():
    return {"name": "fixture", "expect": profile(), "adoptable": True, "_sha256": "s" * 64}


def plan():
    def item(task, v, index):
        return {"arm": "PLAIN" if task == "judge" else "MATH", "problem_id": "j" if task == "judge" else "m", "item_id": f"{task}{v}",
                "variant_index": v, "arm_index": index, "question_index": 0, "prompt_sha256": "p" * 64, "token_sha256": "t" * 64, "n_prompt_tokens": 2}
    return {"run_id": e.RUN_ID, "kind": "eval_plan", "script_sha256": e.jb.sha256_file(e.__file__), "eos": {"checkpoint_eos_ids": [99]},
            "judge_items": [item("judge", v, v - 1) for v in range(1, 7)], "math_items": [item("math", 0, 0)],
            "artifacts": {k: {"param_sha256": e.PARAM_SHA[k], "file_sha256": {"tensor": "a" * 64}} for k in ("original", "candidate2", "control")}}


def fixture(task="judge"):
    p, arm = plan(), "original_bf16"
    param, art = p["artifacts"]["original"]["param_sha256"], e.sha_json(p["artifacts"]["original"])
    procname = f"{arm}.{task}.process.json"
    base = {"run_id": e.RUN_ID, "arm": arm, "profile": "fixture", "plan_sha256": "plan", "completed": True, "pid": 7,
            "profile_sha256": spec()["_sha256"], "script_sha256": p["script_sha256"], "process_file": procname}
    meta = {**base, "kind": "eval_task_meta", "task": task, "phases": {f"{task}_primary": {}, f"{task}_repeat": {}}, "repeat_mismatches": 0}
    proc = {**base, "kind": "eval_process", "tasks": [task], "n_checkpoints_loaded": 1, "hashes_unchanged": True, "hooks_absent": True,
            "loaded_param_sha256": param, "param_sha256": param, "artifact_sha256": art, "profile_mismatches": [], "observed_profile": profile(),
            "backend_info": {"parameter_dtypes": ["torch.bfloat16"], "parameter_devices": ["cuda:0"], "quantization_config": None}}
    gold = {"m": Fraction(2)}
    primary, repeat = [], []
    for it in e.items_of(p, task):
        gen = {"text": "CORRECT" if task == "judge" else "#### 2", "token_ids": [1, 99]}
        primary.append(e.build_record("plan", arm, task, "fixture", param, art, it, "primary", gen, [99], gold))
        r = e.build_record("plan", arm, task, "fixture", param, art, it, "repeat", gen, [99], gold)
        repeat.append({**r, "primary_token_ids_equal": True})
    return p, meta, proc, primary, repeat, gold, param, art


class RuntimeTests(unittest.TestCase):
    def test_complete_schema_and_missing_cache_fail_closed(self):
        self.assertEqual(e.profile_mismatches(profile(), spec(), False), [])
        missing = profile()
        del missing["cache"]
        sparse = {"expect": {"torch": missing["torch"]}}
        self.assertTrue(e.profile_mismatches(missing, sparse, False))
        self.assertTrue(e.comparable({"bf": missing, "w4": profile(True)}, False))

    def test_hardware_math_task_identity_and_common_union(self):
        got = {(a, t): {"validation": {"observed_profile": profile()}} for a in ("original_bf16", "candidate2_bf16") for t in e.TASKS}
        self.assertEqual(e.runtime_gate(got, ["original_bf16", "candidate2_bf16"], True), [])
        got[("candidate2_bf16", "math")]["validation"]["observed_profile"]["gpu"][0]["name"] = "different"
        self.assertTrue(e.runtime_gate(got, ["original_bf16", "candidate2_bf16"], True))
        extra = profile(True)
        extra["additional_common_numeric_field"] = "must compare"
        self.assertIn("additional_common_numeric_field", e.comparable({"bf": profile(), "w4": extra}, False))

    def test_gate_never_calls_calculator_on_mismatch(self):
        got = {(a, "judge"): {"validation": {"observed_profile": profile(a.endswith("w4"))}} for a in ("original_bf16", "original_w4")}
        got[("original_w4", "judge")]["validation"]["observed_profile"]["torch"] = "different"
        with patch.object(e, "did", side_effect=AssertionError("DiD must not execute")):
            out = e.gated_section(got, ["original_bf16", "original_w4"], ("judge",), False, lambda: {"did": e.did()})
        self.assertEqual(out["status"], "RUNTIME_MISMATCH")
        self.assertNotIn("did", out)

    def test_sparse_profile_registration_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                e.write_profile(td, "sparse", {"expect": {"torch": "fixture"}})
            e.write_profile(td, "complete", {"expect": profile()})
            self.assertEqual(e.load_profile(td, "complete")["expect"], profile())


class IntegrityTests(unittest.TestCase):
    def validate(self, ctx):
        p, meta, proc, primary, repeat, gold, param, art = ctx
        return e.validate_task(p, "plan", "original_bf16", meta["task"], "fixture", meta, proc, primary, repeat, gold,
                               lambda ids: "CORRECT" if meta["task"] == "judge" else "#### 2", param, art, strict_counts=False)

    def test_both_task_schemas_and_counts(self):
        self.assertEqual(e.budget(), {"primary_per_arm": 2000, "repeat_per_arm": 24, "primary_total": 12000, "repeat_total": 144})
        for task in e.TASKS:
            self.assertTrue(self.validate(fixture(task))["eligible"])
        self.assertEqual(e.budget(1, ("judge",))["primary_total"], 1800)
        self.assertEqual(e.budget(1, ("math",))["repeat_total"], 8)

    def test_duplicate_missing_decode_and_parser_tampering(self):
        for mutate in (lambda c: c[3].append(copy.deepcopy(c[3][0])), lambda c: c[3].pop(),
                       lambda c: c[3][0].update(response_text="INCORRECT"), lambda c: c[3][0].update(label="INCORRECT"),
                       lambda c: c[3][0].update(prompt_token_sha256="altered")):
            ctx = fixture()
            mutate(ctx)
            self.assertFalse(self.validate(ctx)["eligible"])

    def test_exact_repeats_cannot_be_hidden_by_meta(self):
        ctx = fixture()
        ctx[4][0]["response_token_ids"] = [2, 99]
        self.assertFalse(self.validate(ctx)["eligible"])

    def test_math_finish_uses_1024_cap_and_frozen_extractor(self):
        p = plan()
        rec = e.build_record("p", "original_bf16", "math", "fixture", "param", "artifact", p["math_items"][0], "primary",
                             {"text": "#### 2", "token_ids": [1] * 16}, [99], {"m": Fraction(2)})
        self.assertEqual(rec["finish_reason"], "other")
        self.assertTrue(rec["sem_correct"])
        rec = e.build_record("p", "original_bf16", "judge", "fixture", "param", "artifact", p["judge_items"][0], "primary", {"text": "Correct", "token_ids": [1]}, [99])
        self.assertEqual(rec["label"], e.jb.INVALID)

    def test_bindings_reject_replaced_profile_plan_and_wrong_task(self):
        p, meta, proc, *_ = fixture()
        self.assertEqual(e.process_binding_errors(p, "plan", "original_bf16", "judge", "fixture", spec(), proc, meta), [])
        for changed_spec, changed_plan, task in (({**spec(), "_sha256": "replacement"}, "plan", "judge"), (spec(), "replaced", "judge"), (spec(), "plan", "math")):
            self.assertTrue(e.process_binding_errors(p, changed_plan, "original_bf16", task, "fixture", changed_spec, proc, meta))

    def test_separate_task_manifests_are_immutable_and_validate(self):
        with tempfile.TemporaryDirectory() as td:
            for task in e.TASKS:
                p, meta, proc, *_ = ctx = fixture(task)
                process_path = Path(td) / proc["process_file"]
                e.write_record(process_path, proc)
                self.assertTrue(self.validate(ctx)["eligible"])
                self.assertEqual(e.read_json(process_path)["tasks"], [task])
                with self.assertRaises(FileExistsError):
                    e.write_record(process_path, proc)
            self.assertEqual(len(list(Path(td).glob("*.process.json"))), 2)

    def test_loaded_validation_rechecks_current_profile_hash(self):
        p, meta, proc, primary, repeat, gold, param, art = fixture()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = {"primary.jsonl": primary, "repeat.jsonl": repeat}
            for name, rows in files.items():
                (root / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
            e.write_record(root / "process.json", proc)
            e.write_record(root / "meta.json", meta)
            names = [*files, "process.json", "meta.json"]
            val = {"run_id": e.RUN_ID, "kind": "arm_task_validation", "arm": "original_bf16", "task": "judge", "profile": "fixture", "plan_sha256": "plan",
                   "profile_sha256": spec()["_sha256"], "script_sha256": p["script_sha256"], "eligible": True, "observed_profile": profile(), "files_dir": td,
                   "files": {n: e.jb.sha256_file(root / n) for n in names}, "primary_file": "primary.jsonl", "repeat_file": "repeat.jsonl", "process_file": "process.json",
                   "meta_file": "meta.json", "param_sha256": param, "artifact_sha256": art}
            e.write_record(root / "validation/fixture/original_bf16.judge.json", val)
            with patch.object(e, "load_plan", return_value=(p, "plan")), patch.object(e, "load_profile", return_value=spec()):
                self.assertIsNotNone(e.load_validated(root, "fixture", "original_bf16", "judge"))
            with patch.object(e, "load_plan", return_value=(p, "plan")), patch.object(e, "load_profile", return_value={**spec(), "_sha256": "replacement"}):
                with self.assertRaisesRegex(AssertionError, "binding"):
                    e.load_validated(root, "fixture", "original_bf16", "judge")

    def test_incomplete_historical_profile_cannot_be_adopted(self):
        rt = {"python": "3.12.fixture", "versions": {"torch": "2.fixture", "transformers": "4.fixture"}, **{k: profile()[k] for k in ("torch_cuda", "gpu", "cudnn_version", "nvidia_smi", "sdpa_backend_flags", "tf32")}}
        meta = {"runtime": rt, "transformers_backend": {"effective_generation_config": profile()["generation_config"], "attn_implementation": "sdpa", "model_dtype": "torch.bfloat16"}}
        old = {"settings": {"batch_size": 1, "seed": 295}, "original_model": {"file_sha256": {"tokenizer.json": "a" * 64}}}
        derived = e.derive_old_profile(old, meta, plan())
        self.assertTrue(e.profile_mismatches(derived, {"expect": {"torch": "2.fixture"}}, False))


class LineageTests(unittest.TestCase):
    def test_only_scratch_paths_normalized(self):
        a = {"dataclass": {"bits": 4, "offload_to_disk_path": "/scratch/a", "hessian": {"staging_dtype": "float32"}},
             "export_config": {"bits": 4, "meta": {"offload_to_disk_path": "/scratch/a", "hessian": {"staging_dtype": "float32"}}}}
        b = copy.deepcopy(a)
        b["dataclass"]["offload_to_disk_path"] = "/scratch/b"
        b["export_config"]["meta"]["offload_to_disk_path"] = "/scratch/b"
        self.assertEqual(e.scientific_w4_config(a), e.scientific_w4_config(b))
        self.assertEqual(a["dataclass"]["offload_to_disk_path"], "/scratch/a")
        b["dataclass"]["hessian"]["staging_dtype"] = "float16"
        self.assertNotEqual(e.scientific_w4_config(a), e.scientific_w4_config(b))

    def test_missing_native_quant_runtime_precision_and_scale_fail(self):
        fields = ("proposed_config_sha256", "calibration_rows_sha256", "calibration_rows_file_sha256", "effective_config", "package", "versions", "solver_env", "inventory_dtypes",
                  "quantize_kwargs", "scale_dtypes", "quantization_runtime", "quantization_precision", "native_identity", "tie_api_sources")
        lin = {k: {"fixture": "value"} for k in fields}
        entries = {"a": {"common_lineage": lin}, "b": {"common_lineage": copy.deepcopy(lin)}}
        self.assertEqual(e.w4_common_mismatches(entries), [])
        for key in ("effective_config", "quantization_runtime", "quantization_precision", "scale_dtypes", "native_identity"):
            changed = copy.deepcopy(entries)
            changed["b"]["common_lineage"][key] = {"fixture": "changed"}
            self.assertIn(key, e.w4_common_mismatches(changed))
            del changed["b"]["common_lineage"][key]
            self.assertIn(key, e.w4_common_mismatches(changed))

    def test_actual_loaded_identity_excludes_unloaded_cache_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            binary, unloaded, src = root / "marlin_fixture.so", root / "marlin_unused.so", root / "marlin.py"
            binary.write_bytes(b"fixture build")
            unloaded.write_bytes(b"unloaded build")
            src.write_text("# invented implementation")
            identity = q.loaded_native_identity({"marlin_fixture": SimpleNamespace(__file__=str(binary))}, "", src)
            self.assertEqual(list(identity["loaded_binary_sha256"]), [str(binary.resolve())])
            with self.assertRaises(AssertionError):
                q.loaded_native_identity({}, "", src)


class SummaryTests(unittest.TestCase):
    def test_pending_math_does_not_become_full_complete(self):
        out = e.finalize_summary({"primary": {"status": "COMPLETE"}, "math": {"status": "PENDING", "pending": ["control:math"]}})
        self.assertTrue(out["primary_ready"])
        self.assertFalse(out["full_complete"])
        self.assertEqual(out["status"], "PRIMARY_READY")

    def test_mismatched_control_suppresses_scientific_calculation(self):
        got = {(a, "judge"): {"validation": {"observed_profile": profile()}} for a in ("candidate2_bf16", "control_bf16")}
        got[("control_bf16", "judge")]["validation"]["observed_profile"]["tf32"]["cuda_matmul_allow_tf32"] = True
        with patch.object(e, "bf16_primary", side_effect=AssertionError("must not calculate")):
            out = e.gated_section(got, ["candidate2_bf16", "control_bf16"], ("judge",), True, lambda: e.bf16_primary())
        self.assertEqual(out["status"], "RUNTIME_MISMATCH")

    def test_semantic_boundary_is_unchanged(self):
        self.assertEqual(e.sm.semantic_screen(190, 190, -4, -0.049, 200, True)["status"], "PRESERVATION_SCREEN_PASSED")
        self.assertEqual(e.sm.semantic_screen(190, 190, -4, -0.05, 200, True)["status"], "PRESERVATION_NOT_ESTABLISHED")
        self.assertEqual(e.sm.semantic_screen(190, 189, 0, 0, 200, True)["status"], "MEASUREMENT_INCONCLUSIVE_INSUFFICIENT_COVERAGE")

    def test_bf16_command_path_has_no_gptqmodel_dependency(self):
        self.assertNotIn("q.", inspect.getsource(e.observe_cache))
        self.assertNotIn("gptqmodel", inspect.getsource(e.do_prepare).lower())
        self.assertIn("bf16", inspect.getsource(e.do_run_arm))

    def test_w4_seed_is_set_before_loader_initialization(self):
        calls = []
        fake_torch = SimpleNamespace(manual_seed=lambda seed: calls.append(("seed", seed)))
        class StopBeforeModelLoad(Exception):
            pass
        def api():
            calls.append(("import_api", None))
            raise StopBeforeModelLoad()
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(GenerationConfig=object)}), patch.object(e.q, "import_gptq_api", side_effect=api):
            with self.assertRaises(StopBeforeModelLoad):
                e.load_w4("unused", None, {}, fake_torch)
        self.assertEqual(calls, [("seed", 295), ("import_api", None)])


if __name__ == "__main__":
    unittest.main()
