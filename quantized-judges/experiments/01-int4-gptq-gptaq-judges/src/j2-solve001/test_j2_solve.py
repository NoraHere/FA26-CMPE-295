import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for path in (CODE / "refs", CODE, CODE / "j2-calibration001", HERE):
    sys.path.insert(0, str(path))
import bias_export_001 as b
import judge_baseline_001 as jb
import judge_int4_001 as q
import j2_calibration
import j2_solve


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def real_bias_names():
    return {f"model.layers.{layer}.self_attn.{name}_proj.bias": [1]
            for layer in range(36) for name in ("q", "k", "v")}


def inputs_fixture(root):
    (root / "source").mkdir()
    files = {"manifest.json": {}, "proposed.json": {}, "plan.json": {},
             "sealed.json": {}, "proof.json": {}}
    for name in files:
        write(root / name, {})
    expected = {
        "base_manifest_sha256": sha(root / "manifest.json"),
        "proposed_config_sha256": sha(root / "proposed.json"),
        "calibration_plan_sha256": sha(root / "plan.json"),
        "sealed_provenance_sha256": sha(root / "sealed.json"),
        "prepare_dataset_proof_sha256": sha(root / "proof.json"),
        "j2_calibration_sha256": sha(j2_calibration.__file__),
        "j2_solve_sha256": sha(j2_solve.__file__),
        "judge_int4_001_sha256": sha(q.__file__),
        "bias_export_001_sha256": sha(b.__file__),
        "staged_bundle_sha256": "a" * 64,
    }
    return {"source_dir": str(root / "source"),
            "base_manifest": str(root / "manifest.json"),
            "proposed_config": str(root / "proposed.json"),
            "calibration_plan": str(root / "plan.json"),
            "sealed_provenance": str(root / "sealed.json"),
            "prepare_dataset_proof": str(root / "proof.json"),
            "expected": expected}


class FakeBackend:
    def __init__(self, fail_stage=None, changed=False, ready=True, config_changed=False):
        self.fail_stage, self.changed, self.ready = fail_stage, changed, ready
        self.config_changed = config_changed

    def prepare(self):
        return {"source": {"file_sha256": {"a": "1" * 64}},
                "paths": {"proposed_config": Path("/invented/proposed.json")},
                "entry": {}}

    def freeze(self, ctx, out, scratch, progress=None):
        if progress is not None:
            progress["stage"] = "frozen"
        return {"freeze": {"kind": "invented_freeze", "arm": "WIKI_REPLAY"}}

    def solve(self, ctx, state, out, scratch, progress=None):
        if not (out / "quantize_freeze.json").is_file():
            raise AssertionError("freeze was not written before load")
        if progress is not None:
            progress["stage"] = "loading"
            progress["loaded"] = {"invented": True}
            progress["measured"] = {"top_model_forward_trace":
                                    {"attempts": 2, "completed": 1, "input_tokens": 10},
                                    "note": "top-model hook only; not all partial/module forwards"}
        if self.fail_stage == "quantize":
            if progress is not None:
                progress["stage"] = "quantize_failed"
            raise RuntimeError("invented quantize failure")
        if self.fail_stage == "save":
            if progress is not None:
                progress["stage"] = "save_failed"
            raise RuntimeError("invented save failure")
        return {"all_252_replaced": self.ready,
                "module_row_violations": [] if self.ready else ["invented bad row"],
                "sources_unchanged": True, "config_unchanged": True,
                "saved_embedding_matches_source": True,
                "saved_config_check": {"invented": "checked"},
                "inventory_status": "PASS", "accepted_for_native": False,
                "quality_accepted": False}

    def rehash(self, ctx):
        return {"source": ctx["source"],
                "source_unchanged": not self.changed,
                "config_sha256": "2" * 64 if self.config_changed else "1" * 64}


class T(unittest.TestCase):
    def test_invalid_pins_rejected_before_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = inputs_fixture(root)
            j2_solve.validate_inputs(good)
            for key in ("proposed_config_sha256", "calibration_plan_sha256",
                        "base_manifest_sha256"):
                bad = copy.deepcopy(good)
                bad["expected"][key] = "0" * 64
                with self.subTest(key=key):
                    with self.assertRaises(ValueError):
                        j2_solve.validate_inputs(bad)
            with self.assertRaises(ValueError):
                j2_solve.prepare_inputs(good, "OTHER")

    def test_prepare_proof_requires_actual_schema_and_order(self):
        h = "0" * 64
        plan_sha = "1" * 64
        sealed = {"plans": {arm: {"row_token_hashes": [h] * 128}
                            for arm in j2_solve.ARMS},
                  "plan_canonical_sha256": {arm: h for arm in j2_solve.ARMS}}
        proof = {"status": "ACTUAL_INSTALLED_PREPARE_DATASET_EXACT_TOKEN_PRESERVATION_PASS",
                 "plan_sha256": plan_sha,
                 "base_source_sha256": j2_solve.BASE_SHA,
                 "calibration_source_sha256": j2_solve.CAL_SHA,
                 "invocation": "invented unbound CPU shell; no model loaded",
                 "gpu_allocated": False, "model_loads": 0, "model_forwards": 0,
                 "arms": {arm: {"rows": 128, "tokens": 262144,
                                "prepared_order_ids_and_masks_exact": True,
                                "canonical_rows_sha256": h}
                          for arm in j2_solve.ARMS}}
        j2_solve.validate_prepare_proof(proof, sealed, plan_sha)
        bad = copy.deepcopy(proof)
        bad["arms"]["WIKI_REPLAY"]["prepared_order_ids_and_masks_exact"] = False
        with self.assertRaises(ValueError):
            j2_solve.validate_prepare_proof(bad, sealed, plan_sha)

    def test_runtime_preflight_requires_slurm_gpu0(self):
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "1",
                                          "SLURM_JOB_GPUS": "1"}, clear=False):
            with self.assertRaises(RuntimeError):
                j2_solve._runtime_preflight(object())

    def test_dense_load_call_omits_local_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch = type("FakeTorch", (), {"bfloat16": "bf16"})
            args, kwargs = q.dense_load_call(torch, "frozen-config", Path(tmp))
            self.assertEqual(args, (str(Path(tmp)),))
            self.assertEqual(kwargs["dtype"], "bf16")
            self.assertEqual(kwargs["attn_implementation"], "sdpa")
            self.assertFalse(kwargs["trust_remote_code"])
            self.assertNotIn("local_files_only", kwargs)
            self.assertEqual(set(j2_solve.SOLVE_KWARGS),
                             {"calibration_concat_size", "calibration_sort", "batch_size",
                              "backend", "adapter", "adapter_calibration_dataset",
                              "calibration_data_min_length", "calibration_concat_separator",
                              "embed_quant_config", "embed_quant_mode", "checkpoint"})

    def test_freeze_written_before_fake_load_and_no_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, scratch = root / "out", root / "scratch"
            inputs = {"expected": {"proposed_config_sha256": "1" * 64}}
            j2_solve.run_arm(inputs, "WIKI_REPLAY", out, scratch, FakeBackend())
            record = json.loads((out / "quantize_record.json").read_text(encoding="utf-8"))
            self.assertTrue((out / "quantize_freeze.json").is_file())
            self.assertTrue(record["solve_ready"])
            self.assertFalse(record["completed"])
            self.assertFalse(record["accepted_for_native"])
            self.assertFalse(record["quality_accepted"])
            self.assertTrue(record["source_unchanged_after"])

    def test_quantize_failure_retains_progress_and_rehash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, scratch = root / "out", root / "scratch"
            inputs = {"expected": {"proposed_config_sha256": "1" * 64}}
            with self.assertRaises(RuntimeError):
                j2_solve.run_arm(inputs, "WIKI_REPLAY", out, scratch,
                                 FakeBackend(fail_stage="quantize"))
            record = json.loads((out / "quantize_record.json").read_text(encoding="utf-8"))
            self.assertIn("invented quantize failure", record["error"])
            self.assertIn("source_rehash_after", record)
            self.assertEqual(record["progress"]["stage"], "failed")
            self.assertEqual(record["progress"]["measured"]["top_model_forward_trace"]["attempts"], 2)
            self.assertFalse(record["completed"])
            self.assertFalse(record["accepted_for_native"])

    def test_save_failure_retains_load_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, scratch = root / "out", root / "scratch"
            inputs = {"expected": {"proposed_config_sha256": "1" * 64}}
            with self.assertRaises(RuntimeError):
                j2_solve.run_arm(inputs, "WIKI_REPLAY", out, scratch,
                                 FakeBackend(fail_stage="save"))
            record = json.loads((out / "quantize_record.json").read_text(encoding="utf-8"))
            self.assertIn("invented save failure", record["error"])
            self.assertIn("loaded", record["progress"])
            self.assertIn("source_rehash_after", record)
            self.assertFalse(record["accepted_for_native"])

    def test_config_change_after_solve_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, scratch = root / "out", root / "scratch"
            inputs = {"expected": {"proposed_config_sha256": "1" * 64}}
            with self.assertRaises(AssertionError):
                j2_solve.run_arm(inputs, "WIKI_REPLAY", out, scratch,
                                 FakeBackend(config_changed=True))
            record = json.loads((out / "quantize_record.json").read_text(encoding="utf-8"))
            self.assertFalse(record["accepted_for_native"])
            self.assertFalse(record["completed"])

    def test_source_change_after_solve_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, scratch = root / "out", root / "scratch"
            inputs = {"expected": {"proposed_config_sha256": "1" * 64}}
            with self.assertRaises(AssertionError):
                j2_solve.run_arm(inputs, "WIKI_REPLAY", out, scratch,
                                 FakeBackend(changed=True))
            record = json.loads((out / "quantize_record.json").read_text(encoding="utf-8"))
            self.assertFalse(record["source_unchanged_after"])
            self.assertFalse(record["accepted_for_native"])

    def test_incomplete_rows_cannot_claim_solve_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, scratch = root / "out", root / "scratch"
            inputs = {"expected": {"proposed_config_sha256": "1" * 64}}
            with self.assertRaises(AssertionError):
                j2_solve.run_arm(inputs, "WIKI_REPLAY", out, scratch,
                                 FakeBackend(ready=False))
            record = json.loads((out / "quantize_record.json").read_text(encoding="utf-8"))
            self.assertFalse(record["solve_ready"])
            self.assertFalse(record["accepted_for_native"])

    def test_duplicate_module_rows_fail_validation(self):
        expected = q.expected_quantized_names()
        rows = []
        for name in expected:
            parts = name.split(".")
            rows.append({"module": parts[-1], "layer": int(parts[2]),
                         "loss": 1.0, "damp": 0.01, "samples": 262144})
        rows[1] = dict(rows[0])
        self.assertTrue(q.validate_module_rows(rows, expected))

    def test_structured_inventory_audit_accepts_exact108(self):
        class FakeB:
            def bias_shapes(self, cfg, n_layers=36):
                return real_bias_names()

            def checkpoint_headers(self, directory):
                return ({**{name: {} for name in self.bias_shapes({})},
                         "quantized": {}}, {})

            def read_tensor(self, directory, headers, name):
                return object()

            def check_bias(self, raw, source, shape):
                return {"ok": True}

        class FakeQ:
            def check_inventory(self, projected, cfg, stats_fn):
                return {"nonbias": "ok"}

        cfg = {"num_hidden_layers": 36}
        meta = {name: {"dtype": "F16"} for name in real_bias_names()}
        audit = j2_solve.audit_raw_inventory("raw", "source", meta, cfg,
                                             FakeQ(), FakeB(), None)
        self.assertEqual(audit["status"], "PENDING_CANONICAL_EXPORT")
        self.assertEqual(len(audit["bias_facts"]), 108)

    def test_structured_inventory_audit_mixed_defect_is_technical(self):
        class FakeB:
            def bias_shapes(self, cfg, n_layers=36):
                return real_bias_names()

            def checkpoint_headers(self, directory):
                return ({**{name: {} for name in self.bias_shapes({})},
                         "quantized": {}}, {})

            def read_tensor(self, directory, headers, name):
                return object()

            def check_bias(self, raw, source, shape):
                return {"ok": True}

        class MixedQ:
            def check_inventory(self, projected, cfg, stats_fn):
                raise ValueError("invalid qweight")

        cfg = {"num_hidden_layers": 36}
        meta = {name: {"dtype": "F16"} for name in real_bias_names()}
        audit = j2_solve.audit_raw_inventory("raw", "source", meta, cfg,
                                             MixedQ(), FakeB(), None)
        self.assertEqual(audit["status"], "TECHNICAL")
        self.assertIn("invalid qweight", audit["error"])

    def test_structured_inventory_audit_rejects_source_cast(self):
        class FakeB:
            def bias_shapes(self, cfg, n_layers=36):
                return real_bias_names()

            def checkpoint_headers(self, directory):
                return ({**{name: {} for name in self.bias_shapes({})},
                         "quantized": {}}, {})

            def read_tensor(self, directory, headers, name):
                return object()

            def check_bias(self, raw, source, shape):
                raise AssertionError("raw F16 bias is not source BF16.to(F16)")

        class FakeQ:
            def check_inventory(self, projected, cfg, stats_fn):
                return {"nonbias": "ok"}

        cfg = {"num_hidden_layers": 36}
        meta = {name: {"dtype": "F16"} for name in real_bias_names()}
        audit = j2_solve.audit_raw_inventory("raw", "source", meta, cfg,
                                             FakeQ(), FakeB(), None)
        self.assertEqual(audit["status"], "TECHNICAL")
        self.assertIn("BF16.to(F16)", audit["error"])

    def test_structured_inventory_audit_rejects_wrong_bias_count(self):
        class FakeB:
            def bias_shapes(self, cfg, n_layers=36):
                return {name: [1] for name in list(real_bias_names())[:107]}

            def checkpoint_headers(self, directory):
                return ({**{name: {} for name in self.bias_shapes({})},
                         "quantized": {}}, {})

            def read_tensor(self, directory, headers, name):
                return object()

            def check_bias(self, raw, source, shape):
                return {"ok": True}

        class FakeQ:
            def check_inventory(self, projected, cfg, stats_fn):
                return {"nonbias": "ok"}

        cfg = {"num_hidden_layers": 36}
        meta = {name: {"dtype": "F16"} for name in FakeB().bias_shapes({})}
        audit = j2_solve.audit_raw_inventory("raw", "source", meta, cfg,
                                             FakeQ(), FakeB(), None)
        self.assertEqual(audit["status"], "TECHNICAL")

    def test_exclusive_output_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                j2_solve.run_arm({"expected": {"proposed_config_sha256": "1" * 64}},
                                 "WIKI_REPLAY", out, root / "scratch", FakeBackend())


if __name__ == "__main__":
    unittest.main()
