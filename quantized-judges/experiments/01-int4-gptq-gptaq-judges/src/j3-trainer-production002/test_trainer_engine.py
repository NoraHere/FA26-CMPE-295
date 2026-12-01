import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import journal_controller
import production_provider as pp
import scale_core as sc
import state_schema as schema
import trainer_engine as te

ROOT = Path(os.environ["J3_CODE_ROOT"]).resolve()
MODEL = ROOT / "refs" / "j3-trainer-invented-model009b"
INPUTS = ROOT / "refs" / "j3-trainer-invented009"


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.allowed = Path(self.tmp.name) / "allowed"
        self.allowed.mkdir()
        self.root = self.allowed / "trial"
        self.provider = te.ToyProvider(MODEL, INPUTS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_actual_update_committed_and_retained(self):
        tr = te.Trainer(self.provider, self.root, self.allowed)
        ctl = tr.create(MODEL / "parent-scales.safetensors")
        self.assertEqual(ctl.inspect()["committed"], 0)
        before = {n: p.detach().clone() for n, p in self.provider.a.items()}
        out = tr.update(1, "C_ADAM_0003")
        self.assertEqual(out["status"], "COMMITTED")
        self.assertEqual(tr.rows_done, 8)
        self.assertTrue((self.root / "published" / "001.manifest.json").is_file())
        self.assertTrue((self.root / "published" / "000.manifest.json").is_file())
        changed = any(not torch.equal(before[n], self.provider.a[n]) for n in before)
        self.assertTrue(changed)
        state = schema.replay(journal_controller._read_journal(self.root / "journal.frames")[1],
                              ctl.init)
        self.assertEqual(state["committed"], 1)
        self.assertEqual(state["actual_bw_done"], 8)
        self.assertEqual(state["regularizer_done"], 1)
        self.assertEqual(state["step_done"], 1)
        self.assertEqual(ctl.inspect()["committed"], 1)
        self.assertEqual(ctl.inspect()["status"], "INSPECTED")
        receipts = sorted((self.root / "work").glob("*.json"))
        self.assertEqual(len(receipts), 8)
        for path in receipts:
            r = json.loads(path.read_text())
            self.assertEqual(r["phase"], "COMPLETED")
            self.assertEqual(r["suffix_callbacks"], 2)
            self.assertEqual(r["forward_calls"], [2, 2])
            self.assertEqual(r["recompute_calls"], [2, 2])
        with self.assertRaises(ValueError):
            tr.export()
        with self.assertRaises(ValueError) as ctx:
            tr.finalize(self.allowed / "partial.safetensors")
        self.assertIn("finalization requires", str(ctx.exception))
        with self.assertRaises(ValueError):
            tr._verify_work()

    def test_cli_preflight_rejects_before_provider_or_root(self):
        base = ["--program", "C_ADAM_0003", "--allowed", str(self.allowed)]
        with self.assertRaises(ValueError):
            te.main(base + ["--root", str(self.root), "--updates", "256"])
        with self.assertRaises(ValueError):
            te.main(base + ["--root", str(self.root), "--updates", "0"])
        self.root.mkdir()
        with self.assertRaises(ValueError):
            te.main(base + ["--root", str(self.root), "--updates", "1"])

    def test_second_update_uses_same_engine_and_packet_chain(self):
        tr = te.Trainer(self.provider, self.root, self.allowed)
        tr.create(MODEL / "parent-scales.safetensors")
        a = tr.update(1, "C_ADAM_0003")
        b = tr.update(2, "C_ADAM_0003")
        self.assertEqual(tr.rows_done, 16)
        self.assertNotEqual(a["state_digest"], b["state_digest"])
        self.assertTrue((self.root / "published" / "002.manifest.json").is_file())
        self.assertEqual(tr.ctl.inspect()["committed"], 2)
        with self.assertRaises(ValueError):
            tr.update(3, "A_COHERENCE_050")
        with self.assertRaises(ValueError):
            tr.finalize(self.allowed / "forged.safetensors")
        with self.assertRaises(ValueError):
            tr.create(MODEL / "parent-scales.safetensors")


class ProductionContractTests(unittest.TestCase):
    def _fit(self):
        rows = []
        for g in range(200):
            pid = f"prod-{g:04d}"
            for v in range(1, 7):
                ids = [1, 2, 11 + ((6 * g + v - 1) % 8), 13]
                token = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
                rows.append({
                    "item_id": f"{pid}|v{v}", "problem_id": pid, "variant_index": v,
                    "input_ids": ids,
                    "prompt_sha256": hashlib.sha256(json.dumps(ids[:3], separators=(",", ":")).encode()).hexdigest(),
                    "token_sha256": token, "teacher_margin": 0.5,
                    "teacher_logprobs": {"CORRECT": [0.0, 0.0, 0.5],
                                         "INCORRECT": [0.0, 0.0, 0.0, 0.0]},
                    "parent_WIKI_frozen_native_teacher_margin": 0.25,
                })
        return {"kind": pp.FIT_KIND, "binding": {"CORRECT": pp.CORRECT,
                                                 "INCORRECT": pp.INCORRECT},
                "sigma": pp.SIGMA,
                "teacher_score_file_sha256": "1" * 64,
                "parent_score_file_sha256": "2" * 64,
                "development_items_sha256": "3" * 64,
                "source_order": "original-source-order",
                "training_schedule_selected": False, "rows": rows}

    def test_fit_source_order_schedule_and_hashes(self):
        fit = self._fit()
        pp.validate_fit_document(fit)
        schedule = sc.make_schedule(fit["rows"])
        self.assertNotEqual([r["item_id"] for r in fit["rows"]], schedule["ordered"])
        plan = {"ordered_fit_ids": schedule["ordered"],
                "schedule_ids": schedule["schedule_ids"],
                "schedule_sha256": schedule["sha256"],
                "fit_targets_sha256": "4" * 64,
                "trials": [{} for _ in range(6)]}
        pp.validate_plan_join(fit, plan)
        bad = dict(fit)
        bad["training_schedule_selected"] = True
        with self.assertRaises(ValueError):
            pp.validate_fit_document(bad)
        with self.assertRaises(ValueError):
            pp.validate_fit_document(fit, "0" * 64)
        badrow = json.loads(json.dumps(fit))
        badrow["rows"][0]["token_sha256"] = "9" * 64
        with self.assertRaises(ValueError):
            pp.validate_fit_document(badrow)
        tiny = json.loads(json.dumps(fit))
        tiny["rows"][0]["teacher_margin"] += 1e-7
        with self.assertRaises(ValueError):
            pp.validate_fit_document(tiny)

    def test_actual_family_metadata_and_plan_schema(self):
        fit = self._fit()
        schedule = sc.make_schedule(fit["rows"])
        trials = []
        for pid in pp.PRODUCTION_PROGRAMS:
            lr, alpha = sc.PROGRAMS[pid]
            trials.append({"id": pid,
                           "family": "conventional" if pid.startswith("C_ADAM_") else "agent",
                           "lr": lr, "alpha": alpha})
        plan = {
            "kind": "FROZEN_ACTUAL_FIT_PLAN", "astra_spec_sha256": "1" * 64,
            "fit_targets_sha256": pp.ACTUAL_FIT_SHA, "parent": "2" * 64,
            "parent_model_filemap": {}, "parent_export_record_sha256": "3" * 64,
            "parent_tensor_proof_sha256": "4" * 64,
            "schedule_ids": schedule["schedule_ids"], "schedule_sha256": pp.SCHEDULE_SHA,
            "schedule_serialization": "compact-json", "ordered_fit_ids": schedule["ordered"],
            "qualification_repeat_ids": [], "qualification_repeat_selection": "none",
            "zero_update_qualification_contexts": 0,
            "zero_update_qualification_token_logprobs": 0,
            "new_native_repeat_teacher_path_forwards": 0,
            "surrogate_repeat_path_forwards": 0, "effective_batch": 8,
            "updates_per_trial": 256, "gradient_example_ceiling_per_trial": 2048,
            "trials": trials, "fit_only": True, "CONF_calls": 0,
            "candidate_native_outcomes_must_wait_for_all_six_final_manifests_or_failure_receipts": True,
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plan.json"
            path.write_text(json.dumps(plan))
            pp.load_plan(path, require_actual=False)
            bad = json.loads(json.dumps(plan))
            bad["trials"][0]["family"] = "C"
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                pp.load_plan(path, require_actual=False)

    def test_closed_programs_and_fit_entry_hold(self):
        self.assertEqual(len(pp.PRODUCTION_PROGRAMS), 6)
        with self.assertRaises(ValueError):
            pp.validate_fit_document({"kind": "x"})
        obj = pp.ProductionProvider.__new__(pp.ProductionProvider)
        with self.assertRaises(ValueError):
            obj.start_fit()

    def test_adapter_interface_with_invented_tiny_metadata(self):
        parent = torch.full((1, 1), 0.5, dtype=torch.float16)
        a = torch.zeros((1, 1), dtype=torch.float32)
        binding = sc.make_bound_binding(parent)
        class Layer:
            def __init__(self):
                self.calls = 0
            def register_forward_hook(self, fn):
                self.fn = fn
        class Module:
            def __init__(self):
                self.a, self.parent, self.binding = a, parent, binding
        class Model:
            def __init__(self):
                self.model = type("M", (), {"layers": [Layer()]})()
                self.mod = Module()
            def get_submodule(self, name):
                return self.mod
            def state_dict(self):
                return {"model.layers.0.scales.parent": parent}
        name = "model.layers.0.scales"
        loaded = {"model": Model(), "a": {name: a}, "parent": {name: parent},
                  "bounds": {name: binding.bounds},
                  "counts": {"source_tensors": 1, "frozen_biases": 1,
                             "nonquant_bf16_tensors": 1, "quantized_modules": 1}}
        fit = self._fit()
        plan = {"ordered_fit_ids": sc.make_schedule(fit["rows"])["ordered"]}
        adapter = pp.ProductionAdapter(loaded, "C_ADAM_0003", fit, plan, "r", "t",
                                       device="cpu", parent_dir=".",
                                       expected_scales=1, expected_entries=1,
                                       expected_counts=loaded["counts"], expected_layers=1)
        adapter.init_state()
        self.assertTrue(adapter.init_state_hash)
        self.assertEqual(adapter.binding["CORRECT"], pp.CORRECT)
        self.assertIn("prompt_ids", next(iter(adapter.rows.values())))
        self.assertEqual(set(adapter.arrays()), {f"a::{name}", f"m::{name}", f"v::{name}"})
        self.assertEqual(set(adapter.stored()), {name})
        self.assertEqual(adapter.layer_calls(), [0])
        adapter.verify_live()

    def _allocation(self, physical=0, uuid="GPU-abc", job="job-1", node="cs003",
                    mig=False, healthy=True):
        return {"current_job_id": job, "current_node": node, "job_id": job,
                "allocated_physical": [physical],
                "visible_devices": [{"logical": 0, "uuid": uuid}],
                "inventory": {"node": "cs003", "devices": [
                    {"physical_index": physical, "uuid": uuid, "mig": mig}]},
                "selected_uuid": uuid,
                "health": {"healthy": healthy, "model": "A100-PCIE-40GB",
                           "memory_bytes": 42_405_855_232, "sm": 8.0, "uuid": uuid},
                "stage_plan_sha256": "a" * 64, "source_manifest_sha256": "b" * 64,
                "raw_receipt_sha256": "c" * 64,
                "expected_stage_plan_sha256": "a" * 64,
                "expected_source_manifest_sha256": "b" * 64}

    def test_allocation_guard_pure_fixtures(self):
        sys.path.insert(0, str(pp.ALLOCATED_ROOT))
        import allocation_guard
        import allocated_surrogate
        helper_hashes = {}
        for mod in (allocation_guard, allocated_surrogate):
            p = Path(mod.__file__)
            helper_hashes[p] = hashlib.sha256(p.read_bytes()).hexdigest()
            print(f"LIVE_HELPER path={p} sha256={helper_hashes[p]}")
        for physical in (0, 3):
            receipt = allocation_guard.validate(self._allocation(physical=physical))
            self.assertEqual(receipt["physical_index"], physical)
            self.assertEqual(receipt["logical_index"], 0)
        bad = self._allocation()
        bad["current_job_id"] = "old-job"
        with self.assertRaises(ValueError):
            allocation_guard.validate(bad)
        bad = self._allocation(node="cs001")
        with self.assertRaises(ValueError):
            allocation_guard.validate(bad)
        bad = self._allocation()
        bad["visible_devices"].append({"logical": 1, "uuid": "GPU-abc"})
        with self.assertRaises(ValueError):
            allocation_guard.validate(bad)
        with self.assertRaises(ValueError):
            allocation_guard.validate(self._allocation(mig=True))
        with self.assertRaises(ValueError):
            allocation_guard.validate(self._allocation(healthy=False))
        bad = self._allocation()
        bad["visible_devices"][0]["uuid"] = "GPU-other"
        with self.assertRaises(ValueError):
            allocation_guard.validate(bad)
        bad = self._allocation()
        bad["stage_plan_sha256"] = "d" * 64
        with self.assertRaises(ValueError):
            allocation_guard.validate(bad)
        obs = self._allocation()
        allocated_surrogate.set_allocation_observation(obs)
        class Props:
            uuid = "GPU-abc"
        env = {"SLURM_JOB_ID": "job-1", "SLURM_JOB_NODELIST": "cs003",
               "SLURMD_NODENAME": "cs003", "SLURM_JOB_GPUS": "0",
               "J3_STAGE_PLAN_SHA256": "a" * 64,
               "J3_STAGE_SOURCE_MANIFEST_SHA256": "b" * 64}
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(allocated_surrogate.torch.cuda, "device_count", return_value=1), \
                 mock.patch.object(allocated_surrogate.torch.cuda, "current_device", return_value=0), \
                 mock.patch.object(allocated_surrogate.torch.cuda, "get_device_properties", return_value=Props()):
                self.assertTrue(allocated_surrogate._require_allocation())
            bad_env = dict(env)
            bad_env["SLURM_JOB_NODELIST"] = "cs0030"
            with mock.patch.dict(os.environ, bad_env, clear=False):
                with self.assertRaises(RuntimeError):
                    allocated_surrogate._require_allocation()
            bad_env = dict(env)
            bad_env["J3_STAGE_PLAN_SHA256"] = "d" * 64
            with mock.patch.dict(os.environ, bad_env, clear=False):
                with self.assertRaises(RuntimeError):
                    allocated_surrogate._require_allocation()
        obs2 = json.loads(json.dumps(obs))
        obs2["job_id"] = "changed"
        allocated_surrogate._ALLOCATION_OBSERVATION = obs2
        with self.assertRaises(RuntimeError):
            allocated_surrogate._require_allocation()
        for p, sha in helper_hashes.items():
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), sha)

    def test_preflight_rejects_before_loader(self):
        with self.assertRaises(ValueError):
            pp.ProductionProvider("missing", "missing", "missing",
                                  "missing", "missing", "C_ADAM_0003",
                                  "r", "t")


if __name__ == "__main__":
    unittest.main()
