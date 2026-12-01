import ast
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ["J3_CODE_ROOT"])
for folder in ("j3-local-surrogate001", "j3-m3-qualification004",
               "j3-scale-core001", "j3-quant-linear001",
               "j3-causal-core001", "j3-surrogate-model001"):
    if str(CODE / folder) not in sys.path:
        sys.path.insert(0, str(CODE / folder))

import local_guard
import local_qualification_guard as guard
import m3_worker
import m3_worker_local

BASE_HASHES = {
    "j3-local-surrogate001/local_guard.py":
        "9a492115ba4586391115f9fc6f362e01e094b912cc0edba5d5f8b1d3787a7c25",
    "j3-local-surrogate001/local_surrogate_037.py":
        "75f745f97ecd9a4498d56bffdead2abc88906171322c584c36d9ce43c7a31b56",
    "j3-local-surrogate001/quant_linear_037.py":
        "55c3faeda289820cc8535c4469ebd6464dafd0c37aec8be4e802917d9a9dd5e1",
    "j3-local-surrogate001/tiny_local_proof_037.py":
        "b8aae149aeb07fb7e309c4ff85655d7b4a4e8b51117efc49ab9c531e6d590845",
    "j3-m3-qualification004/m3_worker.py":
        "fd2311943a3c62db31e9ee9464c83ba7e3202d34d521fd77b20f419e287d0924",
    "j3-m3-qualification004/m3_summary.py":
        "ad6c979873609c9f54fcd2afc123bf610e56ea2de8175536f87d6a4c909a0fd3",
}
FIT_SHA = "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84"
FIT_PLAN_SHA = "7388a833d11e73e4da31be7af1b35f22dbe89908db57c00ca12243c49ffe94b9"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_map():
    out = dict(BASE_HASHES)
    for rel in ("j3-causal-core001/causal_score.py",
                "j3-scale-core001/scale_core.py",
                "j3-local-qualification001/local_qualification_guard.py",
                "j3-local-qualification001/m3_worker_local.py"):
        out[rel] = _sha(CODE / rel)
    return out


def _complete_plan(root):
    root = Path(root)
    files = {}
    for name, content in (
            ("a.json", {"status": "PASS_LOCAL_INVENTED_TINY_PROOF_A_ONLY",
                        "ready_for_fit": False}),
            ("b.json", {"status": "PASS_LOCAL_INVENTED_B_ONE_UPDATE",
                        "ready_for_fit": False}),
            ("expected.json", {"kind": "J3_LOCAL_PROFILE_EXPECTED"}),
            ("nvml.json", {"kind": "ROOT_NVML_LOCAL_PROFILE_METADATA_ONLY"}),
            ("runtime.json", {"kind": "J3_LOCAL_RUNTIME_PROFILE"}),
            ("fit.json", {"rows": []}),
            ("fit_plan.json", {"ordered_fit_ids": []}),
            ("reference.json", {"rows": []}),
            ("bounds_packet.json", {}),
            ("bounds_payload.json", {}),
            ("input.bin", b"invented")):
        path = root / name
        path.write_bytes(content if isinstance(content, bytes)
                         else json.dumps(content).encode())
        files[name] = path
    parent = root / "parent"
    parent.mkdir()
    (parent / "model.bin").write_bytes(b"invented-model")
    out = root / "out"
    model = {"model.bin": _sha(parent / "model.bin")}
    paths = {
        "fit_targets": str(files["fit.json"]),
        "fit_plan": str(files["fit_plan.json"]),
        "reference": str(files["reference.json"]),
        "bounds_packet": str(files["bounds_packet.json"]),
        "bounds_payload": str(files["bounds_payload.json"]),
        "parent_dir": str(parent),
        "runtime_profile": str(files["runtime.json"]),
        "out_dir": str(out), "device": "cuda:0",
        "file_hashes": {
            "fit_targets": FIT_SHA, "fit_plan": FIT_PLAN_SHA,
            "bounds_packet": _sha(files["bounds_packet.json"]),
            "bounds_payload": _sha(files["bounds_payload.json"]),
            "reference": _sha(files["reference.json"]),
            "runtime_profile": _sha(files["runtime.json"])},
        "input_files": {str(files["input.bin"]): _sha(files["input.bin"])},
        "model_filemap": model,
    }
    plan = {
        "kind": "J3_LOCAL_ZERO_QUALIFICATION_PLAN",
        "ready_for_execution": True,
        "accepted_a_receipt": str(files["a.json"]),
        "accepted_a_receipt_sha256": _sha(files["a.json"]),
        "accepted_b_receipt": str(files["b.json"]),
        "accepted_b_receipt_sha256": _sha(files["b.json"]),
        "expected_local_profile": str(files["expected.json"]),
        "expected_local_profile_sha256": _sha(files["expected.json"]),
        "nvml_receipt": str(files["nvml.json"]),
        "nvml_receipt_sha256": _sha(files["nvml.json"]),
        "runtime_profile": str(files["runtime.json"]),
        "runtime_profile_sha256": _sha(files["runtime.json"]),
        "source_hashes": _source_map(),
        "fit_targets": str(files["fit.json"]),
        "fit_targets_sha256": FIT_SHA,
        "fit_plan": str(files["fit_plan.json"]),
        "fit_plan_sha256": FIT_PLAN_SHA,
        "reference": str(files["reference.json"]),
        "reference_sha256": _sha(files["reference.json"]),
        "bounds_packet": str(files["bounds_packet.json"]),
        "bounds_packet_sha256": _sha(files["bounds_packet.json"]),
        "bounds_payload": str(files["bounds_payload.json"]),
        "bounds_payload_sha256": _sha(files["bounds_payload.json"]),
        "parent_dir": str(parent), "model_filemap": model,
        "m1_receipt_sha256": "a" * 64,
        "m2_receipt_sha256": "b" * 64,
        "stage_plan_sha256": "c" * 64,
        "paths": paths, "out_dir": str(out), "device": "cuda:0",
    }
    return plan


def _obs(root):
    files = {}
    for rel, want in local_guard.SOURCE_PINS.items():
        path = Path(root) / Path(rel).name
        path.write_text("fixture")
        files[rel] = {"path": str(path), "sha256": want}
    return {
        "kind": local_guard.PROFILE_KIND, "slurm_context": False,
        "native_marlin_required": False, "python": local_guard.PYTHON_VERSION,
        "torch": local_guard.TORCH_VERSION,
        "transformers": local_guard.TRANSFORMERS_VERSION,
        "gptqmodel": local_guard.GPTQMODEL_VERSION,
        "cuda": local_guard.CUDA_VERSION, "device_count": 1,
        "device_name": local_guard.DEVICE_NAME,
        "capability": list(local_guard.CAPABILITY),
        "torch_total_memory_bytes": 12820480000,
        "nvml_total_memory_mib": 12227,
        "uuid": "GPU-4999a46f-c726-ff58-f320-62476e9b46d2",
        "driver": "610.88", "packages": dict(local_guard.PACKAGES),
        "source_imports": files,
        "runtime_flags": {"cudnn_benchmark": False,
                          "cudnn_deterministic": False,
                          "cuda_autocast_enabled": False,
                          "cpu_autocast_enabled": False,
                          "torch_deterministic_algorithms": False,
                          "allow_bf16_reduced_precision_reduction": True,
                          "allow_fp16_reduced_precision_reduction": True},
    }


def _expected():
    return {"kind": "J3_LOCAL_PROFILE_EXPECTED",
            "python": local_guard.PYTHON_VERSION,
            "torch": local_guard.TORCH_VERSION,
            "transformers": local_guard.TRANSFORMERS_VERSION,
            "gptqmodel": local_guard.GPTQMODEL_VERSION,
            "cuda": local_guard.CUDA_VERSION,
            "device_name": local_guard.DEVICE_NAME,
            "uuid": "4999a46f-c726-ff58-f320-62476e9b46d2",
            "driver": "610.88", "capability": [12, 0],
            "total_memory_mib": 12227,
            "source_pins": dict(local_guard.SOURCE_PINS),
            "packages": dict(local_guard.PACKAGES),
            "slurm_context": False, "native_marlin_required": False}


class LocalQualificationTests(unittest.TestCase):
    def test_complete_invented_plan_passes_real_guards(self):
        with tempfile.TemporaryDirectory() as d:
            plan = _complete_plan(d)
            self.assertIs(guard.validate_plan(plan), plan)
            self.assertIs(m3_worker_local.validate_local_plan(plan), plan)
            base_plan = m3_worker_local._base_plan(plan)
            self.assertEqual(set(base_plan), m3_worker.BASE_REFS
                             if hasattr(m3_worker, "BASE_REFS")
                             else m3_worker.REQUIRED_REFS)
            self.assertIs(m3_worker.validate_plan(base_plan), base_plan)
            self.assertEqual(m3_worker_local.summary_projection(plan), base_plan)
            with self.assertRaises(ValueError):
                guard.validate_plan(dict(plan, ready_for_execution=False))
            with self.assertRaises(ValueError):
                guard.validate_plan(dict(plan, paths=dict(
                    plan["paths"], device="cuda:1")))
            with self.assertRaises(ValueError):
                guard.validate_plan(dict(plan, paths=dict(
                    plan["paths"], fit_targets="/other")))
            with self.assertRaises(ValueError):
                guard.validate_plan(dict(plan, m1_receipt_sha256="PENDING"))
            with self.assertRaises(ValueError):
                guard.validate_plan(dict(plan, paths=dict(
                    plan["paths"], file_hashes=dict(
                        plan["paths"]["file_hashes"], fit_targets="0" * 64))))

    def test_profile_is_label_specific_and_exact(self):
        with tempfile.TemporaryDirectory() as d:
            obs = _obs(d)
            a = {"status": "PASS_LOCAL_INVENTED_TINY_PROOF_A_ONLY",
                 "ready_for_fit": False, "runtime_after": obs["runtime_flags"]}
            b = {"status": "PASS_LOCAL_INVENTED_B_ONE_UPDATE",
                 "ready_for_fit": False, "runtime_after": obs["runtime_flags"]}
            old = local_guard._sha_file
            mapping = {Path(rel).name: want
                       for rel, want in local_guard.SOURCE_PINS.items()}
            local_guard._sha_file = lambda path: mapping[Path(path).name]
            try:
                self.assertFalse(guard.validate_profile(
                    obs, _expected(), a, b)["ready_for_fit"])
                with self.assertRaises(ValueError):
                    guard.validate_profile(obs, _expected(), b, a)
                with self.assertRaises(ValueError):
                    guard.validate_profile(
                        obs, _expected(), a,
                        dict(b, status="PASS_LOCAL_INVENTED_TINY_PROOF_A_ONLY"))
                bad = dict(a, runtime_after=dict(obs["runtime_flags"],
                                                 cudnn_benchmark=True))
                with self.assertRaises(ValueError):
                    guard.validate_profile(obs, _expected(), bad, b)
            finally:
                local_guard._sha_file = old

    def test_worker_refuses_native_and_cli_contradiction(self):
        with self.assertRaises(RuntimeError):
            m3_worker_local.native_phase(None, None)
        text = (HERE / "m3_worker_local.py").read_text()
        self.assertNotIn("m3_allocation", text)
        self.assertNotIn("SLURM_JOB_GPUS", text)
        self.assertIn("local_surrogate_037", text)
        self.assertIn("quant_linear_037", text)
        self.assertNotIn("total_memory\"", text)
        with tempfile.TemporaryDirectory() as d:
            plan = _complete_plan(d)
            pp = Path(d) / "plan.json"
            qp = Path(d) / "paths.json"
            pp.write_text(json.dumps(plan))
            qp.write_text(json.dumps(dict(plan["paths"], device="cuda:1")))
            with self.assertRaises(ValueError):
                m3_worker_local.main(["surrogate", "--plan", str(pp),
                                      "--paths", str(qp)])

    def test_source_ast_and_frozen_hashes(self):
        base = ast.parse((CODE / "j3-m3-qualification004" / "m3_worker.py")
                         .read_text())
        local = ast.parse((HERE / "m3_worker_local.py").read_text())
        local_fns = {n.name for n in local.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({"validate_local_plan", "surrogate_phase_local",
                         "native_phase", "summarize_files", "main"} <= local_fns)
        for name in ("build_ledger", "validate_reference",
                     "validate_input_documents", "_score_row",
                     "_snapshot_immutable", "_snapshot_stored_s16"):
            self.assertTrue(hasattr(m3_worker_local.base, name))
        for rel, want in BASE_HASHES.items():
            self.assertEqual(_sha(CODE / rel), want, rel)
        self.assertIn("parent", ast.dump(local))
        self.assertIn("observation_after", ast.dump(local))


if __name__ == "__main__":
    unittest.main()
