import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for path in (CODE / "refs", CODE, CODE / "j2-solve001",
             CODE / "j2-calibration001", HERE):
    sys.path.insert(0, str(path))
import bias_export_001 as b
import judge_baseline_001 as jb
import judge_int4_001 as q
import j2_calibration
import j2_export
import j2_solve


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def packet_fixture(root):
    (root / "source").mkdir()
    (root / "raw").mkdir()
    names = ["base_manifest", "freeze", "record", "quantize_return", "stdout",
             "stderr", "plan", "sealed_provenance", "prepare_proof",
             "proposed_config", "original_reference"]
    for name in names:
        write(root / f"{name}.json", {})
    code = {"j2_solve": j2_solve.__file__,
            "j2_calibration": j2_calibration.__file__,
            "judge_int4": q.__file__, "bias_export": b.__file__,
            "derived_w4_verifier": Path(q.__file__).parent / "derived_w4_verifier_001.py"}
    launcher = root / "launcher.sbatch"
    launcher.write_text("#!/bin/bash\n# invented launcher\n", encoding="utf-8")
    stage = root / "stage.json"
    bundle = root / "bundle.json"
    write(bundle, {"files": {"run-j2-solve.sbatch": sha(launcher)}})
    write(stage, {"files": {"run-j2-solve.sbatch": sha(launcher)},
                  "source_bundle_sha256": sha(bundle)})
    captured = root / "arm.log"
    captured.write_text("invented raw log\n", encoding="utf-8")
    paths = {name: str(root / f"{name}.json") for name in names}
    paths.update({"source_dir": str(root / "source"), "raw_dir": str(root / "raw")})
    paths.update({name: str(path) for name, path in code.items()})
    hashes = {name: sha(paths[name]) for name in j2_export.HASH_KEYS
              if name in paths}
    hashes["staged_bundle_sha256"] = sha(bundle)
    packet = {"schema": j2_export.SCHEMA, "arm": "WIKI_REPLAY",
              "parent_identity": "original", "run_id": "j2-solve001",
              "paths": paths, "hashes": hashes,
              "log_capture": {
                  "kind": "j2-log-capture-v1", "arm": "WIKI_REPLAY",
                  "worker_stdout": "<stdout>", "worker_stderr": "<stderr>",
                  "job_id": "112506",
                  "stage_manifest": {"path": str(stage), "sha256": sha(stage)},
                  "source_bundle": {"path": str(bundle), "sha256": sha(bundle)},
                  "launcher": {"path": str(launcher), "sha256": sha(launcher)},
                  "captured_stdout": {"path": str(captured), "sha256": sha(captured)},
                  "captured_stderr": {"path": str(captured), "sha256": sha(captured)},
                  "both_fds_same_file": True}}
    write(root / "packet.json", packet)
    return root / "packet.json", packet


class T(unittest.TestCase):
    def test_packet_hash_and_code_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, packet = packet_fixture(Path(tmp))
            j2_export.validate_packet(packet)
            for key in ("freeze", "plan", "proposed_config", "prepare_proof",
                        "sealed_provenance", "j2_solve", "bias_export",
                        "stdout", "stderr"):
                bad = copy.deepcopy(packet)
                bad["hashes"][key] = "0" * 64
                with self.subTest(key=key):
                    with self.assertRaises(ValueError):
                        j2_export.validate_packet(bad)
            bad = copy.deepcopy(packet)
            bad["parent_identity"] = "candidate2"
            with self.assertRaises(ValueError):
                j2_export.validate_packet(bad)
            bad = copy.deepcopy(packet)
            bad["arm"] = "OTHER"
            with self.assertRaises(ValueError):
                j2_export.validate_packet(bad)

    def test_imported_helper_hash_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, packet = packet_fixture(root)
            fake = root / "fake_j2_solve.py"
            fake.write_text("# invented different module\n", encoding="utf-8")
            bad = copy.deepcopy(packet)
            bad["paths"]["j2_solve"] = str(fake)
            bad["hashes"]["j2_solve"] = sha(fake)
            with self.assertRaises(ValueError):
                j2_export.validate_packet(bad)

    def test_cross_swapped_arm_parent_and_old_lineage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, packet = packet_fixture(Path(tmp))
            freeze = {"run_id": "j2-solve001", "kind": "j2_quantize_freeze",
                      "arm": "WIKI_REPLAY", "parent": "original",
                      "calibration_plan_sha256": packet["hashes"]["plan"],
                      "proposed_config_sha256": packet["hashes"]["proposed_config"],
                      "sealed_provenance_sha256": packet["hashes"]["sealed_provenance"],
                      "prepare_dataset_proof_sha256": packet["hashes"]["prepare_proof"],
                      "staged_bundle_sha256": packet["hashes"]["staged_bundle_sha256"],
                      "runtime": {"slurm": {"SLURM_JOB_ID": "112506"}}}
            record = {"run_id": "j2-solve001", "kind": "j2_raw_solve",
                      "arm": "WIKI_REPLAY", "parent": "original",
                      "completed": False, "solve_ready": True,
                      "freeze_sha256": packet["hashes"]["freeze"],
                      "source_unchanged_after": True,
                      "config_sha256_after": packet["hashes"]["proposed_config"],
                      "stdout": "<stdout>", "stderr": "<stderr>"}
            j2_export.validate_raw_identity(packet, freeze, record)
            bad = copy.deepcopy(freeze)
            bad["arm"] = "JUDGE_MIX"
            with self.assertRaises(ValueError):
                j2_export.validate_raw_identity(packet, bad, record)
            bad = copy.deepcopy(record)
            bad["run_id"] = "judge-int4-001"
            with self.assertRaises(ValueError):
                j2_export.validate_raw_identity(packet, freeze, bad)

    def test_log_capture_placeholder_job_and_launcher_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, packet = packet_fixture(Path(tmp))
            freeze = {"run_id": "j2-solve001", "kind": "j2_quantize_freeze",
                      "arm": "WIKI_REPLAY", "parent": "original",
                      "calibration_plan_sha256": packet["hashes"]["plan"],
                      "proposed_config_sha256": packet["hashes"]["proposed_config"],
                      "sealed_provenance_sha256": packet["hashes"]["sealed_provenance"],
                      "prepare_dataset_proof_sha256": packet["hashes"]["prepare_proof"],
                      "staged_bundle_sha256": packet["hashes"]["staged_bundle_sha256"],
                      "runtime": {"slurm": {"SLURM_JOB_ID": "112506"}}}
            record = {"run_id": "j2-solve001", "kind": "j2_raw_solve",
                      "arm": "WIKI_REPLAY", "parent": "original",
                      "completed": False, "solve_ready": True,
                      "freeze_sha256": packet["hashes"]["freeze"],
                      "source_unchanged_after": True,
                      "config_sha256_after": packet["hashes"]["proposed_config"],
                      "stdout": "<stdout>", "stderr": "<stderr>"}
            j2_export.validate_raw_identity(packet, freeze, record)
            bad = copy.deepcopy(packet)
            bad["log_capture"]["job_id"] = "999"
            with self.assertRaises(ValueError):
                j2_export.validate_raw_identity(bad, freeze, record)
            bad = copy.deepcopy(packet)
            bad["log_capture"]["launcher"]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                j2_export.validate_raw_identity(bad, freeze, record)
            bad = copy.deepcopy(packet)
            bad["log_capture"]["worker_stdout"] = "wrong"
            with self.assertRaises(ValueError):
                j2_export.validate_raw_identity(bad, freeze, record)
            bad = copy.deepcopy(packet)
            bad["log_capture"]["arm"] = "JUDGE_MIX"
            with self.assertRaises(ValueError):
                j2_export.validate_raw_identity(bad, freeze, record)

    def test_actual_bias_copy_and_wrong_castback(self):
        source = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
        raw = source.to(torch.float16)
        fact = b.check_bias(raw, source, [3])
        self.assertEqual(fact["raw"]["dtype"], "torch.float16")
        bad = (source + 0.5).to(torch.float16)
        with self.assertRaises(AssertionError):
            b.check_bias(bad, source, [3])

    def test_missing_module_rows_rejected(self):
        expected = q.expected_quantized_names()
        rows = []
        for name in expected[:-1]:
            parts = name.split(".")
            rows.append({"module": parts[-1], "layer": int(parts[2]),
                         "loss": 1.0, "damp": 0.01, "samples": 262144})
        self.assertTrue(q.validate_module_rows(rows, expected))

    def test_export_record_acceptance_and_proof_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            proof = Path(tmp) / "proof.json"
            write(proof, {"tensors": []})
            record = {"run_id": "j2-export001", "kind": "j2_canonical_export",
                      "export_complete": True, "accepted_for_native": False,
                      "quality_accepted": False, "native_proof_pending": True,
                      "tensor_proof": {"path": str(proof), "sha256": sha(proof)}}
            self.assertTrue(j2_export.verify_export_record(record, proof))
            bad = copy.deepcopy(record)
            bad["accepted_for_native"] = True
            with self.assertRaises(ValueError):
                j2_export.verify_export_record(bad, proof)
            proof.write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                j2_export.verify_export_record(record, proof)

    def test_missing_derived_sidecar_and_error_receipt(self):
        with self.assertRaises(ValueError):
            j2_export.check_derived_files({"a.safetensors": {}}, {})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, packet = packet_fixture(root)
            out = root / "derived"
            with self.assertRaises(Exception):
                j2_export.export_arm(packet, out)
            receipt = json.loads((root / "derived.export_error.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["kind"], "j2_export_error")
            self.assertFalse(receipt["accepted_for_native"])
            self.assertEqual(receipt["raw_dir"], packet["paths"]["raw_dir"])

    def test_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "derived"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                j2_export._new_output(out)


if __name__ == "__main__":
    unittest.main()
