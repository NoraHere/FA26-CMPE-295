import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for path in (CODE / "refs", CODE, CODE / "j2-export001",
             CODE / "j2-solve001", CODE / "j2-calibration001", HERE):
    sys.path.insert(0, str(path))
import bias_export_001 as b
import judge_compression_eval_001 as ce
import judge_int4_001 as q
import j2_calibration
import j2_export
import j2_native
import j2_solve


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def packet_fixture(root):
    (root / "model").mkdir()
    for name in ("export_packet", "export_record", "tensor_proof",
                 "profile_spec", "source_manifest"):
        write(root / f"{name}.json", {})
    preload = root / "marlin.so"
    preload.write_bytes(b"invented preload")
    code = {"j2_export": j2_export.__file__, "j2_solve": j2_solve.__file__,
            "j2_calibration": j2_calibration.__file__, "judge_int4": q.__file__,
            "bias_export": b.__file__,
            "derived_w4_verifier": Path(q.__file__).parent / "derived_w4_verifier_001.py",
            "j2_native": j2_native.__file__,
            "judge_compression_eval": ce.__file__,
            "judge_baseline": j2_native.jb.__file__,
            "j1_recover_entry": j2_native.rec.__file__,
            "forward_counter": j2_native.forward_counter.__file__}
    packet = {"schema": j2_native.SCHEMA, "arm": "WIKI_REPLAY",
              "export_packet": {"path": str(root / "export_packet.json"), "sha256": sha(root / "export_packet.json")},
              "export_record": {"path": str(root / "export_record.json"), "sha256": sha(root / "export_record.json")},
              "tensor_proof": {"path": str(root / "tensor_proof.json"), "sha256": sha(root / "tensor_proof.json")},
              "model_dir": str(root / "model"),
              "profile_spec": {"path": str(root / "profile_spec.json"), "sha256": sha(root / "profile_spec.json")},
              "source_manifest": {"path": str(root / "source_manifest.json"), "sha256": sha(root / "source_manifest.json")},
              "preload": {"path": str(preload), "sha256": sha(preload),
                          "required_ops": list(j2_native.rec.REQUIRED_OPS)},
              "code": {name: sha(path) for name, path in code.items()}}
    write(root / "packet.json", packet)
    return root / "packet.json", packet


class T(unittest.TestCase):
    def test_packet_arm_preload_code_hash_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, packet = packet_fixture(Path(tmp))
            with mock.patch.object(j2_native, "EXPECTED_BINARY_SHA",
                                   packet["preload"]["sha256"]), \
                    mock.patch.object(j2_native.rec, "LIBRARY_FILE",
                                      packet["preload"]["path"]):
                j2_native.validate_packet(packet)
                bad = copy.deepcopy(packet)
                bad["arm"] = "OTHER"
                with self.assertRaises(ValueError):
                    j2_native.validate_packet(bad)
                bad = copy.deepcopy(packet)
                bad["preload"]["sha256"] = "0" * 64
                with self.assertRaises(ValueError):
                    j2_native.validate_packet(bad)
                bad = copy.deepcopy(packet)
                bad["preload"]["required_ops"] = ["wrong_op"]
                with self.assertRaises(ValueError):
                    j2_native.validate_packet(bad)
                bad = copy.deepcopy(packet)
                bad["code"]["j2_native"] = "0" * 64
                with self.assertRaises(ValueError):
                    j2_native.validate_packet(bad)

    def test_verify_native_composes_refs_after_loading_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "source_manifest.json"
            write(manifest, {"files": {}})
            refs = {}
            for name in ("export_packet", "export_record", "tensor_proof", "profile_spec"):
                path = root / f"{name}.json"
                write(path, {})
                refs[name] = {"path": str(path), "sha256": sha(path)}
            model = root / "model"; model.mkdir()
            packet = {"schema": "j2-native-packet-v1", "arm": "WIKI_REPLAY",
                      "export_packet": refs["export_packet"],
                      "export_record": refs["export_record"],
                      "tensor_proof": refs["tensor_proof"],
                      "profile_spec": refs["profile_spec"],
                      "source_manifest": {"path": str(manifest), "sha256": sha(manifest)},
                      "model_dir": str(model), "preload": {}, "code": {"x": "3" * 64}}
            psha = "a" * 64
            record = {"native_packet_sha256": psha, "code": packet["code"],
                      "export_record_sha256": packet["export_record"]["sha256"],
                      "calibration_arm": packet["arm"],
                      "proposed_config_sha256": "b" * 64,
                      "parent_identity": "original", "model_dir": str(model),
                      "tensor_proof_path": packet["tensor_proof"]["path"],
                      "export_proof_sha256": packet["tensor_proof"]["sha256"],
                      "profile_spec_sha256": packet["profile_spec"]["sha256"],
                      "profile_spec_path": packet["profile_spec"]["path"],
                      "source_manifest_sha256": packet["source_manifest"]["sha256"],
                      "seed": 295, "parity_tolerance": 0.02}
            export = {"export_packet": {
                "hashes": {"base_manifest": packet["source_manifest"]["sha256"],
                           "proposed_config": record["proposed_config_sha256"]},
                "paths": {"base_manifest": str(manifest)}}}
            with mock.patch.object(j2_native, "validate_packet"), \
                    mock.patch.object(j2_native, "verify_export", return_value=export), \
                    mock.patch.object(j2_native, "_check_native_record"):
                self.assertEqual(j2_native.verify_native(packet, record, psha)["native"], record)
                bad = copy.deepcopy(export)
                bad["export_packet"]["hashes"]["base_manifest"] = "c" * 64
                with mock.patch.object(j2_native, "validate_packet"), \
                        mock.patch.object(j2_native, "verify_export", return_value=bad), \
                        mock.patch.object(j2_native, "_check_native_record"):
                    with self.assertRaises(ValueError):
                        j2_native.verify_native(packet, record, psha)

    def test_incomplete_and_cross_swapped_registry_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def entry(arm):
                packet = root / f"{arm}.packet.json"
                proof = root / f"{arm}.proof.json"
                acceptance = root / f"{arm}.acceptance.json"
                write(packet, {"arm": arm})
                body = {"completed": True, "accepted_for_native": True,
                        "quality_accepted": False, "parent_identity": "original",
                        "proposed_config_sha256": "1" * 64,
                        "source_manifest_sha256": "2" * 64,
                        "calibration_arm": arm, "code": {"x": "3" * 64},
                        "preload": {"sha256": "4" * 64},
                        "runtime": {"gpu": "a100", "slurm": {"job": "x"}},
                        "observed_before": {"gpu": "a100", "dtype": "bfloat16"},
                        "observed_after": {"gpu": "a100", "dtype": "bfloat16"},
                        "versions": {"torch": "2.14"}}
                write(proof, body); write(acceptance, body)
                return {"packet": {"path": str(packet), "sha256": sha(packet)},
                        "native_proof": {"path": str(proof), "sha256": sha(proof)},
                        "acceptance": {"path": str(acceptance), "sha256": sha(acceptance)}}
            entries = [entry("WIKI_REPLAY"), entry("JUDGE_MIX")]
            arms = iter(["WIKI_REPLAY", "JUDGE_MIX"])
            with mock.patch.object(j2_native, "load_packet",
                                   side_effect=lambda path, sha: {"arm": next(arms)}):
                self.assertTrue(j2_native.build_registry(
                    entries, verifier=lambda packet, proof, sha: True)["ready_for_quality"])
            with self.assertRaises(ValueError):
                j2_native.build_registry(entries[:1])
            bad_obs = copy.deepcopy(entries)
            proof_path = Path(bad_obs[1]["native_proof"]["path"])
            body = json.loads(proof_path.read_text(encoding="utf-8"))
            body["observed_after"] = {"gpu": "different", "dtype": "bfloat16"}
            write(proof_path, body)
            write(Path(bad_obs[1]["acceptance"]["path"]), body)
            bad_obs[1]["native_proof"]["sha256"] = sha(proof_path)
            bad_obs[1]["acceptance"]["sha256"] = sha(bad_obs[1]["acceptance"]["path"])
            arms = iter(["WIKI_REPLAY", "JUDGE_MIX"])
            with mock.patch.object(j2_native, "load_packet",
                                   side_effect=lambda path, sha: {"arm": next(arms)}):
                with self.assertRaises(ValueError):
                    j2_native.build_registry(
                        bad_obs, verifier=lambda packet, proof, sha: True)
            bad = copy.deepcopy(entries)
            bad[1]["acceptance"] = bad[0]["acceptance"]
            arms = iter(["WIKI_REPLAY", "JUDGE_MIX"])
            with mock.patch.object(j2_native, "load_packet",
                                   side_effect=lambda path, sha: {"arm": next(arms)}):
                with self.assertRaises(ValueError):
                    j2_native.build_registry(
                        bad, verifier=lambda packet, proof, sha: True)

    def test_actual_bias_copy_and_wrong_castback(self):
        source = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        raw = source.to(torch.float16)
        b.check_bias(raw, source, [2])
        with self.assertRaises(AssertionError):
            b.check_bias((source + 0.5).to(torch.float16), source, [2])

    def test_missing_cache_layers_and_parity_changed(self):
        info = ce.observe_cache_tensors(None, 36)
        self.assertIn("error", info)
        with self.assertRaises(AssertionError):
            ce.check_live_bf16_cuda(info)
        passed = q.analyze_profile([
            {"name": "gptq_marlin_gemm", "device_type": "CPU",
             "count": q.PROFILE_MIN_CALLS, "device_time_us": 0},
            {"name": "marlin_kernel", "device_type": "CUDA", "count": 1, "device_time_us": 5}])
        self.assertTrue(passed["passed"])
        changed = q.analyze_profile([
            {"name": "gptq_marlin_gemm", "device_type": "CPU", "count": 1, "device_time_us": 0}])
        self.assertFalse(changed["passed"])

    def test_exclusive_native_output_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                j2_native._new_output(out)


if __name__ == "__main__":
    unittest.main()
