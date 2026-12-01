"""Approved control parent binding: invented CPU-only records/checkpoint, no model/GPU/private data."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import judge_int4_001 as q


def context():
    source = {"model.safetensors": {"sha256": "a" * 64}, "model.safetensors.index.json": {"sha256": "b" * 64}}
    hashes = {k: c * 64 for k, c in zip(("freeze", "fit", "cap", "materialization"), "1234")}
    code_paths = {"script_sha256": "judge_control_001.py", "judge_baseline_001": "judge_baseline_001.py", "judge_edit_001": "judge_edit_001.py", "judge_followup_001": "judge_followup_001.py"}
    code = {k: q.jb.sha256_file(Path(q.__file__).parent / n) for k, n in code_paths.items()}
    stats = {"actual_norm": 1.0, "changed_bf16_values": 2}
    records = {k: {"run_id": "judge-control-001", "kind": "control_materialization" if k == "materialization" else f"control_{k}", "code": code,
                   **({"completed": True, "freeze_sha256": hashes["freeze"]} if k != "freeze" else {})} for k in hashes}
    records["cap"].update(fit_record_sha256=hashes["fit"], expected_patched_parameter_raw_sha256=q.CONTROL_EDITED_SHA256,
                          stats=stats, control_factors_file_sha256="f" * 64)
    records["materialization"].update(cap_record_sha256=hashes["cap"], edited_param_sha256=q.CONTROL_EDITED_SHA256, parameter=q.SOURCE_PARAM,
                                      changed_tensors=[q.SOURCE_PARAM], source_parameter_raw_sha256=q.ORIGINAL_SOURCE_SHA256,
                                      source_file_sha256={n: v["sha256"] for n, v in source.items()}, output_file_sha256={n: v["sha256"] for n, v in source.items()},
                                      cap_B=q.CONTROL_CAP_B, stats=stats, control_factors_file_sha256="f" * 64, modified_shard="model.safetensors")
    return records, hashes, {"files": source}


class ControlParentTests(unittest.TestCase):
    def test_exact_completed_chain_accepted(self):
        records, hashes, entry = context()
        proof = q.check_control_parent_records(records, hashes, entry)
        self.assertEqual(proof["edited_param_sha256"], "f11b037112393dbf2fb2f3e2d33f1ba176244dd563889b749aa99a5eb006e4cd")
        self.assertNotEqual(proof["edited_param_sha256"], q.CANDIDATE2_EDITED_SHA256)

    def test_candidate2_wrong_source_chain_code_and_cap_rejected(self):
        records, hashes, entry = context()
        changes = (("materialization", "edited_param_sha256", q.CANDIDATE2_EDITED_SHA256),
                   ("materialization", "source_parameter_raw_sha256", "altered"), ("fit", "completed", False),
                   ("cap", "fit_record_sha256", "wrong"), ("materialization", "code", {}),
                   ("materialization", "changed_tensors", [q.SOURCE_PARAM, "other"]),
                   ("materialization", "stats", {"actual_norm": q.CONTROL_CAP_B + 0.1, "changed_bf16_values": 2}))
        for record, key, value in changes:
            bad = copy.deepcopy(records)
            bad[record][key] = value
            with self.assertRaises(ValueError, msg=f"{record}:{key}"):
                q.check_control_parent_records(bad, hashes, entry)

    def test_control_cli_requires_exact_materialization_seal(self):
        args = ["quantize", "--parent", "control", "--model-dir", "m", "--base-manifest", "b", "--calibration-dir", "c", "--proposed-config", "p",
                "--output-dir", "o", "--scratch-dir", "s", "--materialization", "control_materialization.json", "--control-run-dir", "r"]
        with self.assertRaises(SystemExit):
            q.main(args)

    def test_real_fixture_source_read_and_record_seal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model, run = root / "model", root / "run"
            model.mkdir()
            run.mkdir()
            tensor = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
            save_file({q.SOURCE_PARAM: tensor}, str(model / "model.safetensors"))
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {q.SOURCE_PARAM: "model.safetensors"}}))
            records, _, entry = context()
            # Every unchanged file equals the source manifest; only the shard is an invented changed artifact.
            files = {p.name: q.jb.sha256_file(p) for p in model.iterdir()}
            entry["files"]["model.safetensors.index.json"]["sha256"] = files["model.safetensors.index.json"]
            actual_sha = q.tensor_sha(tensor)
            records["materialization"].update(edited_param_sha256=actual_sha, output_file_sha256=files,
                source_file_sha256={n: v["sha256"] for n, v in entry["files"].items()})
            records["cap"]["expected_patched_parameter_raw_sha256"] = actual_sha
            for key, name in (("freeze", "control_freeze.json"), ("fit", "control_fit.json"), ("cap", "control_cap.json"), ("materialization", "control_materialization.json")):
                if key != "freeze":
                    records[key]["freeze_sha256"] = q.jb.sha256_file(run / "control_freeze.json")
                if key == "cap":
                    records[key]["fit_record_sha256"] = q.jb.sha256_file(run / "control_fit.json")
                if key == "materialization":
                    records[key]["cap_record_sha256"] = q.jb.sha256_file(run / "control_cap.json")
                (run / name).write_text(json.dumps(records[key]))
            args = SimpleNamespace(parent="control", model_dir=str(model), control_run_dir=str(run), materialization=str(run / "control_materialization.json"),
                                   expect_control_materialization_sha256=q.jb.sha256_file(run / "control_materialization.json"))
            with patch.object(q, "CONTROL_EDITED_SHA256", actual_sha):
                proof = q.verify_parent(args, entry)
                self.assertEqual(proof["edited_param_sha256"], actual_sha)
                self.assertEqual(proof["parent"], "control")
                # Actual saved tensor changed behind an otherwise consistent metadata/hash record must fail its frozen tensor identity.
                save_file({q.SOURCE_PARAM: tensor + 1}, str(model / "model.safetensors"))
                with self.assertRaises(AssertionError):
                    q.verify_parent(args, entry)
                args.expect_control_materialization_sha256 = "wrong"
                with self.assertRaisesRegex(AssertionError, "root-sealed"):
                    q.verify_parent(args, entry)


if __name__ == "__main__":
    unittest.main()
