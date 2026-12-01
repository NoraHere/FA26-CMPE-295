import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "refs"))
sys.path.insert(0, str(ROOT))
import judge_baseline_001 as jb
import judge_compression_eval_001 as ce
import forward_counter
import run_j1 as rj


def binding():
    return {"canonical_terminal_eos_id": 151645,
            "continuations": {"CORRECT": [52320, 44840, 151645],
                              "INCORRECT": [38439, 868, 44840, 151645]}}


def items():
    rows = []
    for group in range(300):
        problem = f"p{group:04d}"
        partition = "FIT" if group < 200 else "SELECT"
        for variant in range(1, 7):
            text = f"invented question {problem} variant {variant}"
            ids = [1, group, variant]
            rows.append({"item_id": f"{problem}|v{variant}", "problem_id": problem,
                         "partition": partition, "variant_index": variant,
                         "capture_fit": partition == "FIT" and group < 32,
                         "audit_correct": variant <= 3, "text": text, "input_ids": ids,
                         "prompt_sha256": jb.sha256_text(text),
                         "token_sha256": jb.token_hash(ids)})
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def manifest_fixture(root):
    files = {"data/items.json": {}, "old.json": {}, "registry.json": {},
             "profile.json": {}}
    for name, body in files.items():
        write_json(root / name, body)
    pins = {name: jb.sha256_file(root / name) for name in files}
    manifest = {"contract_sha256": rj.CONTRACT, "files": pins,
                "development_items": "data/items.json", "old_plan": "old.json",
                "registry": "registry.json", "profile_spec": "profile.json",
                "model_dirs": {"bf16": str(root / "models" / "bf16"),
                               "w4": str(root / "models" / "w4")},
                "tokenizer_dir": str(root / "tokenizer"),
                "receipt_binding": binding(),
                "resource": {"gpu_index": 0, "max_context": 2048, "seed": 295}}
    write_json(root / "manifest.json", manifest)
    return root / "manifest.json", manifest


class T(unittest.TestCase):
    def test_exact_1800_schema_groups_and_capture(self):
        counts = rj.validate_items(items(), binding())
        self.assertEqual((counts["total"], counts["fit"], counts["select"]), (1800, 1200, 600))
        self.assertEqual((counts["fit_groups"], counts["select_groups"]), (200, 100))
        self.assertEqual(counts["capture_items"], 192)
        self.assertEqual(sum(row["capture_fit"] for row in items()), 192)
        self.assertEqual([row["partition"] for row in items()[:1200]], ["FIT"] * 1200)
        self.assertEqual([row["partition"] for row in items()[1200:]], ["SELECT"] * 600)

    def test_duplicate_ids_labels_and_truncation_rejected(self):
        base = items()
        cases = []
        bad = copy.deepcopy(base); bad[1]["item_id"] = bad[0]["item_id"]; cases.append(bad)
        bad = copy.deepcopy(base); bad[1]["item_id"] = "p0000-v1"; cases.append(bad)
        bad = copy.deepcopy(base); bad[0]["audit_correct"] = False; cases.append(bad)
        bad = copy.deepcopy(base); bad[0]["input_ids"] = [1] * 2033; cases.append(bad)
        bad = copy.deepcopy(base); bad[0]["capture_fit"] = False; cases.append(bad)
        for bad in cases:
            with self.subTest(kind="invalid-item"):
                with self.assertRaises(ValueError):
                    rj.validate_items(bad, binding())

    def test_wrong_continuations_rejected(self):
        bad = binding()
        bad["continuations"]["INCORRECT"] = [38439, 868, 151645]
        with self.assertRaises(ValueError):
            rj.validate_binding(bad)
        bad = binding()
        del bad["continuations"]["CORRECT"]
        with self.assertRaises(ValueError):
            rj.validate_binding(bad)

    def test_monotone_fit_then_select_rejected(self):
        bad = items()
        bad[0], bad[1200] = bad[1200], bad[0]
        with self.assertRaises(ValueError):
            rj.validate_items(bad, binding())

    def test_manifest_schema_and_path_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, manifest = manifest_fixture(Path(tmp))
            rj.validate_manifest(path, runtime_files=[])
            bad = copy.deepcopy(manifest)
            bad["model_dirs"]["bf16"] = "../escape"
            write_json(Path(tmp) / "bad-model-path.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-model-path.json", runtime_files=[])
            bad = copy.deepcopy(manifest)
            bad["tokenizer_dir"] = str(Path(tmp) / "tokenizer" / ".." / "escape")
            write_json(Path(tmp) / "bad-tokenizer-path.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-tokenizer-path.json", runtime_files=[])
            bad = copy.deepcopy(manifest)
            bad["model_dirs"]["bf16"] = "relative/model"
            write_json(Path(tmp) / "bad-relative-model.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-relative-model.json", runtime_files=[])
            bad = copy.deepcopy(manifest)
            bad["contract_sha256"] = "0" * 64
            write_json(Path(tmp) / "bad-contract.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-contract.json", runtime_files=[])
            bad = copy.deepcopy(manifest)
            bad["files"]["../escape"] = "0" * 64
            write_json(Path(tmp) / "bad-path.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-path.json", runtime_files=[])
            bad = copy.deepcopy(manifest)
            bad["files"]["data/items.json"] = "0" * 64
            write_json(Path(tmp) / "bad-hash.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-hash.json", runtime_files=[])
            bad = copy.deepcopy(manifest)
            del bad["receipt_binding"]
            write_json(Path(tmp) / "bad-missing.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-missing.json", runtime_files=[])
            bad = copy.deepcopy(manifest)
            bad["resource"]["seed"] = 1
            write_json(Path(tmp) / "bad-resource.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-resource.json", runtime_files=[])
            bad = copy.deepcopy(manifest)
            bad["nonfinite"] = float("nan")
            write_json(Path(tmp) / "bad-nonfinite.json", bad)
            with self.assertRaises(ValueError):
                rj.validate_manifest(Path(tmp) / "bad-nonfinite.json", runtime_files=[])

    def test_old_plan_and_registry_guards(self):
        plan = {"module_sha256": ce.helper_hashes(),
                "script_sha256": jb.sha256_file(ce.__file__),
                "artifacts": {"original": {"file_sha256": {"x": "0" * 64},
                                            "exact_file_set": False}},
                "tokenizer": {"files_sha256": {"tokenizer.json": "0" * 64}}}
        rj.validate_old_plan(plan)
        bad = copy.deepcopy(plan)
        bad["module_sha256"]["extra"] = "0" * 64
        with self.assertRaises(ValueError):
            rj.validate_old_plan(bad)
        registry = {"kind": "w4_registration", "arm": "original_w4",
                    "lineage": "original", "acceptance_kind": ce.dw.KIND,
                    "saved_files_sha256": {"x": "0" * 64},
                    "model_dir_hint": "/approved/w4",
                    "reference": {"path": "/approved/reference.json",
                                  "sha256": "0" * 64},
                    "plan_sha256": "0" * 64}
        rj.validate_registry(registry)
        bad = copy.deepcopy(registry)
        bad["kind"] = "other"
        with self.assertRaises(ValueError):
            rj.validate_registry(bad)

    def test_real_registry_metadata_and_negative_schema(self):
        registry = json.loads((ROOT / "refs" / "original-w4-registry.json").read_text(encoding="utf-8"))
        rj.validate_registry(registry)
        self.assertNotIn("accepted", registry)
        for key in ("kind", "arm", "lineage", "acceptance_kind"):
            bad = copy.deepcopy(registry)
            bad[key] = "invented-wrong"
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    rj.validate_registry(bad)
        bad = copy.deepcopy(registry)
        bad["reference"] = {"path": "", "sha256": "0" * 64}
        with self.assertRaises(ValueError):
            rj.validate_registry(bad)
        bad = copy.deepcopy(registry)
        bad["reference"] = {"path": "/approved/reference.json", "sha256": "not-hex"}
        with self.assertRaises(ValueError):
            rj.validate_registry(bad)
        bad = copy.deepcopy(registry)
        bad["plan_sha256"] = "not-hex"
        with self.assertRaises(ValueError):
            rj.validate_registry(bad)

    def test_checkpoint_alias_allowed_files_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            (target / "config.json").write_text("{}", encoding="utf-8")
            alias = root / "alias"
            alias.symlink_to(target, target_is_directory=True)
            self.assertEqual(rj._checkpoint_path(str(alias), "model"), target.resolve())
            path, manifest = manifest_fixture(root)
            manifest["model_dirs"]["bf16"] = str(alias)
            write_json(root / "manifest-alias.json", manifest)
            rj.validate_manifest(root / "manifest-alias.json", runtime_files=[])
            link = root / "linked.json"
            link.symlink_to(target / "config.json")
            manifest["files"]["linked.json"] = jb.sha256_file(link)
            write_json(root / "manifest-file-symlink.json", manifest)
            with self.assertRaises(ValueError):
                rj.validate_manifest(root / "manifest-file-symlink.json", runtime_files=[])

    def test_derived_binding_plan_hash_and_helper_call(self):
        registry = json.loads((ROOT / "refs" / "original-w4-registry.json").read_text(encoding="utf-8"))
        old_plan = {"derived_w4_references": {"original_w4": registry["reference"]},
                    "derived_w4_policy": ce.dw.POLICY}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old-plan.json"
            write_json(path, old_plan)
            registry["plan_sha256"] = jb.sha256_file(path)
            sentinel = {"kind": "verified-derived-reference"}
            with mock.patch.object(ce, "check_current_derived_registry",
                                   return_value=sentinel) as called:
                result = rj.validate_derived_binding(old_plan, path, registry)
                called.assert_called_once_with(old_plan, "original_w4", registry)
                self.assertIs(result, sentinel)
            bad = copy.deepcopy(registry)
            bad["plan_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                rj.validate_derived_binding(old_plan, path, bad)
            bad = copy.deepcopy(registry)
            bad["reference"] = {"path": "/approved/other.json", "sha256": "0" * 64}
            with self.assertRaises(ValueError):
                rj.validate_derived_binding(old_plan, path, bad)

    def test_exclusive_output_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = rj.create_output_dir(Path(tmp) / "new")
            self.assertTrue(out.is_dir())
            with self.assertRaises(FileExistsError):
                rj.create_output_dir(out)

    def test_forward_counter_phases_failure_cleanup(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(2, 2)

            def forward(self, input_ids, attention_mask=None, **kwargs):
                return types.SimpleNamespace(logits=torch.zeros((1, input_ids.shape[1], 2)))

        class FailToy(Toy):
            def forward(self, input_ids, attention_mask=None, **kwargs):
                raise RuntimeError("invented forward failure")

        model = Toy()
        state = {key: value.clone() for key, value in model.state_dict().items()}
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        original = ids.clone()
        counter = forward_counter.ForwardCounter(model)
        with counter.phase("alpha"):
            model(input_ids=ids)
        with counter.phase("beta"):
            model(input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long))
        self.assertEqual(counter.trace["alpha"],
                         {"attempts": 1, "completed": 1, "input_tokens": 4})
        self.assertEqual(counter.trace["beta"],
                         {"attempts": 1, "completed": 1, "input_tokens": 3})
        failing = FailToy()
        failed = forward_counter.ForwardCounter(failing)
        with failed.phase("bad"):
            with self.assertRaises(RuntimeError):
                failing(input_ids=ids)
        self.assertEqual(failed.trace["bad"]["attempts"], 1)
        self.assertEqual(failed.trace["bad"]["completed"], 0)
        failed.close()
        counter.close()
        self.assertFalse(model._forward_hooks)
        self.assertFalse(model._forward_pre_hooks)
        self.assertFalse(failing._forward_hooks)
        self.assertFalse(failing._forward_pre_hooks)
        self.assertTrue(torch.equal(ids, original))
        for key, value in state.items():
            self.assertTrue(torch.equal(model.state_dict()[key], value))


if __name__ == "__main__":
    unittest.main()
