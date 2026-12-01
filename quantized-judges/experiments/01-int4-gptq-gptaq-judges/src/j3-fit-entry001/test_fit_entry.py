import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import fit_entry


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return path


def _fixture(root):
    source = root / "frozen"
    source.mkdir()
    actual = Path(os.environ["J3_CODE_ROOT"]) / "refs" / "j3-fit-contract030" / "frozen"
    for name in fit_entry.SOURCE_MAP:
        shutil.copyfile(actual / name, source / name)
    kinds = fit_entry.READINESS_KINDS
    files = {key: _write(root / f"{key}.json",
                         {"kind": kinds[key], "status": "COMPLETE"})
             for key in fit_entry.READINESS_FILES}
    fit = _write(root / "fit.json", {"rows": []})
    plan = _write(root / "plan.json", {"rows": []})
    packet = _write(root / "packet.json", {})
    bounds = _write(root / "bounds.json", {})
    payload = _write(root / "payload.json", {})
    teacher = _write(root / "teacher.json", {})
    schedule = _write(root / "schedule.json", {})
    amendment = _write(root / "amendment.json", {})
    for name in ("raw.json", "stage.json", "source.json"):
        (root / name).write_text("{}")
    alloc = {"raw_inventory": str(root / "raw.json"),
             "stage_plan": str(root / "stage.json"),
             "source_manifest": str(root / "source.json"),
             "binding_out": str(root / "binding.json"), "native_binding": None}
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest()
              for key, path in files.items()}
    manifest = {
        "schema": "j3-fit-manifest-v1", "slot": "C_ADAM_0001",
        "program": "C_ADAM_0001", "run_root": str(root / "run"),
        "output_path": str(root / "out.safetensors"),
        "source_hashes": dict(fit_entry.SOURCE_MAP),
        "runtime_profile": str(files["runtime_profile"]),
        "runtime_profile_kind": "LOCAL_SURROGATE_HPC_NATIVE",
        "allocation": alloc, "m1_receipt": str(files["m1_receipt"]),
        "m2_receipt": str(files["m2_receipt"]), "m3_receipt": str(files["m3_receipt"]),
        "root_review": str(files["root_review"]),
        "fit_targets": str(fit), "fit_plan": str(plan),
        "parent_packet": str(packet), "parent_dir": str(root / "parent"),
        "bounds_packet": str(bounds), "bounds_payload": str(payload),
        "storage_evidence": str(files["storage_evidence"]),
        "readiness_status": "READY", "readiness_hashes": hashes,
        "updates": 256, "examples": 2048,
        "parent_model_sha256": "1" * 64, "stage_plan_sha256": "2" * 64,
        "fit_targets_sha256": hashlib.sha256(fit.read_bytes()).hexdigest(),
        "fit_plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "teacher_sha256": hashlib.sha256(teacher.read_bytes()).hexdigest(),
        "schedule_sha256": hashlib.sha256(schedule.read_bytes()).hexdigest(),
        "amendment_sha256": hashlib.sha256(amendment.read_bytes()).hexdigest(),
        "bounds_packet_sha256": hashlib.sha256(bounds.read_bytes()).hexdigest(),
        "bounds_payload_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
        "storage_sha256": hashes["storage_evidence"],
        "registry_sha256": "3" * 64,
        "entry_receipt_path": str(root / "entry-receipt.json"),
        "restart_count": 0, "resume": False,
    }
    return manifest, source, alloc


def _registry(root, manifest):
    manifests = {}
    for slot in fit_entry.SLOTS:
        doc = dict(manifest, slot=slot, program=slot,
                   run_root=str(root / f"run-{slot}"),
                   output_path=str(root / f"out-{slot}.safetensors"),
                   entry_receipt_path=str(root / f"receipt-{slot}.json"))
        path = _write(root / f"{slot}.json", doc)
        manifests[slot] = str(path)
    return {"schema": "j3-fit-registry-v1", "slots": list(fit_entry.SLOTS),
            "manifests": manifests}


class FitEntryTests(unittest.TestCase):
    def test_manifest_registry_and_positive_plumbing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest, source, alloc = _fixture(root)
            registry = _registry(root, manifest)
            manifest = json.loads(Path(registry["manifests"]["C_ADAM_0001"]).read_text())
            calls = []
            def producer(allocation, plan):
                Path(allocation["binding_out"]).write_text('{"binding": 1}')
                calls.append(("allocation", plan["stage_plan_sha256"]))
                return {"observation": {"uuid": "u"}, "receipt": {}}
            class Provider:
                def __init__(self, *a, **k):
                    calls.append(("provider", a[5], k.get("qualification") is not None))
            class Trainer:
                def __init__(self, provider, run_root, allowed):
                    calls.append(("trainer", str(run_root)))
                def create(self, packet):
                    calls.append(("create", packet))
                def run(self, program, updates):
                    calls.append(("run", program, updates))
                    return {"updates": updates, "rows_done": 2048}
                def finalize(self, output):
                    calls.append(("finalize", str(output)))
                    return {"export": "invented"}
            out = fit_entry.run_slot(
                manifest, {}, source, registry, registry["manifests"]["C_ADAM_0001"],
                provider_factory=Provider, trainer_factory=Trainer,
                allocation_producer=producer)
            self.assertEqual(out["updates"], 256)
            self.assertEqual(calls[0][0], "allocation")
            self.assertEqual(calls[1][0], "provider")
            self.assertEqual(calls[-1][0], "finalize")
            self.assertEqual(Path(manifest["entry_receipt_path"]).read_text()
                             .find('"SUCCESS"') > -1, True)
            fit_entry.validate_registry(registry)
            bad = dict(registry, slots=list(reversed(fit_entry.SLOTS)))
            with self.assertRaises(ValueError):
                fit_entry.validate_registry(bad)

            bad_manifest = dict(manifest, readiness_status="PENDING")
            with self.assertRaises(ValueError):
                fit_entry.run_slot(bad_manifest, {}, source, registry,
                                   registry["manifests"]["C_ADAM_0001"],
                                   provider_factory=Provider,
                                   trainer_factory=Trainer,
                                   allocation_producer=producer)
            (source / "trainer_engine.py").write_text("stale")
            with self.assertRaises(ValueError):
                fit_entry.run_slot(manifest, {}, source, registry,
                                   registry["manifests"]["C_ADAM_0001"],
                                   provider_factory=Provider,
                                   trainer_factory=Trainer,
                                   allocation_producer=producer)
            (source / "trainer_engine.py").write_bytes(
                (Path(os.environ["J3_CODE_ROOT"]) / "refs" / "j3-fit-contract030" /
                 "frozen" / "trainer_engine.py").read_bytes())
            Path(manifest["run_root"]).mkdir()
            with self.assertRaises(ValueError):
                fit_entry.run_slot(manifest, {}, source, registry,
                                   registry["manifests"]["C_ADAM_0001"],
                                   provider_factory=Provider,
                                   trainer_factory=Trainer,
                                   allocation_producer=producer)
            Path(manifest["run_root"]).rmdir()
            unknown = dict(manifest, extra=True)
            with self.assertRaises(ValueError):
                fit_entry.validate_manifest(unknown)
            bad_slot = dict(manifest, slot="C_ADAM_9999")
            with self.assertRaises(ValueError):
                fit_entry.validate_manifest(bad_slot)

    def test_real_shared_toy_incomplete_finalizer(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest, source, _ = _fixture(root)
            registry = _registry(root, manifest)
            chosen = "C_ADAM_0003"
            manifest = json.loads(Path(registry["manifests"][chosen]).read_text())
            _, _, trainer_engine = fit_entry._import_frozen(source)
            toy_model = (Path(os.environ["J3_CODE_ROOT"]) /
                         "refs" / "j3-trainer-invented-model009b")
            toy_inputs = (Path(os.environ["J3_CODE_ROOT"]) /
                          "refs" / "j3-trainer-invented009")
            manifest["parent_packet"] = str(toy_model / "parent-scales.safetensors")
            def provider_factory(*args, **kwargs):
                return trainer_engine.ToyProvider(toy_model, toy_inputs,
                                                  program="C_ADAM_0003")
            def producer(allocation, plan):
                Path(allocation["binding_out"]).write_text('{"binding": 1}')
                return {"observation": {"uuid": "u"}, "receipt": {}}
            with self.assertRaisesRegex(ValueError, "complete 2048"):
                fit_entry.run_slot(
                    manifest, {}, source, registry, registry["manifests"][chosen],
                    provider_factory=provider_factory,
                    trainer_factory=trainer_engine.Trainer,
                    allocation_producer=producer, fixture_updates=2)
            receipt = json.loads(Path(manifest["entry_receipt_path"]).read_text())
            self.assertEqual(receipt["status"], "FAILED")
            self.assertEqual(receipt["updates_done"], 2)
            self.assertEqual(receipt["rows_done"], 16)
            self.assertEqual(len(list((Path(manifest["run_root"]) / "work").glob("*.json"))), 16)
            _, records = trainer_engine.jc._read_journal(
                Path(manifest["run_root"]) / "journal.frames")
            self.assertEqual(sum(r.get("kind") == "COMMIT" for r in records), 2)
            self.assertEqual(len(list((Path(manifest["run_root"]) / "published")
                                      .glob("*.manifest.json"))), 3)

    def test_short_driver_and_production_hold(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest, source, _ = _fixture(root)
            registry = _registry(root, manifest)
            manifest = json.loads(Path(registry["manifests"]["C_ADAM_0001"]).read_text())
            calls = []
            Path(manifest["m1_receipt"]).write_text('{"status": "COMPLETE"}')
            with self.assertRaises(ValueError):
                fit_entry.run_slot(manifest, {}, source, registry,
                                   registry["manifests"]["C_ADAM_0001"],
                                   provider_factory=lambda *a, **k: calls.append(1),
                                   trainer_factory=lambda *a, **k: calls.append(1),
                                   allocation_producer=lambda *a, **k: calls.append(1))
            self.assertEqual(calls, [])
            Path(manifest["m3_receipt"]).write_text(
                json.dumps({"kind": "J3_M3_RECEIPT", "status": "PENDING"}))
            with self.assertRaises(ValueError):
                fit_entry.run_slot(manifest, {}, source, registry,
                                   registry["manifests"]["C_ADAM_0001"])
            stale = dict(manifest, readiness_hashes=dict(manifest["readiness_hashes"],
                                                         m2_receipt="0" * 64))
            with self.assertRaises(ValueError):
                fit_entry.run_slot(stale, {}, source, registry,
                                   registry["manifests"]["C_ADAM_0001"])
            with self.assertRaises(ValueError):
                fit_entry.validate_manifest(dict(manifest, restart_count=1))
            with self.assertRaises(ValueError):
                fit_entry.run_slot(manifest, {}, source, registry,
                                   registry["manifests"]["C_ADAM_0001"])
            with self.assertRaises(ValueError):
                fit_entry.run_slot(manifest, {}, source, registry,
                                   registry["manifests"]["C_ADAM_0001"],
                                   updates=2)


if __name__ == "__main__":
    unittest.main()
