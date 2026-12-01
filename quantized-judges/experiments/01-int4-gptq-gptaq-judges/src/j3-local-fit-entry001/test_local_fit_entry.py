import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ["J3_CODE_ROOT"])
for folder in ("j3-local-fit-entry001", "j3-local-surrogate001",
               "j3-causal-core001", "j3-scale-core001",
               "j3-durable-state001", "j3-trainer-production002"):
    if str(CODE / folder) not in sys.path:
        sys.path.insert(0, str(CODE / folder))

import local_fit_entry as entry
import local_guard
import local_readiness


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True))
    return path


def _fake_obs(root):
    imports = {}
    for rel, want in local_guard.SOURCE_PINS.items():
        p = Path(root) / Path(rel).name
        p.write_text("fixture")
        imports[rel] = {"path": str(p), "sha256": want}
    flags = {"cudnn_benchmark": False, "cudnn_deterministic": False,
             "cuda_autocast_enabled": False, "cpu_autocast_enabled": False,
             "torch_deterministic_algorithms": False, "tf32_matmul": False,
             "cudnn_tf32": True, "float32_matmul_precision": "highest",
             "flash_sdp": True, "mem_efficient_sdp": True, "math_sdp": True,
             "cudnn_sdp": True, "allow_bf16_reduced_precision_reduction": True,
             "allow_fp16_reduced_precision_reduction": True}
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
        "source_imports": imports, "runtime_flags": flags,
    }


def _acceptance(obs):
    return {
        "schema": local_readiness.ACCEPTANCE_SCHEMA, "version": 2,
        "status": "PASS_FULL_LOCAL_ZERO_ACCEPTED", "qualification_id": "q1",
        "phase_file_sha256": "1" * 64, "raw_manifest_file_sha256": "2" * 64,
        "root_audit_file_sha256": "3" * 64,
        "astra_acceptance_file_sha256": "4" * 64,
        "qualification_source_manifest_file_sha256": "5" * 64,
        "qualification_profile_file_sha256": "6" * 64,
        "parent_model_file_sha256": "7" * 64,
        "parent_filemap_digest": local_readiness.PARENT_MAP_DIGEST,
        "fit_file_sha256": local_readiness.FIT_SHA,
        "teacher_source_sha256": local_readiness.TEACHER_SHA,
        "full_schedule_digest": local_readiness.FULL_SCHEDULE_DIGEST,
        "bounds_packet_file_sha256": "8" * 64,
        "bounds_payload_file_sha256": "9" * 64,
        "gates": {k: True for k in local_readiness.GATES},
        "counts": dict(local_readiness.COUNTS),
        "native": dict(local_readiness.NATIVE), "backwards": 0,
        "ready_for_fit": False,
    }


def _source_docs(root):
    fit, qual = {}, {}
    for role, rel in entry.SOURCE_ROLES.items():
        fit[role] = {"path": rel, "sha256": _sha(CODE / rel)}
    for role, rel in entry.QUAL_ROLES.items():
        qual[role] = {"path": rel, "sha256": _sha(CODE / rel)}
    bridge = {
        "schema": local_readiness.BRIDGE_SCHEMA, "version": 1,
        "shared_roles": list(local_readiness.SHARED_SOURCE_ROLES),
        "entries": {r: {"qualification_sha256": qual[r]["sha256"],
                        "fit_sha256": fit[r]["sha256"]}
                    for r in local_readiness.SHARED_SOURCE_ROLES},
        "installed_source_hashes": dict(local_guard.SOURCE_PINS),
    }
    return ({"schema": entry.SOURCE_SCHEMA, "version": 2,
             "source_root": str(CODE), "files": fit},
            {"schema": entry.QUAL_SOURCE_SCHEMA, "version": 2,
             "source_root": str(CODE), "files": qual}, bridge)


class LocalFitEntryTests(unittest.TestCase):
    def test_runtime_identity_is_typed_and_flag_sensitive(self):
        with tempfile.TemporaryDirectory() as d:
            obs = _fake_obs(d)
            old = local_guard._sha_file
            mapping = {Path(rel).name: want
                       for rel, want in local_guard.SOURCE_PINS.items()}
            local_guard._sha_file = lambda p: mapping[Path(p).name]
            try:
                a = local_readiness.runtime_identity(obs)
                b = local_readiness.runtime_identity(dict(obs))
                self.assertEqual(a, b)
                self.assertEqual(local_readiness.canonical_digest(a),
                                 local_readiness.canonical_digest(b))
                self.assertNotIn("path", json.dumps(a))
                bad = dict(obs, runtime_flags=dict(obs["runtime_flags"],
                                                   cudnn_benchmark=True))
                self.assertNotEqual(local_readiness.runtime_identity_digest(obs),
                                    local_readiness.runtime_identity_digest(bad))
                self.assertNotEqual(obs["torch_total_memory_bytes"],
                                    obs["nvml_total_memory_mib"])
            finally:
                local_guard._sha_file = old

    def test_source_bridge_requires_exact_shared_roles(self):
        fit, qual, bridge = _source_docs(HERE)
        self.assertIs(local_readiness.validate_bridge(bridge, qual, fit), bridge)
        bad = json.loads(json.dumps(bridge))
        bad["entries"]["local_guard"]["fit_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            local_readiness.validate_bridge(bad, qual, fit)
        bad2 = json.loads(json.dumps(bridge))
        del bad2["entries"]["scale_core"]
        with self.assertRaises(ValueError):
            local_readiness.validate_bridge(bad2, qual, fit)

    def test_acceptance_rejects_old_or_incomplete_evidence(self):
        obs = _fake_obs(tempfile.mkdtemp())
        good = _acceptance(obs)
        self.assertTrue(local_readiness.validate_acceptance(good))
        for bad in (
                dict(good, status="PASS_LOCAL_INVENTED_B_ONE_UPDATE"),
                dict(good, status="PENDING"),
                dict(good, counts=dict(local_readiness.COUNTS, surrogate_paths=2400)),
                dict(good, native={"reused_paths": 0, "new_calls": 96}),
                dict(good, backwards=1),
                dict(good, gates=dict({k: True for k in local_readiness.GATES},
                                      checkpoint_logit_exact=False)),
                dict(good, fit_file_sha256="0" * 64)):
            with self.assertRaises(ValueError):
                local_readiness.validate_acceptance(bad)

    def test_parent_map_is_typed_and_aliases_are_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d)
            mapping = {}
            for i in range(8):
                p = parent / f"model-{i}.bin"
                p.write_bytes(f"bytes-{i}".encode())
                mapping[p.name] = {"bytes": p.stat().st_size, "sha256": _sha(p)}
            digest = local_readiness.canonical_digest(mapping)
            self.assertIs(local_readiness.validate_parent_filemap(
                mapping, parent, digest), mapping)
            bad = json.loads(json.dumps(mapping))
            bad["model-0.bin"]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                local_readiness.validate_parent_filemap(bad, parent, digest)
            with self.assertRaises(ValueError):
                local_readiness.validate_parent_filemap(
                    {k: {"sha256": v["sha256"]} for k, v in mapping.items()},
                    parent, digest)

    def test_provider_denies_loader_after_checks(self):
        import local_production_provider as provider
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            parent = root / "parent"
            parent.mkdir()
            pmap = {}
            for i in range(8):
                p = parent / f"m-{i}.bin"
                p.write_bytes(f"p{i}".encode())
                pmap[p.name] = {"bytes": p.stat().st_size, "sha256": _sha(p)}
            digest = local_readiness.canonical_digest(pmap)
            old_guard, old_digest = local_guard._sha_file, local_readiness.PARENT_MAP_DIGEST
            mapping = {Path(rel).name: want
                       for rel, want in local_guard.SOURCE_PINS.items()}
            local_guard._sha_file = lambda p: mapping[Path(p).name]
            local_readiness.PARENT_MAP_DIGEST = digest
            try:
                obs = _fake_obs(root)
                fit_doc, qual_doc, bridge = _source_docs(root)
                _write(root / "fit-source.json", fit_doc)
                runtime = {"observation": obs, "expected": {
                    "kind": "J3_LOCAL_PROFILE_EXPECTED", "python": obs["python"],
                    "torch": obs["torch"], "transformers": obs["transformers"],
                    "gptqmodel": obs["gptqmodel"], "cuda": obs["cuda"],
                    "device_name": obs["device_name"], "uuid": obs["uuid"],
                    "driver": obs["driver"], "capability": obs["capability"],
                    "total_memory_mib": obs["nvml_total_memory_mib"],
                    "source_pins": dict(local_guard.SOURCE_PINS),
                    "packages": dict(local_guard.PACKAGES),
                    "slurm_context": False, "native_marlin_required": False},
                    "identity_digest": local_readiness.runtime_identity_digest(obs),
                    "qualification_profile_file_sha256": "6" * 64}
                teacher = _write(root / "teacher.json", {"source": local_readiness.TEACHER_SHA})
                contract = _write(root / "contract.json", {"parent_model_sha256": "a" * 64})
                bounds_meta = _write(root / "bounds-meta.json", {})
                qual = {"acceptance": _acceptance(obs),
                        "readiness": {"records": {}}}
                real_file_sha = provider._file_sha
                fit_path = str(teacher)
                def selective(path):
                    return (local_readiness.FIT_SHA if str(Path(path).resolve()) ==
                            str(Path(fit_path).resolve()) else real_file_sha(path))
                with mock.patch.object(provider, "preflight_inputs",
                                       return_value={}), \
                     mock.patch.object(provider, "load_fit",
                                       return_value={"teacher_score_file_sha256":
                                                     local_readiness.TEACHER_SHA}), \
                     mock.patch.object(provider, "load_plan", return_value={}), \
                     mock.patch.object(provider, "validate_plan_join", return_value={}), \
                     mock.patch.object(provider, "_file_sha", side_effect=selective), \
                     mock.patch.object(provider.surrogate, "load_surrogate",
                                       side_effect=RuntimeError("DENIED_LOADER")):
                    with self.assertRaisesRegex(RuntimeError, "DENIED_LOADER"):
                        provider.LocalProductionProvider(
                            str(parent), str(contract), str(bounds_meta),
                            str(teacher), str(teacher), entry.SLOTS[0],
                            "run1", "run1", qualification=qual, device="cuda:0",
                            runtime_profile=runtime, source_manifest=fit_doc,
                            source_root=str(CODE), parent_filemap=pmap,
                            amendment_sha256="8bd7318077bd424362c3f8848dbc127664bd618c02c166e03e75c598415cc15a",
                            schedule_2048_sha256=local_readiness.FULL_SCHEDULE_DIGEST,
                            teacher_sha256=local_readiness.TEACHER_SHA,
                            teacher_provenance_path=str(teacher),
                            source_contract_path=str(contract),
                            bounds_metadata_path=str(bounds_meta),
                            parent_filemap_digest=digest,
                            fit_file_sha256=local_readiness.FIT_SHA)
            finally:
                local_guard._sha_file = old_guard
                local_readiness.PARENT_MAP_DIGEST = old_digest

    def test_authorization_empty_slot1_and_missing_prior_proof(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reg = _write(root / "reg.json", {"r": 1})
            empty = _write(root / "auth1.json", {
                "schema": entry.AUTH_SCHEMA, "version": 1,
                "selected_slot": entry.SLOTS[0], "registry_file_sha256": _sha(reg),
                "prior_records": {}, "classification": "ROOT_VERIFIED_EMPTY_PRIOR",
                "ready_for_fit": False})
            self.assertEqual(entry.validate_authorization(
                empty, entry.SLOTS[0], _sha(reg), {}), entry._load(empty))
            bad = _write(root / "auth2.json", {
                "schema": entry.AUTH_SCHEMA, "version": 1,
                "selected_slot": entry.SLOTS[1], "registry_file_sha256": _sha(reg),
                "prior_records": {}, "classification": "ROOT_VERIFIED_PRIOR",
                "ready_for_fit": False})
            prior = {entry.SLOTS[0]: ({"terminal_path": str(root / "missing.json")},
                                      root / "manifest.json", None)}
            with self.assertRaises(ValueError):
                entry.validate_authorization(bad, entry.SLOTS[1], _sha(reg), prior)

    def test_qualification_profile_derives_identity_not_claim(self):
        with tempfile.TemporaryDirectory() as d:
            obs = _fake_obs(d)
            old = local_guard._sha_file
            mapping = {Path(rel).name: want
                       for rel, want in local_guard.SOURCE_PINS.items()}
            local_guard._sha_file = lambda p: mapping[Path(p).name]
            try:
                good = _write(Path(d) / "profile.json",
                              {"profile": obs,
                               "accepted_runtime": obs["runtime_flags"],
                               "ready_for_fit": False})
                identity, digest = local_readiness.validate_qualification_profile(good)
                self.assertEqual(digest,
                                 local_readiness.runtime_identity_digest(obs))
                bad = json.loads(Path(good).read_text())
                bad["profile"]["runtime_flags"]["cudnn_benchmark"] = True
                bp = _write(Path(d) / "bad.json", bad)
                with self.assertRaises(ValueError):
                    local_readiness.validate_qualification_profile(bp)
            finally:
                local_guard._sha_file = old

    def test_no_production_test_seams_and_frozen_hashes(self):
        text = (HERE / "local_fit_entry.py").read_text()
        for bad in ("provider_factory", "trainer_factory", "fixture_updates",
                    "allocation_observation", "m3_allocation"):
            self.assertNotIn(bad, text)
        self.assertEqual(_sha(CODE / "j3-trainer-production002" / "trainer_engine.py"),
                         "5891cd99069ec0dbfb96ddf68accc77ffdf0123c5350e39aaa4196ff136823ab")
        self.assertEqual(_sha(CODE / "j3-durable-state001" / "journal_controller.py"),
                         "4ea10e091cf03d591ee57172f264c16e5e5042c4eea98f02998c0cb59c6c436a")


if __name__ == "__main__":
    unittest.main()
