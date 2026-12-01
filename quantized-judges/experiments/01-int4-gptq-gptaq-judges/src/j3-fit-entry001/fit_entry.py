"""Thin production fit entry and six-slot manifest boundary.

This module does not implement a trainer, recovery system or optimizer.  It
validates one externally frozen manifest/readiness bundle, performs the
corrected allocation-aware health check, then invokes the existing shared
TrainerEngine and JournalController exactly once for one fixed 256-update
trajectory.  Provider.start_fit remains untouched and is never called.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

SLOTS = ("C_ADAM_0001", "C_ADAM_0003", "C_ADAM_0010",
         "A_COHERENCE_025", "A_COHERENCE_050", "A_COHERENCE_075")
UPDATES = 256
EXAMPLES = 2048
SOURCE_MAP = {
    "allocated_surrogate.py": "c2c993239d5d110d76b5db11ba13a0a365b023a99296bc8524b6e79179cac3de",
    "allocation_guard.py": "40aebab4ae541c98feb95843dd8045ec33c320c4add684cae7633ff3177cc281",
    "byte_export.py": "6f07ac1999b24d82975dd3e54abf7628f77a112b49648f08482f5abc96876aec",
    "journal_controller.py": "4ea10e091cf03d591ee57172f264c16e5e5042c4eea98f02998c0cb59c6c436a",
    "m3_allocation.py": "ba2d5e43dcff887b000876b2fd9a578f6cf0a1535fca69370adf7e05f63d0811",
    "production_provider.py": "4cc1f119a51e8c0de0f6b282ed2e2e248ba89d26f7a7537ed4f108df3ccd0190",
    "state_schema.py": "c835dca78ce36961a8d0ef240ef4c83861fe7679ad3ffc72180d3974993518db",
    "state_storage.py": "e79d7d65c23339ff80dd8f28ebfbc0368a753b18ad2149f25ba29afb8994c4dc",
    "trainer_engine.py": "5891cd99069ec0dbfb96ddf68accc77ffdf0123c5350e39aaa4196ff136823ab",
}
MANIFEST_KEYS = {
    "schema", "slot", "program", "run_root", "output_path", "source_hashes",
    "runtime_profile", "runtime_profile_kind", "allocation", "m1_receipt",
    "m2_receipt", "m3_receipt", "root_review", "fit_targets", "fit_plan",
    "parent_packet", "parent_dir", "bounds_packet", "bounds_payload",
    "storage_evidence", "readiness_status", "readiness_hashes", "updates",
    "examples", "parent_model_sha256", "stage_plan_sha256",
    "fit_targets_sha256", "fit_plan_sha256", "teacher_sha256",
    "schedule_sha256", "amendment_sha256", "bounds_packet_sha256",
    "bounds_payload_sha256", "storage_sha256", "registry_sha256",
    "entry_receipt_path", "restart_count", "resume",
}
READINESS_FILES = ("m1_receipt", "m2_receipt", "m3_receipt", "root_review",
                   "runtime_profile", "storage_evidence")
READINESS_KINDS = {
    "m1_receipt": "J3_M1_RECEIPT", "m2_receipt": "J3_M2_RECEIPT",
    "m3_receipt": "J3_M3_RECEIPT", "root_review": "J3_ROOT_REVIEW",
    "runtime_profile": "J3_RUNTIME_PROFILE",
    "storage_evidence": "J3_STORAGE_EVIDENCE",
}
RUNTIME_KIND = "LOCAL_SURROGATE_HPC_NATIVE"
HASHED_INPUTS = {
    "fit_targets": "fit_targets_sha256", "fit_plan": "fit_plan_sha256",
    "bounds_packet": "bounds_packet_sha256", "bounds_payload": "bounds_payload_sha256",
    "storage_evidence": "storage_sha256",
}


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_KEYS:
        raise ValueError("fit manifest fields differ from the closed schema")
    if manifest["schema"] != "j3-fit-manifest-v1":
        raise ValueError("fit manifest schema differs")
    if manifest["slot"] not in SLOTS or manifest["program"] != manifest["slot"]:
        raise ValueError("fit manifest slot/program is not closed")
    if manifest["updates"] != UPDATES or manifest["examples"] != EXAMPLES:
        raise ValueError("fit manifest must fix 256 updates / 2048 examples")
    if manifest["readiness_status"] != "READY":
        raise ValueError("fit manifest readiness is not complete")
    if manifest["restart_count"] != 0 or manifest["resume"] is not False:
        raise ValueError("fit restart/resume is forbidden")
    if manifest["runtime_profile_kind"] != RUNTIME_KIND:
        raise ValueError("fit runtime profile kind is not LOCAL_SURROGATE_HPC_NATIVE")
    if not isinstance(manifest["readiness_hashes"], dict) or set(
            manifest["readiness_hashes"]) != set(READINESS_FILES):
        raise ValueError("fit readiness hash map differs")
    for key, value in manifest["readiness_hashes"].items():
        if not _hex(value):
            raise ValueError(f"fit readiness hash invalid: {key}")
    for key in ("fit_targets_sha256", "fit_plan_sha256", "teacher_sha256",
                "schedule_sha256", "amendment_sha256", "bounds_packet_sha256",
                "bounds_payload_sha256", "storage_sha256", "registry_sha256"):
        if not _hex(manifest[key]):
            raise ValueError(f"fit manifest hash invalid: {key}")
    if not isinstance(manifest["entry_receipt_path"], str) or not manifest["entry_receipt_path"]:
        raise ValueError("fit terminal receipt path is missing")
    if not isinstance(manifest["source_hashes"], dict) or not manifest["source_hashes"]:
        raise ValueError("fit manifest source hashes are empty")
    if set(manifest["source_hashes"]) != set(SOURCE_MAP):
        raise ValueError("fit manifest source hash set differs from frozen set")
    for name, want in manifest["source_hashes"].items():
        if not _hex(want) or want != SOURCE_MAP[name]:
            raise ValueError(f"fit manifest source pin differs: {name}")
    if not _hex(manifest["parent_model_sha256"]) or not _hex(manifest["stage_plan_sha256"]):
        raise ValueError("fit manifest parent/stage pin differs")
    if not isinstance(manifest["allocation"], dict) or set(manifest["allocation"]) != {
            "raw_inventory", "stage_plan", "source_manifest", "binding_out",
            "native_binding"}:
        raise ValueError("fit manifest allocation paths differ")
    if manifest["allocation"]["native_binding"] is not None:
        raise ValueError("fit native allocation binding must be produced fresh")
    return manifest


def validate_registry(registry, manifest_path=None):
    if not isinstance(registry, dict) or set(registry) != {
            "schema", "slots", "manifests"}:
        raise ValueError("fit registry fields differ")
    if registry["schema"] != "j3-fit-registry-v1":
        raise ValueError("fit registry schema differs")
    if registry["slots"] != list(SLOTS):
        raise ValueError("fit registry slot order differs")
    manifests = registry["manifests"]
    if not isinstance(manifests, dict) or set(manifests) != set(SLOTS):
        raise ValueError("fit registry manifests differ")
    roots, outputs = set(), set()
    for slot, path in manifests.items():
        if not isinstance(path, str) or not path or not Path(path).is_file():
            raise ValueError(f"fit registry path missing: {slot}")
        doc = _load(path)
        validate_manifest(doc)
        if doc["slot"] != slot:
            raise ValueError(f"fit registry slot/manifest join differs: {slot}")
        if doc["run_root"] in roots or doc["output_path"] in outputs:
            raise ValueError("fit registry roots/outputs are not distinct")
        roots.add(doc["run_root"])
        outputs.add(doc["output_path"])
    if manifest_path is not None:
        chosen = next((slot for slot, path in manifests.items()
                       if Path(path).resolve() == Path(manifest_path).resolve()), None)
        if chosen is None:
            raise ValueError("chosen manifest is not in the frozen registry")
    return registry


def validate_readiness(manifest, paths):
    """All readiness files must be complete, distinct and externally pinned."""
    for key in READINESS_FILES:
        path = manifest[key]
        if not isinstance(path, str) or not Path(path).is_file():
            raise ValueError(f"readiness file missing: {key}")
        doc = _load(path)
        if doc.get("kind") != READINESS_KINDS[key] or doc.get("status") != "COMPLETE":
            raise ValueError(f"readiness kind/status differs: {key}")
        if _sha(path) != manifest["readiness_hashes"][key]:
            raise ValueError(f"readiness file SHA differs: {key}")
    if manifest["m3_receipt"] == manifest["m2_receipt"] or \
            manifest["m3_receipt"] == manifest["m1_receipt"]:
        raise ValueError("M1/M2/M3 readiness files are not distinct")
    for key in ("fit_targets", "fit_plan", "parent_packet", "bounds_packet",
                "bounds_payload"):
        if not isinstance(manifest[key], str) or not Path(manifest[key]).is_file():
            raise ValueError(f"fit input missing: {key}")
    for path_key, sha_key in HASHED_INPUTS.items():
        if _sha(manifest[path_key]) != manifest[sha_key]:
            raise ValueError(f"fit input SHA differs: {path_key}")
    return True


def validate_sources(manifest, source_root):
    root = Path(source_root).resolve()
    if not root.is_dir():
        raise ValueError("frozen source root is missing")
    for name, want in SOURCE_MAP.items():
        path = (root / name).resolve()
        if not path.is_file() or not path.is_relative_to(root):
            raise ValueError(f"frozen source missing: {name}")
        if _sha(path) != want:
            raise ValueError(f"frozen source differs: {name}")
    return root


def _import_frozen(source_root):
    source_root = Path(source_root).resolve()
    root = str(source_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve().parent.name == "frozen" and \
                Path(file).resolve().parent != source_root:
            del sys.modules[name]
    import m3_allocation
    import production_provider
    import trainer_engine
    for module in (m3_allocation, production_provider, trainer_engine):
        imported = Path(module.__file__).resolve()
        if imported.parent != source_root or _sha(imported) != SOURCE_MAP[imported.name]:
            raise ValueError(f"frozen import is not bound to approved source: {imported.name}")
    return m3_allocation, production_provider, trainer_engine


def run_slot(manifest, paths, source_root, registry=None, manifest_path=None,
             provider_factory=None, trainer_factory=None,
             allocation_producer=None, updates=UPDATES, fixture_updates=None):
    """Validate one slot, then create/run/finalize once.  No retry path."""
    validate_manifest(manifest)
    validate_readiness(manifest, paths)
    validate_sources(manifest, source_root)
    if registry is None or manifest_path is None:
        raise ValueError("fit entry requires the frozen registry and manifest path")
    validate_registry(registry, manifest_path)
    if updates != UPDATES:
        raise ValueError("production fit entry fixes exactly 256 updates")
    if fixture_updates is not None and fixture_updates != UPDATES:
        if not (provider_factory and trainer_factory and allocation_producer):
            raise ValueError("short fixture updates require an explicit fixture seam")
    root = Path(manifest["run_root"])
    if root.exists() or Path(manifest["output_path"]).exists():
        raise ValueError("fit root/output already exists; restart is forbidden")
    if provider_factory is None or trainer_factory is None or allocation_producer is None:
        raise ValueError("fit entry HOLD: qualified LOCAL_SURROGATE_HPC_NATIVE "
                         "adapter and 031 evidence are absent")
    m3_allocation, provider_mod, trainer_mod = _import_frozen(source_root)
    producer = allocation_producer
    plan = {"stage_plan_sha256": manifest["stage_plan_sha256"],
            "source_hashes": manifest["source_hashes"]}
    binding = producer(manifest["allocation"], plan)
    binding_sha = _sha(manifest["allocation"]["binding_out"])
    if not _hex(binding_sha):
        raise ValueError("allocation binding receipt is missing")
    provider_cls = provider_factory or provider_mod.ProductionProvider
    provider = provider_cls(
        manifest["parent_dir"], manifest["bounds_packet"], manifest["bounds_payload"],
        manifest["fit_targets"], manifest["fit_plan"], manifest["program"],
        manifest["run_root"], manifest["run_root"], qualification=binding,
        device="cuda:0", allocation_observation=binding["observation"])
    trainer_cls = trainer_factory or trainer_mod.Trainer
    trainer = trainer_cls(provider, manifest["run_root"], Path(manifest["run_root"]).parent)
    receipt_path = Path(manifest["entry_receipt_path"])
    try:
        trainer.create(manifest["parent_packet"])
        result = trainer.run(manifest["program"], fixture_updates or UPDATES)
        final = trainer.finalize(manifest["output_path"])
    except BaseException as exc:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        done = {"updates_done": result["updates"], "rows_done": result["rows_done"]} \
            if "result" in locals() else {}
        receipt_path.write_text(json.dumps({"status": "FAILED", "slot": manifest["slot"],
                                            "error": repr(exc), **done}, sort_keys=True))
        raise
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps({"status": "SUCCESS", "slot": manifest["slot"],
                                        "binding_receipt_sha256": binding_sha},
                                       sort_keys=True))
    return {"slot": manifest["slot"], "updates": fixture_updates or UPDATES,
            "examples": EXAMPLES,
            "binding_receipt_sha256": binding_sha,
            "train": result, "final": final, "ready_for_fit": False}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--paths", required=True)
    args = parser.parse_args(argv)
    manifest = _load(args.manifest)
    registry = _load(args.registry)
    paths = _load(args.paths)
    result = run_slot(manifest, paths, args.source_root, registry, args.manifest)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
