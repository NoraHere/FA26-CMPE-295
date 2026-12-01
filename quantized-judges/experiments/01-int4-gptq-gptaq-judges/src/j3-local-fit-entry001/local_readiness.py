"""Typed, fail-closed LOCAL qualification/readiness metadata (Astra045)."""
import hashlib
import json
from pathlib import Path

ACCEPTANCE_SCHEMA = "j3-local-qualification-acceptance-v2"
BUNDLE_SCHEMA = "j3-local-readiness-bundle-v2"
BRIDGE_SCHEMA = "j3-local-source-bridge-v1"
GATES = (
    "token_rmse_0_25", "token_max_1_0", "margin_rmse_0_5",
    "margin_max_1_5", "repeat_residual_018_019", "matched_residual_018_019",
    "checkpoint_logit_exact", "immutable_unchanged",
    "stored_s16_unchanged", "zero_backwards", "source_runtime_bound",
    "counts_exact", "no_new_native",
)
COUNTS = {
    "contexts": 1200, "surrogate_paths": 2496, "tokens": 8400,
    "margins": 1200, "repeat_paths": 96, "repeat_tokens": 336,
    "matched_margins": 24,
}
NATIVE = {"reused_paths": 96, "new_calls": 0}
FIT_SHA = "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84"
FULL_SCHEDULE_DIGEST = "66e9b218a36c11b2ea5c3c69f42169bf2aaf2e07f2b68b2b1271b4a8648bb215"
TEACHER_SHA = "5597c16606a4fd7fbf3791f1d8fd221de7e8948a29288fc877fd7b5ff32f5519"
PARENT_MAP_DIGEST = "483ee430b2ec5d693925cb97c123a8f1be099a7ef7211e99b310cd160263f6d0"
PARENT_SHA_ONLY_DIGEST = "ae100d71560c8a3024afb6cf3bb1ff439d1049964f7d60b6b5e86ad7ec62a5fa"
SOURCE_CONTRACT_FILE_SHA = "bcf0c1d7e155447ffa61202c6989d67da1f2488ba9cca938ec9977eacf1e5468"
BOUNDS_METADATA_FILE_SHA = "bfd291ff2ab18d0b3fa3f20613b3a578a8649de65ca669de0d066e30c86f71b2"
SHARED_SOURCE_ROLES = ("local_surrogate_037", "quant_linear_037",
                       "local_guard", "causal_score", "scale_core")
INSTALLED_SOURCE_ROLES = (
    "transformers/models/qwen2/modeling_qwen2.py",
    "transformers/modeling_layers.py",
    "transformers/modeling_utils.py",
    "torch/utils/checkpoint.py",
)
ACCEPTANCE_KEYS = {
    "schema", "version", "status", "qualification_id",
    "phase_file_sha256", "raw_manifest_file_sha256",
    "root_audit_file_sha256", "astra_acceptance_file_sha256",
    "qualification_source_manifest_file_sha256",
    "qualification_profile_file_sha256", "parent_model_file_sha256",
    "parent_filemap_digest", "fit_file_sha256", "teacher_source_sha256",
    "full_schedule_digest", "bounds_packet_file_sha256",
    "bounds_payload_file_sha256", "gates", "counts", "native",
    "backwards", "ready_for_fit",
}
ACCEPTANCE_JOINS = {
    "phase_file_sha256": "phase",
    "raw_manifest_file_sha256": "raw_manifest",
    "root_audit_file_sha256": "root_audit",
    "astra_acceptance_file_sha256": "astra_acceptance",
    "qualification_source_manifest_file_sha256": "qualification_source_manifest",
    "qualification_profile_file_sha256": "qualification_profile",
    "parent_model_file_sha256": "parent_model",
    "parent_filemap_digest": "parent_filemap",
    "fit_file_sha256": "fit",
    "teacher_source_sha256": "teacher_provenance",
    "bounds_packet_file_sha256": "bounds_packet",
    "bounds_payload_file_sha256": "bounds_payload",
}
RECORD_KEYS = {"path", "sha256", "role"}
BUNDLE_KEYS = {"schema", "version", "status", "records"}
ROLES = tuple(ACCEPTANCE_JOINS.values()) + ("acceptance",)


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode()


def canonical_digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def runtime_identity(observation):
    import local_guard
    if not isinstance(observation, dict):
        raise ValueError("runtime observation is missing")
    local_guard.validate_local_profile(observation)
    imports = observation.get("source_imports")
    if not isinstance(imports, dict) or set(imports) != set(INSTALLED_SOURCE_ROLES):
        raise ValueError("runtime installed-source roles differ")
    flags = observation.get("runtime_flags")
    if not isinstance(flags, dict) or not flags:
        raise ValueError("runtime flags are missing")
    return {
        "python": observation["python"], "torch": observation["torch"],
        "transformers": observation["transformers"],
        "gptqmodel": observation["gptqmodel"], "cuda": observation["cuda"],
        "packages": dict(observation["packages"]),
        "device_count": observation["device_count"],
        "device_name": observation["device_name"],
        "uuid": local_guard.canonical_uuid(observation["uuid"]),
        "capability": list(observation["capability"]),
        "driver": observation["driver"],
        "torch_total_memory_bytes": observation["torch_total_memory_bytes"],
        "nvml_total_memory_mib": observation["nvml_total_memory_mib"],
        "slurm_context": observation["slurm_context"],
        "native_marlin_required": observation["native_marlin_required"],
        "runtime_flags": dict(flags),
        "source_imports": {rel: imports[rel]["sha256"]
                           for rel in INSTALLED_SOURCE_ROLES},
    }


def runtime_identity_digest(observation):
    return canonical_digest(runtime_identity(observation))


def validate_qualification_profile(path):
    """Actual frozen local-worker profile; root exporter maps it explicitly."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {
            "profile", "accepted_runtime", "ready_for_fit"}:
        raise ValueError("qualification profile fields differ")
    if doc["ready_for_fit"] is not False or \
            not isinstance(doc["accepted_runtime"], dict):
        raise ValueError("qualification profile readiness/flags differ")
    identity = runtime_identity(doc["profile"])
    if identity["runtime_flags"] != doc["accepted_runtime"]:
        raise ValueError("qualification profile flags differ from observation")
    return identity, canonical_digest(identity)


def validate_acceptance(doc):
    if not isinstance(doc, dict) or set(doc) != ACCEPTANCE_KEYS:
        raise ValueError("local acceptance fields differ")
    if doc["schema"] != ACCEPTANCE_SCHEMA or doc["version"] != 2:
        raise ValueError("local acceptance schema/version differs")
    if doc["status"] != "PASS_FULL_LOCAL_ZERO_ACCEPTED":
        raise ValueError("local acceptance is not a completed full-zero pass")
    if not isinstance(doc["qualification_id"], str) or \
            not doc["qualification_id"] or "PENDING" in doc["qualification_id"]:
        raise ValueError("local acceptance qualification ID is missing")
    for key in ACCEPTANCE_JOINS:
        if key.endswith("_digest"):
            continue
        if not _hex(doc[key]):
            raise ValueError(f"local acceptance hash invalid: {key}")
    if doc["parent_filemap_digest"] != PARENT_MAP_DIGEST:
        raise ValueError("local acceptance parent map digest differs")
    if doc["fit_file_sha256"] != FIT_SHA:
        raise ValueError("local acceptance FIT pin differs")
    if doc["teacher_source_sha256"] != TEACHER_SHA:
        raise ValueError("local acceptance teacher source differs")
    if doc["full_schedule_digest"] != FULL_SCHEDULE_DIGEST:
        raise ValueError("local acceptance full-schedule digest differs")
    gates = doc["gates"]
    if not isinstance(gates, dict) or set(gates) != set(GATES) or \
            any(v is not True for v in gates.values()):
        raise ValueError("local acceptance does not have every required gate")
    if doc["counts"] != COUNTS or doc["native"] != NATIVE or \
            doc["backwards"] != 0 or doc["ready_for_fit"] is not False:
        raise ValueError("local acceptance counts/native/readiness differ")
    return True


def validate_bundle(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError("local readiness bundle is missing")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != BUNDLE_KEYS or \
            doc["schema"] != BUNDLE_SCHEMA or doc["version"] != 2 or \
            doc["status"] != "READY":
        raise ValueError("local readiness bundle schema/status differs")
    records = doc["records"]
    if not isinstance(records, dict) or set(records) != set(ROLES):
        raise ValueError("local readiness record roles differ")
    seen_paths = set()
    aliases = set()
    for role in ROLES:
        rec = records[role]
        if not isinstance(rec, dict) or set(rec) != RECORD_KEYS or \
                rec["role"] != role or not isinstance(rec["path"], str):
            raise ValueError(f"local readiness record differs: {role}")
        p = Path(rec["path"])
        if not p.is_file() or p.is_symlink() or not _hex(rec["sha256"]) or \
                _sha(p) != rec["sha256"]:
            raise ValueError(f"local readiness file/hash differs: {role}")
        resolved = str(p.resolve())
        if resolved in seen_paths:
            if resolved in aliases:
                raise ValueError("local readiness alias is duplicated")
            aliases.add(resolved)
        seen_paths.add(resolved)
    acceptance = json.loads(
        Path(records["acceptance"]["path"]).read_text(encoding="utf-8"))
    validate_acceptance(acceptance)
    for key, role in ACCEPTANCE_JOINS.items():
        if key == "parent_filemap_digest":
            continue
        if acceptance[key] != records[role]["sha256"]:
            raise ValueError(f"acceptance identity does not join record: {key}")
    return doc


def validate_bridge(doc, qualification_manifest, fit_manifest):
    if not isinstance(doc, dict) or set(doc) != {
            "schema", "version", "shared_roles", "entries",
            "installed_source_hashes"}:
        raise ValueError("local source bridge fields differ")
    if doc["schema"] != BRIDGE_SCHEMA or doc["version"] != 1 or \
            doc["shared_roles"] != list(SHARED_SOURCE_ROLES):
        raise ValueError("local source bridge schema/roles differ")
    entries = doc["entries"]
    if not isinstance(entries, dict) or set(entries) != set(SHARED_SOURCE_ROLES):
        raise ValueError("local source bridge entries differ")
    qfiles, ffiles = qualification_manifest["files"], fit_manifest["files"]
    for role in SHARED_SOURCE_ROLES:
        entry = entries[role]
        if not isinstance(entry, dict) or set(entry) != {
                "qualification_sha256", "fit_sha256"}:
            raise ValueError(f"local source bridge entry fields differ: {role}")
        q, f = entry["qualification_sha256"], entry["fit_sha256"]
        if not _hex(q) or not _hex(f) or q != f:
            raise ValueError(f"local shared source role is not byte-identical: {role}")
        if qfiles.get(role, {}).get("sha256") != q or \
                ffiles.get(role, {}).get("sha256") != f:
            raise ValueError(f"local bridge does not join both manifests: {role}")
    installed = doc["installed_source_hashes"]
    import local_guard
    if installed != local_guard.SOURCE_PINS:
        raise ValueError("local installed-source pins differ from local guard")
    return doc


def validate_parent_filemap(value, parent_dir, expected_digest=PARENT_MAP_DIGEST):
    if not isinstance(value, dict) or len(value) != 8:
        raise ValueError("parent filemap must contain eight basenames")
    for name, entry in value.items():
        if not isinstance(name, str) or "/" in name or "\\" in name or \
                not isinstance(entry, dict) or set(entry) != {"bytes", "sha256"}:
            raise ValueError("parent filemap value schema differs")
        p = (Path(parent_dir) / name).resolve()
        if not p.is_file() or p.is_symlink() or \
                not p.is_relative_to(Path(parent_dir).resolve()):
            raise ValueError(f"parent file missing: {name}")
        if p.stat().st_size != entry["bytes"] or _sha(p) != entry["sha256"]:
            raise ValueError(f"parent file bytes/hash differs: {name}")
    if canonical_digest(value) != expected_digest:
        raise ValueError("parent filemap canonical digest differs")
    return value
