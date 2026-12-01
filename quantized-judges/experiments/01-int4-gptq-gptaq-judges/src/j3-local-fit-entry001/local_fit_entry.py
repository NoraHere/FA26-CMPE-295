"""One-attempt LOCAL fit entry (Astra044/045); no trainer or optimizer code."""
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import sys
import time
from pathlib import Path

import local_guard
import local_readiness

SLOTS = ("C_ADAM_0001", "C_ADAM_0003", "C_ADAM_0010",
         "A_COHERENCE_025", "A_COHERENCE_050", "A_COHERENCE_075")
UPDATES, EXAMPLES = 256, 2048
REGISTRY_SCHEMA = "j3-local-fit-registry-v2"
LAUNCH_SCHEMA = "j3-local-fit-launch-v2"
MANIFEST_SCHEMA = "j3-local-fit-manifest-v2"
SOURCE_SCHEMA = "j3-local-fit-source-manifest-v2"
QUAL_SOURCE_SCHEMA = "j3-local-qualification-source-manifest-v2"
RUNTIME_SCHEMA = "j3-local-runtime-expectation-v2"
SOURCE_ROLES = {
    "local_production_provider": "j3-local-fit-entry001/local_production_provider.py",
    "local_fit_entry": "j3-local-fit-entry001/local_fit_entry.py",
    "local_readiness": "j3-local-fit-entry001/local_readiness.py",
    "local_surrogate_037": "j3-local-surrogate001/local_surrogate_037.py",
    "quant_linear_037": "j3-local-surrogate001/quant_linear_037.py",
    "local_guard": "j3-local-surrogate001/local_guard.py",
    "causal_score": "j3-causal-core001/causal_score.py",
    "scale_core": "j3-scale-core001/scale_core.py",
    "journal_controller": "j3-durable-state001/journal_controller.py",
    "state_schema": "j3-durable-state001/state_schema.py",
    "state_storage": "j3-durable-state001/state_storage.py",
    "trainer_engine": "j3-trainer-production002/trainer_engine.py",
    "byte_export": "j3-byte-export001/byte_export.py",
}
QUAL_ROLES = {
    "local_surrogate_037": "j3-local-surrogate001/local_surrogate_037.py",
    "quant_linear_037": "j3-local-surrogate001/quant_linear_037.py",
    "local_guard": "j3-local-surrogate001/local_guard.py",
    "causal_score": "j3-causal-core001/causal_score.py",
    "scale_core": "j3-scale-core001/scale_core.py",
    "local_qualification_guard": "j3-local-qualification001/local_qualification_guard.py",
    "m3_worker_local": "j3-local-qualification001/m3_worker_local.py",
    "m3_summary": "j3-m3-qualification004/m3_summary.py",
}
MANIFEST_KEYS = {
    "schema", "version", "slot", "program", "run_identity", "allowed_root",
    "run_root", "output_path", "terminal_path", "attempt_path", "updates",
    "examples", "qualification_source_manifest",
    "qualification_source_manifest_file_sha256", "fit_source_manifest",
    "fit_source_manifest_file_sha256", "source_bridge",
    "source_bridge_file_sha256", "readiness", "readiness_file_sha256",
    "runtime_expectation", "runtime_expectation_file_sha256",
    "runtime_identity_digest", "parent_dir", "parent_model_file_sha256",
    "parent_filemap", "parent_filemap_digest", "parent_packet",
    "parent_packet_file_sha256", "bounds_packet", "bounds_packet_file_sha256",
    "bounds_payload", "bounds_payload_file_sha256", "bounds_metadata",
    "bounds_metadata_file_sha256", "source_contract",
    "source_contract_file_sha256", "fit_targets", "fit_targets_file_sha256",
    "fit_plan", "fit_plan_file_sha256", "teacher_source_sha256",
    "teacher_provenance", "teacher_provenance_file_sha256",
    "full_schedule_digest", "schedule_document",
    "schedule_document_file_sha256", "storage_evidence",
    "storage_file_sha256", "amendment_sha256", "registry_identity",
    "restart_count", "resume",
}
AUTH_SCHEMA = "j3-local-root-slot-authorization-v1"
REGISTRY_KEYS = {"schema", "version", "run_identity", "slots", "manifests"}
LAUNCH_KEYS = {"schema", "version", "registry_file_sha256", "selected_slot",
               "readiness_file_sha256", "runtime_expectation_file_sha256",
               "fit_source_manifest_file_sha256",
               "qualification_acceptance_file_sha256",
               "root_authorization_path", "root_authorization_file_sha256"}
RUNTIME_KEYS = {"schema", "version", "expected", "accepted_runtime_flags",
                "accepted_runtime_identity_digest",
                "qualification_profile_file_sha256"}


def _hex(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve(path):
    return Path(path).resolve()


def _contained(path, root):
    p, r = _resolve(path), _resolve(root)
    return p == r or p.is_relative_to(r)


def _no_overlap(values):
    vals = [str(_resolve(p)) for p in values]
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            if a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep):
                raise ValueError("local registry paths overlap")


def validate_source_manifest(path, source_root, roles, schema):
    doc = _load(path)
    if not isinstance(doc, dict) or set(doc) != {"schema", "version", "source_root", "files"}:
        raise ValueError("local source manifest fields differ")
    if doc["schema"] != schema or doc["version"] != 2:
        raise ValueError("local source manifest schema/version differs")
    root = _resolve(source_root)
    if _resolve(doc["source_root"]) != root or not root.is_dir():
        raise ValueError("local source manifest root differs")
    files = doc["files"]
    if not isinstance(files, dict) or set(files) != set(roles):
        raise ValueError("local source manifest roles differ")
    for role, rel in roles.items():
        e = files[role]
        if not isinstance(e, dict) or set(e) != {"path", "sha256"}:
            raise ValueError(f"local source entry differs: {role}")
        p = (root / e["path"]).resolve()
        if e["path"] != rel or not p.is_file() or not p.is_relative_to(root) \
                or not _hex(e["sha256"]) or _sha(p) != e["sha256"]:
            raise ValueError(f"local source bytes differ: {role}")
    return doc


def validate_runtime_expectation(path):
    doc = _load(path)
    if not isinstance(doc, dict) or set(doc) != RUNTIME_KEYS or \
            doc["schema"] != RUNTIME_SCHEMA or doc["version"] != 2:
        raise ValueError("local runtime expectation schema differs")
    expected = doc["expected"]
    for key in ("python", "torch", "transformers", "gptqmodel", "cuda",
                "device_name", "uuid", "driver"):
        if not isinstance(expected.get(key), str) or "PENDING" in expected[key]:
            raise ValueError(f"local runtime expectation pending: {key}")
    if expected.get("capability") != local_guard.CAPABILITY or \
            expected.get("source_pins") != local_guard.SOURCE_PINS or \
            expected.get("packages") != local_guard.PACKAGES:
        raise ValueError("local runtime expectation context differs")
    if not isinstance(expected.get("total_memory_mib"), int) or \
            expected["total_memory_mib"] <= 0 or \
            not isinstance(doc["accepted_runtime_flags"], dict) or \
            not _hex(doc["accepted_runtime_identity_digest"]):
        raise ValueError("local runtime expectation values differ")
    return doc


def validate_manifest(m):
    if not isinstance(m, dict) or set(m) != MANIFEST_KEYS or \
            m["schema"] != MANIFEST_SCHEMA or m["version"] != 2:
        raise ValueError("local fit manifest schema/fields differ")
    if m["slot"] not in SLOTS or m["program"] != m["slot"] or \
            m["updates"] != UPDATES or m["examples"] != EXAMPLES or \
            m["restart_count"] != 0 or m["resume"] is not False:
        raise ValueError("local fit fixed slot/updates/restart differs")
    if not isinstance(m["run_identity"], str) or \
            m["registry_identity"] != m["run_identity"]:
        raise ValueError("local fit registry identity differs")
    for key in ("qualification_source_manifest_file_sha256",
                "fit_source_manifest_file_sha256", "source_bridge_file_sha256",
                "readiness_file_sha256", "runtime_expectation_file_sha256",
                "runtime_identity_digest", "parent_model_file_sha256",
                "parent_filemap_digest", "parent_packet_file_sha256",
                "bounds_packet_file_sha256", "bounds_payload_file_sha256",
                "bounds_metadata_file_sha256", "source_contract_file_sha256",
                "fit_targets_file_sha256", "fit_plan_file_sha256",
                "teacher_source_sha256", "teacher_provenance_file_sha256",
                "full_schedule_digest", "schedule_document_file_sha256",
                "storage_file_sha256", "amendment_sha256"):
        if not _hex(m[key]):
            raise ValueError(f"local fit manifest hash invalid: {key}")
    for key in ("qualification_source_manifest", "fit_source_manifest",
                "source_bridge", "readiness", "runtime_expectation",
                "parent_dir", "parent_packet", "bounds_packet", "bounds_payload",
                "bounds_metadata", "source_contract", "fit_targets", "fit_plan",
                "teacher_provenance", "schedule_document", "storage_evidence",
                "allowed_root", "run_root", "output_path", "terminal_path",
                "attempt_path"):
        if not isinstance(m[key], str) or not m[key]:
            raise ValueError(f"local fit path missing: {key}")
    for path_key, sha_key in (
            ("qualification_source_manifest", "qualification_source_manifest_file_sha256"),
            ("fit_source_manifest", "fit_source_manifest_file_sha256"),
            ("source_bridge", "source_bridge_file_sha256"),
            ("readiness", "readiness_file_sha256"),
            ("runtime_expectation", "runtime_expectation_file_sha256"),
            ("parent_packet", "parent_packet_file_sha256"),
            ("bounds_packet", "bounds_packet_file_sha256"),
            ("bounds_payload", "bounds_payload_file_sha256"),
            ("bounds_metadata", "bounds_metadata_file_sha256"),
            ("source_contract", "source_contract_file_sha256"),
            ("fit_targets", "fit_targets_file_sha256"),
            ("fit_plan", "fit_plan_file_sha256"),
            ("teacher_provenance", "teacher_provenance_file_sha256"),
            ("schedule_document", "schedule_document_file_sha256"),
            ("storage_evidence", "storage_file_sha256")):
        if not Path(m[path_key]).is_file() or _sha(m[path_key]) != m[sha_key]:
            raise ValueError(f"local fit input differs: {path_key}")
    local_readiness.validate_parent_filemap(m["parent_filemap"], m["parent_dir"],
                                            m["parent_filemap_digest"])
    if m["fit_targets_file_sha256"] != local_readiness.FIT_SHA or \
            m["teacher_source_sha256"] != local_readiness.TEACHER_SHA or \
            m["full_schedule_digest"] != local_readiness.FULL_SCHEDULE_DIGEST or \
            m["source_contract_file_sha256"] != local_readiness.SOURCE_CONTRACT_FILE_SHA or \
            m["bounds_metadata_file_sha256"] != local_readiness.BOUNDS_METADATA_FILE_SHA or \
            m["amendment_sha256"] != "8bd7318077bd424362c3f8848dbc127664bd618c02c166e03e75c598415cc15a":
        raise ValueError("local fit hardpinned provenance differs")
    for key in ("run_root", "output_path", "terminal_path", "attempt_path"):
        if not _contained(m[key], m["allowed_root"]):
            raise ValueError(f"local fit path escapes allowed root: {key}")
    _no_overlap([m["run_root"], m["output_path"], m["terminal_path"], m["attempt_path"]])
    return m


def validate_authorization(path, slot, registry_file_sha256, prior_docs):
    doc = _load(path)
    keys = {"schema", "version", "selected_slot", "registry_file_sha256",
            "prior_records", "classification", "ready_for_fit"}
    if not isinstance(doc, dict) or set(doc) != keys or \
            doc["schema"] != AUTH_SCHEMA or doc["version"] != 1 or \
            doc["selected_slot"] != slot or \
            doc["registry_file_sha256"] != registry_file_sha256 or \
            doc["ready_for_fit"] is not False:
        raise ValueError("root slot authorization fields differ")
    expected = list(SLOTS[:SLOTS.index(slot)])
    records = doc["prior_records"]
    if not isinstance(records, dict) or set(records) != set(expected):
        raise ValueError("root authorization prior-record set differs")
    if not expected:
        if records or doc["classification"] != "ROOT_VERIFIED_EMPTY_PRIOR":
            raise ValueError("slot1 authorization must declare an empty prior set")
        return doc
    for prior in expected:
        rec = records[prior]
        rkeys = {"terminal_path", "terminal_file_sha256", "proof_path",
                 "proof_file_sha256", "root_verification_path",
                 "root_verification_file_sha256", "classification"}
        if not isinstance(rec, dict) or set(rec) != rkeys:
            raise ValueError(f"prior authorization record fields differ: {prior}")
        for path_key, sha_key in (
                ("terminal_path", "terminal_file_sha256"),
                ("proof_path", "proof_file_sha256"),
                ("root_verification_path", "root_verification_file_sha256")):
            if not isinstance(rec[path_key], str) or not Path(rec[path_key]).is_file() \
                    or not _hex(rec[sha_key]) or _sha(rec[path_key]) != rec[sha_key]:
                raise ValueError(f"prior authorization evidence differs: {prior}:{path_key}")
        m, manifest_file, _ = prior_docs[prior]
        t = _load(rec["terminal_path"])
        if t.get("status") not in ("SUCCESS", "FAILED"):
            raise ValueError("preceding terminal status differs")
        if t.get("status") == "FAILED":
            if rec["classification"] != "ROOT_CONTINUATION_AFTER_CLASSIFICATION" or \
                    doc["classification"] != "ROOT_CONTINUATION_AFTER_CLASSIFICATION":
                raise ValueError("failed/unclosed prior lacks root continuation")
            continue
        if rec["classification"] != "ROOT_VERIFIED_PRIOR" or \
                doc["classification"] != "ROOT_VERIFIED_PRIOR":
            raise ValueError("prior success classification differs")
        if t.get("manifest_file_sha256") != _sha(manifest_file) or \
                t.get("actual_counts") != {"updates": 256, "rows_done": 2048,
                                            "examples": 2048}:
            raise ValueError("preceding terminal actual proof/counts differ")
        if t.get("final_proof_file_sha256") != rec["proof_file_sha256"]:
            raise ValueError("prior proof file does not join terminal")
        if t.get("final_proof_path") != rec["proof_path"]:
            raise ValueError("prior proof path does not join terminal")
        for key in ("work_manifest_file_sha256", "state_manifest_file_sha256",
                    "packet_file_sha256", "export_file_sha256",
                    "claim_file_sha256", "journal_file_sha256"):
            if not _hex(t.get(key)):
                raise ValueError(f"preceding terminal proof join missing: {key}")
    return doc


def validate_registry(registry_path, registry_file_sha256, launch, source_root):
    if _sha(registry_path) != registry_file_sha256:
        raise ValueError("external registry FILE SHA differs")
    reg = _load(registry_path)
    if not isinstance(reg, dict) or set(reg) != REGISTRY_KEYS or \
            reg["schema"] != REGISTRY_SCHEMA or reg["version"] != 2 or \
            reg["slots"] != list(SLOTS):
        raise ValueError("local registry schema/fields differ")
    if not isinstance(reg["manifests"], dict) or set(reg["manifests"]) != set(SLOTS):
        raise ValueError("local registry manifests differ")
    docs = {}
    roots, outputs, terminals, attempts = [], [], [], []
    for slot in SLOTS:
        rec = reg["manifests"][slot]
        if not isinstance(rec, dict) or set(rec) != {"path", "sha256"} or \
                not Path(rec["path"]).is_file() or _sha(rec["path"]) != rec["sha256"]:
            raise ValueError(f"local registry manifest differs: {slot}")
        m = validate_manifest(_load(rec["path"]))
        if m["slot"] != slot or m["run_identity"] != reg["run_identity"]:
            raise ValueError(f"local registry slot/identity differs: {slot}")
        local_readiness.validate_bundle(m["readiness"])
        q = validate_source_manifest(m["qualification_source_manifest"], source_root,
                                     QUAL_ROLES, QUAL_SOURCE_SCHEMA)
        f = validate_source_manifest(m["fit_source_manifest"], source_root,
                                     SOURCE_ROLES, SOURCE_SCHEMA)
        bridge = local_readiness.validate_bridge(
            _load(m["source_bridge"]), q, f)
        runtime = validate_runtime_expectation(m["runtime_expectation"])
        if runtime["accepted_runtime_identity_digest"] != m["runtime_identity_digest"]:
            raise ValueError("runtime identity digest does not join manifest")
        acceptance = _load(_load(m["readiness"])["records"]["acceptance"]["path"])
        if acceptance["qualification_source_manifest_file_sha256"] != \
                m["qualification_source_manifest_file_sha256"] or \
                acceptance["qualification_profile_file_sha256"] != \
                runtime["qualification_profile_file_sha256"]:
            raise ValueError("qualification acceptance lineage does not join")
        if acceptance["fit_file_sha256"] != m["fit_targets_file_sha256"] or \
                acceptance["parent_filemap_digest"] != m["parent_filemap_digest"]:
            raise ValueError("qualification acceptance data lineage differs")
        docs[slot] = (m, Path(rec["path"]), bridge)
        roots.append(m["run_root"]); outputs.append(m["output_path"])
        terminals.append(m["terminal_path"]); attempts.append(m["attempt_path"])
    _no_overlap(roots + outputs + terminals + attempts)
    chosen = launch["selected_slot"]
    for slot in SLOTS:
        m = docs[slot][0]
        readiness = _load(m["readiness"])
        acceptance = _load(readiness["records"]["acceptance"]["path"])
        qprofile = readiness["records"]["qualification_profile"]
        if acceptance["qualification_profile_file_sha256"] != qprofile["sha256"]:
            raise ValueError("qualification profile record/hash differs")
        identity, identity_digest = local_readiness.validate_qualification_profile(
            qprofile["path"])
        runtime = validate_runtime_expectation(m["runtime_expectation"])
        if identity_digest != runtime["accepted_runtime_identity_digest"] or \
                identity["runtime_flags"] != runtime["accepted_runtime_flags"] or \
                identity_digest != m["runtime_identity_digest"]:
            raise ValueError("accepted runtime identity does not join pinned profile")
        bridge = _load(m["source_bridge"])
        if bridge["installed_source_hashes"] != identity["source_imports"] or \
                bridge["installed_source_hashes"] != local_guard.SOURCE_PINS:
            raise ValueError("source bridge installed hashes do not join runtime")
    chosen = launch["selected_slot"]
    m = docs[chosen][0]
    if launch["readiness_file_sha256"] != m["readiness_file_sha256"] or \
            launch["runtime_expectation_file_sha256"] != m["runtime_expectation_file_sha256"] or \
            launch["fit_source_manifest_file_sha256"] != m["fit_source_manifest_file_sha256"] or \
            launch["qualification_acceptance_file_sha256"] != \
            _sha(_load(m["readiness"])["records"]["acceptance"]["path"]):
        raise ValueError("local launch does not bind selected manifest")
    return reg, docs, chosen


def validate_launch(launch, registry_file_sha256):
    if not isinstance(launch, dict) or set(launch) != LAUNCH_KEYS or \
            launch["schema"] != LAUNCH_SCHEMA or launch["version"] != 2:
        raise ValueError("local launch schema/fields differ")
    if launch["registry_file_sha256"] != registry_file_sha256 or \
            launch["selected_slot"] not in SLOTS:
        raise ValueError("local launch external anchor/slot differs")
    for key in LAUNCH_KEYS - {"schema", "version", "selected_slot",
                              "root_authorization_path"}:
        if not _hex(launch[key]):
            raise ValueError(f"local launch hash invalid: {key}")
    if not isinstance(launch["root_authorization_path"], str) or \
            not Path(launch["root_authorization_path"]).is_file() or \
            _sha(launch["root_authorization_path"]) != \
            launch["root_authorization_file_sha256"]:
        raise ValueError("local launch root authorization differs")
    return launch


def observe_local(expected):
    import torch
    import transformers.models.qwen2.modeling_qwen2 as qwen
    import transformers.modeling_layers as layers
    import transformers.modeling_utils as utils
    import torch.utils.checkpoint as checkpoint
    import pynvml
    imports = {}
    for rel, module in (("transformers/models/qwen2/modeling_qwen2.py", qwen),
                        ("transformers/modeling_layers.py", layers),
                        ("transformers/modeling_utils.py", utils),
                        ("torch/utils/checkpoint.py", checkpoint)):
        p = Path(module.__file__).resolve()
        imports[rel] = {"path": str(p), "sha256": _sha(p)}
    prop = torch.cuda.get_device_properties(0)
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        driver = pynvml.nvmlSystemGetDriverVersion()
        uuid = pynvml.nvmlDeviceGetUUID(handle)
    finally:
        pynvml.nvmlShutdown()
    if isinstance(driver, bytes): driver = driver.decode()
    if isinstance(uuid, bytes): uuid = uuid.decode()
    flags = {
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cuda_autocast_enabled": torch.is_autocast_enabled("cuda"),
        "cpu_autocast_enabled": torch.is_autocast_enabled("cpu"),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
        "allow_bf16_reduced_precision_reduction": getattr(
            torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None),
        "allow_fp16_reduced_precision_reduction": getattr(
            torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", None),
    }
    return {
        "kind": local_guard.PROFILE_KIND, "slurm_context": False,
        "native_marlin_required": False, "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": importlib.metadata.version("transformers"),
        "gptqmodel": importlib.metadata.version("gptqmodel"),
        "cuda": str(torch.version.cuda), "device_count": torch.cuda.device_count(),
        "device_name": prop.name, "capability": [prop.major, prop.minor],
        "torch_total_memory_bytes": int(prop.total_memory),
        "nvml_total_memory_mib": int(mem.total // (1 << 20)),
        "uuid": str(uuid), "driver": str(driver),
        "packages": dict(local_guard.PACKAGES), "source_imports": imports,
        "runtime_flags": flags,
    }


def check_capacity(m):
    import torch
    storage = _load(m["storage_evidence"])
    req, req_cuda = storage.get("peak_required_bytes"), storage.get("cuda_peak_required_bytes")
    if not isinstance(req, int) or req <= 0 or not isinstance(req_cuda, int) or req_cuda <= 0:
        raise ValueError("local storage evidence lacks peak requirements")
    free_disk = shutil.disk_usage(m["allowed_root"]).free
    free_cuda = torch.cuda.mem_get_info(0)[0]
    if free_disk < req or free_cuda < req_cuda:
        raise ValueError("local capacity is insufficient")
    return {"disk_free": free_disk, "cuda_free": free_cuda}


def _marker_write(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, json.dumps(payload, sort_keys=True).encode()); os.fsync(fd)
    finally:
        os.close(fd)


def _terminal_write(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, json.dumps(payload, sort_keys=True).encode()); os.fsync(fd)
    finally:
        os.close(fd)


def _canonical_sha(value):
    return local_readiness.canonical_digest(value)


def _write_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True).encode()
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def _file_or_none(path):
    p = Path(path)
    return _sha(p) if p.is_file() else None


def _success_terminal(m, registry_sha, final, result):
    if result.get("updates") != UPDATES or result.get("rows_done") != EXAMPLES:
        raise ValueError("terminal actual counts differ from 256/2048")
    proof, work = final.get("proof"), final.get("observed_work")
    if not isinstance(proof, dict) or not isinstance(work, dict) or \
            proof.get("final_state_digest") != result.get("last_state_hash"):
        raise ValueError("finalize proof/work join differs")
    run = Path(m["run_root"])
    state_manifest = run / "published" / "256.manifest.json"
    if not state_manifest.is_file():
        raise ValueError("final state manifest is missing")
    state = _load(state_manifest)
    packet = (run / state["paths"]["stored_scales"]).resolve()
    if not packet.is_file() or not packet.is_relative_to(run.resolve()) or \
            proof.get("final_s16_packet_sha256") != state.get("s16_packet_sha256") or \
            _sha(packet) != state.get("s16_packet_sha256"):
        raise ValueError("final packet/state/proof join differs")
    export = Path(final["output"])
    if not export.is_file():
        raise ValueError("final export is missing")
    files = {"claim": run / "claim.json", "init": run / "init.json",
             "journal": run / "journal.frames", "context": run / "context.json"}
    for label, p in files.items():
        if not p.is_file():
            raise ValueError(f"terminal artifact missing: {label}")
    final_dir = run / "final"
    proof_path = final_dir / "proof.json"
    work_path = final_dir / "work-manifest.json"
    _write_once(proof_path, proof)
    _write_once(work_path, work)
    return {
        "status": "SUCCESS", "slot": m["slot"],
        "registry_file_sha256": registry_sha,
        "manifest_file_sha256": _sha(m["_manifest_path"]),
        "qualification_source_manifest_file_sha256": m["qualification_source_manifest_file_sha256"],
        "fit_source_manifest_file_sha256": m["fit_source_manifest_file_sha256"],
        "readiness_file_sha256": m["readiness_file_sha256"],
        "runtime_expectation_file_sha256": m["runtime_expectation_file_sha256"],
        "runtime_identity_digest": m["runtime_identity_digest"],
        "attempt_file_sha256": _sha(m["attempt_path"]),
        "claim_file_sha256": _sha(files["claim"]),
        "init_file_sha256": _sha(files["init"]),
        "journal_file_sha256": _sha(files["journal"]),
        "context_file_sha256": _sha(files["context"]),
        "state_manifest_file_sha256": _sha(state_manifest),
        "final_proof_path": str(proof_path),
        "final_proof_file_sha256": _sha(proof_path),
        "final_proof_digest": _canonical_sha(proof),
        "work_manifest_path": str(work_path),
        "work_manifest_file_sha256": _sha(work_path),
        "work_receipts_digest": work.get("receipts_sha256"),
        "packet_file_sha256": _sha(packet),
        "export_file_sha256": _sha(export),
        "actual_counts": {"updates": result["updates"],
                          "rows_done": result["rows_done"],
                          "examples": EXAMPLES},
        "ready_for_fit": False,
    }


def _failure_terminal(m, registry_sha, exc, result):
    run = Path(m["run_root"])
    partial = {}
    if isinstance(result, dict):
        partial = {"updates_done": result.get("updates"),
                   "rows_done": result.get("rows_done"),
                   "full256": result.get("full256")}
    return {
        "status": "FAILED", "slot": m["slot"],
        "registry_file_sha256": registry_sha,
        "manifest_file_sha256": _sha(m["_manifest_path"]),
        "qualification_source_manifest_file_sha256": m["qualification_source_manifest_file_sha256"],
        "fit_source_manifest_file_sha256": m["fit_source_manifest_file_sha256"],
        "readiness_file_sha256": m["readiness_file_sha256"],
        "attempt_file_sha256": _sha(m["attempt_path"]),
        "claim_file_sha256": _file_or_none(run / "claim.json"),
        "journal_file_sha256": _file_or_none(run / "journal.frames"),
        "partial": partial,
        "uncertainty": "UNKNOWN_PARTIAL_STATE" if partial else "NO_TRAINING_RESULT",
        "error": repr(exc), "ready_for_fit": False,
    }


def _verify_prior(m, registry_sha):
    term = Path(m["terminal_path"])
    if not term.is_file():
        return
    doc = _load(term)
    if doc.get("status") != "SUCCESS":
        raise ValueError("prior slot failed; root classification is required")
    required = ("manifest_file_sha256", "attempt_file_sha256",
                "claim_file_sha256", "journal_file_sha256",
                "state_manifest_file_sha256", "packet_file_sha256",
                "export_file_sha256", "final_proof_digest")
    if any(not _hex(doc.get(k)) for k in required):
        raise ValueError("prior SUCCESS terminal lacks actual proof joins")
    if doc["manifest_file_sha256"] != _sha(m["_manifest_path"]) or \
            doc["attempt_file_sha256"] != _sha(m["attempt_path"]):
        raise ValueError("prior terminal does not join manifest/attempt")
    run = Path(m["run_root"])
    for label, key in (("claim", "claim_file_sha256"),
                       ("journal", "journal_file_sha256")):
        p = run / ("claim.json" if label == "claim" else "journal.frames")
        if not p.is_file() or _sha(p) != doc[key]:
            raise ValueError(f"prior terminal {label} proof differs")
    if doc["actual_counts"] != {"updates": 256, "rows_done": 2048, "examples": 2048}:
        raise ValueError("prior terminal actual counts differ")
    raise ValueError("prior SUCCESS proof exists; no new attempt")


def _revalidate(m, expected, identity_digest, source_root):
    local_readiness.validate_bundle(m["readiness"])
    validate_source_manifest(m["qualification_source_manifest"], source_root,
                             QUAL_ROLES, QUAL_SOURCE_SCHEMA)
    q = _load(m["qualification_source_manifest"])
    f = validate_source_manifest(m["fit_source_manifest"], source_root,
                                 SOURCE_ROLES, SOURCE_SCHEMA)
    local_readiness.validate_bridge(_load(m["source_bridge"]), q, f)
    if _sha(m["readiness"]) != m["readiness_file_sha256"] or \
            _sha(m["fit_source_manifest"]) != m["fit_source_manifest_file_sha256"] or \
            _sha(m["runtime_expectation"]) != m["runtime_expectation_file_sha256"]:
        raise ValueError("source/readiness changed at boundary")
    fresh = observe_local(expected)
    if local_readiness.runtime_identity_digest(fresh) != identity_digest:
        raise ValueError("runtime identity changed at boundary")
    if not Path(m["attempt_path"]).is_file():
        raise ValueError("attempt marker missing at boundary")


def _import_local(source_root, fit_manifest):
    root = _resolve(source_root); text = str(root)
    if text not in sys.path:
        sys.path.insert(0, text)
    for name in ("local_production_provider", "trainer_engine", "local_readiness",
                 "local_guard", "local_surrogate_037", "quant_linear_037",
                 "causal_score", "scale_core", "journal_controller",
                 "state_schema", "state_storage", "byte_export"):
        mod = sys.modules.get(name)
        if mod is not None:
            f = getattr(mod, "__file__", None)
            if f is None or not _resolve(f).is_relative_to(root):
                del sys.modules[name]
    import local_production_provider as provider
    import trainer_engine
    for mod, role in ((provider, "local_production_provider"),
                      (trainer_engine, "trainer_engine")):
        p = Path(mod.__file__).resolve()
        if not p.is_relative_to(root) or \
                _sha(p) != fit_manifest["files"][role]["sha256"]:
            raise ValueError(f"local import is not bound: {role}")
    return provider, trainer_engine


def run_slot(manifest_path, registry_path, launch_path, registry_file_sha256,
             source_root):
    launch = validate_launch(_load(launch_path), registry_file_sha256)
    reg, docs, chosen = validate_registry(registry_path, registry_file_sha256,
                                          launch, source_root)
    m, manifest_file, bridge = docs[chosen]
    if _resolve(manifest_path) != _resolve(manifest_file):
        raise ValueError("selected manifest differs from CLI")
    auth = validate_authorization(launch["root_authorization_path"], chosen,
                                  registry_file_sha256, docs)
    readiness = local_readiness.validate_bundle(m["readiness"])
    acceptance = _load(readiness["records"]["acceptance"]["path"])
    runtime = validate_runtime_expectation(m["runtime_expectation"])
    expected = runtime["expected"]
    for key in ("run_root", "output_path", "terminal_path", "attempt_path"):
        if Path(m[key]).exists():
            raise ValueError(f"local fit path already exists: {key}")
    fresh = observe_local(expected)
    local_guard.validate_local_profile(fresh, expected)
    identity = local_readiness.runtime_identity(fresh)
    identity_digest = local_readiness.runtime_identity_digest(fresh)
    if identity["runtime_flags"] != runtime["accepted_runtime_flags"] or \
            identity_digest != runtime["accepted_runtime_identity_digest"] or \
            identity_digest != m["runtime_identity_digest"]:
        raise ValueError("fresh runtime identity differs from accepted identity")
    if acceptance["qualification_profile_file_sha256"] != \
            runtime["qualification_profile_file_sha256"]:
        raise ValueError("qualification profile lineage differs")
    check_capacity(m)
    marker = {
        "schema": "j3-local-launch-attempt-v2", "version": 2,
        "slot": m["slot"], "run_identity": m["run_identity"],
        "registry_file_sha256": registry_file_sha256,
        "manifest_file_sha256": _sha(manifest_file),
        "fit_source_manifest_file_sha256": m["fit_source_manifest_file_sha256"],
        "readiness_file_sha256": m["readiness_file_sha256"],
        "runtime_expectation_file_sha256": m["runtime_expectation_file_sha256"],
        "runtime_identity_digest": identity_digest,
        "pid": os.getpid(), "host": socket.gethostname(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "state": "PRE_LOAD",
    }
    _marker_write(m["attempt_path"], marker)
    ctx = dict(m, _manifest_path=str(manifest_file))
    result = final = None
    try:
        provider_mod, trainer_mod = _import_local(source_root, _load(m["fit_source_manifest"]))
        provider = provider_mod.LocalProductionProvider(
            m["parent_dir"], m["bounds_packet"], m["bounds_payload"],
            m["fit_targets"], m["fit_plan"], m["program"], m["run_root"],
            m["run_root"], qualification={"acceptance": acceptance,
                                          "readiness": readiness},
            device="cuda:0",
            runtime_profile={"observation": fresh, "expected": expected,
                             "identity_digest": identity_digest,
                             "qualification_profile_file_sha256":
                                 runtime["qualification_profile_file_sha256"]},
            source_manifest=_load(m["fit_source_manifest"]), source_root=source_root,
            parent_filemap=m["parent_filemap"],
            amendment_sha256=m["amendment_sha256"],
            schedule_2048_sha256=m["full_schedule_digest"],
            teacher_sha256=m["teacher_source_sha256"],
            teacher_provenance_path=m["teacher_provenance"],
            source_contract_path=m["source_contract"],
            bounds_metadata_path=m["bounds_metadata"],
            parent_filemap_digest=m["parent_filemap_digest"],
            fit_file_sha256=m["fit_targets_file_sha256"])
        provider.verify_live()
        _revalidate(m, expected, identity_digest, source_root)
        trainer = trainer_mod.Trainer(provider, m["run_root"],
                                      Path(m["run_root"]).parent)
        trainer.create(m["parent_packet"])
        _revalidate(m, expected, identity_digest, source_root)
        result = trainer.run(m["program"], UPDATES)
        _revalidate(m, expected, identity_digest, source_root)
        final = trainer.finalize(m["output_path"])
        terminal = _success_terminal(ctx, registry_file_sha256, final, result)
    except BaseException as exc:
        try:
            _terminal_write(m["terminal_path"],
                            _failure_terminal(ctx, registry_file_sha256, exc, result))
        except FileExistsError:
            pass
        raise
    _terminal_write(m["terminal_path"], terminal)
    return {"slot": m["slot"], "updates": UPDATES, "examples": EXAMPLES,
            "train": result, "final": final, "terminal": terminal,
            "ready_for_fit": False}


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--registry", required=True)
    p.add_argument("--registry-file-sha256", required=True)
    p.add_argument("--launch", required=True)
    p.add_argument("--source-root", required=True)
    a = p.parse_args(argv)
    print(json.dumps(run_slot(a.manifest, a.registry, a.launch,
                              a.registry_file_sha256, a.source_root),
                     sort_keys=True))


if __name__ == "__main__":
    main()
