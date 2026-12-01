"""Closed two-arm J2 raw->canonical export lineage adapter.

This module does not perform native acceptance or evaluation. It validates a
root-sealed raw solve packet, reconstructs raw readiness from frozen evidence,
replaces only the exact108 QKV biases from the original BF16 source via the
frozen low-level bias_export helpers, and emits a new export proof/record with
accepted_for_native and quality_accepted always false.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for candidate in (ROOT, ROOT.parent, ROOT.parent / "refs",
                  ROOT.parent / "j2-solve001", ROOT.parent / "j2-calibration001"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import bias_export_001 as b
import derived_w4_verifier_001 as dw
import judge_baseline_001 as jb
import judge_int4_001 as q
import j2_calibration
import j2_solve

SCHEMA = "j2-export-packet-v2"
ARMS = ("WIKI_REPLAY", "JUDGE_MIX")
PACKET_KEYS = {"schema", "arm", "parent_identity", "run_id", "paths", "hashes",
               "log_capture"}
LOG_KEYS = {"kind", "arm", "worker_stdout", "worker_stderr", "job_id",
            "stage_manifest", "source_bundle", "launcher",
            "captured_stdout", "captured_stderr", "both_fds_same_file"}
PATH_KEYS = {"source_dir", "raw_dir", "base_manifest", "freeze", "record",
             "quantize_return", "stdout", "stderr", "plan", "sealed_provenance",
             "prepare_proof", "proposed_config", "original_reference",
             "j2_solve", "j2_calibration", "judge_int4", "bias_export",
             "derived_w4_verifier"}
HASH_KEYS = (PATH_KEYS - {"source_dir", "raw_dir"}) | {"staged_bundle_sha256"}


def _exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label} must have exactly {sorted(keys)}")


def _hash(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be 64 lowercase hex")


def _load_json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON constant {value}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject)


def _sha(path):
    return jb.sha256_file(path)


def _ref(value, label):
    _exact(value, {"path", "sha256"}, label)
    if not isinstance(value["path"], str) or not Path(value["path"]).is_absolute():
        raise ValueError(f"{label}.path must be absolute")
    _hash(value["sha256"], f"{label}.sha256")
    if not Path(value["path"]).is_file() or _sha(value["path"]) != value["sha256"]:
        raise ValueError(f"{label} file/hash differs")
    return value


def validate_imports(packet):
    actual = {"j2_solve": _sha(j2_solve.__file__),
              "j2_calibration": _sha(j2_calibration.__file__),
              "judge_int4": _sha(q.__file__),
              "bias_export": _sha(b.__file__),
              "derived_w4_verifier": _sha(dw.__file__)}
    for key, digest in actual.items():
        if packet["hashes"][key] != digest:
            raise ValueError(f"actually imported {key} source hash differs from packet")


def validate_log_capture(packet, freeze):
    capture = packet["log_capture"]
    _exact(capture, LOG_KEYS, "log_capture")
    if capture["kind"] != "j2-log-capture-v1":
        raise ValueError("unsupported log-capture evidence")
    if capture["arm"] != packet["arm"]:
        raise ValueError("log-capture arm differs from packet")
    if capture["worker_stdout"] != "<stdout>" or capture["worker_stderr"] != "<stderr>":
        raise ValueError("worker stdout/stderr placeholders are not preserved")
    runtime = freeze.get("runtime") or {}
    slurm = runtime.get("slurm") or {}
    job = (slurm.get("SLURM_JOB_ID") or runtime.get("slurm_job_id")
           or runtime.get("SLURM_JOB_ID"))
    if not job or str(capture["job_id"]) != str(job):
        raise ValueError("log-capture job_id differs from freeze runtime slurm job")
    stage = _ref(capture["stage_manifest"], "log_capture.stage_manifest")
    bundle = _ref(capture["source_bundle"], "log_capture.source_bundle")
    launcher = _ref(capture["launcher"], "log_capture.launcher")
    out_ref = _ref(capture["captured_stdout"], "log_capture.captured_stdout")
    err_ref = _ref(capture["captured_stderr"], "log_capture.captured_stderr")
    if capture["both_fds_same_file"] is not True:
        raise ValueError("supported launcher must bind stdout/stderr to one captured file")
    if Path(out_ref["path"]).resolve() != Path(err_ref["path"]).resolve() or out_ref["sha256"] != err_ref["sha256"]:
        raise ValueError("captured stdout/stderr are not the same hash-pinned file")
    stage_json, bundle_json = _load_json(stage["path"]), _load_json(bundle["path"])
    if (stage_json.get("files", {}).get("run-j2-solve.sbatch") != launcher["sha256"]
            or stage_json.get("source_bundle_sha256") != bundle["sha256"]
            or bundle_json.get("files", {}).get("run-j2-solve.sbatch") != launcher["sha256"]):
        raise ValueError("launcher/stage/source-bundle graph differs")
    text = Path(out_ref["path"]).read_text(encoding="utf-8", errors="replace")
    if q.scan_log_text(text):
        raise ValueError("captured log contains forbidden events")
    return {"job_id": str(job), "captured_log": out_ref,
            "worker_stdout": "<stdout>", "worker_stderr": "<stderr>"}


def validate_packet(packet):
    _exact(packet, PACKET_KEYS, "packet")
    if packet["schema"] != SCHEMA:
        raise ValueError("unsupported export packet schema")
    if packet["arm"] not in ARMS or packet["parent_identity"] != "original":
        raise ValueError("packet arm/parent is not the closed original arm")
    if packet["run_id"] != "j2-solve001":
        raise ValueError("packet run_id is not the J2 solve lineage")
    _exact(packet["paths"], PATH_KEYS, "packet.paths")
    _exact(packet["hashes"], HASH_KEYS, "packet.hashes")
    for key in HASH_KEYS:
        _hash(packet["hashes"][key], f"packet.hashes.{key}")
    paths = {}
    for key, value in packet["paths"].items():
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"packet.paths.{key} must be absolute")
        paths[key] = Path(value)
    for key in ("source_dir", "raw_dir"):
        if not paths[key].is_dir():
            raise ValueError(f"packet.paths.{key} must be a directory")
    for key, path in paths.items():
        if key in ("source_dir", "raw_dir"):
            continue
        if not path.is_file():
            raise ValueError(f"packet.paths.{key} is missing")
        if _sha(path) != packet["hashes"][key]:
            raise ValueError(f"packet.paths.{key} hash differs from the packet")
    validate_imports(packet)
    return packet


def load_packet(path, expected_sha):
    _hash(expected_sha, "expected_packet_sha256")
    if _sha(path) != expected_sha:
        raise ValueError("packet file hash differs from expected")
    return validate_packet(_load_json(path))


def validate_raw_identity(packet, freeze, record):
    if freeze.get("run_id") != "j2-solve001" or freeze.get("kind") != "j2_quantize_freeze":
        raise ValueError("raw freeze is not the J2 solve freeze")
    if freeze.get("arm") != packet["arm"] or freeze.get("parent") != "original":
        raise ValueError("raw freeze arm/parent differs from packet")
    if record.get("run_id") != "j2-solve001" or record.get("kind") not in ("j2_solve_record", "j2_raw_solve"):
        raise ValueError("raw record is not the J2 raw solve record")
    if record.get("arm") != packet["arm"] or record.get("parent") != "original":
        raise ValueError("raw record arm/parent differs from packet")
    if record.get("completed") is not False or record.get("error"):
        raise ValueError("raw record is not the intentional completed-false raw status")
    if record.get("solve_ready") is not True:
        raise ValueError("raw record does not show solve_ready")
    if record.get("freeze_sha256") != packet["hashes"]["freeze"]:
        raise ValueError("raw record freeze hash differs from packet")
    if freeze.get("calibration_plan_sha256") != packet["hashes"]["plan"]:
        raise ValueError("raw freeze plan hash differs from packet")
    if freeze.get("proposed_config_sha256") != packet["hashes"]["proposed_config"]:
        raise ValueError("raw freeze config hash differs from packet")
    if freeze.get("sealed_provenance_sha256") != packet["hashes"]["sealed_provenance"]:
        raise ValueError("raw freeze sealed provenance hash differs from packet")
    if freeze.get("prepare_dataset_proof_sha256") != packet["hashes"]["prepare_proof"]:
        raise ValueError("raw freeze prepare proof hash differs from packet")
    if freeze.get("staged_bundle_sha256") != packet["hashes"]["staged_bundle_sha256"]:
        raise ValueError("raw freeze staged bundle hash differs from packet")
    if record.get("source_unchanged_after") is not True:
        raise ValueError("raw source post-solve rehash is not unchanged")
    if record.get("config_sha256_after") != packet["hashes"]["proposed_config"]:
        raise ValueError("raw config post-solve hash differs from packet")
    if record.get("stdout") != "<stdout>" or record.get("stderr") != "<stderr>":
        raise ValueError("worker stdout/stderr placeholders are not preserved")
    validate_log_capture(packet, freeze)


def raw_lineage(packet):
    freeze = _load_json(packet["paths"]["freeze"])
    record = _load_json(packet["paths"]["record"])
    returned = _load_json(packet["paths"]["quantize_return"])
    validate_raw_identity(packet, freeze, record)
    sealed = _load_json(packet["paths"]["sealed_provenance"])
    prepare = _load_json(packet["paths"]["prepare_proof"])
    proposed = _load_json(packet["paths"]["proposed_config"])
    calibration = j2_calibration.load_j2_calibration(
        packet["paths"]["plan"], packet["hashes"]["plan"], packet["arm"], sealed)
    j2_solve.validate_prepare_proof(prepare, sealed, packet["hashes"]["plan"])
    if calibration.provenance_sha256 != freeze.get("calibration_provenance_sha256"):
        raise ValueError("calibration provenance SHA differs from freeze")
    effective = freeze.get("effective_config") or {}
    scratch = (effective.get("dataclass") or {}).get("offload_to_disk_path")
    if not scratch:
        raise ValueError("freeze effective config lacks its operational scratch path")
    want_dc, want_ex = q.expected_state(proposed, scratch)
    if effective.get("dataclass") != want_dc or effective.get("export_config") != want_ex:
        raise ValueError("freeze effective config differs from proposed/scratch")
    raw_qcfg = _load_json(Path(packet["paths"]["raw_dir"]) / "quantize_config.json")
    q.check_saved_config(raw_qcfg, proposed["export_config"])
    for key in ("effective_check_before_quantize", "effective_check_after_quantize",
                "effective_check_after_save"):
        check = record.get(key)
        if (not isinstance(check, dict) or check.get("algorithm_differences") != []
                or not isinstance(check.get("operational_differences"), list)):
            raise ValueError(f"raw {key} is not a truthful algorithm/operational diff record")
    cfg_json = _load_json(Path(packet["paths"]["source_dir"]) / "config.json")
    expected_names = sorted(q.expected_quantized_names())
    flat = q.flatten_rows(returned)
    violations = q.validate_module_rows(flat, expected_names)
    if violations:
        raise ValueError("raw module rows are incomplete/duplicated/nonfinite")
    if record.get("all_252_replaced") is not True:
        raise ValueError("raw record does not show all252 replaced linears")
    if record.get("saved_embedding_matches_source") is not True:
        raise ValueError("raw saved embedding is not source-exact")
    if not record.get("saved_config_check"):
        raise ValueError("raw saved config check missing")
    if record.get("sources_unchanged") is not True or record.get("config_unchanged") is not True:
        raise ValueError("raw source/config were not unchanged")
    if record.get("inventory_status") != "PENDING_CANONICAL_EXPORT":
        raise ValueError("raw inventory is not the structured pending-export status")
    raw_dir = Path(packet["paths"]["raw_dir"])
    meta, total = q.saved_headers(raw_dir)
    audit = j2_solve.audit_raw_inventory(raw_dir, packet["paths"]["source_dir"],
                                         meta, cfg_json, q, b,
                                         q.saved_stats_fn(raw_dir, meta))
    if audit["status"] != "PENDING_CANONICAL_EXPORT":
        raise ValueError(f"raw structured bias audit failed: {audit['error']}")
    raw_files = b.file_manifest(raw_dir)
    raw_file_sha = {name: fact["sha256"] for name, fact in raw_files.items()}
    if raw_file_sha != record.get("saved_files_sha256"):
        raise ValueError("raw model file map differs from record")
    source_after = q.verify_parent(
        type("SourceArgs", (), {"parent": "original",
                                "model_dir": packet["paths"]["source_dir"]})(),
        jb.load_manifest_entry(packet["paths"]["base_manifest"])[1])
    if source_after["file_sha256"] != freeze["source"]["file_sha256"]:
        raise ValueError("original source changed after raw solve")
    embedding = q.saved_tensor_sha(raw_dir, meta, q.EMB_NAME)
    if embedding != (record.get("tie_proof") or {}).get("source_embedding_sha256"):
        raise ValueError("raw embedding differs from tie source")
    return {"freeze": freeze, "record": record, "returned": returned, "flat": flat,
            "meta": meta, "total": total, "audit": audit, "cfg_json": cfg_json,
            "raw_files": raw_files, "source_after": source_after,
            "embedding": embedding, "expected_names": expected_names}


def _new_output(path):
    out = Path(path)
    if out.exists():
        raise FileExistsError("derived export output must be fresh/exclusive")
    return out


def check_derived_files(raw_files, derived_files):
    if set(derived_files) != set(raw_files):
        raise ValueError("derived model file set differs from raw")
    return True


def export_arm(packet, out_dir):
    out = _new_output(out_dir)
    try:
        raw = raw_lineage(packet)
        shapes = b.bias_shapes(raw["cfg_json"], n_layers=raw["cfg_json"]["num_hidden_layers"])
        proof = b.derive_checkpoint(packet["paths"]["raw_dir"], packet["paths"]["source_dir"],
                                    out, shapes)
        proof_path = out.parent / f"{out.name}.tensor_proof.json"
        jb.write_new_json(proof_path, proof)
        proof_sha = _sha(proof_path)
        headers, _ = b.checkpoint_headers(out)
        derived_inventory = q.check_inventory(headers, raw["cfg_json"],
                                              q.saved_stats_fn(out, headers))
        derived_embedding = q.saved_tensor_sha(out, headers, q.EMB_NAME)
        if derived_embedding != raw["embedding"]:
            raise ValueError("derived embedding differs from raw/source")
        qcfg = _load_json(out / "quantize_config.json")
        saved_config = q.check_saved_config(qcfg, _load_json(packet["paths"]["proposed_config"])["export_config"])
        sizes = {}
        for name in raw["raw_files"]:
            path = out / name
            if not path.is_file():
                raise ValueError(f"derived file is missing: {name}")
            sizes[name] = path.stat().st_size
        derived_files = b.file_manifest(out)
        check_derived_files(raw["raw_files"], derived_files)
        if proof.get("derived_files") != derived_files:
            raise ValueError("tensor proof derived file map differs from actual derived files")
        accounting = q.byte_accounting(headers, sizes, q.logical_params_from_config(raw["cfg_json"]))
        record = {
            "run_id": "j2-export001", "kind": "j2_canonical_export",
            "exporter_sha256": _sha(__file__),
            "calibration_arm": packet["arm"], "parent_identity": "original",
            "raw_freeze_sha256": packet["hashes"]["freeze"],
            "raw_record_sha256": packet["hashes"]["record"],
            "raw_return_sha256": packet["hashes"]["quantize_return"],
            "stdout_sha256": packet["hashes"]["stdout"],
            "stderr_sha256": packet["hashes"]["stderr"],
            "plan_sha256": packet["hashes"]["plan"],
            "sealed_provenance_sha256": packet["hashes"]["sealed_provenance"],
            "prepare_proof_sha256": packet["hashes"]["prepare_proof"],
            "proposed_config_sha256": packet["hashes"]["proposed_config"],
            "source_manifest_sha256": packet["hashes"]["base_manifest"],
            "source_files_sha256": raw["source_after"]["file_sha256"],
            "code": {key: packet["hashes"][key] for key in
                     ("j2_solve", "j2_calibration", "judge_int4", "bias_export", "derived_w4_verifier")},
            "original_reference": {"path": packet["paths"]["original_reference"],
                                   "sha256": packet["hashes"]["original_reference"]},
            "tensor_proof": {"path": str(proof_path), "sha256": proof_sha},
            "derived_inventory": derived_inventory,
            "derived_saved_config": saved_config,
            "derived_embedding_sha256": derived_embedding,
            "derived_file_sha256": derived_files,
            "storage": accounting,
            "export_complete": True,
            "accepted_for_native": False,
            "quality_accepted": False,
            "native_proof_pending": True,
        }
        jb.write_new_json(out.parent / f"{out.name}.export_record.json", record)
        return record
    except BaseException as exc:
        partial = {}
        if out.is_dir():
            try:
                partial = b.file_manifest(out)
            except Exception:
                partial = {}
        receipt = {"kind": "j2_export_error", "run_id": "j2-export001",
                   "arm": packet["arm"], "parent_identity": "original",
                   "error": repr(exc),
                   "raw_freeze_sha256": packet["hashes"]["freeze"],
                   "raw_record_sha256": packet["hashes"]["record"],
                   "source_manifest_sha256": packet["hashes"]["base_manifest"],
                   "source_dir": packet["paths"]["source_dir"],
                   "raw_dir": packet["paths"]["raw_dir"],
                   "partial_derived_files": partial,
                   "accepted_for_native": False, "quality_accepted": False,
                   "native_proof_pending": True}
        jb.write_new_json(out.parent / f"{out.name}.export_error.json", receipt)
        raise


def verify_export_record(record, proof_path):
    if record.get("kind") != "j2_canonical_export" or record.get("run_id") != "j2-export001":
        raise ValueError("not a J2 canonical export record")
    if record.get("export_complete") is not True:
        raise ValueError("export record is incomplete")
    if record.get("accepted_for_native") is not False or record.get("quality_accepted") is not False:
        raise ValueError("export record must not claim native/quality acceptance")
    if record.get("native_proof_pending") is not True:
        raise ValueError("native proof must remain pending")
    proof = record.get("tensor_proof") or {}
    if proof.get("path") != str(proof_path) or proof.get("sha256") != _sha(proof_path):
        raise ValueError("tensor proof path/hash differs from record")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description="J2 canonical export lineage")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    packet = load_packet(args.packet, args.packet_sha256)
    export_arm(packet, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
