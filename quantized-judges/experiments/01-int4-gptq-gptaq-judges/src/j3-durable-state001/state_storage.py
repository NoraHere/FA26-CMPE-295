"""Bounded immutable snapshot publisher/readback (no journal COMMIT/recovery)."""
import hashlib
import json
import os
import shutil
import socket
import re
import stat
import uuid
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

import state_schema as schema

PROGRAMS = schema.PROGRAMS
BINDING_KEYS = {"parent_model", "model_filemap", "packed_frozen",
                "bounds_packet", "bounds_payload", "endpoint_proof",
                "schedule", "fit_targets", "code_bundle", "runtime_profile",
                "numerical_spec"}
CONTEXT_KEYS = {"schema", "version", "run_id", "trial_id", "program",
                "state_schema", "bindings", "parent_raw_hashes",
                "bound_raw_hashes"}
MANIFEST_KEYS = {"schema", "update", "run_id", "trial_id", "program",
                 "context_sha256", "state_schema_sha256", "bindings",
                 "previous_manifest_sha256", "previous_state_hash",
                 "step_done_record_sha256", "journal_prefix_sha256",
                 "state_digest", "state_file_sha256", "array_sha256",
                 "s16_packet_sha256", "s16_raw_sha256", "s16_metadata",
                 "completed_examples", "next_offset", "grad_clear_receipt",
                 "paths"}
ZERO = "0" * 64


def _canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(v):
    return hashlib.sha256(_canonical(v)).hexdigest()


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _hex(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _fsync_file(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_excl(path, data):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        raise


def _state_schema_sha(context):
    return _sha(context["state_schema"])


def _safe_dir(path, root):
    p = Path(path)
    if p.is_symlink() or not p.is_dir():
        raise ValueError(f"unsafe directory: {p}")
    if not p.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"directory escapes root: {p}")
    return p


def _safe_relative(root, rel):
    if not isinstance(rel, str) or rel.startswith(("/", "\\")) or "\\" in rel:
        raise ValueError("manifest path must be strict relative POSIX")
    parts = rel.split("/")
    if len(parts) != 3 or parts[0] != "objects" or not re.fullmatch(r"[0-9a-f]{32}", parts[1]):
        raise ValueError("manifest path is not objects/<uuid>/<file>")
    if parts[2] not in ("state.safetensors", "stored-scales.safetensors"):
        raise ValueError("manifest payload filename differs")
    p = Path(root) / rel
    for part in (Path(root) / "objects", Path(root) / "objects" / parts[1], p):
        if part.is_symlink():
            raise ValueError("manifest payload symlink component")
    if not p.is_file():
        raise ValueError("manifest payload missing")
    if not p.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("manifest payload escapes root")
    if not p.resolve().is_relative_to((Path(root) / "objects").resolve()):
        raise ValueError("manifest payload outside objects")
    return p


def _write_observation(obj, error, **extra):
    try:
        obs = {"schema": "j3-state-storage-failure-v1", "error_type": type(error).__name__,
               "error": str(error), **extra}
        _write_excl(Path(obj) / "failure-observation.json", _canonical(obs))
        _fsync_dir(obj)
    except BaseException:
        pass


def _validate_context(context):
    if not isinstance(context, dict) or set(context) != CONTEXT_KEYS:
        raise ValueError("context fields differ")
    if (context["schema"] != "j3-state-storage-context-v1"
            or type(context["version"]) is not int or context["version"] != 1):
        raise ValueError("context schema/version differs")
    if not isinstance(context["run_id"], str) or not context["run_id"]:
        raise ValueError("context run_id")
    if not isinstance(context["trial_id"], str) or not context["trial_id"]:
        raise ValueError("context trial_id")
    if context["program"] not in PROGRAMS:
        raise ValueError("context program not closed")
    if not isinstance(context["state_schema"], dict) or not context["state_schema"]:
        raise ValueError("context state_schema")
    names = set()
    for key, shape in context["state_schema"].items():
        if (not isinstance(key, str) or "::" not in key
                or key.split("::", 1)[0] not in ("a", "m", "v")
                or not key.split("::", 1)[1] or "::" in key.split("::", 1)[1]
                or not isinstance(shape, (list, tuple)) or len(shape) != 2
                or any(type(v) is not int or v <= 0 for v in shape)):
            raise ValueError("context state schema invalid")
        names.add(key)
    for name in {k.split("::", 1)[1] for k in names}:
        if any(f"{g}::{name}" not in names for g in "amv"):
            raise ValueError("context state schema incomplete group")
    if not isinstance(context["bindings"], dict) or set(context["bindings"]) != BINDING_KEYS:
        raise ValueError("context bindings differ")
    for key, value in context["bindings"].items():
        if not _hex(value):
            raise ValueError(f"context binding SHA invalid: {key}")
    if (not isinstance(context["parent_raw_hashes"], dict)
            or set(context["parent_raw_hashes"]) != names
            or any(not _hex(v) for v in context["parent_raw_hashes"].values())):
        raise ValueError("context parent_raw_hashes invalid")
    if not isinstance(context["bound_raw_hashes"], dict) or set(context["bound_raw_hashes"]) != names:
        raise ValueError("context bound_raw_hashes names differ")
    for key, value in context["bound_raw_hashes"].items():
        if (not isinstance(value, dict) or set(value) != {"L16", "U16", "alo", "ahi", "a0"}
                or any(not _hex(v) for v in value.values())):
            raise ValueError(f"context bound_raw_hashes invalid: {key}")
    return names


def initialize_store(trial_root, context, allowed_output_root):
    _validate_context(context)
    root = Path(trial_root)
    allowed = Path(allowed_output_root).resolve()
    if root.exists() or root.is_symlink():
        raise FileExistsError("trial root already exists")
    if not root.is_absolute() or not root.parent.resolve().is_relative_to(allowed):
        raise ValueError("trial root outside allowed root")
    if not allowed.is_dir() or allowed.is_symlink():
        raise ValueError("allowed output root invalid")
    root.mkdir(mode=0o700, parents=False)
    (root / "objects").mkdir(mode=0o700)
    (root / "published").mkdir(mode=0o700)
    _write_excl(root / "context.json", _canonical(context))
    _fsync_dir(root)
    return {"context_sha256": _sha_file(root / "context.json")}


def _claim(trial_root, init):
    path = Path(trial_root) / "claim.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("exclusive claim.json missing")
    claim = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(claim, dict):
        raise ValueError("claim must be an object")
    if (claim.get("run_id") != init["run_id"] or claim.get("trial_id") != init["trial_id"]
            or claim.get("program") != init["program"]
            or not _hex(claim.get("token")) or claim.get("token") != init["claim"]):
        raise ValueError("claim does not match init")
    if (type(claim.get("pid")) is not int or claim.get("pid") != os.getpid()
            or not isinstance(claim.get("host"), str) or claim.get("host") != socket.gethostname()):
        raise ValueError("claim is not the actual current writer")
    return claim


def _parent_bounds(parent, bounds, context):
    names = _validate_context(context)
    suffixes = {n.split("::", 1)[1] for n in names}
    if not isinstance(parent, dict) or set(parent) != suffixes:
        raise ValueError("parent names differ")
    if not isinstance(bounds, dict) or set(bounds) != suffixes:
        raise ValueError("bounds names differ")
    for key in names:
        name = key.split("::", 1)[1]
        p = parent[name]
        if not isinstance(p, np.ndarray) or p.dtype != np.dtype("<f2"):
            raise ValueError(f"parent must be F16: {name}")
        if tuple(p.shape) != tuple(context["state_schema"][key]):
            raise ValueError(f"parent shape differs: {name}")
        if not np.all(np.isfinite(p)) or np.any(p <= 0):
            raise ValueError(f"parent positive finite: {name}")
        if hashlib.sha256(p.tobytes()).hexdigest() != context["parent_raw_hashes"][key]:
            raise ValueError(f"parent raw hash differs: {name}")
        b = bounds[name]
        if not isinstance(b, dict) or set(b) != {"L16", "U16", "alo", "ahi", "a0"}:
            raise ValueError(f"bounds fields: {name}")
        for k, dt in (("L16", "<f2"), ("U16", "<f2"), ("alo", "<f4"), ("ahi", "<f4"), ("a0", "<f4")):
            if not isinstance(b[k], np.ndarray) or b[k].dtype != np.dtype(dt) or b[k].shape != p.shape:
                raise ValueError(f"bounds dtype/shape: {name}:{k}")
            if hashlib.sha256(b[k].tobytes()).hexdigest() != context["bound_raw_hashes"][key][k]:
                raise ValueError(f"bounds raw hash: {name}:{k}")
        if not np.all(np.isfinite(b["L16"])) or not np.all(np.isfinite(b["U16"])):
            raise ValueError(f"bounds finite: {name}")
        if not np.all(np.isfinite(b["alo"])) or not np.all(np.isfinite(b["ahi"])):
            raise ValueError(f"bounds alo/ahi finite: {name}")
        if (np.any(b["L16"] <= 0) or np.any(b["U16"] <= 0)
                or np.any(b["a0"].view(np.uint32) != 0)
                or np.any(b["alo"] > b["ahi"])):
            raise ValueError(f"bounds positive/zero: {name}")
        if np.any(b["L16"] > p) or np.any(p > b["U16"]):
            raise ValueError(f"parent outside bounds: {name}")
        if not np.all(20.0 * b["L16"].astype(np.float64) >= 19.0 * p.astype(np.float64)) or not np.all(
                20.0 * b["U16"].astype(np.float64) <= 21.0 * p.astype(np.float64)):
            raise ValueError(f"exact bounds failed: {name}")
    return names


def _packet(path, parent, context, update, trial_root=None, incoming_only=False):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("S16 packet must be non-symlink regular file")
    if path.stat().st_nlink != 1:
        raise ValueError("S16 packet must be a newly owned single-link file")
    if incoming_only and trial_root is not None:
        incoming = Path(trial_root) / "incoming"
        if incoming.is_symlink() or not incoming.is_dir():
            raise ValueError("owned incoming directory invalid")
        if path.resolve().parent != incoming.resolve():
            raise ValueError("S16 packet is not in owned incoming directory")
    tensors = load_file(str(path))
    names = {k.split("::", 1)[1] for k in context["state_schema"]}
    if set(tensors) != names:
        raise ValueError("S16 packet keys differ")
    for name in names:
        arr = tensors[name]
        p = parent[name]
        if arr.dtype != np.float16 or arr.shape != p.shape:
            raise ValueError(f"S16 dtype/shape: {name}")
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise ValueError(f"S16 positive finite: {name}")
        if not np.all(20.0 * arr.astype(np.float64) >= 19.0 * p.astype(np.float64)) or not np.all(
                20.0 * arr.astype(np.float64) <= 21.0 * p.astype(np.float64)):
            raise ValueError(f"S16 bounds: {name}")
        if update == 0 and arr.tobytes() != p.tobytes():
            raise ValueError(f"S16 step0 differs from parent: {name}")
    return tensors


def _grad_receipt(receipt, digest, names):
    if not isinstance(receipt, dict) or set(receipt) != {"state_digest", "grads"}:
        raise ValueError("grad receipt fields")
    if receipt["state_digest"] != digest:
        raise ValueError("grad receipt state digest differs")
    grads = receipt["grads"]
    akeys = {k for k in names if k.startswith("a::")}
    if not isinstance(grads, dict) or set(grads) != akeys:
        raise ValueError("grad receipt names differ")
    if any(v is not None for v in grads.values()):
        raise ValueError("grad receipt has non-None gradients")


def _manifest_chain(trial_root, update, init):
    pub = Path(trial_root) / "published"
    if update == 0:
        return ZERO, init["initial_state_hash"], None
    prev_manifest = pub / f"{update - 1:03d}.manifest.json"
    if prev_manifest.is_symlink() or not prev_manifest.is_file():
        raise ValueError("previous published manifest missing/symlink")
    m = json.loads(prev_manifest.read_text(encoding="utf-8"))
    context_path = Path(trial_root) / "context.json"
    if (not isinstance(m, dict) or m.get("schema") != "j3-state-storage-manifest-v1"
            or type(m.get("update")) is not int or m.get("update") != update - 1
            or not _hex(m.get("state_digest"))
            or m.get("run_id") != init["run_id"]
            or m.get("trial_id") != init["trial_id"]
            or m.get("program") != init["program"]
            or m.get("context_sha256") != _sha_file(context_path)
            or m.get("bindings") is None):
        raise ValueError("previous published manifest invalid")
    return _sha_file(prev_manifest), m["state_digest"], m


def publish_snapshot(trial_root, update, arrays, s16_packet_path, records, init,
                     parent16, bounds, grad_clear_receipt, allowed_output_root,
                     hooks=None):
    if type(update) is not int or not 0 <= update <= 256:
        raise ValueError("update must be plain int 0..256")
    root = Path(trial_root)
    allowed = Path(allowed_output_root).resolve()
    if root.is_symlink() or not root.is_dir() or not root.resolve().is_relative_to(allowed):
        raise ValueError("trial root invalid")
    _safe_dir(root / "objects", root)
    _safe_dir(root / "published", root)
    context_path = root / "context.json"
    if not context_path.is_file() or context_path.is_symlink():
        raise ValueError("context missing/symlink")
    context_sha_before = _sha_file(context_path)
    context = json.loads(context_path.read_text(encoding="utf-8"))
    _validate_context(context)
    names = _parent_bounds(parent16, bounds, context)
    _claim(root, init)
    if (init["run_id"] != context["run_id"] or init["trial_id"] != context["trial_id"]
            or init["program"] != context["program"]
            or init["schedule_sha256"] != context["bindings"]["schedule"]):
        raise ValueError("init source context differs")
    expected = {k: tuple(v) for k, v in context["state_schema"].items()}
    state = schema.validate_state(arrays, expected_schema=expected,
                                  initial=(update == 0))
    if update == 0:
        if not records or records[-1]["kind"] != "INIT" or any(r["kind"] != "INIT" for r in records):
            raise ValueError("update0 requires INIT-only records")
        if schema.replay(records, init)["phase"] != "IDLE":
            raise ValueError("update0 phase")
        if state["state_digest"] != init["initial_state_hash"]:
            raise ValueError("update0 initial state hash differs")
    else:
        st = schema.replay(records, init)
        if (st["phase"] != "STEP_DONE" or st["update"] != update
                or st["committed"] != update - 1 or st["actual_bw_starts"] != 8 * update
                or st["actual_bw_done"] != 8 * update
                or st["regularizer_starts"] != update
                or st["regularizer_done"] != update
                or st["step_starts"] != update or st["step_done"] != update):
            raise ValueError("replay state/counters differ")
    prev_sha, prev_state, prev_manifest = _manifest_chain(root, update, init)
    if update > 0:
        begin = next((r for r in records if r["kind"] == "BEGIN"
                      and r.get("update") == update), None)
        if begin is None or begin["prev_state_hash"] != prev_state:
            raise ValueError("BEGIN prev_state_hash does not match published state")
        commits = [r for r in records if r["kind"] == "COMMIT"
                   and r.get("update") == update - 1]
        if commits:
            c = commits[-1]
            if c["manifest_sha256"] != prev_sha or c["state_digest"] != prev_state:
                raise ValueError("previous COMMIT does not match published manifest")
    step_done = None
    for rec in records:
        if rec["kind"] == "STEP_DONE" and rec.get("update") == update:
            step_done = rec
    packet_sha = _sha_file(s16_packet_path)
    if update == 0:
        if step_done is not None:
            raise ValueError("update0 cannot have STEP_DONE")
    else:
        if step_done is None or step_done["state_hash"] != state["state_digest"]:
            raise ValueError("STEP_DONE state hash differs")
        if step_done["s16_packet_sha256"] != packet_sha:
            raise ValueError("STEP_DONE packet SHA differs")
    if update > 0:
        for key in names:
            if key.startswith("a::"):
                name = key.split("::", 1)[1]
                a = arrays[key]
                if np.any(a < bounds[name]["alo"]) or np.any(a > bounds[name]["ahi"]):
                    raise ValueError(f"state a outside frozen bounds: {name}")
    _grad_receipt(grad_clear_receipt, state["state_digest"], names)
    packet_tensors = _packet(s16_packet_path, parent16, context, update, root,
                             incoming_only=True)
    obj_id = uuid.uuid4().hex
    obj = root / "objects" / obj_id
    obj.mkdir(mode=0o700)
    _fsync_dir(root / "objects")
    try:
        state_path = obj / "state.safetensors"
        save_file({k: np.ascontiguousarray(v, dtype=np.float32)
                   for k, v in arrays.items()}, str(state_path))
        _fsync_file(state_path)
        packet_path = obj / "stored-scales.safetensors"
        before = _sha_file(s16_packet_path)
        with Path(s16_packet_path).open("rb") as src, packet_path.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
            dst.flush(); os.fsync(dst.fileno())
        if _sha_file(s16_packet_path) != before or _sha_file(packet_path) != packet_sha:
            raise ValueError("S16 copy/hash differs")
        if os.stat(packet_path).st_ino == os.stat(s16_packet_path).st_ino:
            raise ValueError("S16 copy aliases source inode")
        read_state = load_file(str(state_path))
        if schema.validate_state(read_state, expected_schema=expected,
                                 initial=(update == 0))["state_digest"] != state["state_digest"]:
            raise ValueError("state readback digest differs")
        if schema.validate_state(read_state, expected_schema=expected)["arrays"] != state["arrays"]:
            raise ValueError("state readback raw differs")
        rechecked = schema.validate_state(arrays, expected_schema=expected,
                                          initial=(update == 0))
        if rechecked["state_digest"] != state["state_digest"]:
            raise ValueError("in-memory arrays changed during publication")
        if _sha_file(context_path) != context_sha_before:
            raise ValueError("context changed during publication")
        _claim(root, init)
        step_sha = _sha(step_done) if step_done is not None else ZERO
        manifest = {
            "schema": "j3-state-storage-manifest-v1", "update": update,
            "run_id": init["run_id"], "trial_id": init["trial_id"],
            "program": init["program"], "context_sha256": context_sha_before,
            "state_schema_sha256": _state_schema_sha(context),
            "bindings": context["bindings"], "previous_manifest_sha256": prev_sha,
            "previous_state_hash": prev_state,
            "step_done_record_sha256": step_sha,
            "journal_prefix_sha256": _sha(records),
            "state_digest": state["state_digest"],
            "state_file_sha256": _sha_file(state_path),
            "array_sha256": {k: v["sha256"] for k, v in state["arrays"].items()},
            "s16_packet_sha256": packet_sha,
            "s16_raw_sha256": {n: hashlib.sha256(packet_tensors[n].tobytes()).hexdigest()
                               for n in packet_tensors},
            "s16_metadata": {n: {"dtype": "<f2", "shape": list(packet_tensors[n].shape)}
                             for n in packet_tensors},
            "completed_examples": 8 * update, "next_offset": 8 * update,
            "grad_clear_receipt": grad_clear_receipt,
            "paths": {"state": f"objects/{obj_id}/state.safetensors",
                      "stored_scales": f"objects/{obj_id}/stored-scales.safetensors"},
        }
        manifest_path = obj / "manifest.json"
        _write_excl(manifest_path, _canonical(manifest))
        _fsync_file(manifest_path)
        _fsync_dir(obj); _fsync_dir(root / "objects")
        if hooks:
            hooks("after_payload_fsync")
        final = root / "published" / f"{update:03d}.manifest.json"
        if final.is_symlink() or final.exists():
            raise FileExistsError("published marker exists")
        if hooks:
            hooks("before_link")
        try:
            os.link(manifest_path, final, follow_symlinks=False)
            link_error = None
        except BaseException as exc:
            link_error = exc
        private_stat = manifest_path.stat()
        observed = False
        try:
            final_stat = final.lstat()
            observed = (not stat.S_ISLNK(final_stat.st_mode)
                        and final_stat.st_dev == private_stat.st_dev
                        and final_stat.st_ino == private_stat.st_ino
                        and final_stat.st_nlink == 2)
        except OSError:
            observed = False
        if hooks:
            hooks("after_link", observed=observed, error=repr(link_error) if link_error else None)
        if link_error is not None or not observed:
            _write_observation(obj, link_error or RuntimeError("link not observed"),
                               update=update, final_exists=final.exists())
            raise RuntimeError(f"publication ambiguous/failed: {link_error!r}")
        if _sha_file(final) != _sha_file(manifest_path):
            _write_observation(obj, RuntimeError("published hash differs"), update=update)
            raise RuntimeError("published hash differs")
        _fsync_dir(root / "published")
        return {"status": "PUBLISHED_ONLY", "update": update,
                "manifest_sha256": _sha_file(final),
                "ready_for_fit": False, "commit_pending": True}
    except BaseException as exc:
        if obj.is_dir() and not (obj / "failure-observation.json").exists():
            _write_observation(obj, exc, update=update)
        raise


def read_snapshot(trial_root, update, parent16, bounds):
    if type(update) is not int or not 0 <= update <= 256:
        raise ValueError("update must be plain int 0..256")
    root = Path(trial_root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("trial root invalid")
    _safe_dir(root / "objects", root)
    _safe_dir(root / "published", root)
    context_path = root / "context.json"
    if context_path.is_symlink() or not context_path.is_file():
        raise ValueError("context missing/symlink")
    context = json.loads(context_path.read_text(encoding="utf-8"))
    _validate_context(context)
    names = _parent_bounds(parent16, bounds, context)
    final = root / "published" / f"{update:03d}.manifest.json"
    if final.is_symlink() or not final.is_file():
        raise ValueError("published marker missing/symlink")
    manifest = json.loads(final.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_KEYS:
        raise ValueError("manifest fields differ")
    if (manifest["schema"] != "j3-state-storage-manifest-v1"
            or type(manifest["update"]) is not int or manifest["update"] != update):
        raise ValueError("manifest schema/update differs")
    if (manifest["run_id"] != context["run_id"] or manifest["trial_id"] != context["trial_id"]
            or manifest["program"] != context["program"]):
        raise ValueError("manifest source identity differs")
    for field in ("context_sha256", "state_schema_sha256", "previous_manifest_sha256",
                  "previous_state_hash", "step_done_record_sha256",
                  "journal_prefix_sha256", "state_digest", "state_file_sha256",
                  "s16_packet_sha256"):
        if not _hex(manifest[field]):
            raise ValueError(f"manifest {field} is not 64 hex")
    if manifest["context_sha256"] != _sha_file(context_path):
        raise ValueError("manifest context SHA differs")
    if manifest["state_schema_sha256"] != _state_schema_sha(context):
        raise ValueError("manifest state schema SHA differs")
    if not isinstance(manifest["bindings"], dict) or manifest["bindings"] != context["bindings"]:
        raise ValueError("manifest bindings differ")
    if type(manifest["completed_examples"]) is not int or type(manifest["next_offset"]) is not int:
        raise ValueError("manifest counters must be plain int")
    if manifest["completed_examples"] != 8 * update or manifest["next_offset"] != 8 * update:
        raise ValueError("manifest counters differ")
    if not _hex(manifest["journal_prefix_sha256"]) or not _hex(manifest["state_digest"]):
        raise ValueError("manifest journal/state SHA invalid")
    if update == 0:
        if manifest["previous_manifest_sha256"] != ZERO or manifest["step_done_record_sha256"] != ZERO:
            raise ValueError("initial sentinels differ")
        if manifest["previous_state_hash"] != manifest["state_digest"]:
            raise ValueError("initial previous state differs")
    else:
        prev = root / "published" / f"{update - 1:03d}.manifest.json"
        if prev.is_symlink() or not prev.is_file() or _sha_file(prev) != manifest["previous_manifest_sha256"]:
            raise ValueError("previous manifest chain differs")
        prev_manifest = json.loads(prev.read_text(encoding="utf-8"))
        if (prev_manifest.get("schema") != "j3-state-storage-manifest-v1"
                or prev_manifest.get("update") != update - 1
                or prev_manifest.get("state_digest") != manifest["previous_state_hash"]):
            raise ValueError("previous state hash differs")
        if not _hex(manifest["step_done_record_sha256"]) or manifest["step_done_record_sha256"] == ZERO:
            raise ValueError("step done record SHA invalid")
    if not isinstance(manifest["paths"], dict) or set(manifest["paths"]) != {"state", "stored_scales"}:
        raise ValueError("manifest paths fields differ")
    state_path = _safe_relative(root, manifest["paths"]["state"])
    packet_path = _safe_relative(root, manifest["paths"]["stored_scales"])
    if state_path.parent != packet_path.parent:
        raise ValueError("manifest payloads are not one object")
    if _sha_file(state_path) != manifest["state_file_sha256"]:
        raise ValueError("state file SHA differs")
    if _sha_file(packet_path) != manifest["s16_packet_sha256"]:
        raise ValueError("S16 file SHA differs")
    arrays = load_file(str(state_path))
    expected = {k: tuple(v) for k, v in context["state_schema"].items()}
    st = schema.validate_state(arrays, expected_schema=expected, initial=(update == 0))
    if st["state_digest"] != manifest["state_digest"]:
        raise ValueError("state digest differs")
    if {k: v["sha256"] for k, v in st["arrays"].items()} != manifest["array_sha256"]:
        raise ValueError("array hashes differ")
    if update > 0:
        for key in names:
            if key.startswith("a::"):
                name = key.split("::", 1)[1]
                if np.any(arrays[key] < bounds[name]["alo"]) or np.any(arrays[key] > bounds[name]["ahi"]):
                    raise ValueError(f"state a outside frozen bounds: {name}")
    _grad_receipt(manifest["grad_clear_receipt"], st["state_digest"], names)
    tensors = load_file(str(packet_path))
    if set(tensors) != {k.split("::", 1)[1] for k in context["state_schema"]}:
        raise ValueError("S16 packet keys differ")
    if {n: hashlib.sha256(v.tobytes()).hexdigest() for n, v in tensors.items()} != manifest["s16_raw_sha256"]:
        raise ValueError("S16 raw hashes differ")
    if not isinstance(manifest["s16_metadata"], dict) or set(manifest["s16_metadata"]) != set(tensors):
        raise ValueError("S16 metadata names differ")
    for n, meta in manifest["s16_metadata"].items():
        if (not isinstance(meta, dict) or set(meta) != {"dtype", "shape"}
                or meta["dtype"] != "<f2" or list(tensors[n].shape) != meta["shape"]):
            raise ValueError(f"S16 metadata differs: {n}")
    _packet(packet_path, parent16, context, update, root)
    return {"status": "PUBLISHED_ONLY", "update": update,
            "state_digest": st["state_digest"], "arrays": arrays,
            "s16": tensors, "ready_for_fit": False, "commit_pending": True}
