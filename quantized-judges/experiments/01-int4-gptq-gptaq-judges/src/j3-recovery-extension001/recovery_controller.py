"""Narrow successor-segment writer for J3 recovery extension.

This is the storage/controller seam, not the full trainer. It preserves the
sealed predecessor bytes, creates one non-overwriting successor epoch, and
appends only V2 ordinary events after an authenticated RESUME.
"""
import hashlib
import json
import os
import shutil
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

import continuation
import state_schema as schema
import state_storage as storage

CLAIM_SCHEMA = "j3-recovery-claim-v2"


def _canonical(v):
    return continuation._canonical(v)


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_once(path, data):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        raise


def _fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _claim(segment_root):
    path = Path(segment_root) / "claim.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("successor claim missing/symlink")
    claim = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(claim, dict) or claim.get("schema") != CLAIM_SCHEMA
            or claim.get("pid") != os.getpid() or claim.get("host") != socket.gethostname()):
        raise ValueError("successor claim is not the live writer")
    return claim


class Successor:
    def __init__(self, root):
        self.root = Path(root)
        self.resume = json.loads((self.root / "resume.json").read_text(encoding="utf-8"))
        self.claim = _claim(self.root)
        self.segment_path = self.root / "segment.v2.frames"

    @classmethod
    def create(cls, root, old_segment_path, init, resume, context=None):
        root = Path(root)
        old_path = Path(old_segment_path)
        old_before = old_path.read_bytes()
        old_sha = hashlib.sha256(old_before).hexdigest()
        expected = old_path.parent / "recovery" / resume["segment_id"]
        if root.resolve() != expected.resolve():
            raise ValueError("successor root is not the one shared predecessor anchor")
        if root.exists() or root.is_symlink():
            raise FileExistsError("successor root exists")
        if resume["predecessor_sha256"] != old_sha or resume["predecessor_length"] != len(old_before):
            raise ValueError("resume does not bind sealed predecessor bytes")
        if resume["new_pid"] != os.getpid() or resume["new_host"] != socket.gethostname():
            raise ValueError("resume claim is not the live process")
        anchor = old_path.parent / f".successor-{old_sha}.json"
        if anchor.exists() or anchor.is_symlink():
            raise FileExistsError("a successor anchor already exists for this predecessor")
        anchor_payload = {"schema": "j3-successor-anchor-v1",
                          "predecessor_sha256": old_sha,
                          "segment_id": resume["segment_id"],
                          "claim": resume["new_claim"],
                          "root": str(root.resolve())}
        _write_once(anchor, _canonical(anchor_payload))
        _fsync_dir(anchor.parent)
        root.mkdir(parents=True)
        claim = {"schema": CLAIM_SCHEMA, "version": 1,
                 "run_id": resume["run_id"], "trial_id": resume["trial_id"],
                 "program": resume["program"], "token": resume["new_claim"],
                 "pid": os.getpid(), "host": socket.gethostname(),
                 "segment_id": resume["segment_id"],
                 "predecessor_sha256": old_sha,
                 "predecessor_path": str(Path(old_segment_path).resolve()),
                 "init_sha256": hashlib.sha256(_canonical(init)).hexdigest(),
                 "context_sha256": resume["context_sha256"],
                 "created_utc": datetime.now(timezone.utc).isoformat()}
        _write_once(root / "claim.json", _canonical(claim))
        _write_once(root / "init.json", _canonical(init))
        if context is not None:
            if hashlib.sha256(_canonical(context)).hexdigest() != resume["context_sha256"]:
                raise ValueError("context does not match RESUME binding")
            _write_once(root / "context.json", _canonical(context))
        _write_once(root / "resume.json", _canonical(resume))
        _write_once(root / "segment.v2.frames", continuation._frame(resume))
        (root / "objects").mkdir()
        (root / "published").mkdir()
        _fsync_dir(root)
        if hashlib.sha256(Path(old_segment_path).read_bytes()).hexdigest() != old_sha:
            raise ValueError("predecessor changed during successor creation")
        return cls(root)

    def append(self, kind, payload):
        live = _claim(self.root)
        if (live["token"] != self.resume["new_claim"] or live["pid"] != os.getpid()
                or live["host"] != socket.gethostname()):
            raise ValueError("successor claim is stale/not live")
        old = Path(live["predecessor_path"])
        if _sha_file(old) != live["predecessor_sha256"]:
            raise ValueError("sealed predecessor changed before append")
        init = self.init()
        if hashlib.sha256(_canonical(init)).hexdigest() != live["init_sha256"]:
            raise ValueError("successor init changed")
        segment = continuation.read_segment(self.segment_path, init)
        records = segment["records"]
        if records[0] != self.resume:
            raise ValueError("successor RESUME differs")
        rec, _ = continuation.append_v2(records, init, self.resume, kind, payload)
        frame = continuation._frame(rec)
        fd = os.open(str(self.segment_path), os.O_WRONLY | os.O_APPEND)
        try:
            offset = 0
            while offset < len(frame):
                n = os.write(fd, frame[offset:])
                if n <= 0:
                    raise ValueError("successor append made no progress")
                offset += n
            os.fsync(fd)
        finally:
            os.close(fd)
        if hashlib.sha256(self.segment_path.read_bytes()).hexdigest() != hashlib.sha256(segment["bytes"] + frame).hexdigest():
            raise ValueError("successor append readback differs")
        if _sha_file(old) != live["predecessor_sha256"]:
            raise ValueError("sealed predecessor changed during append")
        return rec

    def init(self):
        # The caller supplies init via a bound file in production; this seam
        # deliberately fails rather than inventing one.
        path = self.root / "init.json"
        if not path.is_file():
            raise ValueError("init binding missing for successor append")
        return json.loads(path.read_text(encoding="utf-8"))


V2_MANIFEST_KEYS = {
    "schema", "provenance", "update", "claim", "segment_id", "resume_sha256",
    "predecessor_sha256", "context_sha256", "source_bundle_sha256",
    "previous_commit", "previous_manifest_sha256", "previous_state_hash",
    "state_digest", "state_file_sha256", "array_sha256", "s16_packet_sha256",
    "s16_raw_sha256", "s16_metadata", "step_done_record_sha256",
    "journal_prefix_sha256", "completed_examples", "next_offset",
    "grad_clear_receipt", "paths",
}


def _actual_records(root):
    init = json.loads((root / "init.json").read_text(encoding="utf-8"))
    resume = json.loads((root / "resume.json").read_text(encoding="utf-8"))
    segment = continuation.read_segment(root / "segment.v2.frames", init)
    if segment["torn_tail_length"]:
        raise ValueError("successor segment has a torn tail")
    return init, resume, segment["records"], segment


def publish_snapshot(root, update, arrays, s16_packet_path, context, parent16,
                     bounds, grad_clear_receipt, previous_manifest_path=None):
    """Publish V2 from the actual successor journal; no caller record list."""
    root = Path(root)
    live = _claim(root)
    init, resume, records, segment = _actual_records(root)
    if live["token"] != resume["new_claim"] or live["pid"] != os.getpid() or live["host"] != socket.gethostname():
        raise ValueError("v2 publisher claim is stale/not live")
    if hashlib.sha256(_canonical(context)).hexdigest() != resume["context_sha256"]:
        raise ValueError("v2 context differs from RESUME")
    storage._validate_context(context)
    names = storage._parent_bounds(parent16, bounds, context)
    state = continuation.replay_v2(records, init, resume)
    if state["phase"] != "STEP_DONE" or state["update"] != update:
        raise ValueError("v2 publish requires matching STEP_DONE")
    step = next(r for r in records if r.get("kind") == "STEP_DONE" and r.get("update") == update)
    st = schema.validate_state(arrays, expected_schema={k: tuple(v) for k, v in context["state_schema"].items()})
    if st["state_digest"] != step["state_hash"]:
        raise ValueError("v2 state digest differs from STEP_DONE")
    if _sha_file(s16_packet_path) != step["s16_packet_sha256"]:
        raise ValueError("v2 packet file SHA differs from STEP_DONE")
    for key in names:
        if key.startswith("a::"):
            name = key.split("::", 1)[1]
            if np.any(arrays[key] < bounds[name]["alo"]) or np.any(arrays[key] > bounds[name]["ahi"]):
                raise ValueError(f"v2 state a outside frozen bounds: {name}")
    storage._grad_receipt(grad_clear_receipt, st["state_digest"], names)
    packet = storage._packet(s16_packet_path, parent16, context, update)
    first = resume["previous_commit"] + 1
    if update == first:
        prev = Path(previous_manifest_path) if previous_manifest_path else None
        if prev is None or not prev.is_file() or _sha_file(prev) != resume["previous_manifest_sha256"]:
            raise ValueError("first v2 update lacks authenticated historical previous manifest")
        prev_state = resume["previous_state_hash"]
    else:
        prev = root / "published" / f"{update - 1:03d}.manifest.json"
        if prev.is_symlink() or not prev.is_file():
            raise ValueError("previous v2 manifest missing")
        prev_obj = json.loads(prev.read_text(encoding="utf-8"))
        if prev_obj.get("schema") != "j3-recovery-manifest-v2" or prev_obj.get("update") != update - 1:
            raise ValueError("previous v2 manifest schema/update differs")
        prev_state = prev_obj["state_digest"]
    obj_id = uuid.uuid4().hex
    obj = root / "objects" / obj_id
    obj.mkdir(parents=True)
    state_path = obj / "state.safetensors"
    save_file({k: np.ascontiguousarray(v, dtype="<f4") for k, v in arrays.items()}, str(state_path))
    packet_path = obj / "stored-scales.safetensors"
    with Path(s16_packet_path).open("rb") as src, packet_path.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
        dst.flush(); os.fsync(dst.fileno())
    for p in (state_path, packet_path):
        fd = os.open(str(p), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    if _sha_file(s16_packet_path) != _sha_file(packet_path):
        raise ValueError("v2 S16 copy/hash differs")
    prefix = records[:records.index(step) + 1]
    manifest = {
        "schema": "j3-recovery-manifest-v2", "provenance": "recovered_v2",
        "update": update, "claim": resume["new_claim"], "segment_id": resume["segment_id"],
        "resume_sha256": continuation._sha(resume),
        "predecessor_sha256": resume["predecessor_sha256"],
        "context_sha256": hashlib.sha256(_canonical(context)).hexdigest(),
        "source_bundle_sha256": resume["source_bundle_sha256"],
        "previous_commit": update - 1,
        "previous_manifest_sha256": _sha_file(prev),
        "previous_state_hash": prev_state,
        "state_digest": st["state_digest"],
        "state_file_sha256": _sha_file(state_path),
        "array_sha256": {k: v["sha256"] for k, v in st["arrays"].items()},
        "s16_packet_sha256": _sha_file(packet_path),
        "s16_raw_sha256": {n: hashlib.sha256(v.tobytes()).hexdigest() for n, v in packet.items()},
        "s16_metadata": {n: {"dtype": "<f2", "shape": list(v.shape)} for n, v in packet.items()},
        "step_done_record_sha256": continuation._sha(step),
        "journal_prefix_sha256": continuation._sha(prefix),
        "completed_examples": 8 * update, "next_offset": 8 * update,
        "grad_clear_receipt": grad_clear_receipt,
        "paths": {"state": f"objects/{obj_id}/state.safetensors",
                  "stored_scales": f"objects/{obj_id}/stored-scales.safetensors"},
    }
    if set(manifest) != V2_MANIFEST_KEYS:
        raise AssertionError("v2 manifest keys differ")
    manifest_path = obj / "manifest.json"
    _write_once(manifest_path, _canonical(manifest))
    _fsync_dir(obj); _fsync_dir(root / "objects")
    final = root / "published" / f"{update:03d}.manifest.json"
    if final.exists() or final.is_symlink():
        raise FileExistsError("v2 published marker exists")
    os.link(manifest_path, final, follow_symlinks=False)
    _fsync_dir(root / "published")
    if _claim(root)["token"] != resume["new_claim"]:
        raise ValueError("v2 claim changed during publication")
    return {"status": "PUBLISHED_V2_ONLY", "update": update,
            "manifest_sha256": _sha_file(final), "ready_for_fit": False}


def read_snapshot(root, update, context, parent16, bounds, previous_manifest_path=None):
    root = Path(root)
    live = _claim(root)
    init, resume, records, segment = _actual_records(root)
    if live["token"] != resume["new_claim"]:
        raise ValueError("v2 reader claim differs")
    if hashlib.sha256(_canonical(context)).hexdigest() != resume["context_sha256"]:
        raise ValueError("v2 reader context differs")
    storage._validate_context(context)
    names = storage._parent_bounds(parent16, bounds, context)
    manifest = json.loads((root / "published" / f"{update:03d}.manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != V2_MANIFEST_KEYS:
        raise ValueError("v2 manifest fields differ")
    if (manifest["schema"] != "j3-recovery-manifest-v2" or manifest["provenance"] != "recovered_v2"
            or manifest["update"] != update or manifest["claim"] != resume["new_claim"]
            or manifest["segment_id"] != resume["segment_id"]
            or manifest["resume_sha256"] != continuation._sha(resume)
            or manifest["predecessor_sha256"] != resume["predecessor_sha256"]
            or manifest["context_sha256"] != hashlib.sha256(_canonical(context)).hexdigest()
            or manifest["source_bundle_sha256"] != resume["source_bundle_sha256"]):
        raise ValueError("v2 manifest provenance/identity differs")
    state_path = storage._safe_relative(root, manifest["paths"]["state"])
    packet_path = storage._safe_relative(root, manifest["paths"]["stored_scales"])
    if state_path.parent != packet_path.parent:
        raise ValueError("v2 payloads not one object")
    if _sha_file(state_path) != manifest["state_file_sha256"] or _sha_file(packet_path) != manifest["s16_packet_sha256"]:
        raise ValueError("v2 payload SHA differs")
    arrays = load_file(str(state_path))
    st = schema.validate_state(arrays, expected_schema={k: tuple(v) for k, v in context["state_schema"].items()})
    if st["state_digest"] != manifest["state_digest"] or {k: v["sha256"] for k, v in st["arrays"].items()} != manifest["array_sha256"]:
        raise ValueError("v2 state digest/arrays differ")
    for key in names:
        if key.startswith("a::"):
            name = key.split("::", 1)[1]
            if np.any(arrays[key] < bounds[name]["alo"]) or np.any(arrays[key] > bounds[name]["ahi"]):
                raise ValueError(f"v2 state a outside frozen bounds: {name}")
    packet = storage._packet(packet_path, parent16, context, update)
    if {n: hashlib.sha256(v.tobytes()).hexdigest() for n, v in packet.items()} != manifest["s16_raw_sha256"]:
        raise ValueError("v2 S16 raw hashes differ")
    if {n: {"dtype": "<f2", "shape": list(v.shape)} for n, v in packet.items()} != manifest["s16_metadata"]:
        raise ValueError("v2 S16 metadata differs")
    storage._grad_receipt(manifest["grad_clear_receipt"], st["state_digest"], names)
    step = next((r for r in records if r.get("kind") == "STEP_DONE" and r.get("update") == update), None)
    if step is None or manifest["step_done_record_sha256"] != continuation._sha(step):
        raise ValueError("v2 STEP_DONE join differs")
    if _sha_file(packet_path) != step["s16_packet_sha256"]:
        raise ValueError("v2 packet file SHA differs from STEP_DONE")
    if manifest["state_digest"] != step["state_hash"]:
        raise ValueError("v2 manifest state digest differs from STEP_DONE")
    if manifest["journal_prefix_sha256"] != continuation._sha(records[:records.index(step) + 1]):
        raise ValueError("v2 journal prefix differs")
    first = resume["previous_commit"] + 1
    if update == first:
        prev = Path(previous_manifest_path) if previous_manifest_path else None
        if prev is None or not prev.is_file() or _sha_file(prev) != resume["previous_manifest_sha256"]:
            raise ValueError("v2 historical previous manifest missing")
        if manifest["previous_state_hash"] != resume["previous_state_hash"]:
            raise ValueError("v2 first previous state differs")
    else:
        prev = root / "published" / f"{update - 1:03d}.manifest.json"
        if prev.is_symlink() or not prev.is_file() or _sha_file(prev) != manifest["previous_manifest_sha256"]:
            raise ValueError("v2 previous manifest chain differs")
        if manifest["previous_state_hash"] != json.loads(prev.read_text())["state_digest"]:
            raise ValueError("v2 previous state chain differs")
    return {"status": "PUBLISHED_V2_ONLY", "update": update,
            "state_digest": st["state_digest"], "arrays": arrays,
            "s16": packet, "ready_for_fit": False}
