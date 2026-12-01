"""Normal single-writer journal controller over frozen schema/storage.

This is the complete normal transaction path only. Recovery, claim handoff,
retirement, and the full crash matrix remain HOLD.
"""
import hashlib
import json
import os
import shutil
import socket
import struct
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import state_schema as schema
import state_storage as storage

FRAME_CAP = 1_048_576
JOURNAL_NAME = "journal.frames"
CLAIM_NAME = "claim.json"
INIT_NAME = "init.json"
PROOF_NAME = "final_proof.json"
POISON_NAME = "journal.POISON"
CLAIM_KEYS = {
    "schema", "version", "run_id", "trial_id", "program", "token", "pid",
    "host", "job_id", "job_source", "created_utc", "context_sha256",
    "init_sha256", "state_schema_sha256", "state_schema_shape_sha256",
    "storage_source_sha256",
}


class JournalError(ValueError):
    pass


class StaleHandle(JournalError):
    pass


class JournalPoisoned(JournalError):
    pass


class JournalCommitPending(JournalError):
    def __init__(self, message, manifest_sha256=None):
        super().__init__(message)
        self.manifest_sha256 = manifest_sha256


def _sha_file(path):
    return storage._sha_file(path)


def _canonical(value):
    return storage._canonical(value)


def _sha(value):
    return storage._sha(value)


def _hex(value):
    return storage._hex(value)


def _module_sha(module):
    return _sha_file(Path(module.__file__))


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _job_identity(job_id):
    slurm = os.environ.get("SLURM_JOB_ID")
    if slurm:
        if job_id is not None and job_id != slurm:
            raise JournalError("caller job_id differs from actual SLURM_JOB_ID")
        return slurm, "slurm"
    if job_id is None:
        return f"LOCAL:{socket.gethostname()}:{os.getpid()}", "local"
    if not isinstance(job_id, str) or not job_id.startswith("LOCAL:"):
        raise JournalError("outside Slurm job_id must be explicit LOCAL:<identity>")
    return job_id, "local"


def _reject_constant(value):
    raise JournalError(f"non-finite JSON constant: {value}")


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise JournalError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _parse_payload(payload):
    try:
        text = payload.decode("utf-8")
        value = json.loads(text, object_pairs_hook=_pairs,
                           parse_constant=_reject_constant)
    except JournalError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JournalError("journal payload is not strict UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise JournalError("journal payload must be an object")
    if _canonical(value) != payload:
        raise JournalError("journal payload is not canonical")
    return value


def _read_journal(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise JournalError("journal must be a non-symlink regular file")
    data = path.read_bytes()
    pos = 0
    records = []
    while pos < len(data):
        if len(data) - pos < 40:
            raise JournalError("torn journal frame header")
        length = struct.unpack("<Q", data[pos:pos + 8])[0]
        if length == 0 or length > FRAME_CAP:
            raise JournalError("journal frame length out of bounds")
        if pos + 40 + length > len(data):
            raise JournalError("torn journal frame payload")
        digest = data[pos + 8:pos + 40]
        payload = data[pos + 40:pos + 40 + length]
        if hashlib.sha256(payload).digest() != digest:
            raise JournalError("journal frame SHA differs")
        records.append(_parse_payload(payload))
        pos += 40 + length
    return data, records


def _write_all(fd, data):
    offset = 0
    while offset < len(data):
        written = os.write(fd, data[offset:])
        if written <= 0:
            raise JournalError("journal write made no progress")
        offset += written


def _safe_root(trial_root, allowed_output_root):
    root = Path(trial_root)
    allowed = Path(allowed_output_root).resolve()
    if root.is_symlink() or not root.is_dir() or not root.resolve().is_relative_to(allowed):
        raise JournalError("trial root invalid/escaping")
    for name in ("objects", "published"):
        p = root / name
        if p.is_symlink() or not p.is_dir() or not p.resolve().is_relative_to(root.resolve()):
            raise JournalError(f"unsafe {name} directory")
    return root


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


class JournalController:
    def __init__(self, trial_root, allowed_output_root, parent16, bounds,
                 hooks=None):
        self.root = _safe_root(trial_root, allowed_output_root)
        self.allowed = Path(allowed_output_root).resolve()
        self.parent16 = parent16
        self.bounds = bounds
        self.hooks = hooks
        self.context_path = self.root / "context.json"
        self.init_path = self.root / INIT_NAME
        self.claim_path = self.root / CLAIM_NAME
        self.journal_path = self.root / JOURNAL_NAME
        self.claim_bytes = None
        self.context_bytes = None
        self.init_bytes = None
        self.journal_bytes = b""
        self.records = []
        self.state = None
        self.context = None
        self.init = None
        self.claim = None

    @classmethod
    def create(cls, trial_root, allowed_output_root, context, init,
               parent16, bounds, s16_parent_path, grad_clear_receipt,
               job_id=None, hooks=None):
        root = Path(trial_root)
        allowed = Path(allowed_output_root).resolve()
        if root.exists() or root.is_symlink():
            raise JournalError("trial root already exists")
        storage.initialize_store(root, context, allowed)
        incoming = root / "incoming"
        incoming.mkdir(mode=0o700)
        source_packet = Path(s16_parent_path)
        if source_packet.is_symlink() or not source_packet.is_file():
            raise JournalError("initial S16 source must be a regular non-symlink file")
        owned_parent = incoming / "step0.safetensors"
        with source_packet.open("rb") as src, owned_parent.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        _fsync_dir(incoming)
        _fsync_dir(root)
        token = os.urandom(32).hex()
        actual_job, job_source = _job_identity(job_id)
        init = dict(init)
        init["claim"] = token
        # Frozen schema replay validates init/schedule/initial hash.
        init_record = {
            "seq": 1, "prev": "0" * 64, "run_id": init["run_id"],
            "trial_id": init["trial_id"], "claim": token,
            "utc": _utc_now(), "kind": "INIT",
            "state_hash": init["initial_state_hash"], "program": init["program"],
        }
        try:
            schema.replay([init_record], init)
        except ValueError as exc:
            raise JournalError(str(exc)) from exc
        init_bytes = _canonical(init)
        _write_once(root / INIT_NAME, init_bytes)
        _fsync_dir(root)
        claim = {
            "schema": "j3-journal-claim-v1", "version": 1,
            "run_id": context["run_id"], "trial_id": context["trial_id"],
            "program": context["program"], "token": token,
            "pid": os.getpid(), "host": socket.gethostname(),
            "job_id": actual_job, "job_source": job_source,
            "created_utc": _utc_now(),
            "context_sha256": _sha_file(root / "context.json"),
            "init_sha256": hashlib.sha256(init_bytes).hexdigest(),
            "state_schema_sha256": _module_sha(schema),
            "state_schema_shape_sha256": storage._state_schema_sha(context),
            "storage_source_sha256": _module_sha(storage),
        }
        _write_once(root / CLAIM_NAME, _canonical(claim))
        _fsync_dir(root)
        _write_once(root / JOURNAL_NAME, b"")
        _fsync_dir(root)
        obj = cls(root, allowed, parent16, bounds, hooks=hooks)
        obj.context_bytes = (root / "context.json").read_bytes()
        obj.init_bytes = init_bytes
        obj.claim_bytes = _canonical(claim)
        obj.context = context
        obj.init = init
        obj.claim = claim
        obj._append("INIT", {"state_hash": init["initial_state_hash"],
                             "program": init["program"]})
        receipt = storage.publish_snapshot(
            root, 0, {k: np.zeros(tuple(shape), dtype="<f4")
                      for k, shape in context["state_schema"].items()},
            owned_parent, obj.records, init, parent16, bounds,
            grad_clear_receipt, allowed)
        storage.read_snapshot(root, 0, parent16, bounds)
        return obj, {"status": "INITIALIZED", "update": 0,
                     "step0_manifest_sha256": receipt["manifest_sha256"],
                     "ready_for_fit": False, "commit_pending": False}

    @classmethod
    def open(cls, trial_root, allowed_output_root, parent16, bounds, hooks=None):
        obj = cls(trial_root, allowed_output_root, parent16, bounds, hooks=hooks)
        obj.context_bytes = obj.context_path.read_bytes()
        obj.init_bytes = obj.init_path.read_bytes()
        obj.claim_bytes = obj.claim_path.read_bytes()
        obj._verify_sources()
        obj._refresh(exact=False)
        if not obj.records:
            raise JournalError("journal is uninitialized")
        return obj

    def _poison(self, error):
        path = self.root / POISON_NAME
        try:
            if not path.exists():
                _write_once(path, _canonical({
                    "schema": "j3-journal-poison-v1",
                    "error_type": type(error).__name__,
                    "error": str(error), "utc": _utc_now(),
                }))
                _fsync_dir(self.root)
        except BaseException:
            pass

    def _verify_sources(self):
        if (self.root / POISON_NAME).exists():
            raise JournalPoisoned("journal is poisoned; no retry")
        for path in (self.context_path, self.init_path, self.claim_path, self.journal_path):
            if path.is_symlink() or not path.is_file():
                raise JournalError(f"source file missing/symlink: {path.name}")
        context_bytes = self.context_path.read_bytes()
        init_bytes = self.init_path.read_bytes()
        claim_bytes = self.claim_path.read_bytes()
        if context_bytes != self.context_bytes:
            raise JournalError("context bytes changed")
        if init_bytes != self.init_bytes:
            raise JournalError("init bytes changed")
        if claim_bytes != self.claim_bytes:
            raise JournalError("claim bytes changed")
        try:
            context = json.loads(context_bytes.decode("utf-8"), object_pairs_hook=_pairs)
            init = json.loads(init_bytes.decode("utf-8"), object_pairs_hook=_pairs)
            claim = json.loads(claim_bytes.decode("utf-8"), object_pairs_hook=_pairs)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise JournalError("source JSON invalid") from exc
        if _canonical(context) != context_bytes or _canonical(init) != init_bytes:
            raise JournalError("context/init not canonical")
        if _canonical(claim) != claim_bytes:
            raise JournalError("claim not canonical")
        storage._validate_context(context)
        try:
            schema.replay([{
                "seq": 1, "prev": "0" * 64, "run_id": init["run_id"],
                "trial_id": init["trial_id"], "claim": init["claim"],
                "utc": _utc_now(), "kind": "INIT",
                "state_hash": init["initial_state_hash"], "program": init["program"],
            }], init)
        except ValueError as exc:
            raise JournalError(str(exc)) from exc
        if not isinstance(claim, dict) or set(claim) != CLAIM_KEYS:
            raise JournalError("claim fields differ")
        if claim["schema"] != "j3-journal-claim-v1" or type(claim["version"]) is not int or claim["version"] != 1:
            raise JournalError("claim schema/version differs")
        if (claim["run_id"] != context["run_id"] or claim["trial_id"] != context["trial_id"]
                or claim["program"] != context["program"]):
            raise JournalError("claim identity differs")
        if not _hex(claim["token"]) or claim["token"] != init["claim"]:
            raise JournalError("claim token differs")
        if type(claim["pid"]) is not int or claim["pid"] != os.getpid():
            raise JournalError("claim is not the actual current process")
        if not isinstance(claim["host"], str) or claim["host"] != socket.gethostname():
            raise JournalError("claim host differs")
        if not isinstance(claim["job_id"], str) or not claim["job_id"]:
            raise JournalError("claim job id invalid")
        if claim["job_source"] == "slurm":
            if claim["job_id"] != os.environ.get("SLURM_JOB_ID"):
                raise JournalError("claim SLURM job id is not actual")
        elif claim["job_source"] == "local":
            if not claim["job_id"].startswith("LOCAL:"):
                raise JournalError("local claim job id is not explicit LOCAL identity")
        else:
            raise JournalError("claim job source invalid")
        try:
            stamp = datetime.fromisoformat(claim["created_utc"])
        except (TypeError, ValueError) as exc:
            raise JournalError("claim created_utc invalid") from exc
        if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
            raise JournalError("claim created_utc must be UTC zero offset")
        if claim["context_sha256"] != hashlib.sha256(context_bytes).hexdigest():
            raise JournalError("claim context SHA differs")
        if claim["init_sha256"] != hashlib.sha256(init_bytes).hexdigest():
            raise JournalError("claim init SHA differs")
        if claim["state_schema_sha256"] != _module_sha(schema):
            raise JournalError("frozen state_schema source SHA differs")
        if claim["state_schema_shape_sha256"] != storage._state_schema_sha(context):
            raise JournalError("context shape-schema SHA differs")
        if claim["storage_source_sha256"] != _module_sha(storage):
            raise JournalError("frozen storage source SHA differs")
        self.context = context
        self.init = init
        self.claim = claim

    def _refresh(self, exact=True):
        self._verify_sources()
        data, records = _read_journal(self.journal_path)
        if exact:
            if data != self.journal_bytes:
                raise StaleHandle("journal changed since this handle was opened")
        else:
            if not data.startswith(self.journal_bytes):
                raise StaleHandle("journal historical prefix changed")
        if records:
            try:
                state = schema.replay(records, self.init)
            except ValueError as exc:
                raise JournalError(str(exc)) from exc
        else:
            state = None
        self.journal_bytes = data
        self.records = records
        self.state = state
        return records, state

    def _append(self, kind, payload):
        records, _ = self._refresh(exact=True)
        record = {
            "seq": len(records) + 1,
            "prev": _sha(records[-1]) if records else "0" * 64,
            "run_id": self.init["run_id"], "trial_id": self.init["trial_id"],
            "claim": self.init["claim"], "utc": _utc_now(), "kind": kind,
        }
        record.update(payload)
        prospective = records + [record]
        # Transition is validated before any byte is written.
        try:
            schema.replay(prospective, self.init)
        except ValueError as exc:
            raise JournalError(str(exc)) from exc
        if kind == "COMMIT":
            self._verify_prospective_commit(records, payload)
        raw = _canonical(record)
        if len(raw) > FRAME_CAP:
            raise JournalError("record exceeds frame cap")
        frame = struct.pack("<Q", len(raw)) + hashlib.sha256(raw).digest() + raw
        fd = os.open(str(self.journal_path), os.O_WRONLY | os.O_APPEND)
        try:
            _write_all(fd, frame)
            if self.hooks:
                self.hooks("after_frame_write_before_fsync")
            os.fsync(fd)
            if self.hooks:
                self.hooks("after_frame_fsync")
        except BaseException as exc:
            os.close(fd)
            self._poison(exc)
            raise
        else:
            os.close(fd)
        try:
            data, read_records = _read_journal(self.journal_path)
            if data != self.journal_bytes + frame:
                raise JournalError("journal readback differs from appended frame")
            state = schema.replay(read_records, self.init)
        except BaseException as exc:
            self._poison(exc)
            raise
        self.journal_bytes = data
        self.records = read_records
        self.state = state
        return record

    def _manifest(self, update):
        path = self.root / "published" / f"{update:03d}.manifest.json"
        if path.is_symlink() or not path.is_file():
            raise JournalError("manifest missing/symlink")
        return path, json.loads(path.read_text(encoding="utf-8"))

    def _verify_manifest(self, update, manifest, step, prefix, commit=None):
        if not isinstance(manifest, dict) or set(manifest) != storage.MANIFEST_KEYS:
            raise JournalError("manifest fields differ")
        if manifest["schema"] != "j3-state-storage-manifest-v1" or type(manifest["update"]) is not int or manifest["update"] != update:
            raise JournalError("manifest schema/update differs")
        if (manifest["run_id"] != self.context["run_id"] or manifest["trial_id"] != self.context["trial_id"]
                or manifest["program"] != self.context["program"]):
            raise JournalError("manifest identity differs")
        if manifest["context_sha256"] != self.claim["context_sha256"]:
            raise JournalError("manifest context SHA differs")
        if manifest["state_schema_sha256"] != self.claim["state_schema_shape_sha256"]:
            raise JournalError("manifest shape-schema SHA differs")
        if manifest["bindings"] != self.context["bindings"]:
            raise JournalError("manifest bindings differ")
        if not isinstance(manifest["paths"], dict) or set(manifest["paths"]) != {"state", "stored_scales"}:
            raise JournalError("manifest paths fields differ")
        storage._safe_relative(self.root, manifest["paths"]["state"])
        storage._safe_relative(self.root, manifest["paths"]["stored_scales"])
        if manifest["journal_prefix_sha256"] != _sha(prefix):
            raise JournalError("manifest journal prefix SHA differs")
        if manifest["completed_examples"] != 8 * update or manifest["next_offset"] != 8 * update:
            raise JournalError("manifest counters differ")
        prev_path = self.root / "published" / f"{update - 1:03d}.manifest.json"
        if update == 0:
            if manifest["state_digest"] != self.init["initial_state_hash"]:
                raise JournalError("initial manifest state differs")
            if manifest["previous_manifest_sha256"] != "0" * 64:
                raise JournalError("initial previous manifest sentinel differs")
            if manifest["previous_state_hash"] != self.init["initial_state_hash"]:
                raise JournalError("initial previous state differs")
            if manifest["step_done_record_sha256"] != "0" * 64:
                raise JournalError("initial step sentinel differs")
        else:
            if step is None:
                raise JournalError("STEP_DONE missing for manifest")
            if manifest["state_digest"] != step["state_hash"]:
                raise JournalError("manifest state digest differs from STEP_DONE")
            if manifest["step_done_record_sha256"] != _sha(step):
                raise JournalError("manifest STEP_DONE record SHA differs")
            if manifest["s16_packet_sha256"] != step["s16_packet_sha256"]:
                raise JournalError("manifest S16 SHA differs from STEP_DONE")
            if prev_path.is_symlink() or not prev_path.is_file():
                raise JournalError("previous manifest missing")
            if manifest["previous_manifest_sha256"] != _sha_file(prev_path):
                raise JournalError("previous manifest SHA differs")
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            if manifest["previous_state_hash"] != prev["state_digest"]:
                raise JournalError("previous state hash differs")
        if commit is not None:
            if commit["manifest_sha256"] != _sha_file(self.root / "published" / f"{update:03d}.manifest.json"):
                raise JournalError("COMMIT manifest SHA differs from actual file")
            if commit["state_digest"] != manifest["state_digest"]:
                raise JournalError("COMMIT state digest differs")
            if commit["completed_examples"] != 8 * update or commit["next_offset"] != 8 * update:
                raise JournalError("COMMIT counters differ")
            if commit["regularizer_updates"] != update or commit["optimizer_updates"] != update:
                raise JournalError("COMMIT update counters differ")
        return manifest

    def _verify_prospective_commit(self, records, commit):
        update = commit["update"]
        step_idx, step = self._step_for(records, update)
        path, manifest = self._manifest(update)
        self._verify_manifest(update, manifest, step, records[:step_idx + 1], commit)
        if commit["manifest_sha256"] != _sha_file(path):
            raise JournalError("COMMIT prospective manifest SHA differs")
        if commit["state_digest"] != step["state_hash"]:
            raise JournalError("COMMIT prospective state digest differs")
        storage.read_snapshot(self.root, update, self.parent16, self.bounds)

    def _step_for(self, records, update, before=None):
        found = None
        for idx, rec in enumerate(records):
            if before is not None and idx >= before:
                break
            if rec["kind"] == "STEP_DONE" and rec.get("update") == update:
                found = (idx, rec)
        if found is None:
            raise JournalError("STEP_DONE missing")
        return found

    def _verify_commit(self, records, commit):
        idx = records.index(commit)
        update = commit["update"]
        step_idx, step = self._step_for(records, update, before=idx)
        path, manifest = self._manifest(update)
        self._verify_manifest(update, manifest, step, records[:step_idx + 1], commit)
        if commit["manifest_sha256"] != _sha_file(path):
            raise JournalError("COMMIT actual manifest hash differs")
        if commit["state_digest"] != step["state_hash"]:
            raise JournalError("COMMIT/STEP_DONE state differ")
        if update > 1:
            begin = next(r for r in records if r["kind"] == "BEGIN" and r.get("update") == update)
            prev_path = self.root / "published" / f"{update - 1:03d}.manifest.json"
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            if begin["prev_state_hash"] != prev["state_digest"]:
                raise JournalError("BEGIN previous state differs")
        return path, manifest

    def _verify_committed(self, update):
        records, state = self._refresh(exact=True)
        if update == 0:
            path, manifest = self._manifest(0)
            self._verify_manifest(0, manifest, None, records[:1])
            if manifest["state_digest"] != self.init["initial_state_hash"]:
                raise JournalError("initial manifest state differs")
            storage.read_snapshot(self.root, 0, self.parent16, self.bounds)
            return manifest
        commit = next((r for r in records if r["kind"] == "COMMIT" and r.get("update") == update), None)
        if commit is None:
            raise JournalError("committed update missing")
        path, manifest = self._verify_commit(records, commit)
        storage.read_snapshot(self.root, update, self.parent16, self.bounds)
        return manifest

    def _verify_all_commits(self):
        records, state = self._refresh(exact=False)
        commits = [r for r in records if r["kind"] == "COMMIT"]
        self._verify_manifest(0, self._manifest(0)[1], None, records[:1])
        for commit in commits:
            self._verify_commit(records, commit)
        latest = state["committed"]
        if latest == 0:
            storage.read_snapshot(self.root, 0, self.parent16, self.bounds)
        else:
            commit = next(r for r in commits if r["update"] == latest)
            self._verify_commit(records, commit)
            storage.read_snapshot(self.root, latest, self.parent16, self.bounds)
        return records, state, commits

    def begin(self, update, prev_state_hash, offset, mod_offset, positions, item_ids):
        records, state = self._refresh(exact=True)
        if state["phase"] != "IDLE":
            raise JournalError("BEGIN requires IDLE phase")
        if type(update) is not int or update != state["committed"] + 1:
            raise JournalError("BEGIN update is not next committed update")
        latest = self._verify_committed(state["committed"])
        if prev_state_hash != latest["state_digest"]:
            raise JournalError("BEGIN prev_state_hash differs from actual manifest")
        want_offset = 8 * (update - 1)
        if type(offset) is not int or offset != want_offset or type(mod_offset) is not int or mod_offset != want_offset % 1200:
            raise JournalError("BEGIN offset differs")
        want_positions = list(range(offset, offset + 8))
        want_ids = [self.init["schedule_ids"][(offset + j) % 1200] for j in range(8)]
        if positions != want_positions or item_ids != want_ids:
            raise JournalError("BEGIN schedule differs")
        return self._append("BEGIN", {"update": update, "prev_state_hash": prev_state_hash,
                                      "offset": offset, "mod_offset": mod_offset,
                                      "positions": positions, "item_ids": item_ids})

    def forward_start(self, update, microbatch, position, item_id, recomputes=0):
        return self._append("FORWARD_START", {"update": update, "microbatch": microbatch,
                                              "position": position, "item_id": item_id,
                                              "recomputes": recomputes})

    def backward_start(self, update, microbatch, position, item_id):
        return self._append("BACKWARD_START", {"update": update, "microbatch": microbatch,
                                               "position": position, "item_id": item_id})

    def backward_done(self, update, microbatch, position, item_id,
                      both_suffixes_complete, finite):
        if both_suffixes_complete is not True or finite is not True:
            raise JournalError("backward_done requires true synchronization facts")
        return self._append("BACKWARD_DONE", {
            "update": update, "microbatch": microbatch, "position": position,
            "item_id": item_id, "both_suffixes_complete": True, "finite": True})

    def regularizer_start(self, update):
        return self._append("REGULARIZER_START", {"update": update})

    def regularizer_done(self, update):
        return self._append("REGULARIZER_DONE", {"update": update})

    def step_start(self, update):
        return self._append("STEP_START", {"update": update})

    def step_done(self, update, state_hash, s16_packet_sha256):
        return self._append("STEP_DONE", {"update": update, "state_hash": state_hash,
                                          "s16_packet_sha256": s16_packet_sha256})

    def publish_and_commit(self, update, arrays, s16_packet_path, grad_clear_receipt):
        records, state = self._refresh(exact=True)
        if state["phase"] != "STEP_DONE" or state["update"] != update or state["committed"] != update - 1:
            raise JournalError("publish requires matching STEP_DONE/committed prefix")
        self._verify_committed(update - 1)
        receipt = storage.publish_snapshot(
            self.root, update, arrays, s16_packet_path, records, self.init,
            self.parent16, self.bounds, grad_clear_receipt, self.allowed)
        if self.hooks:
            self.hooks("after_publish_before_commit")
        path, manifest = self._manifest(update)
        step_idx, step = self._step_for(records, update)
        self._verify_manifest(update, manifest, step, records[:step_idx + 1])
        storage.read_snapshot(self.root, update, self.parent16, self.bounds)
        try:
            self._append("COMMIT", {
                "update": update, "manifest_sha256": _sha_file(path),
                "state_digest": manifest["state_digest"],
                "completed_examples": 8 * update,
                "regularizer_updates": update, "optimizer_updates": update,
                "next_offset": 8 * update,
            })
        except BaseException as exc:
            raise JournalCommitPending(
                f"published but COMMIT not durably appended: {exc}",
                manifest_sha256=_sha_file(path)) from exc
        return {"status": "COMMITTED", "update": update,
                "manifest_sha256": _sha_file(path),
                "state_digest": manifest["state_digest"],
                "ready_for_fit": False}

    def inspect(self):
        records, state, commits = self._verify_all_commits()
        latest = state["committed"]
        orphan = None
        for update in range(latest + 1, 257):
            p = self.root / "published" / f"{update:03d}.manifest.json"
            if p.is_file():
                orphan = {"update": update, "manifest_sha256": _sha_file(p)}
                break
        return {"status": "INCOMPLETE" if state.get("incomplete") else "INSPECTED",
                "phase": state["phase"], "committed": latest,
                "incomplete": state.get("incomplete"),
                "orphan": orphan,
                "latest_manifest_sha256": (_sha_file(self.root / "published" / f"{latest:03d}.manifest.json")),
                "ready_for_fit": False}

    def final_proof(self):
        records, state, commits = self._verify_all_commits()
        if state["phase"] != "IDLE" or state["committed"] != 256:
            raise JournalError("final proof requires 256 committed updates")
        counts = Counter(r["kind"] for r in records)
        expected = {"INIT": 1, "BEGIN": 256, "FORWARD_START": 2048,
                    "BACKWARD_START": 2048, "BACKWARD_DONE": 2048,
                    "REGULARIZER_START": 256, "REGULARIZER_DONE": 256,
                    "STEP_START": 256, "STEP_DONE": 256, "COMMIT": 256}
        if dict(counts) != expected:
            raise JournalError("final proof event counts differ")
        if (state["actual_bw_starts"] != 2048 or state["actual_bw_done"] != 2048
                or state["regularizer_done"] != 256 or state["step_done"] != 256):
            raise JournalError("final proof counters differ")
        published = self.root / "published"
        names = sorted(p.name for p in published.iterdir()
                       if p.name.endswith(".manifest.json"))
        if names != [f"{u:03d}.manifest.json" for u in range(257)]:
            raise JournalError("final proof manifest set is not exactly 000..256")
        manifests = {}
        for update in range(257):
            path, manifest = self._manifest(update)
            manifests[f"{update:03d}"] = _sha_file(path)
        storage.read_snapshot(self.root, 256, self.parent16, self.bounds)
        final_manifest = json.loads((self.root / "published" / "256.manifest.json").read_text())
        proof = {
            "schema": "j3-journal-final-proof-v1", "status": "FINAL_256_PROVEN",
            "run_id": self.context["run_id"], "trial_id": self.context["trial_id"],
            "program": self.context["program"], "committed": 256,
            "counts": dict(counts), "manifest_sha256": manifests,
            "journal_sha256": _sha_file(self.journal_path),
            "journal_bytes": len(self.journal_bytes),
            "context_sha256": self.claim["context_sha256"],
            "init_sha256": self.claim["init_sha256"],
            "claim_sha256": hashlib.sha256(self.claim_bytes).hexdigest(),
            "state_schema_sha256": self.claim["state_schema_sha256"],
            "state_schema_shape_sha256": self.claim["state_schema_shape_sha256"],
            "storage_source_sha256": self.claim["storage_source_sha256"],
            "final_state_digest": final_manifest["state_digest"],
            "final_state_file_sha256": final_manifest["state_file_sha256"],
            "final_s16_packet_sha256": final_manifest["s16_packet_sha256"],
            "ready_for_fit": False, "created_utc": _utc_now(),
        }
        path = self.root / PROOF_NAME
        _write_once(path, _canonical(proof))
        _fsync_dir(self.root)
        return proof
