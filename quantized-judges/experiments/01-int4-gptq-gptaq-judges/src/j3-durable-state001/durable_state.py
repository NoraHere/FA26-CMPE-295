"""Crash-safe complete-update journal/snapshot writer (no optimizer/model code)."""
import hashlib
import json
import os
import secrets
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

SCHEMA = "j3-durable-state-v1"
UPDATES = 256
EXAMPLES = 2048
PROGRAMS = ("C_ADAM_0001", "C_ADAM_0003", "C_ADAM_0010",
            "A_COHERENCE_025", "A_COHERENCE_050", "A_COHERENCE_075")


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _state_hash(arrays):
    rows = []
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name], dtype=np.float32)
        rows.append({"name": name, "dtype": "F32", "shape": list(arr.shape),
                     "sha256": _sha_bytes(arr.tobytes())})
    return _sha_bytes(_canonical(rows))


def _validate_arrays(arrays):
    if not isinstance(arrays, dict) or not arrays:
        raise ValueError("state arrays must be a nonempty dict")
    for name, arr in arrays.items():
        if not isinstance(name, str) or not name:
            raise ValueError("state name invalid")
        a = np.asarray(arr)
        if a.dtype != np.float32 or a.ndim < 1 or not np.all(np.isfinite(a)):
            raise ValueError(f"state tensor dtype/shape/finite: {name}")
    return {n: np.ascontiguousarray(a, dtype=np.float32) for n, a in arrays.items()}


class DurableError(RuntimeError):
    def __init__(self, status, detail):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def _write_exclusive(path, data):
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


def _read_journal(path):
    data = Path(path).read_bytes()
    pos, prev, records = 0, "0" * 64, []
    while pos < len(data):
        if len(data) - pos < 40:
            raise DurableError("TORN_TAIL", "short frame header")
        length = struct.unpack("<Q", data[pos:pos + 8])[0]
        digest = data[pos + 8:pos + 40].hex()
        end = pos + 40 + length
        if length <= 0 or end > len(data):
            raise DurableError("TORN_TAIL", "incomplete frame")
        payload = data[pos + 40:end]
        if _sha_bytes(payload) != digest:
            raise DurableError("TORN_TAIL", "frame checksum")
        rec = json.loads(payload.decode("utf-8"))
        if (rec.get("seq") != len(records) + 1
                or rec.get("prev") != prev):
            raise DurableError("JOURNAL_CHAIN", "sequence/prev differs")
        prev = _sha_bytes(payload)
        records.append(rec)
        pos = end
    return records


class TrialWriter:
    def __init__(self, root, claim):
        self.root = Path(root)
        self.claim = claim
        self.journal = self.root / "journal.bin"
        self.records = _read_journal(self.journal)
        self.claim_path = self.root / "claim.json"

    def _verify_claim(self):
        try:
            current = json.loads(self.claim_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DurableError("CLAIM", "claim unreadable") from exc
        if current != self.claim:
            raise DurableError("CLAIM", "fencing token differs")

    def _append(self, kind, **fields):
        self._verify_claim()
        seq = len(self.records) + 1
        prev = _sha_bytes(_canonical(self.records[-1])) if self.records else "0" * 64
        rec = {"seq": seq, "prev": prev, "run_id": self.claim["run_id"],
               "trial_id": self.claim["trial_id"], "claim": self.claim["token"],
               "utc": __import__("datetime").datetime.now(
                   __import__("datetime").timezone.utc).isoformat(),
               "kind": kind, **fields}
        payload = _canonical(rec)
        frame = struct.pack("<Q", len(payload)) + hashlib.sha256(payload).digest() + payload
        fd = os.open(str(self.journal), os.O_WRONLY | os.O_APPEND)
        try:
            os.write(fd, frame)
            os.fsync(fd)
        finally:
            os.close(fd)
        self.records.append(rec)
        return rec

    def committed(self):
        commits = [r for r in self.records if r["kind"] in ("COMMIT", "RECOVERED_COMMIT")]
        return int(commits[-1]["update"]) if commits else 0

    def begin_update(self, update):
        if not isinstance(update, int) or not 1 <= update <= UPDATES:
            raise ValueError("update must be 1..256")
        if update != self.committed() + 1:
            raise DurableError("ORDER", "update is not next committed")
        if any(r["kind"] == "BEGIN" and r.get("update") == update for r in self.records):
            raise DurableError("ORDER", "duplicate BEGIN")
        offset = 8 * (update - 1)
        return self._append("BEGIN", update=update, state_hash=self._committed_state_hash(),
                            schedule_offset=offset % 1200, examples=8)

    def _committed_state_hash(self):
        commits = [r for r in self.records if r["kind"] in ("COMMIT", "RECOVERED_COMMIT")]
        return commits[-1]["state_hash"] if commits else self.init["state_hash"]

    def _current_begin(self):
        begins = [r for r in self.records if r["kind"] == "BEGIN"]
        if not begins:
            raise DurableError("ORDER", "no BEGIN")
        return begins[-1]

    def forward_start(self, microbatch):
        self._append("FORWARD_START", update=self._current_begin()["update"],
                     microbatch=microbatch)

    def backward_start(self, microbatch):
        self._append("BACKWARD_START", update=self._current_begin()["update"],
                     microbatch=microbatch)

    def backward_done(self, microbatch, token_sha):
        b = self._current_begin()
        done = [r for r in self.records if r["kind"] == "BACKWARD_DONE"
                and r.get("update") == b["update"]]
        if any(r["microbatch"] == microbatch for r in done):
            raise DurableError("ORDER", "duplicate BACKWARD_DONE")
        return self._append("BACKWARD_DONE", update=b["update"],
                            microbatch=microbatch, token_sha=token_sha)

    def regularizer_start(self):
        return self._append("REGULARIZER_START", update=self._current_begin()["update"])

    def regularizer_done(self):
        return self._append("REGULARIZER_DONE", update=self._current_begin()["update"])

    def step_start(self):
        return self._append("STEP_START", update=self._current_begin()["update"])

    def step_done(self, state_hash):
        return self._append("STEP_DONE", update=self._current_begin()["update"],
                            state_hash=state_hash)

    def publish_complete(self, update, arrays, s16_packet_sha, bounds):
        arrays = _validate_arrays(arrays)
        b = self._current_begin()
        if b["update"] != update:
            raise DurableError("ORDER", "BEGIN update differs")
        done = [r for r in self.records if r["kind"] == "BACKWARD_DONE"
                and r.get("update") == update]
        if sorted(r["microbatch"] for r in done) != list(range(8)):
            raise DurableError("INCOMPLETE", "eight backward DONE required")
        if not any(r["kind"] == "REGULARIZER_DONE" and r.get("update") == update):
            raise DurableError("INCOMPLETE", "regularizer DONE required")
        steps = [r for r in self.records if r["kind"] == "STEP_DONE"
                 and r.get("update") == update]
        if not steps:
            raise DurableError("INCOMPLETE", "STEP_DONE required")
        state_hash = _state_hash(arrays)
        if steps[-1]["state_hash"] != state_hash:
            raise DurableError("STATE_HASH", "STEP_DONE digest differs")
        tmp = Path(tempfile.mkdtemp(prefix=".state-", dir=str(self.root / "states")))
        try:
            state_path = tmp / "state.safetensors"
            save_file(arrays, str(state_path))
            sfd = os.open(str(state_path), os.O_RDONLY)
            try:
                os.fsync(sfd)
            finally:
                os.close(sfd)
            state_file_sha = _sha_file(state_path)
            manifest = {
                "schema": SCHEMA, "update": update, "state_hash": state_hash,
                "state_file_sha256": state_file_sha,
                "arrays": {n: {"shape": list(a.shape), "sha256": _sha_bytes(a.tobytes())}
                           for n, a in arrays.items()},
                "s16_packet_sha256": s16_packet_sha,
                "bounds": bounds,
                "bindings": self.init["bindings"],
                "completed_examples": 8 * update,
                "next_offset": (8 * update) % 1200,
                "optimizer_updates": update, "regularizer_updates": update,
            }
            manifest_bytes = _canonical(manifest)
            manifest_path = tmp / "manifest.json"
            _write_exclusive(manifest_path, manifest_bytes)
            _fsync_dir(tmp)
            states = self.root / "states"
            state_final = states / f"{update:03d}.safetensors"
            if state_final.exists():
                raise DurableError("PUBLISH_RACE", "state file exists")
            os.link(state_path, state_final, follow_symlinks=False)
            _fsync_dir(states)
            commits = self.root / "commits"
            commits.mkdir(exist_ok=True)
            final = commits / f"{update:03d}.manifest.json"
            if final.exists():
                raise DurableError("PUBLISH_RACE", "commit manifest exists")
            os.link(manifest_path, final, follow_symlinks=False)
            _fsync_dir(commits)
            manifest["state_path"] = str(state_final)
            self._append("COMMIT", update=update, state_hash=state_hash,
                         state_file_sha256=state_file_sha,
                         manifest_sha256=_sha_file(final),
                         s16_packet_sha256=s16_packet_sha)
            return {"status": "COMMITTED", "update": update,
                    "state_hash": state_hash, "manifest": str(final)}
        except BaseException:
            raise


def create_trial(trial_root, run_id, trial_id, program_id, bindings, arrays,
                 schedule_ids, job_id, pid, host):
    if program_id not in PROGRAMS:
        raise ValueError("unknown closed program")
    if not isinstance(bindings, dict) or not bindings:
        raise ValueError("bindings must be nonempty")
    for key, value in bindings.items():
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"binding SHA malformed: {key}")
    arrays = _validate_arrays(arrays)
    if len(schedule_ids) != 1200 or len(set(schedule_ids)) != 1200:
        raise ValueError("schedule must contain 1200 unique ids")
    root = Path(trial_root)
    if root.exists():
        raise FileExistsError("trial root already exists")
    root.mkdir(parents=True)
    (root / "states").mkdir()
    (root / "commits").mkdir()
    token = secrets.token_hex(32)
    claim = {"run_id": run_id, "trial_id": trial_id, "program_id": program_id,
             "job_id": str(job_id), "pid": int(pid), "host": str(host), "token": token}
    _write_exclusive(root / "claim.json", _canonical(claim))
    init = {"schema": SCHEMA, "bindings": bindings, "program_id": program_id,
            "state_hash": _state_hash(arrays), "update": 0,
            "next_offset": 0, "completed_examples": 0,
            "schedule_ids": list(schedule_ids)}
    _write_exclusive(root / "init.json", _canonical(init))
    journal = root / "journal.bin"
    _write_exclusive(journal, b"")
    writer = TrialWriter(root, claim)
    writer.init = init
    writer._append("INIT", state_hash=init["state_hash"],
                   program_id=program_id, bindings=bindings)
    return writer


def inspect(root):
    root = Path(root)
    try:
        records = _read_journal(root / "journal.bin")
    except DurableError as exc:
        return {"status": exc.status, "detail": exc.detail}
    commits = [r for r in records if r["kind"] in ("COMMIT", "RECOVERED_COMMIT")]
    if not commits:
        return {"status": "UNCOMMITTED", "commits": 0, "records": len(records)}
    last = commits[-1]
    manifest = root / "commits" / f"{last['update']:03d}.manifest.json"
    if not manifest.is_file() or _sha_file(manifest) != last["manifest_sha256"]:
        return {"status": "LATEST_CORRUPT", "update": last["update"]}
    return {"status": "COMMITTED", "update": last["update"],
            "state_hash": last["state_hash"], "records": len(records)}


def reconcile(root, dead_writer_proof):
    if (not isinstance(dead_writer_proof, dict)
            or set(dead_writer_proof) != {"old_claim_sha256", "handoff_record_sha256"}
            or any(not isinstance(v, str) or len(v) != 64
                   for v in dead_writer_proof.values())):
        raise DurableError("CLAIM", "explicit recorded dead-writer proof required")
    root = Path(root)
    records = _read_journal(root / "journal.bin")
    commits = [r for r in records if r["kind"] in ("COMMIT", "RECOVERED_COMMIT")]
    last = commits[-1]["update"] if commits else 0
    candidate = root / "commits" / f"{last + 1:03d}.manifest.json"
    if not candidate.is_file():
        return {"status": "TECHNICALLY_INCOMPLETE", "update": last}
    manifest = json.loads(candidate.read_text(encoding="utf-8"))
    state_path = root / "states" / f"{last + 1:03d}.safetensors"
    if not state_path.is_file() or _sha_file(state_path) != manifest["state_file_sha256"]:
        return {"status": "TECHNICALLY_INCOMPLETE", "update": last}
    claim = json.loads((root / "claim.json").read_text(encoding="utf-8"))
    writer = TrialWriter(root, claim)
    writer._append("RECOVERED_COMMIT", update=last + 1,
                   state_hash=manifest["state_hash"],
                   state_file_sha256=manifest["state_file_sha256"],
                   manifest_sha256=_sha_file(candidate),
                   s16_packet_sha256=manifest["s16_packet_sha256"],
                   dead_writer_proof=True)
    return {"status": "RECOVERED", "update": last + 1,
            "manifest_sha256": _sha_file(candidate)}


def retire_old(root, update):
    root = Path(root)
    if update <= 2:
        return {"status": "NO_RETIRE", "update": update}
    state = inspect(root)
    if state.get("status") != "COMMITTED" or state.get("update", 0) < update:
        raise DurableError("RETIRE", "newer commit not verified")
    path = root / "states" / f"{update - 2:03d}.safetensors"
    if not path.exists():
        return {"status": "ALREADY_RETIRED", "update": update - 2}
    claim = json.loads((root / "claim.json").read_text(encoding="utf-8"))
    writer = TrialWriter(root, claim)
    old_sha = _sha_file(path)
    writer._append("RETIRE_INTENT", update=update - 2, state_sha256=old_sha)
    path.unlink()
    writer._append("RETIRED", update=update - 2, state_sha256=old_sha)
    return {"status": "RETIRED", "update": update - 2}
