"""Bounded physical retirement controller for J3 recovery extension.

Only an old k-2 state.safetensors may be deleted. Authority is read from the
actual current claim/context, a durable commit/orphan anchor, newest k/k-1
manifests and the target manifest/state file. S16 packets, manifests, INIT and
final256 artifacts remain.
"""
import hashlib
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

import continuation
import journal_controller
import state_schema as schema
import state_storage as storage

JOURNAL = "retirement.frames"
SCHEMA = "j3-retirement-v2"
FIELDS = {"schema", "seq", "prev", "claim", "utc", "kind",
          "target_update", "target_state_path", "target_state_sha256",
          "anchor_manifest_sha256", "anchor_state_digest",
          "newest_k_manifest_sha256", "newest_k1_manifest_sha256",
          "target_device", "target_inode", "target_nlink",
          "target_manifest_path", "target_manifest_sha256",
          "newest_k_state_path", "newest_k_state_sha256",
          "newest_k_packet_sha256", "newest_k1_state_path",
          "newest_k1_state_sha256", "newest_k1_packet_sha256",
          "verified_before_retirement"}



def _sha(path):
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


def _read(path):
    data = Path(path).read_bytes()
    records = []
    pos = 0
    while pos < len(data):
        if len(data) - pos < 40:
            raise ValueError("torn retirement frame")
        n = int.from_bytes(data[pos:pos + 8], "little")
        if n <= 0 or n > continuation.FRAME_CAP or pos + 40 + n > len(data):
            raise ValueError("retirement frame length/tail invalid")
        raw = data[pos + 40:pos + 40 + n]
        if hashlib.sha256(raw).digest() != data[pos + 8:pos + 40]:
            raise ValueError("retirement frame hash differs")
        records.append(continuation._parse(raw))
        pos += 40 + n
    return records


class RetirementController:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / JOURNAL

    def _claim(self):
        path = self.root / "claim.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("current claim missing/symlink")
        claim = json.loads(path.read_text(encoding="utf-8"))
        if claim.get("pid") != os.getpid() or claim.get("host") != socket.gethostname():
            raise ValueError("retirement claim is not live writer")
        return claim

    def intent_from_journal(self, target_update, init, context, parent16, bounds):
        """Derive authority from actual normal journal + published snapshots."""
        claim = storage._claim(self.root, init)
        storage._validate_context(context)
        actual_context = json.loads((self.root / "context.json").read_text(encoding="utf-8"))
        if actual_context != context:
            raise ValueError("retirement context differs from on-disk context")
        data, records = journal_controller._read_journal(self.root / "journal.frames")
        state = schema.replay(records, init)
        k = state["committed"]
        if type(k) is not int or k < 3 or k > 255 or target_update != k - 2:
            raise ValueError("actual journal is not a committed k>=3 with target k-2")
        commits = [r for r in records if r.get("kind") == "COMMIT" and r.get("update") == k]
        if len(commits) != 1:
            raise ValueError("durable COMMIT k missing/duplicated")
        commit = commits[0]
        if commit["manifest_sha256"] != _sha(self.root / "published" / f"{k:03d}.manifest.json"):
            raise ValueError("COMMIT manifest hash differs from actual file")
        if not continuation._hex(commit["state_digest"]):
            raise ValueError("COMMIT state digest invalid")
        manifests = {}
        states = {}
        for u in (k, k - 1, target_update):
            p = self.root / "published" / f"{u:03d}.manifest.json"
            if p.is_symlink() or not p.is_file():
                raise ValueError("retirement manifest missing/symlink")
            manifests[u] = json.loads(p.read_text(encoding="utf-8"))
            got = storage.read_snapshot(self.root, u, parent16, bounds)
            states[u] = got
            if got["state_digest"] != manifests[u]["state_digest"]:
                raise ValueError("snapshot state digest differs from manifest")
        if manifests[k]["state_digest"] != commit["state_digest"]:
            raise ValueError("COMMIT state digest differs from manifest")
        paths = [self.root / manifests[u]["paths"]["state"] for u in (k, k - 1, target_update)]
        inodes = []
        for p in paths:
            if p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1:
                raise ValueError("retirement state is not owned single-link file")
            if not p.resolve().is_relative_to((self.root / "objects").resolve()):
                raise ValueError("retirement state outside objects")
            inodes.append((p.stat().st_dev, p.stat().st_ino))
        if len(set(inodes)) != 3:
            raise ValueError("newest/target states alias the same inode")
        target = paths[2]
        target_sha = _sha(target)
        if manifests[target_update]["state_file_sha256"] != target_sha:
            raise ValueError("target state hash differs from manifest")
        if manifests[k]["state_digest"] != states[k]["state_digest"]:
            raise ValueError("newest k state digest differs")
        stat = target.stat()
        target_manifest = self.root / "published" / f"{target_update:03d}.manifest.json"
        state_paths = {u: self.root / manifests[u]["paths"]["state"] for u in (k, k - 1)}
        packet_paths = {u: self.root / manifests[u]["paths"]["stored_scales"] for u in (k, k - 1)}
        for p in list(state_paths.values()) + list(packet_paths.values()):
            if p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1:
                raise ValueError("newest payload missing/symlink/aliased")
        prev = continuation._sha(records[-1])
        existing = _read(self.path) if self.path.exists() else []
        if existing and existing[-1]["kind"] == "RETIRE_INTENT":
            raise ValueError("pending INTENT requires reconcile before a new pair")
        if existing and target_update <= max(r["target_update"] for r in existing):
            raise ValueError("retirement target is not monotonically increasing")
        seq = len(existing) + 1
        prev = continuation._sha(existing[-1]) if existing else "0" * 64
        rec = {"schema": SCHEMA, "seq": seq, "prev": prev,
               "claim": claim["token"], "utc": datetime.now(timezone.utc).isoformat(),
               "kind": "RETIRE_INTENT", "target_update": target_update,
               "target_state_path": str(target.relative_to(self.root)),
               "target_state_sha256": target_sha,
               "anchor_manifest_sha256": _sha(self.root / "published" / f"{k:03d}.manifest.json"),
               "anchor_state_digest": manifests[k]["state_digest"],
               "newest_k_manifest_sha256": _sha(self.root / "published" / f"{k:03d}.manifest.json"),
               "newest_k1_manifest_sha256": _sha(self.root / "published" / f"{k-1:03d}.manifest.json"),
               "target_device": stat.st_dev, "target_inode": stat.st_ino,
               "target_nlink": stat.st_nlink,
               "target_manifest_path": str(target_manifest.relative_to(self.root)),
               "target_manifest_sha256": _sha(target_manifest),
               "newest_k_state_path": str(state_paths[k].relative_to(self.root)),
               "newest_k_state_sha256": _sha(state_paths[k]),
               "newest_k_packet_sha256": _sha(packet_paths[k]),
               "newest_k1_state_path": str(state_paths[k-1].relative_to(self.root)),
               "newest_k1_state_sha256": _sha(state_paths[k-1]),
               "newest_k1_packet_sha256": _sha(packet_paths[k-1]),
               "verified_before_retirement": True}
        continuation.retirement_records_validate(existing + [rec], claim["token"])
        if not self.path.exists():
            _write_once(self.path, b"")
            _fsync_dir(self.root)
        self._append(rec)
        return rec

    def _append(self, rec):
        frame = continuation._frame(rec)
        fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND)
        try:
            off = 0
            while off < len(frame):
                n = os.write(fd, frame[off:])
                if n <= 0:
                    raise ValueError("retirement write made no progress")
                off += n
            os.fsync(fd)
        finally:
            os.close(fd)
        _fsync_dir(self.root)
        return rec

    def intent(self, target_update, anchor_path, newest_k_path, newest_k1_path,
               target_manifest_path):
        raise ValueError("standalone JSON anchors are not retirement authority; use intent_from_journal")

    def _no_symlink_ancestors(self, path):
        path = Path(path)
        try:
            rel = path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("retirement path is not trial-relative") from exc
        if any(part in ("", ".", "..") for part in rel.parts):
            raise ValueError("retirement path has an invalid component")
        current = self.root
        for part in rel.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("retirement path has symlink ancestor")
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("retirement path escapes trial root")
        if (self.root / "objects").is_symlink():
            raise ValueError("objects directory is a symlink")

    def _verify_preunlink(self, intent, claim):
        if self._claim()["token"] != claim["token"]:
            raise ValueError("retirement claim changed")
        target = self.root / intent["target_state_path"]
        manifest_path = self.root / intent["target_manifest_path"]
        if manifest_path.is_symlink() or _sha(manifest_path) != intent["target_manifest_sha256"]:
            raise ValueError("target manifest changed")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["paths"]["state"] != intent["target_state_path"]:
            raise ValueError("target path is not the manifest-listed path")
        for key, path_key, sha_key in (
                ("newest_k", "newest_k_state_path", "newest_k_state_sha256"),
                ("newest_k1", "newest_k1_state_path", "newest_k1_state_sha256")):
            p = self.root / intent[path_key]
            self._no_symlink_ancestors(p)
            if p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 or _sha(p) != intent[sha_key]:
                raise ValueError(f"{key} live state changed")
        k = intent["target_update"] + 2
        for update, packet_key, manifest_key, state_key, state_path_key in (
                (k, "newest_k_packet_sha256", "newest_k_manifest_sha256",
                 "newest_k_state_sha256", "newest_k_state_path"),
                (k - 1, "newest_k1_packet_sha256", "newest_k1_manifest_sha256",
                 "newest_k1_state_sha256", "newest_k1_state_path")):
            mp = self.root / "published" / f"{update:03d}.manifest.json"
            self._no_symlink_ancestors(mp)
            if mp.is_symlink() or _sha(mp) != intent[manifest_key]:
                raise ValueError("newest manifest changed")
            mo = json.loads(mp.read_text(encoding="utf-8"))
            if mo["paths"]["state"] != intent[state_path_key]:
                raise ValueError("newest state path differs from manifest")
            if mo["state_file_sha256"] != intent[state_key]:
                raise ValueError("newest state hash differs from manifest")
            pp = self.root / mo["paths"]["stored_scales"]
            self._no_symlink_ancestors(pp)
            if pp.is_symlink() or not pp.is_file() or _sha(pp) != intent[packet_key]:
                raise ValueError("newest packet changed")
        self._no_symlink_ancestors(target)
        if target.is_symlink():
            raise ValueError("retirement target became a symlink")
        if target.exists():
            st = target.stat()
            if (st.st_dev != intent["target_device"] or st.st_ino != intent["target_inode"]
                    or st.st_nlink != intent["target_nlink"] or _sha(target) != intent["target_state_sha256"]):
                raise ValueError("retirement target device/inode/hash changed")
        return target

    def retire(self):
        records = _read(self.path)
        claim = self._claim()
        continuation.retirement_records_validate(records, claim["token"])
        intent = records[-1] if records[-1]["kind"] == "RETIRE_INTENT" else None
        if intent is None:
            return records
        target = self._verify_preunlink(intent, claim)
        if target.exists():
            target.unlink()
        _fsync_dir(target.parent)
        if _sha_file_claim(self._claim()) != _sha_file_claim(claim):
            raise ValueError("claim changed during retirement")
        rec = {"schema": SCHEMA, "seq": len(records) + 1,
               "prev": continuation._sha(records[-1]), "claim": claim["token"],
               "utc": datetime.now(timezone.utc).isoformat(), "kind": "RETIRED",
               **{k: intent[k] for k in FIELDS if k not in ("schema", "seq", "prev", "claim", "utc", "kind")}}
        self._append(rec)
        return _read(self.path)

    def reconcile(self):
        if not self.path.is_file():
            raise ValueError("no retirement journal")
        records = _read(self.path)
        continuation.retirement_records_validate(records, self._claim()["token"])
        return self.retire()


def _sha_file_claim(claim):
    return hashlib.sha256(json.dumps(claim, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def target_manifest_obj_path(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return obj["paths"]["state"]
