"""Hashing, atomic writes and code provenance shared by the Experiment 9 modules.

stdlib only, so the bank builder and the analysis run anywhere (no torch, no GPU).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from qjudge.core.common import CODE

# Files whose content is hashed into every run configuration.  A job that resumes with
# different code must not append to rows scored by other code.
CODE_FILES = (
    "qjudge/exp9_neutral_note/bank.py",
    "qjudge/exp9_neutral_note/score.py",
    "qjudge/exp9_neutral_note/provenance.py",
    "qjudge/exp1_bank/trapbank.py",
    "qjudge/core/judge.py",
    "qjudge/core/common.py",
    "qjudge/core/data.py",
)


def canon_json(obj) -> str:
    """Canonical JSON text: sorted keys, no NaN/Infinity (they are not valid JSON)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def canon_sha256(obj) -> str:
    return hashlib.sha256(canon_json(obj).encode("utf-8")).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def pretty_json(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write via a temp file in the same directory, fsync, then rename over the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: str | Path, obj) -> None:
    atomic_write_text(path, pretty_json(obj))


def create_json_once(path: str | Path, obj) -> bool:
    """Create `path` with `obj` only if it does not exist yet; True if this call created it.

    Two Slurm jobs may start together.  The content is written to a private temp file and
    then hard-linked into place, so a reader never sees a half-written file and exactly one
    creator wins.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.new{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(pretty_json(obj))
        fh.flush()
        os.fsync(fh.fileno())
    try:
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
        except OSError:                      # filesystem without hard links: O_EXCL fallback
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                return False
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(pretty_json(obj))
                fh.flush()
                os.fsync(fh.fileno())
            return True
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode()


def git_state(repo: str | Path = CODE) -> dict:
    """Full commit, whether the tree has uncommitted changes, and a hash of those changes."""
    repo = Path(repo)
    try:
        sha = _git(repo, "rev-parse", "HEAD").strip()
        status = _git(repo, "status", "--porcelain")
        diff = _git(repo, "diff", "HEAD")
    except Exception:
        return {"git_sha": "nogit", "git_dirty": None, "git_diff_sha256": None, "git_status_lines": None}
    return {"git_sha": sha, "git_dirty": bool(status.strip()), "git_diff_sha256": sha256_text(diff),
            "git_status_lines": status.count("\n")}


def code_files_sha256(repo: str | Path = CODE, files=CODE_FILES) -> dict:
    out = {}
    for rel in files:
        p = Path(repo) / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out
