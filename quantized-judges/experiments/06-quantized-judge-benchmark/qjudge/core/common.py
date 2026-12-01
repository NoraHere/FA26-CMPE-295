"""Paths, seeding, run manifests, and small IO helpers."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable

# Heavy artifacts (weights, banks, results) live outside git in $QJUDGE_ROOT.
ROOT = Path(os.environ.get("QJUDGE_ROOT", Path.home() / "qjudge"))
CODE = Path(os.environ.get("QJUDGE_CODE", Path(__file__).resolve().parents[2]))

MODELS_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"
BANKS_DIR = ROOT / "banks"
CALIB_DIR = ROOT / "calib"

for _d in (MODELS_DIR, RUNS_DIR, BANKS_DIR, CALIB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Judge roster.  The two sizes are the plan's "size axis"; Qwen3-1.7B/4B replace
# the v1.1 plan's Qwen2.5-1.5B/3B (same family, one tokenizer, newer generation).
JUDGES = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",   # floor anchor (added Oct 2026)
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    # Third size point (added Oct 2026).  A plain local directory: the login node's
    # memory cgroup stalls snapshot_download on a 16 GB repo, so it was fetched
    # with curl.  from_pretrained accepts a path in place of a repo id.
    "qwen3-8b": str(ROOT / "models" / "base" / "Qwen3-8B"),
    # Second family (round 3, grid lottery).  MIT, ungated, fetched with curl.
    "phi-4-mini": str(ROOT / "models" / "base" / "Phi-4-mini-instruct"),
    # Third family (round 3).  Apache-2.0, ungated.  INCORRECT's first token is a
    # generic piece, so label parity may fall back to another pair; see the run log.
    "granite-3.3-8b": str(ROOT / "models" / "base" / "granite-3.3-8b-instruct"),
    # Addendum F families (ungated; exact revision in each directory's .source file).
    "olmo-2-7b": str(ROOT / "models" / "base" / "OLMo-2-1124-7B-Instruct"),
    "mistral-7b": str(ROOT / "models" / "base" / "Mistral-7B-Instruct-v0.3"),
    "falcon3-7b": str(ROOT / "models" / "base" / "Falcon3-7B-Instruct"),
    "yi-1.5-9b": str(ROOT / "models" / "base" / "Yi-1.5-9B-Chat"),
}
# Home quota is full: a job may stage weights on node-local disk (env/stage_model.py)
# and point here; a staged copy wins over the home path of the same name.
if os.environ.get("QJUDGE_LOCAL_MODELS"):
    for _k, _v in list(JUDGES.items()):
        _p = Path(os.environ["QJUDGE_LOCAL_MODELS"]) / Path(_v).name
        if _p.is_dir():
            JUDGES[_k] = str(_p)
GEN_INFAMILY = "Qwen/Qwen3-1.7B"
GEN_NONQWEN = "HuggingFaceTB/SmolLM2-1.7B-Instruct"


def local_model_path(repo_id: str) -> str:
    """Resolve a repo id to its cached snapshot directory, without any network.

    GPU compute nodes here have no outbound network, and some libraries (gptqmodel
    among them) call the hub API to enumerate files even when every byte is already
    cached -- which raises OfflineModeIsEnabled.  Handing them a plain local path
    sidesteps the hub client entirely.
    """
    from huggingface_hub import snapshot_download

    if Path(repo_id).is_dir():
        return repo_id
    return snapshot_download(repo_id=repo_id, local_files_only=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stable_hash(s: str) -> int:
    """Deterministic across processes and Python versions (hash() is not)."""
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:16], 16)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)


def read_json(path: str | Path) -> Any:
    with open(path) as fh:
        return json.load(fh)


def git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(CODE), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "nogit"


@dataclass
class RunManifest:
    """Provenance block written next to every result file.

    The pre-registration in the plan requires that quantization configuration,
    seeds, and the exact code revision be recoverable from the artifact alone.
    """

    stage: str
    seed: int
    started: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    git_rev: str = field(default_factory=git_rev)
    host: str = field(default_factory=platform.node)
    python: str = field(default_factory=lambda: sys.version.split()[0])
    slurm_job: str = field(default_factory=lambda: os.environ.get("SLURM_JOB_ID", "-"))
    gpu: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.gpu:
            try:
                import torch

                if torch.cuda.is_available():
                    p = torch.cuda.get_device_properties(0)
                    self.gpu = f"{p.name} cc{p.major}.{p.minor} {p.total_memory >> 20}MiB"
                    self.extra.setdefault("torch", torch.__version__)
            except Exception:
                self.gpu = "cpu"

    def to_dict(self) -> dict:
        return asdict(self)
