"""Shared helpers: hashing, refuse-overwrite writers, preserved-evaluate loader.

No model/GPU work happens here. Nothing in this module globs for "latest" files;
every path is passed explicitly by the caller.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import math
import os
import platform
import sys
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_ids(ids) -> str:
    """Same recipe as the preserved activations.py: sha256(json.dumps(ids).encode())."""
    return sha256_bytes(json.dumps([int(i) for i in ids]).encode())


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f.read().splitlines() if line.strip()]


def to_jsonable(obj):
    """Recursively convert tensors/numpy/paths to JSON types; non-finite floats -> None."""
    try:
        import torch
    except Exception:  # pragma: no cover - torch always present in target env
        torch = None
    if torch is not None and isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return to_jsonable(obj.item())
        except Exception:
            pass
    return obj


def write_new_json(path, obj, indent: int = 1) -> str:
    """Write JSON to a path that must not exist ('x' mode). Returns sha256 of the bytes."""
    text = json.dumps(to_jsonable(obj), indent=indent, sort_keys=True, allow_nan=False) + "\n"
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return sha256_text(text)


def write_new_jsonl(path, rows) -> str:
    text = "".join(json.dumps(to_jsonable(r), sort_keys=True, allow_nan=False) + "\n" for r in rows)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
    return sha256_text(text)


def require_new_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=False)  # raises FileExistsError: never overwrite
    return p


def load_preserved_evaluate(src_dir):
    """Import the preserved evaluate.py from an explicit directory (read-only use).

    Returns (module, sha256_of_file). The module is used for NUMBER/extract/numeric/
    user_text/load_engine/get_native_model so scoring and engine options are the
    original ones. evaluate.py has no import-time side effects beyond defining ROOT.
    """
    path = Path(src_dir) / "evaluate.py"
    if not path.is_file():
        raise FileNotFoundError(f"preserved evaluate.py not found at {path}")
    spec = importlib.util.spec_from_file_location("preserved_evaluate", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("NUMBER", "numeric", "extract", "user_text", "load_engine", "get_native_model"):
        if not hasattr(module, name):
            raise AttributeError(f"preserved evaluate.py lacks {name}")
    return module, sha256_file(path)


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "VLLM_USE_V1": os.environ.get("VLLM_USE_V1")}
    for name in ("torch", "vllm", "transformers", "safetensors", "numpy"):
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = None
    try:
        import torch
        if torch.cuda.is_available():
            info["device"] = torch.cuda.get_device_name()
    except Exception:
        pass
    return info
