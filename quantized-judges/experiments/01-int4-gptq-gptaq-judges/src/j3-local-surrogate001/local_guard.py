"""Explicit LOCAL_SURROGATE_HPC_NATIVE guard.

This is a new, separate local profile.  It does not read or spoof Slurm
variables, does not use the old C2/A100 allocation dictionary and never calls
the old allocation guard.  A caller must supply a prospective runtime
observation; absent or placeholder evidence is rejected before any model or
checkpoint import.
"""
import hashlib
import json
import os
from pathlib import Path

PROFILE_KIND = "LOCAL_SURROGATE_HPC_NATIVE"
PYTHON_VERSION = "3.11.15"
TORCH_VERSION = "2.14.1+cu130"
TRANSFORMERS_VERSION = "5.20.2"
GPTQMODEL_VERSION = "7.8.0"
CUDA_VERSION = "13.0"
DEVICE_NAME = "NVIDIA GeForce RTX 5070"
CAPABILITY = [12, 0]
NATIVE_MARLIN_REQUIRED = False
SOURCE_PINS = {
    "transformers/models/qwen2/modeling_qwen2.py":
        "1ca484d22356b2efd13ce03faaad818a5fe95d6b374a2192a90709d87b0ec463",
    "transformers/modeling_layers.py":
        "30fb87c5ddbd6634fdd8cb483441d3a94cd9eafe223c45908e35254702516dc2",
    "transformers/modeling_utils.py":
        "553412f58334f65abba617f3b344828698dbf63615e109159fd03dafd3422d38",
    "torch/utils/checkpoint.py":
        "86a3d3ce928f5e302996e5a4f185dd47d42bdfe55021355cec90c37259b89887",
}
PACKAGES = {"torch": TORCH_VERSION, "transformers": TRANSFORMERS_VERSION,
            "gptqmodel": GPTQMODEL_VERSION}
_PLACEHOLDERS = {"", "PENDING", "PENDING_UNUSABLE", "ACTUAL_UUID",
                 "ACTUAL_DRIVER", "ACTUAL_LOCAL_PROFILE"}


def _is_placeholder(value):
    return isinstance(value, str) and (value in _PLACEHOLDERS or
                                       "PENDING" in value)


def canonical_uuid(value):
    """One canonical UUID for Torch/NVML/expected joins; raw values preserved."""
    if not isinstance(value, str):
        raise ValueError("local UUID is not text")
    text = value.strip().lower()
    if text.startswith("gpu-"):
        text = text[4:]
    text = text.replace("-", "")
    if len(text) != 32 or any(c not in "0123456789abcdef" for c in text):
        raise ValueError("local UUID is not a full non-MIG UUID")
    return text


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def load_expected(path):
    """Load the frozen expected local profile; placeholders are unusable."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("kind") != "J3_LOCAL_PROFILE_EXPECTED":
        raise ValueError("local expected profile kind differs")
    for key in ("python", "torch", "transformers", "gptqmodel", "cuda",
                "device_name", "uuid", "driver"):
        value = doc.get(key)
        if not isinstance(value, str) or _is_placeholder(value):
            raise ValueError(f"local expected profile is pending/invalid: {key}")
    if doc["python"] != PYTHON_VERSION or doc["torch"] != TORCH_VERSION or \
            doc["transformers"] != TRANSFORMERS_VERSION or \
            doc["gptqmodel"] != GPTQMODEL_VERSION or doc["cuda"] != CUDA_VERSION:
        raise ValueError("local expected profile version pins differ")
    if doc["device_name"] != DEVICE_NAME:
        raise ValueError("local expected device name differs")
    canonical_uuid(doc["uuid"])
    if not isinstance(doc.get("capability"), list) or \
            doc["capability"] != CAPABILITY:
        raise ValueError("local expected capability differs")
    if not isinstance(doc.get("total_memory_mib"), int) or \
            doc["total_memory_mib"] <= 0:
        raise ValueError("local expected memory is missing")
    if doc.get("source_pins") != SOURCE_PINS:
        raise ValueError("local expected source pins differ")
    if doc.get("packages") != PACKAGES:
        raise ValueError("local expected package pins differ")
    if doc.get("slurm_context") is not False or \
            doc.get("native_marlin_required") is not False:
        raise ValueError("local expected profile context differs")
    return doc


def validate_local_profile(observation, expected=None):
    """Validate a complete prospective local observation; fail closed."""
    if not isinstance(observation, dict):
        raise ValueError("local profile observation is missing")
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURMD_NODENAME"):
        raise ValueError("local profile refuses a Slurm context")
    if observation.get("kind") != PROFILE_KIND:
        raise ValueError("local profile kind differs")
    if observation.get("slurm_context") is not False:
        raise ValueError("local profile must explicitly have no Slurm context")
    if observation.get("native_marlin_required") is not NATIVE_MARLIN_REQUIRED:
        raise ValueError("local profile must not require native Marlin")
    if observation.get("python") != PYTHON_VERSION:
        raise ValueError("local CPython version differs")
    if observation.get("torch") != TORCH_VERSION:
        raise ValueError("local Torch version differs")
    if observation.get("transformers") != TRANSFORMERS_VERSION:
        raise ValueError("local Transformers version differs")
    if observation.get("gptqmodel") != GPTQMODEL_VERSION:
        raise ValueError("local GPTQModel version differs")
    if observation.get("cuda") != CUDA_VERSION:
        raise ValueError("local CUDA version differs")
    if observation.get("device_count") != 1:
        raise ValueError("local profile requires exactly one device")
    if observation.get("device_name") != DEVICE_NAME:
        raise ValueError("local device name differs")
    if observation.get("capability") != CAPABILITY:
        raise ValueError("local capability differs from SM12.0")
    if not isinstance(observation.get("torch_total_memory_bytes"), int) or \
            observation["torch_total_memory_bytes"] <= 0:
        raise ValueError("local Torch total-memory bytes are missing")
    if not isinstance(observation.get("nvml_total_memory_mib"), int) or \
            observation["nvml_total_memory_mib"] <= 0:
        raise ValueError("local NVML total-memory MiB are missing")
    uuid = observation.get("uuid")
    if _is_placeholder(uuid):
        raise ValueError("local GPU UUID is missing")
    canonical_uuid(uuid)
    if _is_placeholder(observation.get("driver")):
        raise ValueError("local driver is missing")
    if observation.get("packages") != PACKAGES:
        raise ValueError("local package pins differ")
    imports = observation.get("source_imports")
    if not isinstance(imports, dict) or set(imports) != set(SOURCE_PINS):
        raise ValueError("local source import map differs")
    for rel, want in SOURCE_PINS.items():
        entry = imports[rel]
        if not isinstance(entry, dict) or not _hex(entry.get("sha256")):
            raise ValueError(f"local source hash missing: {rel}")
        if entry["sha256"] != want:
            raise ValueError(f"local source pin differs: {rel}")
        if not isinstance(entry.get("path"), str) or not Path(entry["path"]).is_file():
            raise ValueError(f"local source path missing: {rel}")
        if _sha_file(entry["path"]) != want:
            raise ValueError(f"local source bytes differ: {rel}")
    flags = observation.get("runtime_flags")
    if not isinstance(flags, dict) or not flags:
        raise ValueError("local runtime flags are missing")
    for key in ("cudnn_benchmark", "cudnn_deterministic", "cuda_autocast_enabled",
                "cpu_autocast_enabled", "torch_deterministic_algorithms"):
        if key not in flags:
            raise ValueError(f"local runtime flag missing: {key}")
    if expected is not None:
        for key in ("python", "torch", "transformers", "gptqmodel", "cuda",
                    "device_name", "driver"):
            if expected.get(key) != observation.get(key):
                raise ValueError(f"local profile differs from frozen expectation: {key}")
        if canonical_uuid(expected["uuid"]) != canonical_uuid(observation["uuid"]):
            raise ValueError("local UUID differs from frozen expectation")
        if expected.get("capability") != observation.get("capability"):
            raise ValueError("local capability differs from frozen expectation")
        if expected.get("total_memory_mib") != observation.get("nvml_total_memory_mib"):
            raise ValueError("local NVML memory differs from frozen expectation")
        if expected.get("source_pins") != SOURCE_PINS:
            raise ValueError("expected local source pins differ")
    observation = dict(observation)
    observation["uuid_canonical"] = canonical_uuid(observation["uuid"])
    return observation


def profile_sha(observation):
    return hashlib.sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest()
