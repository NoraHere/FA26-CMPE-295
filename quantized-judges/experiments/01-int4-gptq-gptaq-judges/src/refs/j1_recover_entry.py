#!/usr/bin/env python3
"""Fail-closed Marlin preload entry for the frozen Job1 core."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

CORE_SHA = "24737823e62107d1bdad9c24994e88d98c599f0b7c4a307caf434104f387bb93"
EXPECTED_BINARY_SHA = "9755ce9528998ca0f0018e10fe31ca5517180e02b0c751f0fb96cad5c0902546"
LIBRARY_FILE = "/home/SJSU_ID/.cache/gptqmodel/torch_extensions/marlin_bf16/25043af1dca4328b/gptqmodel_marlin_bf16_ops.so"
REQUIRED_OPS = ("gptq_marlin_gemm_bf16", "marlin_scratch_sizes",
                "gptq_marlin_repack", "awq_marlin_repack")
ENV_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
            "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "TORCH_CUDA_ARCH_LIST", "MAX_JOBS", "GPTQMODEL_DISABLE_GPTQ_CUDA",
            "PYTHONDONTWRITEBYTECODE", "CUDA_HOME", "LIBRARY_PATH")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_slurm(env):
    if not env.get("SLURM_JOB_ID"):
        raise RuntimeError("SLURM_JOB_ID is required")
    if env.get("SLURM_JOB_GPUS") != "0":
        raise RuntimeError("SLURM_JOB_GPUS must be exactly 0")


def _resolve_manifest(stage, value):
    path = Path(value)
    path = (stage / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(stage):
        raise ValueError("manifest must resolve inside the stage")
    return path


def _preload(torch_module, library_path, expected_sha, required_ops):
    path = Path(library_path)
    if not path.is_file() or _sha256(path) != expected_sha:
        raise RuntimeError("approved Marlin library is missing or has the wrong SHA256")
    try:
        torch_module.ops.load_library(str(path))
    except Exception as exc:
        raise RuntimeError(f"torch.ops.load_library failed: {exc}") from exc
    try:
        namespace = torch_module.ops.gptqmodel_marlin_bf16
    except AttributeError as exc:
        raise RuntimeError("gptqmodel_marlin_bf16 namespace is absent") from exc
    missing = [name for name in required_ops if not hasattr(namespace, name)]
    if missing:
        raise RuntimeError(f"required Marlin ops are missing: {missing}")
    return {"library_path": str(path), "library_sha256": expected_sha,
            "ops": list(required_ops)}


def _profile_matches(fingerprint, expected):
    if not isinstance(fingerprint, dict) or not isinstance(expected, dict) or not expected:
        raise RuntimeError("W4 profile expectation is missing")
    mismatches = {key: (fingerprint.get(key), value)
                  for key, value in expected.items() if fingerprint.get(key) != value}
    if mismatches:
        raise RuntimeError(f"W4 profile mismatches: {sorted(mismatches)}")
    kernel = fingerprint.get("w4_kernel_build_sha256")
    values = kernel if isinstance(kernel, list) else [kernel]
    if values != [EXPECTED_BINARY_SHA]:
        raise RuntimeError("loaded Marlin binary SHA256 differs from the approved binary")
    return True


def _receipt_path(out):
    out = Path(out)
    return out.parent / f"{out.name}.preload.json"


def _write_exclusive(path, payload):
    with open(path, "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
        handle.write("\n")


def _core_args(manifest, arm, out):
    return ["--manifest", str(manifest), "--arm", arm, "--out", str(out)]


def _env_subset(env):
    return {key: env.get(key) for key in ENV_KEYS}


def _probe(ctx, out, torch_module, probe_only):
    health = _gpu_health(torch_module)
    started = time.monotonic()
    preload = _preload(torch_module, LIBRARY_FILE, EXPECTED_BINARY_SHA, REQUIRED_OPS)
    fingerprint = _w4_fingerprint()
    _profile_matches(fingerprint, ctx["profile"].get("w4_expect"))
    receipt = {
        "kind": "marlin_preload_receipt",
        "manifest_sha256": ctx["manifest"]["_manifest_sha256"],
        "core_sha256": CORE_SHA,
        "probe_only": bool(probe_only),
        "preload": preload,
        "fingerprint": fingerprint,
        "preload_seconds": time.monotonic() - started,
        "allocated_gpu": health,
        "env": _env_subset(os.environ),
    }
    _write_exclusive(_receipt_path(out), receipt)
    return receipt


def _gpu_health(torch_module):
    import run_j1
    return run_j1._gpu_health(torch_module)


def _w4_fingerprint():
    import judge_compression_eval_001 as ce
    return ce.w4_package_fingerprint()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fail-closed Job1 recovery entry")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--arm", required=True, choices=("bf16", "w4"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args(argv)
    if args.probe_only and args.arm != "w4":
        parser.error("--probe-only requires --arm w4")
    _check_slurm(os.environ)
    stage = Path(__file__).resolve().parent
    manifest = _resolve_manifest(stage, args.manifest)
    core = stage / "run_j1.py"
    if not core.is_file() or _sha256(core) != CORE_SHA:
        raise RuntimeError("frozen run_j1.py SHA256 differs from the approved core")
    import run_j1
    entry_rel = Path(__file__).resolve().relative_to(stage).as_posix()
    runtime = run_j1._runtime_files(run_j1.ROOT) | {
        "fit_capture.py", "forward_counter.py", entry_rel}
    ctx = run_j1.validate_all(manifest, args.arm, runtime)
    if args.arm == "bf16":
        return run_j1.main(_core_args(manifest, "bf16", args.out))
    import torch
    _probe(ctx, args.out, torch, args.probe_only)
    if args.probe_only:
        return 0
    return run_j1.main(_core_args(manifest, "w4", args.out))


if __name__ == "__main__":
    sys.exit(main())
