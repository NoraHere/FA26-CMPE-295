"""Explicit LOCAL_SURROGATE_HPC_NATIVE qualification guard.

Host/allocation/profile/source plumbing only.  It does not use m3_allocation,
Slurm, C2 allocation receipts or the old A100 runtime expectation.
"""
import hashlib
import json
import os
from pathlib import Path

PROFILE_KIND = "LOCAL_SURROGATE_HPC_NATIVE"
REQUIRED = {
    "kind", "ready_for_execution",
    "accepted_a_receipt", "accepted_a_receipt_sha256",
    "accepted_b_receipt", "accepted_b_receipt_sha256",
    "expected_local_profile", "expected_local_profile_sha256",
    "nvml_receipt", "nvml_receipt_sha256", "runtime_profile",
    "runtime_profile_sha256", "source_hashes", "fit_targets",
    "fit_targets_sha256", "fit_plan", "fit_plan_sha256", "reference",
    "reference_sha256", "bounds_packet", "bounds_packet_sha256",
    "bounds_payload", "bounds_payload_sha256", "parent_dir",
    "model_filemap", "paths", "out_dir", "device", "m1_receipt_sha256",
    "m2_receipt_sha256", "stage_plan_sha256",
}
PATHS_REQUIRED = {
    "fit_targets", "fit_plan", "reference", "bounds_packet",
    "bounds_payload", "parent_dir", "runtime_profile", "out_dir", "device",
    "file_hashes", "input_files", "model_filemap",
}
PATH_ALIASES = {
    "fit_targets": "fit_targets", "fit_plan": "fit_plan",
    "reference": "reference", "bounds_packet": "bounds_packet",
    "bounds_payload": "bounds_payload", "parent_dir": "parent_dir",
    "runtime_profile": "runtime_profile", "out_dir": "out_dir",
    "device": "device", "model_filemap": "model_filemap",
}
HASH_ALIASES = {
    "fit_targets": "fit_targets_sha256", "fit_plan": "fit_plan_sha256",
    "reference": "reference_sha256",
    "bounds_packet": "bounds_packet_sha256",
    "bounds_payload": "bounds_payload_sha256",
    "runtime_profile": "runtime_profile_sha256",
}
LOCAL_FILE_HASHES = ("accepted_a_receipt", "accepted_b_receipt",
                     "expected_local_profile", "nvml_receipt",
                     "runtime_profile")


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value)


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != REQUIRED:
        raise ValueError("local qualification plan fields differ")
    if plan["kind"] != "J3_LOCAL_ZERO_QUALIFICATION_PLAN":
        raise ValueError("local qualification plan kind differs")
    if plan["ready_for_execution"] is not True:
        raise ValueError("local qualification plan is pending")
    if plan["device"] != "cuda:0":
        raise ValueError("local qualification device must be cuda:0")
    for key in ("accepted_a_receipt_sha256", "accepted_b_receipt_sha256",
                "expected_local_profile_sha256", "nvml_receipt_sha256",
                "runtime_profile_sha256", "fit_targets_sha256",
                "fit_plan_sha256", "reference_sha256",
                "bounds_packet_sha256", "bounds_payload_sha256",
                "m1_receipt_sha256", "m2_receipt_sha256",
                "stage_plan_sha256"):
        if not _hex(plan[key]):
            raise ValueError(f"local qualification hash invalid: {key}")
    paths = plan["paths"]
    if not isinstance(paths, dict) or set(paths) != PATHS_REQUIRED:
        raise ValueError("local qualification paths schema differs")
    for path_key, plan_key in PATH_ALIASES.items():
        if paths[path_key] != plan[plan_key]:
            raise ValueError(f"local qualification path alias differs: {path_key}")
    if paths["device"] != plan["device"] or paths["out_dir"] != plan["out_dir"]:
        raise ValueError("local qualification device/output alias differs")
    if paths["model_filemap"] != plan["model_filemap"]:
        raise ValueError("local qualification model alias differs")
    for label, plan_key in HASH_ALIASES.items():
        if paths["file_hashes"].get(label) != plan[plan_key]:
            raise ValueError(f"local qualification external hash alias differs: {label}")
    if set(paths["file_hashes"]) != set(HASH_ALIASES):
        raise ValueError("local qualification external hash labels differ")
    if not isinstance(paths["input_files"], dict) or not paths["input_files"]:
        raise ValueError("local qualification input file manifest is empty")
    # Root's external-hash helper rechecks FIT/reference/bounds bytes at phase
    # time.  The guard itself binds local receipts/profile/NVML bytes here.
    for path_key in LOCAL_FILE_HASHES:
        path = Path(plan[path_key])
        if not path.is_file() or _sha(path) != plan[path_key + "_sha256"]:
            raise ValueError(f"local qualification input differs: {path_key}")
    if not isinstance(plan["source_hashes"], dict) or not plan["source_hashes"]:
        raise ValueError("local qualification source hash map is empty")
    for rel, want in plan["source_hashes"].items():
        if not _hex(want):
            raise ValueError(f"local qualification source hash invalid: {rel}")
        path = (Path(os.environ["J3_CODE_ROOT"]) / rel).resolve()
        if not path.is_file() or _sha(path) != want:
            raise ValueError(f"local qualification source differs: {rel}")
    if not isinstance(plan["model_filemap"], dict) or not plan["model_filemap"]:
        raise ValueError("local qualification model filemap is empty")
    parent = Path(plan["parent_dir"])
    for rel, want in plan["model_filemap"].items():
        path = (parent / rel).resolve()
        if not path.is_file() or path.is_symlink() or _sha(path) != want:
            raise ValueError(f"local qualification model file differs: {rel}")
    if Path(plan["out_dir"]).exists():
        raise ValueError("local qualification output root already exists")
    if not isinstance(plan["paths"], dict):
        raise ValueError("local qualification paths differ")
    return plan


def validate_profile(observation, expected, accepted_a, accepted_b):
    import local_guard
    local_guard.validate_local_profile(observation, expected)
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURMD_NODENAME"):
        raise ValueError("local qualification refuses a Slurm context")
    for label, receipt, status in (
            ("A", accepted_a, "PASS_LOCAL_INVENTED_TINY_PROOF_A_ONLY"),
            ("B", accepted_b, "PASS_LOCAL_INVENTED_B_ONE_UPDATE")):
        if receipt.get("status") != status:
            raise ValueError(f"accepted {label} receipt status differs")
        if receipt.get("ready_for_fit") is not False:
            raise ValueError(f"accepted {label} receipt overclaims fit")
    a_runtime = accepted_a.get("runtime_after")
    b_runtime = accepted_b.get("runtime_after")
    if not isinstance(a_runtime, dict) or not isinstance(b_runtime, dict):
        raise ValueError("accepted A/B runtime dictionaries are missing")
    if a_runtime != b_runtime:
        raise ValueError("accepted A/B runtime dictionaries differ")
    if observation["runtime_flags"] != a_runtime:
        raise ValueError("live runtime differs from accepted A/B runtime")
    return {"profile": observation, "accepted_runtime": a_runtime,
            "ready_for_fit": False}
