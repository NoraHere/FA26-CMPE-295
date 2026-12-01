"""M3 allocation static precheck and durable binding producer.

Phase 1 (pure, pre-Torch): validates the captured raw allocation inventory
(j3-m3-allocated-inventory-v1), joins it to the CURRENT Slurm/visibility
environment (SLURM_JOB_ID/SLURMD_NODENAME/SLURM_JOB_GPUS/nodelist/
CUDA_VISIBLE_DEVICES and the raw scontrol JobId/NodeList), and joins the
stage plan + source manifest + per-file source hashes to their external SHA
pins and the worker plan — all before torch.  Source-manifest entries must
match plan.source_hashes EXACTLY; stage-plan self entries, escapes outside
J3_CODE_ROOT and missing files are rejected, never skipped.

Phase 2 (post-health): imports torch, runs the NEW
m3_allocation._allocation_health exactly once.  It first checks the live
single visible logical device against the actual allocation (job/node/physical
index/NVML UUID/SKU/VRAM/SM), then executes the frozen run_j1 numeric body
verbatim (two 8x8 BF16 CUDA randn draws, one matmul, synchronize, finite
rejection, mem/properties queries, identical return fields).  The old
j1_recover_entry._gpu_health -> run_j1 physical-0 chain is not called.  The
allocation_guard observation uses the EXACT str(props.uuid), validates from
the READONLY j3-allocated-surrogate001 source set, and records the new helper
source identity.  The binding receipt is written and fsynced BEFORE any
model/preload work.

No HF/GPTQ/CUDA beyond the single corrected health probe; no environment or
visibility mutation anywhere; no tests in this module.
"""
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
from pathlib import Path

CODE_ROOT = Path(os.environ.get("J3_CODE_ROOT", Path(__file__).resolve().parent.parent))
ALLOCATED_SURROGATE_DIR = CODE_ROOT / "j3-allocated-surrogate001"
INVENTORY_SCHEMA = "j3-m3-allocated-inventory-v1"
INVENTORY_KEYS = {"schema", "job_id", "node", "slurm_job_gpus",
                  "cuda_visible_devices", "raw_nvidia_smi", "raw_scontrol_job",
                  "captured_utc"}
ALLOCATION_KEYS = {"raw_inventory", "stage_plan", "source_manifest",
                   "binding_out", "native_binding"}
CSV_COLUMNS = ("index", "uuid", "name", "driver_version",
               "memory_total", "memory_free", "mig_mode")
NVIDIA_PREFIX = "NVIDIA "
MODEL_CLASS = "A100-PCIE-40GB"
MEMORY_BYTES = 42_405_855_232
SM_MAJOR, SM_MINOR = 8, 0
NODE = "cs003"


def _hex(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _class_name(raw):
    """Normalize only the known NVIDIA prefix; preserve the raw name elsewhere."""
    name = str(raw).strip()
    if name.startswith(NVIDIA_PREFIX):
        name = name[len(NVIDIA_PREFIX):].strip()
    return name


def _canonical_uuid(raw):
    """GPU- prefix stripped, hyphens removed, lowercased; exactly 32 hex."""
    value = str(raw).strip()
    if value.startswith("GPU-"):
        value = value[len("GPU-"):]
    value = value.replace("-", "").lower()
    if len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"device UUID is not a canonical 32-hex value: {raw!r}")
    return value


def _bootstrap():
    for sub in (ALLOCATED_SURROGATE_DIR, CODE_ROOT / "j2-native001",
                CODE_ROOT / "refs", CODE_ROOT):
        if str(sub) not in sys.path:
            sys.path.insert(0, str(sub))
    import allocation_guard
    return allocation_guard


def _parse_nvidia_smi(raw, physical_index):
    rows = list(csv.reader(io.StringIO(raw)))
    if len(rows) != 1:
        raise ValueError("raw nvidia-smi CSV must contain exactly one row")
    fields = rows[0]
    if len(fields) != len(CSV_COLUMNS):
        raise ValueError("raw nvidia-smi CSV must have exactly the seven pinned columns")
    row = dict(zip(CSV_COLUMNS, (f.strip() for f in fields)))
    if not row["index"].isdigit() or int(row["index"]) != physical_index:
        raise ValueError("nvidia-smi index differs from the allocated physical index")
    if row["mig_mode"] != "Disabled":
        raise ValueError("allocated device is a MIG instance")
    if _class_name(row["name"]) != MODEL_CLASS:
        raise ValueError("allocated device class differs from A100-PCIE-40GB")
    if not row["uuid"]:
        raise ValueError("allocated device UUID missing")
    _canonical_uuid(row["uuid"])
    return row


def _parse_scontrol(raw, job_id):
    fields = dict(part.strip().split("=", 1) for part in raw.split()
                  if "=" in part)
    if fields.get("JobId") != job_id:
        raise ValueError("raw scontrol JobId differs from the current job")
    if fields.get("NodeList") != NODE:
        raise ValueError("raw scontrol NodeList differs from cs003")


def precheck_allocation(paths, plan):
    """Pure pre-Torch static precheck; no torch import anywhere in here."""
    allocation = paths.get("allocation")
    if not isinstance(allocation, dict) or set(allocation) != ALLOCATION_KEYS:
        raise ValueError("allocation paths differ from the closed five-key contract")
    raw_sha = _sha(allocation["raw_inventory"])
    expected_raw = os.environ.get("J3_ALLOCATION_RAW_SHA256", "")
    if not _hex(expected_raw) or raw_sha != expected_raw:
        raise ValueError("raw allocation inventory SHA differs from J3_ALLOCATION_RAW_SHA256")
    inventory = _load(allocation["raw_inventory"])
    if not isinstance(inventory, dict) or set(inventory) != INVENTORY_KEYS:
        raise ValueError("allocation inventory fields differ")
    if inventory["schema"] != INVENTORY_SCHEMA:
        raise ValueError("allocation inventory schema differs")
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job or str(inventory["job_id"]) != job:
        raise ValueError("allocation inventory job differs from the current job")
    node = os.environ.get("SLURMD_NODENAME", "")
    if not node or str(inventory["node"]) != node:
        raise ValueError("allocation inventory node differs from the current node")
    if node != NODE:
        raise ValueError("allocation node is not cs003")
    nodelist = os.environ.get("SLURM_JOB_NODELIST") or os.environ.get("SLURM_NODELIST", "")
    if nodelist != NODE:
        raise ValueError("live Slurm nodelist is not exactly one cs003 node")
    gpus_env = os.environ.get("SLURM_JOB_GPUS", "")
    if str(inventory["slurm_job_gpus"]) != gpus_env:
        raise ValueError("allocation inventory SLURM_JOB_GPUS differs from the environment")
    parts = [p for p in gpus_env.split(",") if p != ""]
    if (len(parts) != 1 or not parts[0].isdigit() or not 0 <= int(parts[0]) <= 3):
        raise ValueError("allocation must be exactly one physical index in 0..3")
    physical_index = int(parts[0])
    visibility = str(inventory["cuda_visible_devices"])
    if visibility != os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("allocation visibility differs from the current environment")
    _parse_scontrol(inventory["raw_scontrol_job"], job)
    row = _parse_nvidia_smi(inventory["raw_nvidia_smi"], physical_index)
    stage_sha = _sha(allocation["stage_plan"])
    expected_stage = os.environ.get("J3_STAGE_PLAN_SHA256", "")
    if not _hex(expected_stage) or stage_sha != expected_stage:
        raise ValueError("stage plan SHA differs from J3_STAGE_PLAN_SHA256")
    if stage_sha != plan.get("stage_plan_sha256"):
        raise ValueError("stage plan SHA differs from the worker plan pin")
    source_sha = _sha(allocation["source_manifest"])
    expected_source = os.environ.get("J3_STAGE_SOURCE_MANIFEST_SHA256", "")
    if not _hex(expected_source) or source_sha != expected_source:
        raise ValueError("source manifest SHA differs from J3_STAGE_SOURCE_MANIFEST_SHA256")
    stage_plan = _load(allocation["stage_plan"])
    if not isinstance(stage_plan, dict) or not isinstance(
            stage_plan.get("source_manifest"), dict):
        raise ValueError("stage plan source manifest join differs")
    if source_sha != stage_plan["source_manifest"].get("sha256"):
        raise ValueError("source manifest SHA differs from the stage plan join")
    manifest = _load(allocation["source_manifest"])
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("source manifest files map differs")
    stage_plan_path = Path(allocation["stage_plan"]).resolve()
    checked = {}
    checked_paths = {}
    for rel, want in sorted(files.items()):
        if not _hex(want):
            raise ValueError(f"source manifest hash invalid: {rel}")
        actual = (CODE_ROOT / rel).resolve()
        if actual == stage_plan_path:
            raise ValueError("source manifest contains the stage plan itself (self-cycle)")
        if not actual.is_file() or not actual.is_relative_to(CODE_ROOT):
            raise ValueError(f"source manifest file missing/escaping root: {rel}")
        if _sha(actual) != want:
            raise ValueError(f"source manifest file hash differs: {rel}")
        checked[rel] = want
        checked_paths[str(actual)] = want
    if checked != plan.get("source_hashes"):
        raise ValueError("source manifest files differ from the worker plan source hashes")
    return {"raw_inventory_sha256": raw_sha, "job_id": job, "node": node,
            "physical_index": physical_index, "cuda_visible_devices": visibility,
            "nvml_uuid": row["uuid"], "csv_row": row,
            "stage_plan_sha256": stage_sha, "source_manifest_sha256": source_sha,
            "manifest_files": checked, "manifest_paths": checked_paths,
            "slurm_job_gpus": gpus_env,
            "raw_scontrol_job": inventory["raw_scontrol_job"],
            "captured_utc": inventory["captured_utc"]}


def _allocation_health(torch, pre):
    """Current-allocation identity checks, then the frozen numeric health body."""
    if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
        raise ValueError("live CUDA visibility is not exactly one logical device")
    props = torch.cuda.get_device_properties(0)
    if _canonical_uuid(str(props.uuid)) != _canonical_uuid(pre["nvml_uuid"]):
        raise ValueError("live torch device UUID differs from the allocated NVML UUID")
    if _class_name(props.name) != MODEL_CLASS:
        raise ValueError("live device class differs from A100-PCIE-40GB")
    if int(props.total_memory) != MEMORY_BYTES:
        raise ValueError("live device memory differs from 42405855232 bytes")
    if (int(props.major), int(props.minor)) != (SM_MAJOR, SM_MINOR):
        raise ValueError("live device capability differs from SM (8, 0)")
    if torch.cuda.device_count() < 1:
        raise RuntimeError("no visible CUDA device")
    left = torch.randn(8, 8, device="cuda:0", dtype=torch.bfloat16)
    right = torch.randn(8, 8, device="cuda:0", dtype=torch.bfloat16)
    product = left @ right
    torch.cuda.synchronize()
    if not bool(torch.isfinite(product).all()):
        raise RuntimeError("CUDA health matmul produced nonfinite values")
    free, total = torch.cuda.mem_get_info()
    properties = torch.cuda.get_device_properties(0)
    return {"name": torch.cuda.get_device_name(0),
            "uuid": str(getattr(properties, "uuid", "")),
            "free_bytes": int(free), "total_bytes": int(total)}


def _post_health(paths, plan, pre, native_receipt):
    guard = _bootstrap()
    path = Path(guard.__file__).resolve()
    if str(path) not in pre["manifest_paths"] \
            or pre["manifest_paths"][str(path)] != _sha(path):
        raise ValueError(f"imported allocation helper not pinned in the source "
                         f"manifest: {path}")
    import torch
    health = _allocation_health(torch, pre)
    props = torch.cuda.get_device_properties(0)
    torch_uuid = str(props.uuid)
    if health["uuid"] != torch_uuid:
        raise ValueError("health UUID differs from live torch UUID")
    obs = {"current_job_id": pre["job_id"], "current_node": pre["node"],
           "job_id": pre["job_id"], "allocated_physical": [pre["physical_index"]],
           "visible_devices": [{"logical": 0, "uuid": torch_uuid}],
           "inventory": {"node": pre["node"],
                         "devices": [{"physical_index": pre["physical_index"],
                                      "mig": False, "uuid": torch_uuid}]},
           "selected_uuid": torch_uuid,
           "health": {"healthy": True, "model": _class_name(props.name),
                      "memory_bytes": int(props.total_memory),
                      "sm": float(props.major), "uuid": torch_uuid},
           "stage_plan_sha256": pre["stage_plan_sha256"],
           "source_manifest_sha256": pre["source_manifest_sha256"],
           "raw_receipt_sha256": pre["raw_inventory_sha256"],
           "expected_stage_plan_sha256": os.environ["J3_STAGE_PLAN_SHA256"],
           "expected_source_manifest_sha256": os.environ["J3_STAGE_SOURCE_MANIFEST_SHA256"]}
    receipt = guard.validate(obs)
    binding = {"schema": "j3-m3-allocation-binding-v1",
               "mode": "surrogate" if native_receipt is not None else "native",
               "observation": obs, "receipt": receipt,
               "static": {k: pre[k] for k in ("raw_inventory_sha256", "job_id", "node",
                                              "physical_index", "cuda_visible_devices",
                                              "nvml_uuid", "csv_row",
                                              "stage_plan_sha256",
                                              "source_manifest_sha256",
                                              "manifest_files")},
               "live": {"torch_uuid": torch_uuid, "device_name_raw": str(props.name),
                        "capability": [int(props.major), int(props.minor)],
                        "total_memory": int(props.total_memory)},
               "health": health,
               "health_source": {"helper": "m3_allocation._allocation_health",
                                 "source_sha256": _sha(Path(__file__)),
                                 "old_health_called": False},
               "ready_for_fit": False}
    if native_receipt is not None:
        binding["native_binding_sha256"] = _sha(paths["allocation"]["native_binding"])
        for key in ("job_id", "node", "physical_index"):
            if native_receipt["static"][key] != pre[key]:
                raise ValueError(f"native binding {key} differs from current allocation")
        for key in ("nvml_uuid", "stage_plan_sha256", "source_manifest_sha256",
                    "raw_inventory_sha256"):
            if native_receipt["static"][key] != pre[key]:
                raise ValueError(f"native binding {key} differs from current allocation")
        if native_receipt["receipt"].get("uuid") != torch_uuid:
            raise ValueError("native binding torch UUID differs from current device")
    out = Path(paths["allocation"]["binding_out"])
    with out.open("x", encoding="utf-8") as handle:
        json.dump(binding, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    dir_fd = os.open(str(out.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return binding


def produce_native_binding(paths, plan):
    """Native producer: allocation[native_binding] must be None."""
    if paths["allocation"].get("native_binding") is not None:
        raise ValueError("native binding producer must not receive a native receipt")
    pre = precheck_allocation(paths, plan)
    return _post_health(paths, plan, pre, None)


def produce_surrogate_binding(paths, plan):
    """Surrogate producer: requires the native binding receipt joined to env."""
    native_path = paths["allocation"].get("native_binding")
    if not native_path:
        raise ValueError("surrogate binding producer requires the native binding path")
    expected_native = os.environ.get("J3_NATIVE_ALLOCATION_SHA256", "")
    if not _hex(expected_native) or _sha(native_path) != expected_native:
        raise ValueError("native binding SHA differs from J3_NATIVE_ALLOCATION_SHA256")
    native_receipt = _load(native_path)
    if native_receipt.get("schema") != "j3-m3-allocation-binding-v1" or \
            native_receipt.get("mode") != "native":
        raise ValueError("native binding receipt is not a native allocation binding")
    pre = precheck_allocation(paths, plan)
    return _post_health(paths, plan, pre, native_receipt)


def revalidate_binding(binding, paths, plan):
    """Post-requests recheck: pure precheck re-run plus light live joins.

    No second _gpu_health matrix probe and no model call: only the direct
    torch visibility/identity queries compared against the stored receipt.
    """
    if not isinstance(binding, dict) or binding.get("schema") != "j3-m3-allocation-binding-v1":
        raise ValueError("binding receipt schema differs")
    pre = precheck_allocation(paths, plan)
    static = binding["static"]
    for key in ("job_id", "node", "physical_index", "cuda_visible_devices",
                "nvml_uuid", "stage_plan_sha256", "source_manifest_sha256",
                "raw_inventory_sha256"):
        if static[key] != pre[key]:
            raise ValueError(f"current allocation differs from the binding after "
                             f"requests: {key}")
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
        raise ValueError("live CUDA visibility differs after requests")
    if str(torch.cuda.get_device_properties(0).uuid) != binding["receipt"]["uuid"]:
        raise ValueError("live torch UUID differs from the binding receipt after requests")
    guard = _bootstrap()
    if guard.validate(binding["observation"]) != binding["receipt"]:
        raise ValueError("allocation binding changed after requests")
    return True


__all__ = ["precheck_allocation", "produce_native_binding",
           "produce_surrogate_binding", "revalidate_binding"]
