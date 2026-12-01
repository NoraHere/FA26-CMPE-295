"""Narrow pure allocation validator for one visible A100 on cs003.

No CUDA/HF imports and no process/network access.  The M3 worker supplies raw
scheduler/inventory/health observations; this module only checks their joins.
"""
import hashlib
import json

NODE = "cs003"
MODEL = "A100-PCIE-40GB"
MEMORY = 42_405_855_232
SM = 8.0
REQUIRED = {"current_job_id", "current_node", "job_id", "allocated_physical",
            "visible_devices", "inventory", "selected_uuid", "health",
            "stage_plan_sha256", "source_manifest_sha256", "raw_receipt_sha256",
            "expected_stage_plan_sha256", "expected_source_manifest_sha256"}


def _canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def validate(obs):
    if not isinstance(obs, dict) or set(obs) != REQUIRED:
        raise ValueError("allocation observation fields differ")
    if not isinstance(obs["job_id"], str) or not obs["job_id"]:
        raise ValueError("allocation job id missing")
    if obs["current_job_id"] != obs["job_id"]:
        raise ValueError("allocation is stale for current job")
    if obs["current_node"] != NODE or obs["inventory"].get("node") != NODE:
        raise ValueError("allocation node is not cs003")
    physical = obs["allocated_physical"]
    if (not isinstance(physical, list) or len(physical) != 1
            or type(physical[0]) is not int or not 0 <= physical[0] <= 3):
        raise ValueError("allocation must contain exactly one physical GPU")
    visible = obs["visible_devices"]
    if (not isinstance(visible, list) or len(visible) != 1
            or visible[0].get("logical") != 0
            or not isinstance(visible[0].get("uuid"), str)):
        raise ValueError("allocation must expose exactly one logical cuda:0")
    inv = obs["inventory"]
    devices = inv.get("devices")
    if not isinstance(devices, list):
        raise ValueError("allocation inventory devices missing")
    matches = [d for d in devices if d.get("physical_index") == physical[0]]
    if len(matches) != 1:
        raise ValueError("allocated physical index has no unique inventory entry")
    dev = matches[0]
    if dev.get("mig") is not False:
        raise ValueError("MIG allocation is not authorized")
    if dev.get("uuid") != obs["selected_uuid"]:
        raise ValueError("selected UUID does not match allocated physical device")
    if visible[0]["uuid"] != obs["selected_uuid"]:
        raise ValueError("visible cuda:0 UUID does not match allocated UUID")
    health = obs["health"]
    if (not isinstance(health, dict) or health.get("healthy") is not True
            or health.get("model") != MODEL or health.get("memory_bytes") != MEMORY
            or health.get("sm") != SM):
        raise ValueError("allocated device health/profile differs")
    if health.get("uuid") != obs["selected_uuid"]:
        raise ValueError("health UUID does not match allocation")
    for key in ("stage_plan_sha256", "source_manifest_sha256", "raw_receipt_sha256",
                "expected_stage_plan_sha256", "expected_source_manifest_sha256"):
        if not isinstance(obs[key], str) or len(obs[key]) != 64 or any(
                c not in "0123456789abcdef" for c in obs[key]):
            raise ValueError(f"allocation {key} must be 64 lowercase hex")
    if obs["stage_plan_sha256"] != obs["expected_stage_plan_sha256"]:
        raise ValueError("stage plan hash differs from frozen worker expectation")
    if obs["source_manifest_sha256"] != obs["expected_source_manifest_sha256"]:
        raise ValueError("source manifest hash differs from frozen worker expectation")
    receipt = {"schema": "j3-allocation-guard-v1", "job_id": obs["job_id"],
               "node": NODE, "physical_index": physical[0],
               "logical_index": 0, "uuid": obs["selected_uuid"],
               "model": MODEL, "memory_bytes": MEMORY, "sm": SM,
               "stage_plan_sha256": obs["stage_plan_sha256"],
               "source_manifest_sha256": obs["source_manifest_sha256"],
               "raw_receipt_sha256": obs["raw_receipt_sha256"],
               "observation_sha256": hashlib.sha256(_canonical(obs)).hexdigest()}
    receipt["binding_sha256"] = hashlib.sha256(_canonical(receipt)).hexdigest()
    return receipt
