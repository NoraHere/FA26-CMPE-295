"""One-allocation A100 guard; replaces only the old physical-index assertion."""
import os
import socket
import subprocess


A100_NAME = "NVIDIA A100-PCIE-40GB"
A100_MEMORY_BYTES = 42405855232
A100_CAPABILITY = [8, 0]
HOSTS = ("cs001", "cs001.hpc.coe")


def _inventory():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name",
         "--format=csv,noheader,nounits"], text=True)
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        index, uuid, name = [part.strip() for part in line.split(",", 2)]
        rows.append({"index": index, "uuid": uuid, "name": name})
    return out, rows


def _one_token(value, label):
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"{label} is missing")
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) != 1:
        raise RuntimeError(f"{label} must identify exactly one GPU")
    return parts[0]


def _canonical_uuid(value):
    text = str(value).strip()
    if text.startswith("GPU-"):
        text = text[4:]
    return text.lower()


def _resolve(token, inventory):
    token_uuid = _canonical_uuid(token)
    matches = [row for row in inventory
               if token == row["index"] or token == row["uuid"] or
               token_uuid == _canonical_uuid(row["uuid"])]
    if len(matches) != 1:
        raise RuntimeError(
            f"allocated GPU token {token!r} is absent or non-unique in inventory")
    return matches[0]


def resolve_allocation(slurm_job_gpus, cuda_visible, inventory, torch_uuids,
                       torch_count, device_name, capability, total_memory,
                       job_id, hostname):
    if not job_id:
        raise RuntimeError("SLURM_JOB_ID is required")
    if hostname not in HOSTS:
        raise RuntimeError("hostname is not the accepted cs001 allocation host")
    token = _one_token(slurm_job_gpus, "SLURM_JOB_GPUS")
    allocated = _resolve(token, inventory)
    if torch_count != 1 or len(torch_uuids) != 1:
        raise RuntimeError("exactly one visible Torch device is required")
    allocated_canonical = _canonical_uuid(allocated["uuid"])
    torch_canonical = _canonical_uuid(torch_uuids[0])
    if torch_canonical != allocated_canonical:
        raise RuntimeError("allocated UUID differs from logical cuda:0 UUID")
    visible = None
    visible_representation = None
    if cuda_visible is not None and str(cuda_visible).strip():
        visible_token = _one_token(cuda_visible, "CUDA_VISIBLE_DEVICES")
        try:
            visible = _resolve(visible_token, inventory)
        except RuntimeError:
            visible = None
        if visible is not None:
            if _canonical_uuid(visible["uuid"]) != allocated_canonical:
                if visible_token == "0" and torch_count == 1 and \
                        torch_canonical == allocated_canonical:
                    visible = None
                    visible_representation = "logical_renumbered_cuda0"
                else:
                    raise RuntimeError("CUDA_VISIBLE_DEVICES differs from allocation")
            else:
                visible_representation = "host_index_or_uuid"
        elif visible_token == "0" and torch_count == 1:
            # cgroup/container renumbering: logical cuda:0 is the allocated GPU.
            visible_representation = "logical_renumbered_cuda0"
        else:
            raise RuntimeError("CUDA_VISIBLE_DEVICES cannot be resolved")
    if str(device_name) != A100_NAME:
        raise RuntimeError("visible device is not the fixed A100-PCIE-40GB profile")
    if list(capability) != A100_CAPABILITY:
        raise RuntimeError("visible device capability is not A100 SM80")
    if int(total_memory) != A100_MEMORY_BYTES:
        raise RuntimeError("visible A100 memory differs from fixed profile")
    return {"job_id": job_id, "hostname": hostname,
            "slurm_job_gpus_raw": slurm_job_gpus,
            "cuda_visible_devices_raw": cuda_visible,
            "allocated_physical_index": allocated["index"],
            "allocated_uuid": allocated["uuid"],
            "allocated_uuid_canonical": allocated_canonical,
            "visible_uuid": allocated["uuid"] if visible is None else visible["uuid"],
            "visible_uuid_canonical": (
                allocated_canonical if visible is None
                else _canonical_uuid(visible["uuid"])),
            "visible_representation": visible_representation,
            "torch_logical_index": 0,
            "torch_uuid": str(torch_uuids[0]),
            "torch_uuid_canonical": torch_canonical,
            "torch_device_count": torch_count,
            "device_name": device_name, "capability": list(capability),
            "total_memory_bytes": int(total_memory),
            "inventory": inventory,
            "no_environment_mutation": True}


def guard(torch, inventory=None, health=True, evidence=None):
    """Validate allocation, then run the unchanged numerical BF16 health body."""
    evidence = {} if evidence is None else evidence
    raw_env = {key: os.environ.get(key) for key in
               ("SLURM_JOB_ID", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES")}
    evidence["env_before"] = dict(raw_env)
    if inventory is None:
        inventory_raw, inv = _inventory()
    elif isinstance(inventory, dict):
        inventory_raw = inventory.get("raw")
        inv = inventory.get("rows", [])
    else:
        inventory_raw, inv = None, inventory
    evidence["inventory_raw"] = inventory_raw
    evidence["inventory_rows"] = inv
    evidence["stage"] = "resolve"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    count = torch.cuda.device_count()
    uuids = [str(torch.cuda.get_device_properties(i).uuid) for i in range(count)]
    props = torch.cuda.get_device_properties(0)
    facts = resolve_allocation(
        raw_env["SLURM_JOB_GPUS"], raw_env["CUDA_VISIBLE_DEVICES"], inv,
        uuids, count, torch.cuda.get_device_name(0),
        list(torch.cuda.get_device_capability(0)),
        int(props.total_memory), raw_env["SLURM_JOB_ID"], socket.gethostname())
    facts["inventory_raw"] = inventory_raw
    facts["inventory_rows"] = inv
    evidence.update(facts)
    evidence["stage"] = "numerical_health"
    if not health:
        evidence["status"] = "passed"
        return facts
    left = torch.randn(8, 8, device="cuda:0", dtype=torch.bfloat16)
    right = torch.randn(8, 8, device="cuda:0", dtype=torch.bfloat16)
    product = left @ right
    torch.cuda.synchronize()
    if not bool(torch.isfinite(product).all()):
        raise RuntimeError("CUDA health matmul produced nonfinite values")
    free, total = torch.cuda.mem_get_info()
    properties = torch.cuda.get_device_properties(0)
    facts["health"] = {"name": torch.cuda.get_device_name(0),
                       "uuid": str(getattr(properties, "uuid", "")),
                       "free_bytes": int(free), "total_bytes": int(total)}
    if _canonical_uuid(facts["health"]["uuid"]) != \
            facts["allocated_uuid_canonical"]:
        raise RuntimeError("post-health UUID differs from allocation")
    facts["health"]["uuid_canonical"] = _canonical_uuid(
        facts["health"]["uuid"])
    facts["env_after"] = {key: os.environ.get(key) for key in raw_env}
    if facts["env_after"] != raw_env:
        raise RuntimeError("environment changed during allocation guard")
    evidence.update(facts)
    evidence["stage"] = "complete"
    evidence["status"] = "passed"
    return facts
