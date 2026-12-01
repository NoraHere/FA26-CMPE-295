"""CPU-only four-arm packet/artifact materialization for native-evidence049.

No Torch/HF/GPTQ/CUDA import.  Native arithmetic/scoring is not implemented
here; this module only binds the frozen 12 down-projection scale tensors to
their parent-linked byte-patch receipts.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

import byte_export

ARMS = ("P", "Dplus", "Dminus", "R")
LAYERS = tuple(range(24, 36))
SUFFIX = ".mlp.down_proj.scales"
NAME_RE = re.compile(r"^model\.layers\.(2[4-9]|3[0-5])\.mlp\.down_proj\.scales$")
SALT = "direct-int4-judge-001|native-evidence049|mixed-sign|"
PACKET_SCHEMA = "j3-native-evidence-packet-v1"
RECEIPT_SCHEMA = "j3-native-evidence-materialization-v1"


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode()


def canonical_names(names):
    names = list(names)
    if len(names) != 12 or len(set(names)) != 12:
        raise ValueError("exactly 12 distinct scale names are required")
    expected = {f"model.layers.{i}{SUFFIX}" for i in LAYERS}
    if set(names) != expected or any(not NAME_RE.fullmatch(n) for n in names):
        raise ValueError("scale names are not the frozen layers 24..35 down_proj set")
    return sorted(names)


def r_factors(names):
    names = canonical_names(names)
    ranked = sorted(names, key=lambda n: (hashlib.sha256(
        (SALT + n).encode("utf-8")).hexdigest(), n))
    return {n: (1.02 if i < 6 else 0.98) for i, n in enumerate(ranked)}


def arm_factors(arm, names):
    names = canonical_names(names)
    if arm == "P":
        return {n: 1.0 for n in names}
    if arm == "Dplus":
        return {n: 1.02 for n in names}
    if arm == "Dminus":
        return {n: 0.98 for n in names}
    if arm == "R":
        return r_factors(names)
    raise ValueError("arm is not P/Dplus/Dminus/R")


def _load_scale_tensor(path, name):
    with safe_open(str(path), framework="np") as f:
        if name not in f.keys():
            raise ValueError(f"parent missing scale tensor: {name}")
        arr = f.get_tensor(name)
    if arr.dtype != np.float16 or arr.ndim != 2:
        raise ValueError(f"scale tensor must be 2D F16: {name}")
    return np.ascontiguousarray(arr)


def _f16_changed(a, b):
    return int(np.count_nonzero(a.view(np.uint16) != b.view(np.uint16)))


def _bf16_bits(values):
    # Reuse the unchanged frozen byte-export cast; no local mirror.
    return byte_export._bf16_bits_from_f16(values)


def materialize_packet(parent_path, parent_sha256, names, arm, output_path,
                       receipt_path):
    names = canonical_names(names)
    parent_path, output_path = Path(parent_path), Path(output_path)
    if _sha(parent_path) != parent_sha256:
        raise ValueError("parent FILE SHA differs")
    if output_path.exists() or Path(receipt_path).exists():
        raise FileExistsError("packet/receipt already exists")
    factors = arm_factors(arm, names)
    tensors, audit = {}, {}
    for name in names:
        s0 = _load_scale_tensor(parent_path, name)
        s = (s0.astype(np.float32) * np.float32(factors[name])).astype(np.float16)
        if not np.all(np.isfinite(s)) or not np.all(s > 0):
            raise ValueError(f"packet scale is not positive finite: {name}")
        if not np.all(20.0 * s.astype(np.float32) >= 19.0 * s0.astype(np.float32)) or \
                not np.all(20.0 * s.astype(np.float32) <= 21.0 * s0.astype(np.float32)):
            raise ValueError(f"packet scale violates exact +/-5% domain: {name}")
        changed = _f16_changed(s0, s)
        effective = int(np.count_nonzero(_bf16_bits(s0) != _bf16_bits(s)))
        unchanged_effective = int(s0.size) - effective
        if changed == 0 or effective == 0:
            raise ValueError(f"prescribed perturbation ineffective: {name}")
        ratio = (s.astype(np.float32) / s0.astype(np.float32))
        if not np.all(np.isfinite(ratio)) or not np.all(s > 0):
            raise ValueError(f"packet realized ratio is invalid: {name}")
        tensors[name] = s
        audit[name] = {"factor": factors[name], "changed_stored": changed,
                       "unchanged_stored": int(s0.size) - changed,
                       "changed_effective_bf16": effective,
                       "unchanged_effective_bf16": unchanged_effective,
                       "realized_relative_min": float(ratio.min()),
                       "realized_relative_max": float(ratio.max()),
                       "shape": list(s.shape)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_path))
    receipt = {
        "schema": RECEIPT_SCHEMA, "arm": arm, "parent_path": str(parent_path),
        "parent_sha256": parent_sha256, "packet_path": str(output_path),
        "packet_sha256": _sha(output_path), "scale_names": names,
        "factors": factors, "tensors": audit,
        "changed_stored_total": sum(v["changed_stored"] for v in audit.values()),
        "changed_effective_bf16_total": sum(v["changed_effective_bf16"] for v in audit.values()),
        "ready_for_native": False,
    }
    Path(receipt_path).parent.mkdir(parents=True, exist_ok=True)
    Path(receipt_path).write_text(json.dumps(receipt, sort_keys=True))
    return receipt


def patch_artifact(parent_artifact, parent_sha256, packet_path, packet_sha256,
                   names, output_artifact, allowed_root):
    import byte_export
    names = canonical_names(names)
    receipt = byte_export.patch_scales(
        parent_artifact, packet_path, output_artifact, parent_sha256,
        packet_sha256, names, allowed_root)
    receipt["schema"] = "j3-native-evidence-artifact-patch-v1"
    receipt["packet_path"] = str(packet_path)
    receipt["output_artifact"] = str(output_artifact)
    receipt["arm_scale_names"] = names
    receipt["ready_for_native"] = False
    return receipt


def authorize_candidate(parent_artifact, parent_sha256, parent_record_path,
                        parent_record_sha256, candidate_artifact,
                        candidate_sha256, patch_receipt, names, arm,
                        materialization_receipt):
    """Candidate auth from parent ancestry + own patch/complement, never prior J2 accept."""
    names = canonical_names(names)
    if arm not in ("Dplus", "Dminus", "R"):
        raise ValueError("native candidate arm must be Dplus/Dminus/R")
    if _sha(parent_artifact) != parent_sha256:
        raise ValueError("parent artifact SHA differs")
    if _sha(parent_record_path) != parent_record_sha256:
        raise ValueError("parent record SHA differs")
    if _sha(candidate_artifact) != candidate_sha256:
        raise ValueError("candidate artifact SHA differs")
    packet_path = Path(patch_receipt.get("packet_path", ""))
    if not isinstance(patch_receipt, dict) or patch_receipt.get("parent_sha256") != parent_sha256 \
            or patch_receipt.get("packet_sha256") != _sha(packet_path) \
            or patch_receipt.get("output_sha256") != candidate_sha256 \
            or patch_receipt.get("scale_names") != names:
        raise ValueError("candidate patch receipt does not bind parent/packet/output")
    if patch_receipt.get("changed_tensors") != 12:
        raise ValueError("candidate patch did not change all 12 tensors")
    if not isinstance(materialization_receipt, dict) or \
            materialization_receipt.get("arm") != arm or \
            materialization_receipt.get("factors") != arm_factors(arm, names) or \
            materialization_receipt.get("packet_sha256") != _sha(packet_path):
        raise ValueError("materialization receipt does not bind arm factors/packet")
    pidx = byte_export.read_index(parent_artifact)
    kidx = byte_export.read_index(candidate_artifact)
    if pidx["header_bytes"] != kidx["header_bytes"] or \
            pidx["file_bytes"] != kidx["file_bytes"]:
        raise ValueError("candidate header/size differs from parent")
    selected = [(pidx["data_start"] + pidx["tensors"][n]["data_offsets"][0],
                 pidx["data_start"] + pidx["tensors"][n]["data_offsets"][1])
                for n in names]
    parent_complement = byte_export._complement_sha(parent_artifact, pidx, selected)
    candidate_complement = byte_export._complement_sha(candidate_artifact, kidx, selected)
    if candidate_complement != parent_complement or \
            patch_receipt.get("nonselected_sha256") != candidate_complement:
        raise ValueError("candidate actual complement differs")
    for name in names:
        pbytes = byte_export.read_tensor_bytes(parent_artifact, name)
        cbytes = byte_export.read_tensor_bytes(candidate_artifact, name)
        kbytes = byte_export.read_tensor_bytes(packet_path, name)
        if cbytes != kbytes or cbytes == pbytes:
            raise ValueError(f"candidate selected bytes differ from packet/parent: {name}")
    return {"parent_artifact_sha256": parent_sha256,
            "parent_record_sha256": parent_record_sha256,
            "candidate_artifact_sha256": candidate_sha256,
            "packet_sha256": _sha(packet_path),
            "nonselected_sha256": candidate_complement,
            "materialization_receipt_sha256": hashlib.sha256(
                _canonical(materialization_receipt)).hexdigest(),
            "arm": arm, "scale_names": names,
            "prior_j2_native_acceptance_claimed": False,
            "fresh_native_proof_required": True, "ready_for_fit": False}


def descriptive(p_rows, t_margins):
    """Existing native margins -> 049 descriptive aggregates; no recomputation."""
    if len(p_rows) != 24 or len(t_margins) != 24:
        raise ValueError("descriptive requires 24 native margins")
    e = [float(r["margin"]) - float(t) for r, t in zip(p_rows, t_margins)]
    b = math.fsum(e) / 24.0
    d = math.fsum((x - b) ** 2 for x in e) / 24.0
    return {"b": b, "D": d,
            "uncentered_mse": math.fsum(x * x for x in e) / 24.0}
