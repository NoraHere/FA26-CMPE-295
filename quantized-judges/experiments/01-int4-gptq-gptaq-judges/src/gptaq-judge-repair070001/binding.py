"""New-parent child binding, reusing 060 low-level byte arithmetic."""
import hashlib
import importlib.util
import math
import struct
from pathlib import Path

TARGET = "model.layers.35.self_attn.v_proj.bias"
TARGET_BYTES = 512
TARGET_SHAPE = [256]
CONTRACT_SHA256 = "714983756a945698d0e58a01c7c89e10cf89c7b10f5c342323213e0daacea345"
LABELS = ("W05", "W10", "W20")


def _load_060_derived():
    path = Path(__file__).resolve().parent.parent / "operating-point060001" / "derived_bias.py"
    spec = importlib.util.spec_from_file_location("repair070_060_derived", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


db = _load_060_derived()


def _sha(path):
    return db._sha_file(path)


def verify_child(parent_path, candidate_path, report, label):
    if not isinstance(report, dict) or report.get("contract_sha256") != CONTRACT_SHA256:
        raise ValueError("070 preparation report contract SHA differs")
    if report.get("target") != TARGET or report.get("target_dtype") != "BF16" or \
            report.get("target_shape") != TARGET_SHAPE:
        raise ValueError("070 preparation report target differs")
    arms = {a.get("label"): a for a in report.get("arms", [])
            if isinstance(a, dict)}
    if set(arms) != set(LABELS):
        raise ValueError("070 preparation report arm labels differ")
    arm = arms.get(label)
    if arm is None:
        raise ValueError("arm has no frozen 070 preparation entry")
    parent_raw, parent_header, _, parent_start, parent_tensors = db._parse(parent_path)
    cand_raw, cand_header, _, cand_start, cand_tensors = db._parse(candidate_path)
    if parent_header != cand_header:
        raise ValueError("child safetensors header bytes changed")
    if db._layout(parent_tensors) != db._layout(cand_tensors):
        raise ValueError("child tensor layouts changed")
    if len(parent_tensors) != 1190 or len(cand_tensors) != 1190:
        raise ValueError("child tensor count is not 1190")
    if set(parent_tensors) != set(cand_tensors) or \
            not set(db.bias_names()).issubset(parent_tensors):
        raise ValueError("child 108-bias complement differs")
    target = cand_tensors[TARGET]
    if target.get("dtype") != "BF16" or target.get("shape") != TARGET_SHAPE:
        raise ValueError("child target dtype/shape differs")
    rel, end = target.get("data_offsets", [None, None])
    if not isinstance(rel, int) or not isinstance(end, int) or end - rel != TARGET_BYTES:
        raise ValueError("child target slot is not 512 bytes")
    offset = cand_start + rel
    if offset != report.get("tensor_offset"):
        raise ValueError("child target offset differs from report")
    if parent_start + parent_tensors[TARGET]["data_offsets"][0] != offset:
        raise ValueError("parent/child target offsets differ")
    parent_block = parent_raw[offset:offset + TARGET_BYTES]
    cand_block = cand_raw[offset:offset + TARGET_BYTES]
    if db._sha_bytes(parent_block) != report.get("parent_bias_sha256"):
        raise ValueError("parent target raw SHA differs from report")
    if db._sha_bytes(cand_block) != arm.get("patch_sha256"):
        raise ValueError("child target raw SHA differs from report")
    parent_sha, cand_sha = _sha(parent_path), _sha(candidate_path)
    if parent_sha not in set((report.get("source_file_hashes") or {}).values()):
        raise ValueError("parent full SHA is not in report source hashes")
    if cand_sha != arm.get("model_sha256") or \
            len(cand_raw) != arm.get("model_bytes") or \
            len(parent_raw) != len(cand_raw):
        raise ValueError("child full SHA/size differs from report")
    complement = hashlib.sha256(
        parent_raw[:offset] + parent_raw[offset + TARGET_BYTES:]).hexdigest()
    child_complement = hashlib.sha256(
        cand_raw[:offset] + cand_raw[offset + TARGET_BYTES:]).hexdigest()
    if complement != child_complement:
        raise ValueError("bytes outside child target slot changed")
    if complement != arm.get("complement_sha256") or \
            arm.get("full_complement_equal") is not True:
        raise ValueError("child complement differs from report")
    pvals, cvals = db._bf16_values(parent_block), db._bf16_values(cand_block)
    changed_entries = sum(a != b for a, b in zip(pvals, cvals))
    changed_bytes = sum(a != b for a, b in zip(parent_block, cand_block))
    maximum = max(abs(a - b) for a, b in zip(pvals, cvals))
    ratio = math.sqrt(math.fsum((a - b) ** 2
                                for a, b in zip(pvals, cvals))) / report["r"]
    if changed_entries <= 0 or changed_entries != arm.get("changed_entries"):
        raise ValueError("child changed entry count differs")
    if changed_bytes != arm.get("changed_bytes"):
        raise ValueError("child changed byte count differs")
    if maximum != arm.get("maximum_absolute_change"):
        raise ValueError("child maximum change differs")
    if not math.isclose(ratio, arm.get("actual_delta_norm_ratio"),
                        rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("child delta norm ratio differs")
    if db._sha_bytes(cand_block) == db._sha_bytes(parent_block):
        raise ValueError("child target is not distinct from parent")
    db._config_check(Path(candidate_path).parent,
                     arm.get("configuration_hashes") or {})
    db._config_check(Path(parent_path).parent,
                     arm.get("configuration_hashes") or {})
    return {
        "label": label, "target": TARGET, "tensor_offset": offset,
        "parent_full_sha256": parent_sha, "candidate_full_sha256": cand_sha,
        "parent_target_sha256": db._sha_bytes(parent_block),
        "candidate_target_sha256": db._sha_bytes(cand_block),
        "changed_entries": changed_entries, "changed_bytes": changed_bytes,
        "actual_delta_norm_ratio": ratio,
        "maximum_absolute_change": maximum,
        "complement_sha256": complement,
        "full_complement_equal": True,
        "all1190_tensor_layouts_preserved": True,
        "other1189_tensor_payloads_unchanged": True,
        "configuration_hashes": arm.get("configuration_hashes"),
    }
