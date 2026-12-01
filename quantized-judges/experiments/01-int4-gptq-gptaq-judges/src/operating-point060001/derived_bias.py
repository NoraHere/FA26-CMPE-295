"""Pure-CPU derived-artifact binding for the one BF16 operating-point bias."""
import copy
import hashlib
import json
import math
import struct
from pathlib import Path

TARGET = "model.layers.35.self_attn.v_proj.bias"
TARGET_BYTES = 512
TARGET_SHAPE = [256]
CONTRACT_SHA256 = "5405ae24f1cfce41cd86850062ac66f0a0ee3921f38ad62ef951173b1aff4ba6"
EXPECTED_TENSORS = 1190
EXPECTED_BIASES = 108
NON_MODEL_FILES = ("chat_template.jinja", "config.json",
                   "generation_config.json", "quantize_config.json",
                   "quant_log.csv", "tokenizer.json",
                   "tokenizer_config.json")


def _sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _parse(path):
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("safetensors header truncated")
    n = struct.unpack("<Q", raw[:8])[0]
    if n <= 0 or n > len(raw) - 8:
        raise ValueError("safetensors header length invalid")
    header_raw = raw[8:8 + n]
    header = json.loads(header_raw)
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return raw, header_raw, header, 8 + n, tensors


def _layout(tensors):
    return {name: {"dtype": v.get("dtype"), "shape": v.get("shape"),
                   "data_offsets": v.get("data_offsets")}
            for name, v in tensors.items()}


def bias_names():
    return [f"model.layers.{layer}.self_attn.{kind}_proj.bias"
            for layer in range(36) for kind in ("q", "k", "v")]


def _bf16_values(block):
    if len(block) != TARGET_BYTES:
        raise ValueError("target block is not 512 bytes")
    vals = []
    for u in struct.unpack("<256H", block):
        val = struct.unpack("<f", struct.pack("<I", u << 16))[0]
        if not math.isfinite(val):
            raise ValueError("nonfinite BF16 target")
        vals.append(val)
    return vals


def _config_check(directory, expected):
    actual = {p.name for p in Path(directory).iterdir()
              if p.is_file() and not p.name.endswith(".safetensors")}
    if actual != set(expected):
        raise ValueError("candidate non-model file set differs from report")
    hashes = {name: _sha_file(Path(directory) / name) for name in expected}
    if hashes != expected:
        raise ValueError("candidate non-model config hashes differ from report")


def verify_candidate(parent_path, candidate_path, report, label):
    if not isinstance(report, dict) or report.get("contract_sha256") != CONTRACT_SHA256:
        raise ValueError("preparation report contract SHA differs")
    if report.get("target") != TARGET or report.get("target_dtype") != "BF16" or \
            report.get("target_shape") != TARGET_SHAPE:
        raise ValueError("preparation report target identity differs")
    arms = {a.get("label"): a for a in report.get("arms", [])
            if isinstance(a, dict)}
    if set(arms) != {"alpha005", "alpha010", "alpha020"}:
        raise ValueError("preparation report arm set differs")
    arm = arms.get(label)
    if arm is None:
        raise ValueError("arm has no frozen preparation entry")
    parent_raw, parent_header_raw, _, parent_start, parent_tensors = _parse(parent_path)
    cand_raw, cand_header_raw, _, cand_start, cand_tensors = _parse(candidate_path)
    if parent_header_raw != cand_header_raw:
        raise ValueError("safetensors header bytes changed")
    if _layout(parent_tensors) != _layout(cand_tensors):
        raise ValueError("safetensors tensor layouts changed")
    if len(parent_tensors) != EXPECTED_TENSORS or len(cand_tensors) != EXPECTED_TENSORS:
        raise ValueError("tensor count is not 1190")
    if set(parent_tensors) != set(cand_tensors) or \
            not set(bias_names()).issubset(parent_tensors):
        raise ValueError("108-bias complement/name set differs")
    if TARGET not in cand_tensors:
        raise ValueError("target tensor absent")
    target = cand_tensors[TARGET]
    if target.get("dtype") != "BF16" or target.get("shape") != TARGET_SHAPE:
        raise ValueError("target dtype/shape differs")
    rel, end = target.get("data_offsets", [None, None])
    if not isinstance(rel, int) or not isinstance(end, int) or end - rel != TARGET_BYTES:
        raise ValueError("target slot is not 512 bytes")
    offset = cand_start + rel
    if offset != report.get("tensor_offset"):
        raise ValueError("target tensor offset differs from report")
    if parent_start + parent_tensors[TARGET]["data_offsets"][0] != offset:
        raise ValueError("parent/candidate target offsets differ")
    parent_block = parent_raw[offset:offset + TARGET_BYTES]
    cand_block = cand_raw[offset:offset + TARGET_BYTES]
    if len(parent_block) != TARGET_BYTES or len(cand_block) != TARGET_BYTES:
        raise ValueError("target slot outside file")
    if _sha_bytes(parent_block) != report.get("parent_bias_sha256"):
        raise ValueError("parent target raw SHA differs from report")
    if _sha_bytes(cand_block) != arm.get("patch_sha256"):
        raise ValueError("candidate target raw SHA differs from report")
    parent_sha, cand_sha = _sha_file(parent_path), _sha_file(candidate_path)
    if parent_sha not in set((report.get("source_file_hashes") or {}).values()):
        raise ValueError("parent full SHA is not in report source hashes")
    if cand_sha != arm.get("model_sha256") or \
            len(cand_raw) != arm.get("model_bytes") or \
            len(parent_raw) != len(cand_raw):
        raise ValueError("candidate full SHA/size differs from report")
    complement = hashlib.sha256(parent_raw[:offset] + parent_raw[offset + TARGET_BYTES:]).hexdigest()
    cand_complement = hashlib.sha256(cand_raw[:offset] + cand_raw[offset + TARGET_BYTES:]).hexdigest()
    if complement != cand_complement:
        raise ValueError("bytes outside target slot changed")
    if complement != arm.get("complement_sha256") or \
            arm.get("full_complement_equal") is not True:
        raise ValueError("complement hash differs from report")
    parent_vals, cand_vals = _bf16_values(parent_block), _bf16_values(cand_block)
    changed_entries = sum(a != b for a, b in zip(parent_vals, cand_vals))
    changed_bytes = sum(a != b for a, b in zip(parent_block, cand_block))
    maximum = max(abs(a - b) for a, b in zip(parent_vals, cand_vals))
    delta_norm = math.sqrt(math.fsum((a - b) ** 2
                                     for a, b in zip(parent_vals, cand_vals)))
    ratio = delta_norm / report["r"]
    if changed_entries <= 0 or changed_entries != arm.get("changed_entries"):
        raise ValueError("changed entry count differs from report")
    if changed_bytes != arm.get("changed_bytes"):
        raise ValueError("changed byte count differs from report")
    if maximum != arm.get("maximum_absolute_change"):
        raise ValueError("maximum absolute change differs from report")
    if not math.isclose(ratio, arm.get("actual_delta_norm_ratio"),
                        rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("actual delta norm ratio differs from report")
    if _sha_bytes(cand_block) == _sha_bytes(parent_block):
        raise ValueError("candidate target is not distinct from parent")
    _config_check(Path(candidate_path).parent, arm.get("configuration_hashes") or {})
    _config_check(Path(parent_path).parent, arm.get("configuration_hashes") or {})
    return {
        "label": label, "target": TARGET, "target_bytes": TARGET_BYTES,
        "tensor_offset": offset, "parent_full_sha256": parent_sha,
        "candidate_full_sha256": cand_sha,
        "parent_target_sha256": _sha_bytes(parent_block),
        "candidate_target_sha256": _sha_bytes(cand_block),
        "changed_entries": changed_entries, "changed_bytes": changed_bytes,
        "actual_delta_norm_ratio": ratio,
        "maximum_absolute_change": maximum,
        "complement_sha256": complement,
        "full_complement_equal": True,
        "all1190_tensor_layouts_preserved": True,
        "other1189_tensor_payloads_unchanged": True,
        "configuration_hashes": arm.get("configuration_hashes"),
    }


def derive_expected_replacements(parent_replacements, target_raw_sha256):
    if not isinstance(parent_replacements, list) or \
            len(parent_replacements) != EXPECTED_BIASES:
        raise ValueError("parent export proof does not contain exactly108 biases")
    if not isinstance(target_raw_sha256, str) or len(target_raw_sha256) != 64:
        raise ValueError("derived target raw SHA invalid")
    out = []
    found = 0
    names = set()
    for row in parent_replacements:
        if not isinstance(row, dict) or "name" not in row or "source" not in row:
            raise ValueError("parent replacement row schema differs")
        name, source = row["name"], row["source"]
        if not isinstance(name, str) or name in names:
            raise ValueError("duplicate/invalid parent bias name")
        names.add(name)
        if not isinstance(source, dict) or \
                set(source) != {"dtype", "shape", "raw_sha256", "payload_bytes"}:
            raise ValueError("parent replacement source schema differs")
        projected = {"name": name, "source": copy.deepcopy(source)}
        if name == TARGET:
            found += 1
            if source["dtype"] != "torch.bfloat16" or \
                    source["shape"] != TARGET_SHAPE or \
                    source["payload_bytes"] != TARGET_BYTES:
                raise ValueError("target parent source fact differs")
            projected["source"]["raw_sha256"] = target_raw_sha256
        out.append(projected)
    if found != 1 or names != set(bias_names()):
        raise ValueError("derived expectation does not cover the exact108 biases")
    return out
