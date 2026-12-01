"""Forward-only M3 phase planner and bounded call ledger.

Actual model/native work is performed by root-authorized phase runners.  This
module contains no Trainer, optimizer, backward, recovery or fit-entry path.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import struct
import sys
from pathlib import Path

import m3_summary

REQUIRED_REFS = {
    "fit_targets_sha256", "fit_plan_sha256", "reference_sha256",
    "source_hashes", "model_filemap", "bounds_packet_sha256",
    "bounds_payload_sha256", "m1_receipt_sha256", "m2_receipt_sha256",
    "runtime_profile_sha256", "stage_plan_sha256",
}
AUX_CALLS = []  # derived only from actual native helper calls; currently UNKNOWN


def _hex(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != REQUIRED_REFS:
        raise ValueError("worker plan refs differ")
    for key, value in plan.items():
        if key in ("source_hashes", "model_filemap"):
            if not isinstance(value, dict) or not value:
                raise ValueError(f"worker plan {key} invalid")
            for k, v in value.items():
                if not _hex(v):
                    raise ValueError(f"worker plan {key}.{k} invalid")
        elif not _hex(value):
            raise ValueError(f"worker plan {key} invalid")
    if plan["fit_targets_sha256"] != "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84":
        raise ValueError("worker plan FIT hash differs")
    if plan["fit_plan_sha256"] != "7388a833d11e73e4da31be7af1b35f22dbe89908db57c00ca12243c49ffe94b9":
        raise ValueError("worker plan plan hash differs")
    return plan


def build_ledger(plan):
    validate_plan(plan)
    return {"surrogate_full_paths": 2400, "surrogate_repeat_paths": 96,
            "surrogate_paths": 2496, "native_repeat_paths": 96,
            "scored_paths": 2592, "full_tokens": 8400, "full_margins": 1200,
            "repeat_tokens_per_backend": 336, "matched_tokens": 168,
            "matched_margins": 24,
            "auxiliary": [], "auxiliary_status": "UNKNOWN_PENDING_ACTUAL_HELPER_DERIVATION",
            "auxiliary_total": None,
            "ready_for_fit": False}


def validate_reference(ref):
    if not isinstance(ref, dict) or ref.get("kind") != "ROOT_M3_EXISTING_WIKI_NATIVE_FIT_TOKEN_REFERENCE_NO_LABELS":
        raise ValueError("reference kind differs")
    if ref.get("fit_targets_sha256") != "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84":
        raise ValueError("reference FIT hash differs")
    rows = ref.get("rows")
    if not isinstance(rows, list) or len(rows) != 1200:
        raise ValueError("reference rows differ")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"item_id", "problem_id",
                                                     "variant_index", "token_sha256", "score"}:
            raise ValueError("reference row fields differ")
        if row["item_id"] in seen:
            raise ValueError("duplicate reference item")
        seen.add(row["item_id"])
        score = row["score"]
        if not isinstance(score, dict) or set(score) != {"CORRECT", "INCORRECT", "margin"}:
            raise ValueError("reference score fields differ")
        for name, n in (("CORRECT", 3), ("INCORRECT", 4)):
            s = score[name]
            if not isinstance(s, dict) or set(s) != {"logprobs", "sum"}:
                raise ValueError("reference suffix fields differ")
            if (not isinstance(s["logprobs"], list) or len(s["logprobs"]) != n
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v)
                           for v in s["logprobs"])):
                raise ValueError("reference logprobs differ")
            if not isinstance(s["sum"], (int, float)) or not math.isfinite(s["sum"]):
                raise ValueError("reference sum differs")
        if not isinstance(score.get("margin"), (int, float)) or not math.isfinite(score["margin"]):
            raise ValueError("reference margin differs")
    return ref


def validate_input_documents(fit, fit_plan, reference):
    """Pure source-order join; training order is never used for M3 scoring."""
    if not isinstance(fit, dict) or not isinstance(fit.get("rows"), list):
        raise ValueError("FIT document rows differ")
    rows = fit["rows"]
    if len(rows) != 1200:
        raise ValueError("surrogate FIT rows differ")
    ordered = fit_plan.get("ordered_fit_ids")
    repeat_ids = fit_plan.get("qualification_repeat_ids")
    if (not isinstance(ordered, list) or len(ordered) != 1200
            or len(set(ordered)) != 1200):
        raise ValueError("frozen training-order FIT IDs differ")
    source_ids = [r.get("item_id") for r in rows]
    if len(set(source_ids)) != 1200 or set(source_ids) != set(ordered):
        raise ValueError("FIT source IDs differ from frozen training set")
    if (not isinstance(repeat_ids, list) or len(repeat_ids) != 24
            or len(set(repeat_ids)) != 24 or repeat_ids != source_ids[:24]):
        raise ValueError("repeat IDs differ from frozen first 24 source FIT rows")
    validate_reference(reference)
    if [r["item_id"] for r in reference["rows"]] != source_ids:
        raise ValueError("reference rows differ from frozen source order")
    by_id = {}
    for row, ref_row in zip(rows, reference["rows"]):
        compact = json.dumps(row["input_ids"], separators=(",", ":")).encode()
        if hashlib.sha256(compact).hexdigest() != row["token_sha256"]:
            raise ValueError("FIT token hash differs")
        if (ref_row["problem_id"] != row["problem_id"]
                or ref_row["variant_index"] != row["variant_index"]
                or ref_row["token_sha256"] != row["token_sha256"]):
            raise ValueError("FIT/reference token join differs")
        by_id[row["item_id"]] = row
    return rows, repeat_ids, by_id


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _tensor_meta(tensor):
    import torch
    t = tensor.detach().cpu().contiguous()
    return {"sha256": hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "dtype": str(tensor.dtype), "shape": list(tensor.shape)}


def _snapshot_immutable(model, loaded):
    import torch
    params = {name: _tensor_meta(p) for name, p in model.named_parameters()}
    buffers = {name: _tensor_meta(b) for name, b in model.named_buffers()}
    parent = {name: _tensor_meta(t) for name, t in loaded["parent"].items()}
    bounds = {name: {key: _tensor_meta(t) for key, t in b.items()}
              for name, b in loaded["bounds"].items()}
    embed = model.get_submodule("model.embed_tokens").weight
    head = model.get_submodule("lm_head").weight
    return {"parameters": params, "buffers": buffers, "parent": parent,
            "bounds": bounds, "tied_head_alias": head is embed,
            "a_zero": all(not bool(torch.any(v != 0)) for v in loaded["a"].values()),
            "grads_none": all(p.grad is None for p in model.parameters())}


def _snapshot_stored_s16(loaded, scale_core):
    import torch
    receipt = {}
    with torch.no_grad():
        quant_names = set(loaded["quant_names"])
        for name in sorted(loaded["parent"]):
            if not name.endswith(".scales"):
                raise ValueError(f"parent scale key lacks .scales suffix: {name}")
            module_name = name[:-len(".scales")]
            if module_name not in quant_names:
                raise ValueError(f"parent scale key is not a loaded quant module: {name}")
            module = loaded["model"].get_submodule(module_name)
            trusted = module.binding
            if trusted is None or module.a is not loaded["a"][name]:
                raise ValueError(f"trusted binding/a identity differs: {name}")
            if module.parent is not loaded["parent"][name]:
                raise ValueError(f"trusted parent identity differs: {name}")
            if trusted.bounds is not loaded["bounds"][name]:
                raise ValueError(f"trusted bounds identity differs: {name}")
            if (not torch.equal(trusted.parent, module.parent)
                    or trusted.parent.dtype != module.parent.dtype
                    or trusted.parent.shape != module.parent.shape):
                raise ValueError(f"trusted parent bytes differ: {name}")
            stored = scale_core.stored_scale_export(
                trusted.parent, module.a, trusted)
            parent_meta = _tensor_meta(loaded["parent"][name])
            stored_meta = _tensor_meta(stored)
            if stored_meta != parent_meta:
                raise ValueError(f"stored S16 identity differs: {name}")
            receipt[name] = stored_meta
    return receipt


def _check_external_hashes(plan, paths):
    expected = paths.get("file_hashes")
    required = {"fit_targets", "fit_plan", "bounds_packet", "bounds_payload",
                "reference", "runtime_profile"}
    if not isinstance(expected, dict) or set(expected) != required:
        raise ValueError("external file hash labels differ")
    for label, want in expected.items():
        if not _hex(want) or label not in paths:
            raise ValueError(f"external file hash {label} invalid")
        if _sha_file(paths[label]) != want:
            raise ValueError(f"external file hash differs: {label}")
    if expected["fit_targets"] != plan["fit_targets_sha256"]:
        raise ValueError("FIT hash differs from external plan")
    if expected["fit_plan"] != plan["fit_plan_sha256"]:
        raise ValueError("fit-plan hash differs from external plan")
    if expected["bounds_packet"] != plan["bounds_packet_sha256"]:
        raise ValueError("bounds packet hash differs from external plan")
    if expected["bounds_payload"] != plan["bounds_payload_sha256"]:
        raise ValueError("bounds payload hash differs from external plan")
    if expected["reference"] != plan["reference_sha256"]:
        raise ValueError("reference hash differs from external plan")
    if expected["runtime_profile"] != plan["runtime_profile_sha256"]:
        raise ValueError("runtime profile hash differs from external plan")
    inputs = paths.get("input_files")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("input file hash manifest is empty")
    for path, want in inputs.items():
        if not _hex(want) or _sha_file(path) != want:
            raise ValueError(f"input file hash differs: {path}")
    return {str(Path(p).resolve()): want for p, want in inputs.items()}


def _check_model_filemap(plan, paths):
    parent = Path(paths["parent_dir"])
    expected = paths.get("model_filemap")
    if not isinstance(expected, dict) or expected != plan["model_filemap"]:
        raise ValueError("model filemap differs from external plan")
    for name, want in expected.items():
        path = parent / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"model file missing/symlink: {name}")
        if _sha_file(path) != want:
            raise ValueError(f"model file hash differs: {name}")


def _check_source_hashes(plan, paths, modules):
    root_value = os.environ.get("J3_CODE_ROOT") or paths.get("code_root")
    if not root_value:
        raise ValueError("J3_CODE_ROOT is required for source hashes")
    code_root = Path(root_value).resolve()
    if not code_root.is_dir():
        raise ValueError("J3_CODE_ROOT is required for source hashes")
    checked = set()
    for rel, want in plan["source_hashes"].items():
        path = (code_root / rel).resolve()
        if not path.is_file() or not path.is_relative_to(code_root):
            raise ValueError(f"source helper missing: {rel}")
        if _sha_file(path) != want:
            raise ValueError(f"source helper hash differs: {rel}")
        checked.add(path)
    for module in modules:
        path = Path(module.__file__).resolve()
        if path not in checked:
            raise ValueError(f"imported helper absent from plan source hashes: {path}")
    return sorted(str(p) for p in checked)


def _runtime_receipt(torch_module):
    props = torch_module.cuda.get_device_properties(0)
    packages = {}
    for name in ("torch", "transformers", "accelerate", "safetensors", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "torch": str(torch_module.__version__),
            "cuda_runtime": str(torch_module.version.cuda),
            "cudnn": str(torch_module.backends.cudnn.version()),
            "cudnn_version": int(torch_module.backends.cudnn.version()),
            "cudnn_benchmark": bool(torch_module.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch_module.backends.cudnn.deterministic),
            "tf32_matmul": bool(torch_module.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn": bool(torch_module.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch_module.get_float32_matmul_precision(),
            "deterministic": bool(torch_module.are_deterministic_algorithms_enabled()),
            "sdpa": {"cudnn_sdp_enabled": bool(torch_module.backends.cuda.cudnn_sdp_enabled()),
                     "flash_sdp_enabled": bool(torch_module.backends.cuda.flash_sdp_enabled()),
                     "math_sdp_enabled": bool(torch_module.backends.cuda.math_sdp_enabled()),
                     "mem_efficient_sdp_enabled": bool(
                         torch_module.backends.cuda.mem_efficient_sdp_enabled())},
            "autocast": {"cpu": bool(torch_module.is_autocast_cpu_enabled()),
                         "cuda": bool(torch_module.is_autocast_enabled())},
            "device": {"name": props.name, "uuid": str(props.uuid),
                       "capability": [props.major, props.minor],
                       "total_memory": props.total_memory},
            "slurm": {k: os.environ.get(k) for k in
                      ("SLURM_JOB_ID", "SLURMD_NODENAME", "SLURM_JOB_GPUS",
                       "CUDA_VISIBLE_DEVICES")},
            "packages": packages}


def _check_runtime_expectation(receipt, expect):
    if receipt["python"] != expect["python"]:
        raise ValueError("surrogate python differs from frozen profile")
    if receipt["torch"] != expect["torch"]:
        raise ValueError("surrogate torch differs from frozen profile")
    if receipt["cuda_runtime"] != expect["torch_cuda"]:
        raise ValueError("surrogate CUDA runtime differs from frozen profile")
    if receipt["packages"]["transformers"] != expect["transformers"]:
        raise ValueError("surrogate transformers differs from frozen profile")
    if receipt["cudnn_version"] != int(expect["cudnn_version"]):
        raise ValueError("surrogate cuDNN differs from frozen profile")
    if receipt["sdpa"] != expect["sdpa_backend_flags"]:
        raise ValueError("surrogate SDPA flags differ from frozen profile")
    if receipt["deterministic"] is not bool(expect["torch_deterministic_algorithms"]):
        raise ValueError("surrogate deterministic flag differs from frozen profile")
    tf32 = expect["tf32"]
    if (receipt["tf32_matmul"] is not bool(tf32["cuda_matmul_allow_tf32"])
            or receipt["tf32_cudnn"] is not bool(tf32["cudnn_allow_tf32"])
            or receipt["float32_matmul_precision"] != tf32["float32_matmul_precision"]):
        raise ValueError("surrogate TF32 flags differ from frozen profile")
    if receipt["autocast"] != {"cpu": False, "cuda": False}:
        raise ValueError("surrogate autocast differs from frozen profile")
    if receipt["cudnn_benchmark"] or receipt["cudnn_deterministic"]:
        raise ValueError("surrogate cuDNN mode differs from frozen profile")
    gpu = expect["gpu"][0]
    if (receipt["device"]["name"] != gpu["name"]
            or receipt["device"]["capability"] != gpu["capability"]
            or receipt["device"]["total_memory"] != gpu["total_memory_bytes"]):
        raise ValueError("surrogate device differs from frozen profile")
    return True


class _LogitsTap:
    """Read-only wrapper: records the existing call's selected BF16 logits."""

    def __init__(self, model):
        self.model = model
        self.vocab_size = getattr(model, "vocab_size", None)
        self.config = getattr(model, "config", None)
        self.supports_checkpoint = getattr(model, "supports_checkpoint", False)
        self.records = []

    def __call__(self, *args, **kwargs):
        import torch
        out = self.model(*args, **kwargs)
        logits = out.logits
        self.records.append((str(logits.dtype), list(logits.shape),
                             hashlib.sha256(logits.detach().cpu().contiguous()
                                            .view(torch.uint8).numpy().tobytes()).hexdigest()))
        return out


def _observed_fp32(tensor):
    flat = tensor.detach().reshape(-1)
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "device": str(tensor.device),
            "fp32_bits": [struct.unpack("<I", struct.pack("<f", float(v)))[0]
                          for v in flat]}


def _score_row(tap, row, binding, device, checkpoint):
    import causal_score
    before = len(tap.records)
    score = causal_score.score_causal(tap, row["input_ids"], binding, device=device,
                                      checkpoint=checkpoint)
    if len(tap.records) != before + 2:
        raise ValueError("scorer did not make exactly two tapped calls")
    hashes = {"CORRECT": tap.records[before][2], "INCORRECT": tap.records[before + 1][2]}
    return {"item_id": row["item_id"], "problem_id": row["problem_id"],
            "variant_index": row["variant_index"], "token_sha256": row["token_sha256"],
            "suffix": {"CORRECT": [float(v) for v in score["correct_logprobs"]],
                       "INCORRECT": [float(v) for v in score["incorrect_logprobs"]]},
            "margin": float(score["margin"]),
            "correct_sum": float(score["correct_sum"]),
            "incorrect_sum": float(score["incorrect_sum"]),
            "logprobs_meta": {"CORRECT": _observed_fp32(score["correct_logprobs"]),
                              "INCORRECT": _observed_fp32(score["incorrect_logprobs"])},
            "sum_meta": {"correct_sum": _observed_fp32(score["correct_sum"]),
                         "incorrect_sum": _observed_fp32(score["incorrect_sum"])},
            "margin_meta": _observed_fp32(score["margin"]),
            "logits_sha256": hashes,
            "logits_dtype": {"CORRECT": tap.records[before][0],
                             "INCORRECT": tap.records[before + 1][0]},
            "logits_shape": {"CORRECT": tap.records[before][1],
                             "INCORRECT": tap.records[before + 1][1]}}


def surrogate_phase(plan, paths):
    """Actual forward-only surrogate phase; lazy imports occur only here."""
    validate_plan(plan)
    import m3_allocation
    allocation_binding = m3_allocation.produce_surrogate_binding(paths, plan)
    import torch
    helper = Path(os.environ["J3_CODE_ROOT"]) / "j3-allocated-surrogate001"
    if str(helper) not in sys.path:
        sys.path.insert(0, str(helper))
    import allocated_surrogate as surrogate_model
    import allocation_guard
    import causal_score
    import scale_core
    import quant_linear
    if torch.cuda.is_available() is not True:
        raise ValueError("surrogate phase requires an actual CUDA device")
    surrogate_model.set_allocation_observation(allocation_binding["observation"])
    before_inputs = _check_external_hashes(plan, paths)
    _check_model_filemap(plan, paths)
    source_modules = (surrogate_model, allocation_guard, causal_score,
                      scale_core, quant_linear)
    _check_source_hashes(plan, paths, source_modules)
    fit = json.loads(Path(paths["fit_targets"]).read_text(encoding="utf-8"))
    fit_plan = json.loads(Path(paths["fit_plan"]).read_text(encoding="utf-8"))
    reference = json.loads(Path(paths["reference"]).read_text(encoding="utf-8"))
    rows, repeat_ids, by_id = validate_input_documents(fit, fit_plan, reference)
    out = Path(paths["out_dir"])
    out.mkdir(parents=True, exist_ok=False)
    runtime_before = _runtime_receipt(torch)
    profile_doc = json.loads(Path(paths["runtime_profile"]).read_text(encoding="utf-8"))
    expect = profile_doc.get("expect")
    if not isinstance(expect, dict):
        raise ValueError("runtime profile lacks frozen expect block")
    _check_runtime_expectation(runtime_before, expect)
    (out / "runtime_before.json").write_text(json.dumps(runtime_before, sort_keys=True))
    loaded = surrogate_model.load_surrogate(
        paths["parent_dir"], paths["bounds_packet"], paths["bounds_payload"],
        target_device=paths.get("device", "cuda:0"))
    model = loaded["model"]
    quant_names = loaded.get("quant_names")
    counts = loaded.get("counts")
    if not isinstance(quant_names, list) or len(quant_names) != 252:
        raise ValueError("surrogate quantized-module count differs from 252")
    if counts != {"source_tensors": 1190, "quantized_modules": 252,
                  "scale_entries": 21676032, "frozen_biases": 108,
                  "nonquant_bf16_tensors": 182}:
        raise ValueError("surrogate loaded counts differ from frozen profile")
    if sum(t.numel() for t in loaded["parent"].values()) != 21676032:
        raise ValueError("surrogate parent scale entries differ from 21676032")
    if len(model.model.layers) != 36:
        raise ValueError("surrogate decoder layer count differs from 36")
    if not _snapshot_immutable(model, loaded)["a_zero"]:
        raise ValueError("surrogate a must be exactly zero before forward")
    immutable_pre = _snapshot_immutable(model, loaded)
    (out / "immutable_pre.json").write_text(json.dumps(immutable_pre, sort_keys=True))
    if not immutable_pre["tied_head_alias"] or not immutable_pre["grads_none"]:
        raise ValueError("surrogate initial tied/gradient state differs")
    stored_s16_pre = _snapshot_stored_s16(loaded, scale_core)
    (out / "stored_s16_pre.json").write_text(json.dumps(stored_s16_pre, sort_keys=True))
    surrogate_model.configure_checkpointing(model, enabled=False)
    continuation_binding = {"CORRECT": [52320, 44840, 151645],
                            "INCORRECT": [38439, 868, 44840, 151645]}
    tap = _LogitsTap(model)
    full = []
    repeats = []
    try:
        with torch.no_grad():
            for row in rows:
                full.append(_score_row(tap, row, continuation_binding,
                                       paths.get("device", "cuda:0"), False))
                if len(full) % 50 == 0:
                    (out / "surrogate_full.partial.json").write_text(json.dumps(full))
            (out / "surrogate_full.json").write_text(json.dumps(full))
            for checkpoint in (False, True):
                if checkpoint:
                    surrogate_model.configure_checkpointing(model, enabled=True)
                reps = [_score_row(tap, by_id[i], continuation_binding,
                                   paths.get("device", "cuda:0"),
                                   checkpoint) for i in repeat_ids]
                repeats.append(reps)
                (out / f"surrogate_repeat_p{len(repeats)}.json").write_text(
                    json.dumps(reps))
    except BaseException as exc:
        (out / "surrogate_failure.json").write_text(
            json.dumps({"error": repr(exc), "partial_full_rows": len(full),
                        "partial_repeat_passes": len(repeats),
                        "model_calls": len(tap.records)}, sort_keys=True))
        raise
    runtime_after = _runtime_receipt(torch)
    (out / "runtime_after.json").write_text(json.dumps(runtime_after, sort_keys=True))
    immutable_post = _snapshot_immutable(model, loaded)
    (out / "immutable_post.json").write_text(json.dumps(immutable_post, sort_keys=True))
    stored_s16_post = _snapshot_stored_s16(loaded, scale_core)
    (out / "stored_s16_post.json").write_text(json.dumps(stored_s16_post, sort_keys=True))
    if immutable_post != immutable_pre:
        raise RuntimeError("surrogate immutable state changed")
    if stored_s16_post != stored_s16_pre:
        raise RuntimeError("surrogate stored S16 changed")
    _check_model_filemap(plan, paths)
    _check_source_hashes(plan, paths, source_modules)
    if any(_sha_file(path) != want for path, want in before_inputs.items()):
        raise RuntimeError("surrogate input files changed")
    if runtime_after != runtime_before:
        raise RuntimeError("surrogate runtime changed across phase")
    _check_runtime_expectation(runtime_after, expect)
    m3_allocation.revalidate_binding(allocation_binding, paths, plan)
    return {"phase": "surrogate", "full_paths": len(full) * 2,
            "full_tokens": sum(len(r["suffix"][s]) for r in full
                               for s in ("CORRECT", "INCORRECT")),
            "full_margins": len(full), "repeat_paths": sum(len(p) for p in repeats) * 2,
            "repeat_tokens": sum(len(r["suffix"][s]) for p in repeats for r in p
                                 for s in ("CORRECT", "INCORRECT")),
            "model_calls": len(tap.records), "records": len(full),
            "quantized_modules": len(quant_names), "scale_entries": 21676032,
            "frozen_biases": 108, "source_tensors": 1190, "layers": 36,
            "immutable_unchanged": True, "ready_for_fit": False}


def native_phase(plan, paths):
    import m3_native
    merged = dict(plan)
    merged["native_packet_sha256"] = paths["native_packet_sha256"]
    merged["accepted_native_record_sha256"] = paths["accepted_native_record_sha256"]
    native_paths = {k: paths[k] for k in m3_native.PATH_KEYS}
    return m3_native.native_phase(merged, native_paths)


def summarize_files(surrogate_path, cached_path, repeat_path, plan_path,
                    fit_plan_path):
    plan = validate_plan(m3_summary.load_json(plan_path))
    if _sha_file(cached_path) != plan["reference_sha256"]:
        raise ValueError("reference file SHA differs from plan pin")
    cached = m3_summary.load_json(cached_path)
    if not isinstance(cached, dict) or "rows" not in cached:
        raise ValueError("actual reference object is required")
    validate_reference(cached)
    cached = m3_summary.adapt_reference(cached)
    if _sha_file(fit_plan_path) != plan["fit_plan_sha256"]:
        raise ValueError("fit-plan file SHA differs from plan pin")
    fit_plan = m3_summary.load_json(fit_plan_path)
    repeat_ids = fit_plan.get("qualification_repeat_ids")
    if not isinstance(repeat_ids, list) or len(repeat_ids) != 24:
        raise ValueError("fit-plan repeat IDs differ")
    return m3_summary.summarize(m3_summary.load_json(surrogate_path), cached,
                                m3_summary.load_json(repeat_path),
                                plan["stage_plan_sha256"], repeat_ids)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("native", "surrogate", "summarize"))
    parser.add_argument("--plan")
    parser.add_argument("--surrogate")
    parser.add_argument("--cached")
    parser.add_argument("--repeat")
    parser.add_argument("--fit-plan")
    parser.add_argument("--paths")
    args = parser.parse_args(argv)
    if args.phase == "summarize":
        if not args.fit_plan:
            raise ValueError("summarize requires --fit-plan")
        print(json.dumps(summarize_files(args.surrogate, args.cached,
                                         args.repeat, args.plan, args.fit_plan),
                         sort_keys=True))
        return
    if not args.paths:
        raise ValueError("phase requires --paths")
    paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    plan = validate_plan(json.loads(Path(args.plan).read_text(encoding="utf-8")))
    if args.phase == "surrogate":
        print(json.dumps(surrogate_phase(plan, paths), sort_keys=True))
    else:
        print(json.dumps(native_phase(plan, paths), sort_keys=True))


if __name__ == "__main__":
    main()
