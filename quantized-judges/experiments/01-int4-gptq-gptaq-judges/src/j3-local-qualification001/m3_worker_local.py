"""LOCAL zero-update qualification worker (source preparation).

Numeric scorer/model/loop helpers are imported unchanged from the frozen
m3_worker.py.  Only host/allocation/profile/source plumbing is new.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

CODE = Path(os.environ.get("J3_CODE_ROOT", Path(__file__).resolve().parents[1]))
for folder in ("j3-m3-qualification004", "j3-local-surrogate001",
               "j3-scale-core001", "j3-quant-linear001",
               "j3-causal-core001", "j3-surrogate-model001"):
    if str(CODE / folder) not in sys.path:
        sys.path.insert(0, str(CODE / folder))

import m3_summary
import m3_worker as base
import local_qualification_guard as guard

BASE_KEYS = {
    "fit_targets_sha256", "fit_plan_sha256", "reference_sha256",
    "source_hashes", "model_filemap", "bounds_packet_sha256",
    "bounds_payload_sha256", "m1_receipt_sha256", "m2_receipt_sha256",
    "runtime_profile_sha256", "stage_plan_sha256",
}


def _base_plan(plan):
    return {key: plan[key] for key in BASE_KEYS}


def validate_local_plan(plan):
    guard.validate_plan(plan)
    base.validate_plan(_base_plan(plan))
    if plan["paths"].get("device") != "cuda:0":
        raise ValueError("local paths device differs")
    return plan


def build_ledger(plan):
    return base.build_ledger(_base_plan(plan))


def _sha_file(path):
    return base._sha_file(path)


def _local_observation(torch, expected, nvml):
    import local_guard
    import transformers.models.qwen2.modeling_qwen2 as qwen
    import transformers.modeling_layers as layers
    import transformers.modeling_utils as utils
    import torch.utils.checkpoint as checkpoint
    imports = {}
    for rel, module in (("transformers/models/qwen2/modeling_qwen2.py", qwen),
                        ("transformers/modeling_layers.py", layers),
                        ("transformers/modeling_utils.py", utils),
                        ("torch/utils/checkpoint.py", checkpoint)):
        path = Path(module.__file__).resolve()
        imports[rel] = {"path": str(path), "sha256": _sha_file(path)}
    prop = torch.cuda.get_device_properties(0)
    flags = {
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cuda_autocast_enabled": torch.is_autocast_enabled("cuda"),
        "cpu_autocast_enabled": torch.is_autocast_enabled("cpu"),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
        "allow_bf16_reduced_precision_reduction": getattr(
            torch.backends.cuda.matmul,
            "allow_bf16_reduced_precision_reduction", None),
        "allow_fp16_reduced_precision_reduction": getattr(
            torch.backends.cuda.matmul,
            "allow_fp16_reduced_precision_reduction", None),
    }
    return {
        "kind": local_guard.PROFILE_KIND, "slurm_context": False,
        "native_marlin_required": False,
        "python": platform.python_version(), "torch": str(torch.__version__),
        "transformers": importlib.metadata.version("transformers"),
        "gptqmodel": importlib.metadata.version("gptqmodel"),
        "cuda": str(torch.version.cuda), "device_count": torch.cuda.device_count(),
        "device_name": prop.name,
        "capability": [prop.major, prop.minor],
        "torch_total_memory_bytes": int(prop.total_memory),
        "nvml_total_memory_mib": int(nvml["total_memory_mib"]),
        "uuid": str(prop.uuid), "driver": nvml["driver"],
        "packages": dict(local_guard.PACKAGES), "source_imports": imports,
        "runtime_flags": flags, "nvml_receipt_sha256": "",
    }


def surrogate_phase_local(plan, paths):
    """New host/profile phase; the numeric loop is the frozen worker order."""
    if paths != plan["paths"]:
        raise ValueError("CLI paths differ from plan paths")
    validate_local_plan(plan)
    import local_guard
    import local_surrogate_037 as ls
    import torch
    import causal_score
    import scale_core
    import quant_linear_037
    expected = local_guard.load_expected(plan["expected_local_profile"])
    accepted_a = json.loads(Path(plan["accepted_a_receipt"]).read_text())
    accepted_b = json.loads(Path(plan["accepted_b_receipt"]).read_text())
    nvml = json.loads(Path(plan["nvml_receipt"]).read_text())
    if nvml.get("kind") != "ROOT_NVML_LOCAL_PROFILE_METADATA_ONLY":
        raise ValueError("local NVML receipt kind differs")
    row = [v.strip() for v in nvml["raw_rows"][0].split(",")]
    nvml_view = {"uuid": row[1], "name": row[2], "driver": row[3],
                 "total_memory_mib": int(row[4]),
                 "capability": [int(x) for x in row[6].split(".")]}
    observation = _local_observation(torch, expected, nvml_view)
    observation["nvml_receipt_sha256"] = _sha_file(plan["nvml_receipt"])
    profile = guard.validate_profile(observation, expected, accepted_a, accepted_b)
    ls.set_local_profile(observation, expected)
    if (torch.tensor([1.0], device="cuda:0") * 2).item() != 2.0:
        raise RuntimeError("local CUDA health vector failed")
    torch.cuda.synchronize(0)
    before_inputs = base._check_external_hashes(_base_plan(plan), paths)
    base._check_model_filemap(_base_plan(plan), paths)
    source_modules = (ls, quant_linear_037, local_guard, causal_score,
                      scale_core, base, m3_summary)
    base._check_source_hashes(_base_plan(plan), paths, source_modules)
    fit = json.loads(Path(paths["fit_targets"]).read_text())
    fit_plan = json.loads(Path(paths["fit_plan"]).read_text())
    reference = json.loads(Path(paths["reference"]).read_text())
    rows, repeat_ids, by_id = base.validate_input_documents(
        fit, fit_plan, reference)
    out = Path(paths["out_dir"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "local_profile_pre.json").write_text(
        json.dumps(profile, sort_keys=True))
    loaded = ls.load_surrogate(
        paths["parent_dir"], paths["bounds_packet"], paths["bounds_payload"],
        target_device=paths.get("device", "cuda:0"))
    model = loaded["model"]
    if len(loaded.get("quant_names", [])) != 252 or \
            loaded.get("counts") != {"source_tensors": 1190,
                                     "quantized_modules": 252,
                                     "scale_entries": 21676032,
                                     "frozen_biases": 108,
                                     "nonquant_bf16_tensors": 182}:
        raise ValueError("local surrogate loaded counts differ")
    if sum(t.numel() for t in loaded["parent"].values()) != 21676032:
        raise ValueError("local parent scale entries differ from 21676032")
    if len(model.model.layers) != 36:
        raise ValueError("local surrogate layer count differs")
    if not base._snapshot_immutable(model, loaded)["a_zero"]:
        raise ValueError("local surrogate a is not zero")
    immutable_pre = base._snapshot_immutable(model, loaded)
    (out / "immutable_pre.json").write_text(json.dumps(immutable_pre, sort_keys=True))
    if not immutable_pre["tied_head_alias"] or not immutable_pre["grads_none"]:
        raise ValueError("local surrogate initial tied/gradient state differs")
    stored_pre = base._snapshot_stored_s16(loaded, scale_core)
    (out / "stored_s16_pre.json").write_text(json.dumps(stored_pre, sort_keys=True))
    ls.configure_checkpointing(model, enabled=False)
    continuation = {"CORRECT": [52320, 44840, 151645],
                    "INCORRECT": [38439, 868, 44840, 151645]}
    tap = base._LogitsTap(model)
    full, repeats = [], []
    try:
        with torch.no_grad():
            for row in rows:
                full.append(base._score_row(tap, row, continuation,
                                            paths.get("device", "cuda:0"), False))
                if len(full) % 50 == 0:
                    (out / "surrogate_full.partial.json").write_text(
                        json.dumps(full))
            (out / "surrogate_full.json").write_text(json.dumps(full))
            for checkpoint in (False, True):
                if checkpoint:
                    ls.configure_checkpointing(model, enabled=True)
                reps = [base._score_row(tap, by_id[i], continuation,
                                        paths.get("device", "cuda:0"),
                                        checkpoint) for i in repeat_ids]
                repeats.append(reps)
                (out / f"surrogate_repeat_p{len(repeats)}.json").write_text(
                    json.dumps(reps))
    except BaseException as exc:
        (out / "surrogate_failure.json").write_text(json.dumps({
            "error": repr(exc), "partial_full_rows": len(full),
            "partial_repeat_passes": len(repeats),
            "model_calls": len(tap.records)}, sort_keys=True))
        raise
    observation_after = _local_observation(torch, expected, nvml_view)
    observation_after["nvml_receipt_sha256"] = _sha_file(plan["nvml_receipt"])
    profile_after = guard.validate_profile(
        observation_after, expected, accepted_a, accepted_b)
    if observation_after != observation:
        raise RuntimeError("local runtime/profile changed across phase")
    (out / "local_profile_post.json").write_text(
        json.dumps(profile_after, sort_keys=True))
    immutable_post = base._snapshot_immutable(model, loaded)
    stored_post = base._snapshot_stored_s16(loaded, scale_core)
    (out / "immutable_post.json").write_text(json.dumps(immutable_post, sort_keys=True))
    (out / "stored_s16_post.json").write_text(json.dumps(stored_post, sort_keys=True))
    if immutable_post != immutable_pre or stored_post != stored_pre:
        raise RuntimeError("local surrogate immutable/stored state changed")
    base._check_model_filemap(_base_plan(plan), paths)
    base._check_source_hashes(_base_plan(plan), paths, source_modules)
    if any(_sha_file(path) != want for path, want in before_inputs.items()):
        raise RuntimeError("local qualification inputs changed")
    return {"phase": "local_surrogate", "full_paths": len(full) * 2,
            "full_tokens": sum(len(r["suffix"][s]) for r in full
                               for s in ("CORRECT", "INCORRECT")),
            "full_margins": len(full),
            "repeat_paths": sum(len(p) for p in repeats) * 2,
            "repeat_tokens": sum(len(r["suffix"][s]) for p in repeats for r in p
                                 for s in ("CORRECT", "INCORRECT")),
            "model_calls": len(tap.records), "records": len(full),
            "ready_for_fit": False}


def native_phase(plan, paths):
    raise RuntimeError("local qualification entry refuses native execution")


def summary_projection(plan):
    """The unchanged m3_summary entry consumes only the frozen base refs."""
    return _base_plan(plan)


def summarize_files(surrogate_path, cached_path, repeat_path, plan_path,
                    fit_plan_path, base_plan_path=None):
    full = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if base_plan_path is None:
        out = Path(full["out_dir"])
        if not out.is_dir():
            raise ValueError("summarize requires the completed output directory")
        base_plan_path = out / "summary-base-plan.json"
        base_plan_path.write_text(json.dumps(summary_projection(full),
                                             sort_keys=True))
    projected = json.loads(Path(base_plan_path).read_text(encoding="utf-8"))
    if set(projected) != BASE_KEYS:
        raise ValueError("summary base-plan projection differs")
    return base.summarize_files(surrogate_path, cached_path, repeat_path,
                                base_plan_path, fit_plan_path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("surrogate", "summarize", "native"))
    parser.add_argument("--plan")
    parser.add_argument("--surrogate")
    parser.add_argument("--cached")
    parser.add_argument("--repeat")
    parser.add_argument("--fit-plan")
    parser.add_argument("--paths")
    parser.add_argument("--summary-plan")
    args = parser.parse_args(argv)
    if args.phase == "native":
        native_phase(None, None)
    if args.phase == "summarize":
        if not args.fit_plan:
            raise ValueError("summarize requires --fit-plan")
        print(json.dumps(summarize_files(
            args.surrogate, args.cached, args.repeat, args.plan,
            args.fit_plan, args.summary_plan), sort_keys=True))
        return
    if not args.paths:
        raise ValueError("surrogate requires --paths")
    paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    plan_doc = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if paths != plan_doc.get("paths"):
        raise ValueError("CLI paths differ from plan paths")
    plan = validate_local_plan(plan_doc)
    print(json.dumps(surrogate_phase_local(plan, paths), sort_keys=True))


if __name__ == "__main__":
    main()
