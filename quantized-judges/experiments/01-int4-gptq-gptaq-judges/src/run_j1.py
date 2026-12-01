#!/usr/bin/env python3
"""Job1 integration: strict CPU validation plus one-arm BF16/W4 native judge run."""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "refs"))
sys.path.insert(0, str(ROOT))
import judge_baseline_001 as jb  # noqa: E402
import judge_compression_eval_001 as ce  # noqa: E402
import forward_counter  # noqa: E402
import margin_score  # noqa: E402

CONTRACT = "5ab23da8af0151251ac524f18f6f90c5da5a1d3947bbbe5d8041ddf98731db18"
EOS = 151645
CONTINUATIONS = {"CORRECT": [52320, 44840, 151645],
                 "INCORRECT": [38439, 868, 44840, 151645]}
FIT_ITEMS, SELECT_ITEMS = 1200, 600
FIT_GROUPS, SELECT_GROUPS = 200, 100
CAPTURE_GROUPS, CAPTURE_ITEMS = 32, 192
MAX_CONTEXT, MAX_NEW, SEED, GPU_INDEX = 2048, 16, 295, 0
HEX = re.compile(r"[0-9a-f]{64}\Z")


def _int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _load_json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON constant {value}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject)


def _resolve(root, value):
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _checkpoint_path(value, label):
    if (not isinstance(value, str) or not value or not Path(value).is_absolute()
            or ".." in Path(value).parts):
        raise ValueError(f"{label} must be an absolute path without '..' components")
    return Path(value).resolve()


def _check_hash_map(value, label):
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{label} must be a nonempty hash map")
    for name, digest in value.items():
        if not isinstance(name, str) or not isinstance(digest, str) or not HEX.fullmatch(digest):
            raise ValueError(f"{label} has a malformed entry")
    return value


def validate_binding(binding):
    if not isinstance(binding, dict):
        raise ValueError("receipt_binding must be an object")
    if binding.get("canonical_terminal_eos_id") != EOS:
        raise ValueError("canonical_terminal_eos_id differs from the pin")
    continuations = binding.get("continuations")
    if not isinstance(continuations, dict) or set(continuations) != {"CORRECT", "INCORRECT"}:
        raise ValueError("continuations must contain CORRECT and INCORRECT")
    for name, want in CONTINUATIONS.items():
        if continuations.get(name) != want:
            raise ValueError(f"{name} continuation differs from the pin")
    return {"canonical_terminal_eos_id": EOS,
            "continuations": {name: list(want) for name, want in CONTINUATIONS.items()}}


def validate_items(items, binding):
    if not isinstance(items, list) or len(items) != FIT_ITEMS + SELECT_ITEMS:
        raise ValueError("development_items must contain exactly 1800 rows")
    seen_ids, seen_pairs, groups, group_partition = set(), set(), {}, {}
    partitions, fit_order, select_order = [], [], []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"item {index} is not an object")
        item_id, problem_id = item.get("item_id"), item.get("problem_id")
        partition, variant = item.get("partition"), item.get("variant_index")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"item {index}: invalid item_id")
        if not isinstance(problem_id, str) or not problem_id:
            raise ValueError(f"item {index}: invalid problem_id")
        if partition not in ("FIT", "SELECT"):
            raise ValueError(f"item {index}: partition must be FIT or SELECT")
        if not _int(variant) or variant not in range(1, 7):
            raise ValueError(f"item {index}: variant_index must be 1..6")
        if item_id in seen_ids or (problem_id, variant) in seen_pairs:
            raise ValueError(f"item {index}: duplicate item id or problem/variant")
        if item_id != f"{problem_id}|v{variant}":
            raise ValueError(f"item {index}: item id must be problem_id|v{variant}")
        if type(item.get("audit_correct")) is not bool or item["audit_correct"] is not (variant <= 3):
            raise ValueError(f"item {index}: audit_correct must be bool from variant <= 3")
        text = item.get("text", item.get("prompt"))
        ids = item.get("input_ids")
        if not isinstance(text, str) or not text:
            raise ValueError(f"item {index}: missing text")
        if (not isinstance(ids, list) or not ids
                or any(not _int(token) or token < 0 for token in ids)):
            raise ValueError(f"item {index}: input_ids must be nonempty nonnegative ints")
        if len(ids) + MAX_NEW > MAX_CONTEXT:
            raise ValueError(f"item {index}: prompt plus 16 tokens exceeds max context")
        prompt_sha = item.get("prompt_sha256", item.get("rendered_input_sha256"))
        token_sha = item.get("token_sha256", item.get("prompt_token_sha256"))
        if prompt_sha != jb.sha256_text(text):
            raise ValueError(f"item {index}: text/prompt hash mismatch")
        if token_sha != jb.token_hash(ids):
            raise ValueError(f"item {index}: token hash mismatch")
        if type(item.get("capture_fit")) is not bool:
            raise ValueError(f"item {index}: capture_fit must be bool")
        seen_ids.add(item_id)
        seen_pairs.add((problem_id, variant))
        groups.setdefault(problem_id, set()).add(variant)
        if problem_id in group_partition and group_partition[problem_id] != partition:
            raise ValueError(f"item {index}: group appears in both partitions")
        group_partition[problem_id] = partition
        partitions.append(partition)
        if partition == "FIT" and problem_id not in fit_order:
            fit_order.append(problem_id)
        if partition == "SELECT" and problem_id not in select_order:
            select_order.append(problem_id)
    if partitions != ["FIT"] * FIT_ITEMS + ["SELECT"] * SELECT_ITEMS:
        raise ValueError("items must be 1200 FIT first, then 600 SELECT")
    if len(fit_order) != FIT_GROUPS or len(select_order) != SELECT_GROUPS:
        raise ValueError("expected 200 FIT groups and 100 SELECT groups")
    if any(variants != set(range(1, 7)) for variants in groups.values()):
        raise ValueError("every group must contain variants 1..6")
    capture_groups = set(fit_order[:CAPTURE_GROUPS])
    for index, item in enumerate(items):
        expected = item["partition"] == "FIT" and item["problem_id"] in capture_groups
        if item["capture_fit"] is not expected:
            raise ValueError(f"item {index}: capture_fit differs from the first-32-FIT rule")
    if sum(item["capture_fit"] for item in items) != CAPTURE_ITEMS:
        raise ValueError("capture_fit must cover exactly 192 items")
    validate_binding(binding)
    return {"total": len(items), "fit": FIT_ITEMS, "select": SELECT_ITEMS,
            "fit_groups": len(fit_order), "select_groups": len(select_order),
            "capture_items": CAPTURE_ITEMS}


def validate_old_plan(plan):
    if not isinstance(plan, dict):
        raise ValueError("old_plan must be an object")
    if plan.get("module_sha256") != ce.helper_hashes():
        raise ValueError("old_plan.module_sha256 differs from the current helper sources")
    if plan.get("script_sha256") != jb.sha256_file(ce.__file__):
        raise ValueError("old_plan.script_sha256 differs from the evaluator source")
    original = (plan.get("artifacts") or {}).get("original")
    if not isinstance(original, dict):
        raise ValueError("old_plan lacks artifacts.original")
    _check_hash_map(original.get("file_sha256"), "old_plan original file_sha256")
    if type(original.get("exact_file_set")) is not bool:
        raise ValueError("old_plan original exact_file_set must be bool")
    tokenizer = (plan.get("tokenizer") or {}).get("files_sha256")
    _check_hash_map(tokenizer, "old_plan tokenizer files_sha256")
    return plan


def validate_registry(registry):
    if not isinstance(registry, dict):
        raise ValueError("original W4 registry must be an object")
    if registry.get("kind") != "w4_registration":
        raise ValueError("registry kind is not w4_registration")
    if registry.get("arm") != "original_w4":
        raise ValueError("registry arm is not original_w4")
    if registry.get("lineage") != "original":
        raise ValueError("registry lineage is not original")
    if registry.get("acceptance_kind") != ce.dw.KIND:
        raise ValueError("registry acceptance_kind differs from the derived acceptance kind")
    _check_hash_map(registry.get("saved_files_sha256"), "registry saved_files_sha256")
    if not isinstance(registry.get("model_dir_hint"), str) or not registry["model_dir_hint"]:
        raise ValueError("registry model_dir_hint missing")
    reference = registry.get("reference")
    if (not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
            or not isinstance(reference["path"], str) or not reference["path"]
            or not isinstance(reference["sha256"], str) or not HEX.fullmatch(reference["sha256"])):
        raise ValueError("registry reference must contain path and 64-hex sha256")
    plan_sha = registry.get("plan_sha256")
    if not isinstance(plan_sha, str) or not HEX.fullmatch(plan_sha):
        raise ValueError("registry plan_sha256 must be 64 lowercase hex")
    return registry


def validate_derived_binding(old_plan, old_plan_path, registry):
    if registry["plan_sha256"] != jb.sha256_file(old_plan_path):
        raise ValueError("registry plan_sha256 differs from old-plan.json")
    sealed = (old_plan.get("derived_w4_references") or {}).get("original_w4")
    if not sealed or registry["reference"] != sealed:
        raise ValueError("registry reference differs from old_plan derived_w4_references.original_w4")
    return ce.check_current_derived_registry(old_plan, "original_w4", registry)


def validate_profile_spec(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get("expect"), dict):
        raise ValueError("profile_spec must contain an expect object")
    if "w4_expect" in spec and not isinstance(spec["w4_expect"], dict):
        raise ValueError("profile_spec w4_expect must be an object")
    return spec


def _runtime_files(root):
    root = Path(root).resolve()
    found = set()
    for name, module in sys.modules.items():
        if name.startswith("test_"):
            continue
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str) or not filename:
            continue
        source = Path(filename)
        if not source.is_absolute():
            continue
        try:
            path = source.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if path.suffix == ".py" and path.is_file() and path.is_relative_to(root):
            found.add(path.relative_to(root).as_posix())
    return found


def validate_manifest(path, runtime_files=None):
    manifest_path = Path(path).resolve()
    root = manifest_path.parent
    manifest = _load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    required = ("contract_sha256", "files", "development_items", "old_plan", "registry",
                "profile_spec", "model_dirs", "tokenizer_dir", "receipt_binding", "resource")
    if any(key not in manifest for key in required):
        raise ValueError("manifest lacks required keys")
    if manifest["contract_sha256"] != CONTRACT:
        raise ValueError("contract_sha256 differs from the pin")
    files = manifest["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("manifest files must be a nonempty mapping")
    resolved = {}
    for name, digest in files.items():
        if (not isinstance(name, str) or not name or Path(name).is_absolute()
                or ".." in Path(name).parts):
            raise ValueError("manifest file path is absolute or traverses")
        if not isinstance(digest, str) or not HEX.fullmatch(digest):
            raise ValueError(f"manifest pin for {name} is malformed")
        raw = root / name
        if raw.is_symlink():
            raise ValueError(f"manifest file {name} is a symlink")
        target = raw.resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"manifest file {name} escapes the staging root")
        if not target.is_file() or jb.sha256_file(target) != digest:
            raise ValueError(f"manifest file {name} is missing or hash differs")
        resolved[name] = target
    for key in ("development_items", "old_plan", "registry", "profile_spec"):
        if not isinstance(manifest[key], str) or manifest[key] not in files:
            raise ValueError(f"manifest {key} must name a pinned file")
    if runtime_files:
        missing = sorted(set(runtime_files) - set(files))
        if missing:
            raise ValueError(f"manifest does not pin runtime modules: {missing}")
    model_dirs = manifest["model_dirs"]
    if not isinstance(model_dirs, dict) or set(model_dirs) != {"bf16", "w4"}:
        raise ValueError("model_dirs must contain bf16 and w4")
    if not all(isinstance(model_dirs[key], str) and model_dirs[key] for key in ("bf16", "w4")):
        raise ValueError("model_dirs paths must be nonempty strings")
    if not isinstance(manifest["tokenizer_dir"], str) or not manifest["tokenizer_dir"]:
        raise ValueError("tokenizer_dir must be a nonempty string")
    binding = validate_binding(manifest["receipt_binding"])
    resource = manifest["resource"]
    if (not isinstance(resource, dict) or resource.get("gpu_index") != GPU_INDEX
            or resource.get("max_context") != MAX_CONTEXT or resource.get("seed") != SEED):
        raise ValueError("resource block differs from the frozen resource")
    return {**manifest, "_path": manifest_path, "_root": root, "_files": resolved,
            "_paths": {key: resolved[manifest[key]] for key in
                       ("development_items", "old_plan", "registry", "profile_spec")},
            "_model_dirs": {key: _checkpoint_path(model_dirs[key], f"model_dirs.{key}")
                            for key in ("bf16", "w4")},
            "_tokenizer_dir": _checkpoint_path(manifest["tokenizer_dir"], "tokenizer_dir"),
            "_binding": binding, "_manifest_sha256": jb.sha256_file(manifest_path)}


def validate_all(manifest_path, arm, runtime_files=None):
    manifest = validate_manifest(manifest_path, runtime_files)
    items = _load_json(manifest["_paths"]["development_items"])
    counts = validate_items(items, manifest["_binding"])
    old_plan_path = manifest["_paths"]["old_plan"]
    old_plan = validate_old_plan(_load_json(old_plan_path))
    registry = validate_registry(_load_json(manifest["_paths"]["registry"]))
    derived_reference = validate_derived_binding(old_plan, old_plan_path, registry)
    profile = validate_profile_spec(_load_json(manifest["_paths"]["profile_spec"]))
    tokenizer_files = ce.verify_files(manifest["_tokenizer_dir"],
                                      old_plan["tokenizer"]["files_sha256"], exact=False)
    artifact = old_plan["artifacts"]["original"]
    bf16_hint = artifact.get("dir_hint")
    if not isinstance(bf16_hint, str) or not bf16_hint:
        raise ValueError("old_plan original dir_hint is required")
    if _resolve(manifest["_root"], bf16_hint) != manifest["_model_dirs"]["bf16"]:
        raise ValueError("BF16 model_dir differs from old_plan original dir_hint")
    tokenizer_hint = ((old_plan.get("tokenizer") or {}).get("dir_hint")
                      or old_plan.get("tokenizer_dir") or bf16_hint)
    if _resolve(manifest["_root"], tokenizer_hint) != manifest["_tokenizer_dir"]:
        raise ValueError("tokenizer_dir differs from the original BF16 tokenizer path")
    if arm == "bf16":
        files, exact = artifact["file_sha256"], artifact["exact_file_set"]
        model_dir = manifest["_model_dirs"]["bf16"]
    elif arm == "w4":
        files, exact = registry["saved_files_sha256"], True
        model_dir = manifest["_model_dirs"]["w4"]
        if _resolve(manifest["_root"], registry["model_dir_hint"]) != model_dir:
            raise ValueError("W4 model_dir differs from registry.model_dir_hint")
    else:
        raise ValueError("arm must be bf16 or w4")
    model_files = ce.verify_files(model_dir, files, exact)
    return {"manifest": manifest, "items": items, "counts": counts, "old_plan": old_plan,
            "registry": registry, "profile": profile, "tokenizer_files": tokenizer_files,
            "model_dir": model_dir, "model_files": model_files, "files": files, "exact": exact,
            "binding": manifest["_binding"], "tokenizer_hint": tokenizer_hint,
            "derived_reference": derived_reference}


def create_output_dir(path):
    out = Path(path)
    if out.exists():
        raise FileExistsError(f"{out} exists; output is exclusive")
    out.mkdir(parents=True, exist_ok=False)
    return out


def _gpu_health(torch):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("SLURM_JOB_ID is required")
    if os.environ.get("SLURM_JOB_GPUS") != "0":
        raise RuntimeError("SLURM_JOB_GPUS must be exactly '0'")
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


def _offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _load_model(ctx, torch, arm):
    _offline()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(ctx["manifest"]["_tokenizer_dir"]),
                                              local_files_only=True)
    if arm == "bf16":
        hf = jb.hf_load(ctx["model_dir"], tokenizer, {"max_model_len": MAX_CONTEXT})
        native = {}
    else:
        hf, native = ce.load_w4(ctx["model_dir"], tokenizer, ctx["registry"], torch)
    hf["info"]["torch_deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
    hf["info"]["tokenizer_chat_template_sha256"] = ce.sha_json(tokenizer.chat_template)
    ce.je.assert_no_hooks(hf["model"])
    if EOS not in hf["eos_ids"]:
        raise AssertionError("checkpoint EOS ids do not include the canonical terminal EOS")
    return hf, native, tokenizer


def _score_record(item, generated, score):
    return {"item_id": item["item_id"], "problem_id": item["problem_id"],
            "partition": item["partition"], "variant_index": item["variant_index"],
            "prompt_sha256": item.get("prompt_sha256", item.get("rendered_input_sha256")),
            "token_sha256": item.get("token_sha256", item.get("prompt_token_sha256")),
            "truth": item["audit_correct"],
            "native": {"text": generated["text"], "token_ids": generated["token_ids"],
                       "n_output_tokens": len(generated["token_ids"]),
                       "token_ids_sha256": jb.token_hash(generated["token_ids"]),
                       "finish_reason": generated["finish_reason"],
                       "stop_reason": generated["stop_reason"],
                       "label": jb.parse_label(generated["text"])},
            "score": score}


def _run(ctx, out, process):
    import torch
    process["gpu"] = _gpu_health(torch)
    process["slurm"] = {key: os.environ.get(key) for key in
                        ("SLURM_JOB_ID", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES")}
    started = time.monotonic()
    counts = process["counts"]
    hf, native, tokenizer = _load_model(ctx, torch, ctx["arm"])
    generation_before = json.loads(json.dumps(hf["gc"].to_dict()))
    items, binding = ctx["items"], ctx["binding"]
    fit_items = [item for item in items if item["partition"] == "FIT"]
    select_items = [item for item in items if item["partition"] == "SELECT"]
    fit_margins, fit_truth, primary_first = [], [], {}
    threshold = threshold_sha = None
    capture_index = 0
    counter = observer = None
    scores = repeats = None
    try:
        scores = open(out / "scores.jsonl", "x", encoding="utf-8")
        repeats = open(out / "repeat.jsonl", "x", encoding="utf-8")
        counter = forward_counter.ForwardCounter(hf["model"])
        process["forward_trace"] = counter.trace
        with counter.phase("cache_prefill"):
            cache = ce.observe_cache(hf, items[0]["input_ids"], torch)
        counts["cache_prefills"] += 1
        extras = ce.w4_package_fingerprint() if ctx["arm"] == "w4" else {}
        if ctx["arm"] == "w4":
            ce.check_derived_execution_identity(extras, ctx["registry"])
        observed = ce.observed_profile(jb.runtime_metadata(), hf["info"], cache,
                                       ctx["old_plan"]["tokenizer"]["files_sha256"], extras)
        mismatches = ce.profile_mismatches(observed, ctx["profile"], ctx["arm"] == "w4")
        if mismatches:
            raise AssertionError(f"runtime profile mismatches: {mismatches[:5]}")
        process["receipts"].update({"cache": cache, "observed_profile": observed,
                                    "profile_mismatches": [],
                                    "generation_config_before": generation_before,
                                    "model_files_pre": ctx["model_files"],
                                    "tokenizer_files": ctx["tokenizer_files"]})
        if native:
            process["native"] = native
        from safetensors.torch import save_file
        import fit_capture
        if any(item["capture_fit"] for item in items):
            observer = fit_capture.FitCaptureObserver(hf["model"], require_cuda=True)
        def generate(item, phase):
            return jb.hf_generate_one(hf, item["input_ids"])
        generator = ce.native_wrap(generate, torch, native) if native else generate

        def run_item(item, use_threshold):
            nonlocal capture_index
            with counter.phase("native_primary"):
                generated = generator(item, "primary")
            counts["native_primary"] += 1
            counts["native_prompt_tokens"] += len(item["input_ids"])
            counts["native_output_tokens"] += len(generated["token_ids"])
            with counter.phase("teacher"):
                score = margin_score.score_pair(hf["model"], item["input_ids"],
                                                binding["continuations"], "cuda:0",
                                                observer=observer if item["capture_fit"] else None)
            counts["teacher_forwards"] += 2
            counts["teacher_input_tokens"] += sum(
                len(item["input_ids"]) + len(cont) - 1
                for cont in binding["continuations"].values())
            record = _score_record(item, generated, score)
            if use_threshold:
                record["threshold"] = threshold
                record["threshold_verdict"] = "CORRECT" if score["margin"] > threshold else "INCORRECT"
            scores.write(json.dumps(record) + "\n")
            if item["partition"] == "FIT":
                fit_margins.append(score["margin"])
                fit_truth.append(item["audit_correct"])
            if len(primary_first) < 16:
                primary_first[item["item_id"]] = generated
            if item["capture_fit"]:
                if not generated["token_ids"]:
                    raise RuntimeError("native capture requires at least one generated token")
                prompt_len = len(item["input_ids"])
                positions = list(range(prompt_len - 1, prompt_len + len(generated["token_ids"]) - 1))
                native_input = torch.tensor([item["input_ids"] + generated["token_ids"][:-1]],
                                            dtype=torch.long, device="cuda:0")
                with counter.phase("native_capture"):
                    observer("NATIVE", native_input, positions, "before")
                    try:
                        with torch.inference_mode():
                            hf["model"](input_ids=native_input,
                                        attention_mask=torch.ones_like(native_input),
                                        use_cache=False, return_dict=True)
                    finally:
                        observer("NATIVE", native_input, positions, "after")
                counts["capture_forwards"] += 1
                counts["capture_input_tokens"] += prompt_len + len(generated["token_ids"]) - 1
                stem = f"fit{capture_index:04d}"
                for label in ("CORRECT", "INCORRECT", "NATIVE"):
                    payload = observer.by_label[label]
                    if len(payload["tensors"]) != 111:
                        raise RuntimeError(f"{stem}.{label}: expected 111 tensors")
                    save_file(payload["tensors"], str(out / "capture" / f"{stem}.{label}.safetensors"))
                metadata = {"capture_index": capture_index, "item_id": item["item_id"],
                            "problem_id": item["problem_id"], "variant_index": item["variant_index"],
                            "labels": {label: observer.by_label[label]["metadata"]
                                       for label in ("CORRECT", "INCORRECT", "NATIVE")}}
                jb.write_new_json(out / "capture" / f"{stem}.metadata.json", metadata)
                capture_index += 1
                observer.reset()

        for item in fit_items:
            run_item(item, False)
        threshold, threshold_counts, balanced, nfit = margin_score.fit_threshold(fit_margins, fit_truth)
        threshold_path = out / "threshold-fit.json"
        jb.write_new_json(threshold_path, {"threshold": threshold, "counts": threshold_counts,
                                           "balancedacc": balanced, "nfit": nfit})
        threshold_sha = jb.sha256_file(threshold_path)
        process["receipts"]["threshold_fit"] = {"threshold": threshold, "counts": threshold_counts,
                                                "balancedacc": balanced, "nfit": nfit,
                                                "sha256": threshold_sha}
        for item in select_items:
            run_item(item, True)
        for item in items[:16]:
            with counter.phase("native_repeat"):
                generated = generator(item, "repeat")
            base = primary_first[item["item_id"]]
            same = (generated["token_ids"] == base["token_ids"]
                    and generated["text"] == base["text"]
                    and generated["finish_reason"] == base["finish_reason"])
            repeats.write(json.dumps({"item_id": item["item_id"], "match": same,
                                      "token_ids": generated["token_ids"],
                                      "text": generated["text"],
                                      "finish_reason": generated["finish_reason"]}) + "\n")
            counts["native_repeats"] += 1
            if not same:
                raise AssertionError(f"native repeat mismatch for {item['item_id']}")
        counter.close()
        ce.je.assert_no_hooks(hf["model"])
        generation_after = json.loads(json.dumps(hf["gc"].to_dict()))
        if generation_after != generation_before:
            raise AssertionError("generation config changed during the run")
        post = ce.verify_files(ctx["model_dir"], ctx["files"], ctx["exact"])
        if post != ctx["model_files"]:
            raise AssertionError("model file hashes changed during the run")
        if native:
            ce.finish_derived_bias_observation(hf["model"], native, ctx["registry"])
            process["native"] = native
        ce.je.assert_no_hooks(hf["model"])
        trace = counter.trace
        counts["generation_internal_forward_attempts"] = (
            trace.get("native_primary", {}).get("attempts", 0)
            + trace.get("native_repeat", {}).get("attempts", 0))
        counts["generation_internal_forward_completed"] = (
            trace.get("native_primary", {}).get("completed", 0)
            + trace.get("native_repeat", {}).get("completed", 0))
        process["receipts"]["generation_config_after"] = generation_after
        process["receipts"]["model_files_post"] = post
        process["receipts"]["threshold_fit_sha256"] = threshold_sha
        counts["capture_files"] = capture_index * 3
        counts["wall_gpu_seconds"] = time.monotonic() - started
        counts["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        counts["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        counts["allocated_gpu_index"] = int(torch.cuda.current_device())
        process["completed"] = True
    finally:
        if scores is not None:
            scores.close()
        if repeats is not None:
            repeats.close()
        if observer is not None:
            observer.close()
        if counter is not None:
            counter.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Astra contract001 Job1 integration")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--arm", required=True, choices=("bf16", "w4"))
    parser.add_argument("--out")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    runtime = _runtime_files(ROOT) | {"fit_capture.py", "forward_counter.py"}
    if args.arm == "w4":
        runtime |= {"refs/judge_int4_001.py", "refs/bias_export_001.py"}
    if args.verify_only:
        ctx = validate_all(args.manifest, args.arm, runtime)
        print(json.dumps({"status": "VERIFY_ONLY_OK", "arm": args.arm,
                          "counts": ctx["counts"], "model_files": len(ctx["model_files"]),
                          "tokenizer_files": len(ctx["tokenizer_files"])}))
        return 0
    if not args.out:
        parser.error("--out is required unless --verify-only")
    out = create_output_dir(args.out)
    process = {"run_id": "direct-int4-judge-001|job1", "arm": args.arm,
               "completed": False, "started_unix": time.time(),
               "script_sha256": jb.sha256_file(__file__),
               "contract_sha256": CONTRACT, "counts": {
                   "native_primary": 0, "native_repeats": 0, "teacher_forwards": 0,
                   "capture_forwards": 0, "cache_prefills": 0, "native_prompt_tokens": 0,
                   "native_output_tokens": 0, "teacher_input_tokens": 0,
                   "capture_input_tokens": 0}, "receipts": {}}
    try:
        ctx = validate_all(args.manifest, args.arm, runtime)
        ctx["arm"] = args.arm
        process["manifest_sha256"] = ctx["manifest"]["_manifest_sha256"]
        process["receipts"]["derived_reference"] = ctx["derived_reference"]
        process["receipts"]["checkpoint_paths"] = {
            "bf16": {"logical": ctx["manifest"]["model_dirs"]["bf16"],
                     "resolved": str(ctx["manifest"]["_model_dirs"]["bf16"])},
            "w4": {"logical": ctx["manifest"]["model_dirs"]["w4"],
                   "resolved": str(ctx["manifest"]["_model_dirs"]["w4"])},
            "tokenizer": {"logical": ctx["manifest"]["tokenizer_dir"],
                          "resolved": str(ctx["manifest"]["_tokenizer_dir"])}}
        process["counts"].update({key: value for key, value in ctx["counts"].items() if key != "total"})
        (out / "capture").mkdir()
        _run(ctx, out, process)
        return 0
    except BaseException as exc:
        process["error"] = repr(exc)
        raise
    finally:
        process["finished_unix"] = time.time()
        jb.write_new_json(out / "process.json", process)


if __name__ == "__main__":
    sys.exit(main())
