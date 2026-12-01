"""Forward-only M3 native repeat phase over the accepted J2 native packet.

Reuses only the verified J2 low-level helpers (j2_native / j1_recover_entry /
judge_baseline_001 / judge_compression_eval_001 / bias_export_001 /
judge_int4_001 / margin_score / forward_counter).  The auxiliary sequence is
the exact approved synthetic smoke sequence of j2_native.run_native
(SMOKE_PROMPT prefill -> 36-layer cache observation -> profiled deterministic
generation -> profiler/native proof -> layer-35 parity), kept separate from the
96 frozen teacher repeat paths.  No Trainer, no backward, no two-arm
math/SELECT runner, no recovery imports, no fabricated counts: helper calls
are recorded at their actual invocation sites and forward accounting is the
live ForwardCounter trace only.  Module import is CPU-safe; every GPU/HF
import happens lazily inside native_phase after the Slurm/GPU-health/preload/
source gates.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

CORRECT_IDS = [52320, 44840, 151645]
INCORRECT_IDS = [38439, 868, 44840, 151645]
CONTINUATIONS = {"CORRECT": CORRECT_IDS, "INCORRECT": INCORRECT_IDS}
DEVICE = "cuda:0"
PASSES = 2
REPEAT_IDS = 24
PATHS_PER_PAIR = 2
SCORED_PATHS = PASSES * REPEAT_IDS * PATHS_PER_PAIR          # 96 suffix paths
TOKEN_LPS = PASSES * REPEAT_IDS * (len(CORRECT_IDS) + len(INCORRECT_IDS))  # 336
CACHE_LAYERS = 36
GENERATION_MAX_NEW_TOKENS = 16
PARITY_TOLERANCE = 0.02
RUNTIME_SCALE_MODULES = 252
MARLIN_UTILS_SHA = "a63219ac1f3c557d0974200aa3341789c3424a61c4da3232229b095fe0ab8c8d"
SCALE_BINDING_SHA = "704f350dd004c527fc3eeb87fef5dcb942a3a8a1d362632adc285a00f7171251"
FIT_TARGETS_SHA = "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84"
FIT_PLAN_SHA = "7388a833d11e73e4da31be7af1b35f22dbe89908db57c00ca12243c49ffe94b9"
PLAN_KEYS = {"fit_targets_sha256", "fit_plan_sha256", "native_packet_sha256",
             "accepted_native_record_sha256", "reference_sha256",
             "source_hashes", "model_filemap", "bounds_packet_sha256",
             "bounds_payload_sha256", "m1_receipt_sha256", "m2_receipt_sha256",
             "runtime_profile_sha256", "stage_plan_sha256"}
PATH_KEYS = {"native_packet", "accepted_native_record", "profile_spec",
             "fit_targets", "fit_plan", "out_dir", "repeat_ids", "allocation"}


def _hex(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != PLAN_KEYS:
        raise ValueError("native worker plan refs differ")
    for key, value in plan.items():
        if key in ("source_hashes", "model_filemap"):
            if not isinstance(value, dict) or not value:
                raise ValueError(f"native worker plan {key} invalid")
            for k, v in value.items():
                if not _hex(v):
                    raise ValueError(f"native worker plan {key}.{k} invalid")
        elif not _hex(value):
            raise ValueError(f"native worker plan {key} invalid")
    if plan["fit_targets_sha256"] != FIT_TARGETS_SHA:
        raise ValueError("native worker plan FIT hash differs")
    if plan["fit_plan_sha256"] != FIT_PLAN_SHA:
        raise ValueError("native worker plan plan hash differs")
    return plan


def validate_paths(paths):
    if not isinstance(paths, dict) or set(paths) != PATH_KEYS:
        raise ValueError("native phase paths differ")
    out = Path(paths["out_dir"])
    if out.exists():
        raise ValueError("native out_dir must not exist before the phase")
    repeat_ids = paths["repeat_ids"]
    if (not isinstance(repeat_ids, list) or len(repeat_ids) != REPEAT_IDS
            or len(set(repeat_ids)) != REPEAT_IDS
            or any(not isinstance(i, str) or not i for i in repeat_ids)):
        raise ValueError("24 unique frozen repeat IDs are required")
    return paths


def _fit_rows(paths, plan):
    if _sha(paths["fit_targets"]) != plan["fit_targets_sha256"]:
        raise ValueError("fit targets file SHA differs from plan pin")
    if _sha(paths["fit_plan"]) != plan["fit_plan_sha256"]:
        raise ValueError("fit plan file SHA differs from plan pin")
    fit = _load(paths["fit_targets"])
    rows = fit.get("rows") if isinstance(fit, dict) else None
    if not isinstance(rows, list) or len(rows) != 1200:
        raise ValueError("native phase requires the 1200-row FIT target file")
    by_id = {}
    for row in rows:
        iid = row.get("item_id") if isinstance(row, dict) else None
        ids = row.get("input_ids") if isinstance(row, dict) else None
        pid = row.get("problem_id") if isinstance(row, dict) else None
        variant = row.get("variant_index") if isinstance(row, dict) else None
        if (not isinstance(iid, str) or iid in by_id
                or not isinstance(pid, str) or not pid
                or type(variant) is not int or not 1 <= variant <= 6
                or not isinstance(ids, list) or not ids
                or any(type(t) is not int or t < 0 for t in ids)):
            raise ValueError("FIT row identity/input_ids invalid")
        by_id[iid] = row
    plan_doc = _load(paths["fit_plan"])
    frozen = plan_doc.get("qualification_repeat_ids")
    if frozen != paths["repeat_ids"]:
        raise ValueError("repeat IDs differ from frozen plan qualification_repeat_ids")
    missing = [i for i in paths["repeat_ids"] if i not in by_id]
    if missing:
        raise ValueError(f"repeat IDs missing from FIT rows: {missing[:3]}")
    return by_id


def _bootstrap():
    code = Path(os.environ.get("J3_CODE_ROOT", Path(__file__).resolve().parent.parent))
    for sub in (code / "j2-native001", code / "scale-binding001", code):
        if str(sub) not in sys.path:
            sys.path.insert(0, str(sub))
    import j2_native
    return j2_native


def _t_sha(t):
    import torch
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8)
                          .numpy().tobytes()).hexdigest()


def _quant_modules(model, api):
    modules = []
    for name, module in model.named_modules():
        if isinstance(module, api.BaseQuantLinear) or type(module).__name__ == "MarlinLinear":
            modules.append((name, module))
    if len(modules) != RUNTIME_SCALE_MODULES:
        raise ValueError(f"runtime scale module count differs from {RUNTIME_SCALE_MODULES}")
    return modules


def _verify_marlin_source(sb):
    import inspect
    if _sha(Path(sb.__file__)) != SCALE_BINDING_SHA:
        raise ValueError("imported scale_binding source differs from the pin")
    marlin_utils = importlib.import_module("gptqmodel.utils.marlin")
    source_file = Path(inspect.getsourcefile(marlin_utils.get_scale_perms))
    if _sha(source_file) != MARLIN_UTILS_SHA:
        raise ValueError("imported gptqmodel marlin utils source differs from the pin")
    if list(marlin_utils.get_scale_perms()[0]) != list(sb.P64):
        raise ValueError("marlin get_scale_perms differs from the frozen P64")
    return {"scale_binding_sha256": SCALE_BINDING_SHA,
            "marlin_utils_sha256": MARLIN_UTILS_SHA,
            "get_scale_perm_matches_P64": True}


def _scale_state(t):
    return {"dtype": str(t.dtype), "shape": list(t.shape), "sha256": _t_sha(t)}


def _same_state(a, b):
    return (a["dtype"] == b["dtype"] and a["shape"] == b["shape"]
            and a["sha256"] == b["sha256"])


def _load_saved_scales(modules, model_dir):
    import torch
    from safetensors import safe_open
    saved = {}
    with safe_open(str(Path(model_dir) / "model.safetensors"),
                   framework="pt", device="cpu") as handle:
        for name, module in modules:
            src = handle.get_tensor(f"{name}.scales")
            if src.dtype != torch.float16 or src.ndim != 2:
                raise ValueError(f"saved source scales must be 2D F16: {name}")
            if tuple(src.shape) != tuple(module.scales.shape):
                raise ValueError(f"saved source scale shape differs: {name}")
            saved[name] = src
    return saved


def _observe_runtime_scales(modules, saved, sb, stage, require):
    """Detached CPU copies only; raw SHA+dtype+shape equality, no torch.equal.

    No live-buffer restore, no casts of live scales, no new forward.
    """
    import torch
    evidence = {}
    for name, module in modules:
        live = module.scales.detach().to("cpu").clone()
        canonical = sb.marlin_to_canonical_group_scales(live)
        src = saved[name]
        canonical_state = _scale_state(canonical)
        source_state = _scale_state(src)
        bf16_state = _scale_state(src.to(torch.bfloat16))
        matches_f16 = _same_state(canonical_state, source_state)
        matches_bf16 = _same_state(canonical_state, bf16_state)
        evidence[name] = {"stage": stage,
                          "live_dtype": str(live.dtype),
                          "live_shape": list(live.shape),
                          "raw_layout_sha256": _t_sha(live),
                          "canonical_sha256": canonical_state["sha256"],
                          "matches_source_f16": matches_f16,
                          "matches_source_bf16": matches_bf16}
        if require == "pre" and not (matches_f16 or matches_bf16):
            raise ValueError(f"pre-first runtime scale differs from source: {name}")
        if require == "bf16" and not matches_bf16:
            raise ValueError(f"{stage} runtime scale is not BF16(saved F16): {name}")
    return evidence


def _repeat_row(item_id, row, score):
    correct, incorrect = score["CORRECT"], score["INCORRECT"]
    return {"item_id": item_id,
            "problem_id": row["problem_id"],
            "variant_index": row["variant_index"],
            "token_sha256": row["token_sha256"],
            "suffix": {"CORRECT": [float(v) for v in correct["logprobs"]],
                       "INCORRECT": [float(v) for v in incorrect["logprobs"]]},
            "correct_sum": float(correct["sum"]),
            "incorrect_sum": float(incorrect["sum"]),
            "margin": float(score["margin"]),
            "zero_threshold_verdict": score["zero_threshold_verdict"]}


def _counted(calls, name):
    calls.append(name)
    return name


def native_phase(plan, paths):
    """Actual forward-only native phase; lazy imports occur only here."""
    validate_plan(plan)
    validate_paths(paths)
    rows = _fit_rows(paths, plan)
    import copy
    import m3_allocation

    # --- Current allocation binding (pure precheck, one health probe) first. ---
    binding = m3_allocation.produce_native_binding(paths, plan)
    n = _bootstrap()
    import margin_score
    calls = []

    # --- New allocation guard precedes any HF/CUDA/model work. ---
    _counted(calls, "m3_allocation.produce_native_binding")
    torch = importlib.import_module("torch")
    gpu = binding["health"]
    _counted(calls, "j1_recover_entry._preload")
    n.rec._preload(torch, n.rec.LIBRARY_FILE, n.EXPECTED_BINARY_SHA,
                   list(n.rec.REQUIRED_OPS))

    # --- Accepted native packet/record joins (pinned source gates). ---
    _counted(calls, "j2_native.load_packet")
    packet = n.load_packet(paths["native_packet"], plan["native_packet_sha256"])
    if _sha(paths["accepted_native_record"]) != plan["accepted_native_record_sha256"]:
        raise ValueError("accepted native record file SHA differs from plan pin")
    record = _load(paths["accepted_native_record"])
    _counted(calls, "j2_native.verify_native")
    verified = n.verify_native(packet, record, plan["native_packet_sha256"])
    export = verified["export"]
    if Path(paths["profile_spec"]).resolve() != Path(packet["profile_spec"]["path"]).resolve():
        raise ValueError("profile_spec path differs from the packet pin")
    profile = _load(paths["profile_spec"])
    _counted(calls, "judge_compression_eval_001.w4_package_fingerprint")
    fingerprint_before = n.ce.w4_package_fingerprint()
    _counted(calls, "j1_recover_entry._profile_matches")
    n.rec._profile_matches(fingerprint_before, profile.get("w4_expect") or {})
    _counted(calls, "judge_int4_001.import_gptq_api")
    api = n.q.import_gptq_api()
    source_dir = export["export_packet"]["paths"]["source_dir"]

    # --- Lazy HF import only after every gate above. ---
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
    _counted(calls, "judge_compression_eval_001.load_w4")
    hf, native = n.ce.load_w4(packet["model_dir"], tokenizer,
                              {"source_embedding_sha256": export["embedding"]},
                              torch)
    model = hf["model"]
    _counted(calls, "bias_export_001.assert_no_hooks")
    n.b.assert_no_hooks(model)
    _counted(calls, "bias_export_001.observe_biases")
    bias_before = n.b.observe_biases(model, export["proof"]["replacements"],
                                     require_cuda=True)
    _counted(calls, "bias_export_001.file_manifest")
    source_before = n.b.file_manifest(source_dir)
    _counted(calls, "bias_export_001.file_manifest")
    model_before = n.b.file_manifest(packet["model_dir"])

    # --- Runtime/profile/tokenizer/GenerationConfig "before" portions. ---
    _counted(calls, "judge_baseline_001.runtime_metadata")
    runtime_before = n.jb.runtime_metadata()
    _counted(calls, "judge_int4_001.package_versions")
    versions = n.q.package_versions()
    info_before = dict(hf["info"])
    info_before["torch_deterministic_algorithms"] = bool(
        torch.are_deterministic_algorithms_enabled())
    info_before["tokenizer_chat_template_sha256"] = n.ce.sha_json(tokenizer.chat_template)
    tokenizer_files = (profile.get("expect") or {}).get("tokenizer_files_sha256") or {}
    actual_tokenizer = {name: _sha(Path(source_dir) / name) for name in tokenizer_files}
    if actual_tokenizer != tokenizer_files:
        raise ValueError("actual source tokenizer file hashes differ from profile spec")
    generation_config_before = hf["gc"].to_dict()
    if not generation_config_before:
        raise ValueError("generation config is empty")

    # --- Exact 252 runtime-scale setup + pre-first-forward observation. ---
    import scale_binding as sb
    scale_source_pins = _verify_marlin_source(sb)
    scale_modules = _quant_modules(model, api)
    saved_scales = _load_saved_scales(scale_modules, packet["model_dir"])
    runtime_scales = {"count": len(scale_modules), "source_pins": scale_source_pins,
                      "saved_dtype": "float16"}
    runtime_scales["pre"] = _observe_runtime_scales(
        scale_modules, saved_scales, sb, "pre_first", "pre")

    out = Path(paths["out_dir"])
    out.mkdir(parents=True, exist_ok=False)
    counter = n.forward_counter.ForwardCounter(model)
    passes = []
    aux = {}
    error = None
    try:
        # --- Exact approved synthetic aux sequence (run_native 467-496). ---
        ids = tokenizer(n.q.SMOKE_PROMPT, return_tensors="pt")["input_ids"].to(DEVICE)
        mask = tokenizer(n.q.SMOKE_PROMPT, return_tensors="pt")["attention_mask"].to(DEVICE)
        _counted(calls, "judge_compression_eval_001.observe_cache_tensors")
        with torch.inference_mode():
            with counter.phase("native_prefill"):
                forward = model(input_ids=ids, attention_mask=mask, use_cache=True)
            cache = n.ce.observe_cache_tensors(forward.past_key_values, CACHE_LAYERS)
            _counted(calls, "judge_compression_eval_001.check_live_bf16_cuda")
            n.ce.check_live_bf16_cuda(cache)
            if cache.get("error") or cache.get("n_layers") != CACHE_LAYERS:
                raise ValueError("native cache is not the actual 36-layer cache")
            runtime_scales["after_first"] = _observe_runtime_scales(
                scale_modules, saved_scales, sb, "after_first_forward", "bf16")
            from torch.profiler import ProfilerActivity, profile as torch_profile
            with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                with counter.phase("native_generate"):
                    generated = model.generate(input_ids=ids, attention_mask=mask,
                                                generation_config=hf["gc"],
                                                max_new_tokens=GENERATION_MAX_NEW_TOKENS,
                                                do_sample=False)
                torch.cuda.synchronize()
        aux.update(synthetic_ids=ids.tolist(),
                   synthetic_generated_ids=generated.tolist(),
                   cache=cache,
                   generation_forwards_note="generation forwards are variable; "
                                           "read only from counter_trace[native_generate]")
        # --- 96 frozen teacher repeat paths, separate counter phases. ---
        for pass_index in (1, 2):
            scored = []
            for item_id in paths["repeat_ids"]:
                with counter.phase(f"native_repeat_teacher_p{pass_index}"):
                    score = margin_score.score_pair(model, rows[item_id]["input_ids"],
                                                    CONTINUATIONS, DEVICE)
                scored.append(_repeat_row(item_id, rows[item_id], score))
            passes.append(scored)
            (out / f"native_repeat_p{pass_index}.partial.json").write_text(
                json.dumps(scored, sort_keys=True))
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        trace = copy.deepcopy(counter.trace)
        counter.close()
        if error is not None:
            (out / "native_aux_failure.json").write_text(
                json.dumps({"error": error, "counter_trace": trace,
                            "helper_calls": dict(sorted(set((c, calls.count(c))
                                                            for c in calls)))},
                           sort_keys=True))

    # --- Profiler proof + parity OUTSIDE the counter (module calls separate). ---
    try:
        new_ids = generated[:, ids.shape[1]:]
        aux["synthetic_new_ids"] = new_ids.tolist()
        aux["synthetic_new_text"] = tokenizer.batch_decode(new_ids, skip_special_tokens=False)
        _counted(calls, "judge_int4_001.aggregate_profile_events")
        events = n.q.aggregate_profile_events(n.q.raw_profile_events(prof))
        _counted(calls, "judge_int4_001.analyze_profile")
        execution_proof = n.q.analyze_profile(events)
        if not execution_proof.get("passed"):
            raise ValueError("native profiler proof did not pass")
        _counted(calls, "judge_int4_001.loaded_native_identity")
        native_identity = n.q.loaded_native_identity()
        _counted(calls, "judge_int4_001.parity_check")
        parity = n.q.parity_check(api, hf["w4_model"], packet["model_dir"],
                                  n.q.PARAM_35_DOWN, PARITY_TOLERANCE)
        _counted(calls, "judge_int4_001.parity_errors")
        parity_errs = n.q.parity_errors(parity)
        if parity_errs:
            raise ValueError("native parity errors")

        # --- After all requests + parity: exact 252 runtime-scale observation. ---
        runtime_scales["after_all"] = _observe_runtime_scales(
            scale_modules, saved_scales, sb, "after_all_requests_parity", "bf16")
        _counted(calls, "m3_allocation.revalidate_binding")
        m3_allocation.revalidate_binding(binding, paths, plan)
        (out / "native_raw_receipt.json").write_text(
            json.dumps({"aux": aux, "runtime_scales": runtime_scales,
                        "profile_events": events,
                        "native_execution_proof": execution_proof,
                        "native_identity": native_identity,
                        "mathematical_parity": parity,
                        "parity_errors": parity_errs,
                        "counter_trace": trace}, sort_keys=True))
    except BaseException as exc:
        (out / "native_aux_failure.json").write_text(
            json.dumps({"error": repr(exc), "counter_trace": trace,
                        "aux": aux, "runtime_scales": runtime_scales,
                        "profile_events": locals().get("events"),
                        "native_execution_proof": locals().get("execution_proof"),
                        "native_identity": locals().get("native_identity"),
                        "mathematical_parity": locals().get("parity"),
                        "parity_errors": locals().get("parity_errs")}, sort_keys=True))
        raise

    # --- Runtime/profile/source/tokenizer/GenerationConfig "after" portions. ---
    generation_config_after = hf["gc"].to_dict()
    _counted(calls, "judge_compression_eval_001.w4_package_fingerprint")
    fingerprint_after = n.ce.w4_package_fingerprint()
    _counted(calls, "judge_baseline_001.runtime_metadata")
    runtime_after = n.jb.runtime_metadata()
    info_after = dict(hf["info"])
    info_after["attn_implementation"] = getattr(
        getattr(model, "config", None), "_attn_implementation",
        info_after.get("attn_implementation"))
    info_after["model_dtype"] = str(next(model.parameters()).dtype)
    info_after["effective_generation_config"] = hf["gc"].to_dict()
    info_after["torch_deterministic_algorithms"] = bool(
        torch.are_deterministic_algorithms_enabled())
    info_after["tokenizer_chat_template_sha256"] = n.ce.sha_json(tokenizer.chat_template)
    _counted(calls, "judge_compression_eval_001.observed_profile")
    observed_before = n.ce.observed_profile(runtime_before, info_before, cache,
                                            actual_tokenizer, fingerprint_before)
    _counted(calls, "judge_compression_eval_001.observed_profile")
    observed_after = n.ce.observed_profile(runtime_after, info_after, cache,
                                           actual_tokenizer, fingerprint_after)
    post_check = {
        "runtime_before": runtime_before, "runtime_after": runtime_after,
        "info_before": info_before, "info_after": info_after,
        "generation_config_before": generation_config_before,
        "generation_config_after": generation_config_after,
        "fingerprint_before": fingerprint_before,
        "fingerprint_after": fingerprint_after,
        "observed_before": observed_before, "observed_after": observed_after,
        "profile_spec_sha256": packet["profile_spec"]["sha256"],
    }
    (out / "native_post_check.json").write_text(json.dumps(post_check, sort_keys=True))
    _counted(calls, "judge_compression_eval_001.profile_mismatches")
    try:
        mismatches = n.ce.profile_mismatches(observed_before, profile, True)
    except BaseException as exc:
        post_check["profile_mismatches_error"] = repr(exc)
        post_check["profile_mismatches_input"] = {
            "observed": observed_before, "spec": profile, "is_w4": True}
        (out / "native_post_check_failure.json").write_text(
            json.dumps(post_check, sort_keys=True))
        raise
    post_check["profile_mismatches"] = mismatches
    (out / "native_post_check.json").write_text(json.dumps(post_check, sort_keys=True))
    if mismatches:
        raise ValueError("native observed profile mismatches")
    if observed_before != observed_after:
        raise ValueError("native observed profile changed")
    if fingerprint_after != fingerprint_before:
        raise ValueError("w4 package fingerprint changed")
    if generation_config_after != generation_config_before:
        raise ValueError("generation config changed")

    _counted(calls, "bias_export_001.assert_no_hooks")
    n.b.assert_no_hooks(model)
    _counted(calls, "bias_export_001.observe_biases")
    bias_after = n.b.observe_biases(model, export["proof"]["replacements"],
                                    require_cuda=True)
    _counted(calls, "bias_export_001.file_manifest")
    source_after = n.b.file_manifest(source_dir)
    _counted(calls, "bias_export_001.file_manifest")
    model_after = n.b.file_manifest(packet["model_dir"])
    if source_after != source_before or model_after != model_before:
        raise ValueError("native source/model file maps changed")

    token_lps = sum(len(r["suffix"][s]) for p in passes for r in p
                    for s in ("CORRECT", "INCORRECT"))
    if token_lps != TOKEN_LPS:
        raise ValueError(f"native token logprob count differs from {TOKEN_LPS}")
    scored_paths = sum(len(p) * PATHS_PER_PAIR for p in passes)
    if scored_paths != SCORED_PATHS:
        raise ValueError(f"native scored path count differs from {SCORED_PATHS}")

    (out / "native_repeat.json").write_text(json.dumps({"native": passes}, sort_keys=True))
    aux.update(profile_events=events, native_execution_proof=execution_proof,
               native_identity=native_identity, mathematical_parity=parity,
               parity_errors=parity_errs,
               generation_config_before=generation_config_before,
               generation_config_after=generation_config_after,
               runtime_before=runtime_before, runtime_after=runtime_after,
               info_before=info_before, info_after=info_after,
               versions=versions, tokenizer_files_actual=actual_tokenizer,
               observed_before=observed_before, observed_after=observed_after,
               fingerprint_before=fingerprint_before,
               fingerprint_after=fingerprint_after,
               counter_trace=trace,
               parity_calls_note="parity module calls occur after counter.close() "
                                 "and are recorded here, not in counter_trace")
    (out / "native_aux.json").write_text(json.dumps(aux, sort_keys=True))
    helper_calls = {}
    for name in calls:
        helper_calls[name] = helper_calls.get(name, 0) + 1
    return {"phase": "native", "passes": PASSES, "repeat_ids": REPEAT_IDS,
            "scored_paths": scored_paths, "token_logprobs": token_lps,
            "counter_trace": trace,
            "model_forwards": sum(e["completed"] for e in trace.values()),
            "generation_forwards": trace.get("native_generate", {}).get("completed"),
            "aux_phases": sorted(k for k in trace if k.startswith("native_")
                                 and "repeat_teacher" not in k),
            "helper_calls": helper_calls,
            "helper_calls_note": "recorded at actual invocation sites; scalar "
                                 "observations are never reported as forwards",
            "parity_errors": parity_errs, "gpu": gpu,
            "native_facts": {"module_inventory": native["module_inventory"],
                             "high_precision": native["high_precision"],
                             "tied_embedding": native["tied_embedding"],
                             "tied_embedding_errors": native["tied_embedding_errors"],
                             "runtime_scale_dtypes": native["runtime_scale_dtypes"]},
            "bias_facts": {"before": bias_before, "after": bias_after},
            "source_facts": {"before": source_before, "after": source_after,
                             "source_manifest_sha256": packet["source_manifest"]["sha256"]},
            "model_facts": {"before": model_before, "after": model_after,
                            "export_record_sha256": packet["export_record"]["sha256"]},
            "profile_facts": {"fingerprint_before": fingerprint_before,
                              "fingerprint_after": fingerprint_after,
                              "profile_spec_sha256": packet["profile_spec"]["sha256"]},
            "packet_sha256": plan["native_packet_sha256"],
            "accepted_record_sha256": plan["accepted_native_record_sha256"],
            "ready_for_fit": False}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("native",))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--paths", required=True)
    args = parser.parse_args(argv)
    plan = validate_plan(_load(args.plan))
    paths = validate_paths(_load(args.paths))
    result = native_phase(plan, paths)
    print(json.dumps(result, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
