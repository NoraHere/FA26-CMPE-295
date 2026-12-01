"""Thin four-arm native caller; reuses unchanged m3_native/j2_native helpers.

This module contains no new model, kernel, scorer or arithmetic implementation.
It only changes candidate artifact provenance/expected scales and output root.
It must run in one fresh process per arm; root prepares the allocation.
"""
import copy
import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("J3_CODE_ROOT", HERE.parent))
for sub in ("j3-m3-qualification002", "j2-native001", "scale-binding001",
            "j3-byte-export001", CODE):
    if str(CODE / sub) not in sys.path:
        sys.path.insert(0, str(CODE / sub))

import materialize as mat
import m3_native as mn

DEVICE = "cuda:0"


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    return mn._sha(path)


def _candidate_scales(candidate_dir, packet_path, names):
    import torch
    from safetensors import safe_open
    saved, packet = {}, {}
    with safe_open(str(Path(candidate_dir) / "model.safetensors"),
                   framework="pt", device="cpu") as f:
        for name in names:
            saved[name] = f.get_tensor(name)
    with safe_open(str(packet_path), framework="pt", device="cpu") as f:
        for name in names:
            packet[name] = f.get_tensor(name)
    for name in names:
        if saved[name].dtype != torch.float16 or packet[name].dtype != torch.float16:
            raise ValueError(f"candidate/packet scale dtype differs: {name}")
        if saved[name].detach().cpu().numpy().tobytes() != \
                packet[name].detach().cpu().numpy().tobytes():
            raise ValueError(f"candidate artifact scale differs from packet: {name}")
    return saved


def run_arm(arm, parent_plan_path, paths_path, parent_artifact,
            parent_artifact_sha256, candidate_dir, candidate_sha256,
            packet_path, packet_sha256, patch_receipt_path,
            materialization_receipt_path):
    plan = mn.validate_plan(_load(parent_plan_path))
    paths = mn.validate_paths(_load(paths_path))
    if arm not in ("Dplus", "Dminus", "R"):
        raise ValueError("native_arm runs Dplus/Dminus/R; P uses unchanged frontend")
    receipt = _load(patch_receipt_path)
    materialization = _load(materialization_receipt_path)
    names = mat.canonical_names(receipt.get("scale_names"))
    candidate_dir = Path(candidate_dir)
    if _sha(candidate_dir / "model.safetensors") != candidate_sha256:
        raise ValueError("candidate model FILE SHA differs")
    if _sha(packet_path) != packet_sha256 or receipt.get("packet_sha256") != packet_sha256:
        raise ValueError("candidate packet FILE SHA differs")
    candidate = mat.authorize_candidate(
        parent_artifact, parent_artifact_sha256,
        paths["accepted_native_record"], plan["accepted_native_record_sha256"],
        candidate_dir / "model.safetensors", candidate_sha256, receipt, names,
        arm, materialization)

    n = mn._bootstrap()
    import margin_score
    import m3_allocation
    calls = []
    binding = m3_allocation.produce_native_binding(paths, plan)
    mn._counted(calls, "m3_allocation.produce_native_binding")
    torch = importlib.import_module("torch")
    n.rec._preload(torch, n.rec.LIBRARY_FILE, n.EXPECTED_BINARY_SHA,
                   list(n.rec.REQUIRED_OPS))
    mn._counted(calls, "j1_recover_entry._preload")

    # Parent ancestry/export remains the accepted bootstrap; candidate never
    # claims that prior J2 native acceptance.
    parent_packet = n.load_packet(paths["native_packet"], plan["native_packet_sha256"])
    parent_record = _load(paths["accepted_native_record"])
    verified = n.verify_native(parent_packet, parent_record,
                               plan["native_packet_sha256"])
    export = verified["export"]
    profile = _load(paths["profile_spec"])
    fingerprint_before = n.ce.w4_package_fingerprint()
    n.rec._profile_matches(fingerprint_before, profile.get("w4_expect") or {})
    api = n.q.import_gptq_api()
    source_dir = export["export_packet"]["paths"]["source_dir"]
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source_dir, local_files_only=True)
    hf, native = n.ce.load_w4(
        str(candidate_dir), tokenizer,
        {"source_embedding_sha256": export["embedding"]}, torch)
    model = hf["model"]
    n.b.assert_no_hooks(model)
    bias_before = n.b.observe_biases(model, export["proof"]["replacements"],
                                     require_cuda=True)
    source_before = n.b.file_manifest(source_dir)
    model_before = n.b.file_manifest(str(candidate_dir))
    runtime_before = n.jb.runtime_metadata()
    info_before = dict(hf["info"])
    info_before["torch_deterministic_algorithms"] = bool(
        torch.are_deterministic_algorithms_enabled())
    info_before["tokenizer_chat_template_sha256"] = n.ce.sha_json(tokenizer.chat_template)
    tokenizer_files = (profile.get("expect") or {}).get("tokenizer_files_sha256") or {}
    actual_tokenizer = {name: _sha(Path(source_dir) / name) for name in tokenizer_files}
    if actual_tokenizer != tokenizer_files:
        raise ValueError("source tokenizer file hashes differ")
    generation_before = hf["gc"].to_dict()
    if not generation_before:
        raise ValueError("generation config is empty")
    parent_model = n.b.file_manifest(parent_packet["model_dir"])
    for name, value in parent_model.items():
        if name != "model.safetensors" and model_before.get(name) != value:
            raise ValueError(f"candidate non-scale payload differs: {name}")
    if len(model_before) != len(parent_model):
        raise ValueError("candidate file count differs from parent")

    import scale_binding as sb
    pins = mn._verify_marlin_source(sb)
    modules = mn._quant_modules(model, api)
    saved = mn._load_saved_scales(modules, str(candidate_dir))
    _candidate_scales(candidate_dir, packet_path, names)
    runtime_scales = {"count": len(modules), "source_pins": pins,
                      "saved_dtype": "float16"}
    runtime_scales["pre"] = mn._observe_runtime_scales(
        modules, saved, sb, "pre_first", "pre")

    out = Path(paths["out_dir"])
    out.mkdir(parents=True, exist_ok=False)
    counter = n.forward_counter.ForwardCounter(model)
    passes, aux, error = [], {}, None
    try:
        ids = tokenizer(n.q.SMOKE_PROMPT, return_tensors="pt")["input_ids"].to(DEVICE)
        mask = tokenizer(n.q.SMOKE_PROMPT, return_tensors="pt")["attention_mask"].to(DEVICE)
        with torch.inference_mode():
            with counter.phase("native_prefill"):
                forward = model(input_ids=ids, attention_mask=mask, use_cache=True)
            cache = n.ce.observe_cache_tensors(forward.past_key_values, mn.CACHE_LAYERS)
            n.ce.check_live_bf16_cuda(cache)
            if cache.get("error") or cache.get("n_layers") != mn.CACHE_LAYERS:
                raise ValueError("native cache differs")
            runtime_scales["after_first"] = mn._observe_runtime_scales(
                modules, saved, sb, "after_first_forward", "bf16")
            from torch.profiler import ProfilerActivity, profile as torch_profile
            with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                with counter.phase("native_generate"):
                    generated = model.generate(
                        input_ids=ids, attention_mask=mask, generation_config=hf["gc"],
                        max_new_tokens=mn.GENERATION_MAX_NEW_TOKENS, do_sample=False)
                    torch.cuda.synchronize()
        aux.update(synthetic_ids=ids.tolist(),
                   synthetic_generated_ids=generated.tolist(), cache=cache)
        rows = mn._fit_rows(paths, plan)
        for pass_index in (1, 2):
            scored = []
            for item_id in paths["repeat_ids"]:
                with counter.phase(f"native_repeat_teacher_p{pass_index}"):
                    score = margin_score.score_pair(
                        model, rows[item_id]["input_ids"],
                        mn.CONTINUATIONS, DEVICE)
                scored.append(mn._repeat_row(item_id, rows[item_id], score))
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
            (out / "native_aux_failure.json").write_text(json.dumps(
                {"error": error, "counter_trace": trace}, sort_keys=True))
    new_ids = generated[:, ids.shape[1]:]
    events = n.q.aggregate_profile_events(n.q.raw_profile_events(prof))
    execution_proof = n.q.analyze_profile(events)
    if not execution_proof.get("passed"):
        raise ValueError("native profiler proof did not pass")
    parity = n.q.parity_check(api, hf["w4_model"], str(candidate_dir),
                              n.q.PARAM_35_DOWN, mn.PARITY_TOLERANCE)
    parity_errs = n.q.parity_errors(parity)
    if parity_errs:
        raise ValueError("native parity errors")
    runtime_scales["after_all"] = mn._observe_runtime_scales(
        modules, saved, sb, "after_all_requests_parity", "bf16")
    m3_allocation.revalidate_binding(binding, paths, plan)
    generation_config = hf["gc"].to_dict()
    if generation_config != generation_before:
        raise ValueError("generation config changed")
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
    fingerprint_after = n.ce.w4_package_fingerprint()
    if fingerprint_after != fingerprint_before:
        raise ValueError("w4 package fingerprint changed")
    observed_before = n.ce.observed_profile(runtime_before, info_before, cache,
                                            actual_tokenizer, fingerprint_before)
    observed_after = n.ce.observed_profile(runtime_after, info_after, cache,
                                           actual_tokenizer, fingerprint_after)
    if n.ce.profile_mismatches(observed_before, profile, True):
        raise ValueError("native observed profile mismatches")
    if observed_before != observed_after:
        raise ValueError("native observed profile changed")
    n.b.assert_no_hooks(model)
    bias_after = n.b.observe_biases(model, export["proof"]["replacements"],
                                    require_cuda=True)
    source_after = n.b.file_manifest(source_dir)
    model_after = n.b.file_manifest(str(candidate_dir))
    if source_after != source_before or model_after != model_before:
        raise ValueError("candidate source/model file maps changed")
    native_identity = n.q.loaded_native_identity()
    token_lps = sum(len(r["suffix"][s]) for p in passes for r in p
                    for s in ("CORRECT", "INCORRECT"))
    if token_lps != mn.TOKEN_LPS:
        raise ValueError("native token logprob count differs")
    if sum(len(p) * mn.PATHS_PER_PAIR for p in passes) != mn.SCORED_PATHS:
        raise ValueError("native scored path count differs")
    raw = {"arm": arm, "candidate": candidate, "runtime_scales": runtime_scales,
           "aux": aux, "profile_events": events,
           "native_execution_proof": execution_proof,
           "mathematical_parity": parity, "parity_errors": parity_errs,
           "generation_config": generation_config, "counter_trace": trace,
           "bias_before": bias_before, "bias_after": bias_after,
           "source_before": source_before, "source_after": source_after,
           "model_before": model_before, "model_after": model_after,
           "runtime_before": runtime_before, "runtime_after": runtime_after,
           "info_before": info_before, "info_after": info_after,
           "observed_before": observed_before, "observed_after": observed_after,
           "fingerprint_before": fingerprint_before,
           "fingerprint_after": fingerprint_after,
           "native_identity": native_identity, "helper_calls": calls,
           "ready_for_fit": False}
    (out / "native_raw_receipt.json").write_text(json.dumps(raw, sort_keys=True))
    (out / "native_repeat.json").write_text(json.dumps({"native": passes},
                                                       sort_keys=True))
    return {"arm": arm, "scored_paths": mn.SCORED_PATHS,
            "token_logprobs": token_lps, "passes": passes,
            "candidate": candidate, "ready_for_fit": False}
