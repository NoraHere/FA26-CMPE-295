"""Bounded J2 native/evaluation integration wrapper (no loaders invented)."""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT.parent
for candidate in (ROOT, CODE, CODE / "refs", CODE / "j2-native001",
                  CODE / "j2-eval-tasks001", CODE / "j2-export001",
                  CODE / "j2-solve001", CODE / "j2-calibration001"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import bias_export_001 as b
import forward_counter
import j1_run_reference as j1
import j2_calibration
import j2_eval_tasks as et
import j2_export
import j2_native as n
import j2_solve
import judge_int4_001 as q
import derived_w4_verifier_001 as dw
import run_j1
import judge_baseline_001 as jb
import judge_compression_eval_001 as ce
import judge_fresh_001 as fr
import margin_score
import semantic_math_001 as sm
import token_plans

SCHEMA = "j2-eval-packet-v1"
ARMS = ("WIKI_REPLAY", "JUDGE_MIX")
RUN_ID = "direct-int4-judge-001|j2-eval-runner"
PINNED = {
    "development_items": "f61ce3bdb0d10f261a767c1da2c19c18c73d0582905aa32339cd8fa6156595bb",
    "old_plan": "a3db6ed18cbd58ca79f77d29a7102b855e5e729baa3d0c76fa41e675dbfe6882",
    "profile_spec": "be77c69e2caffb1c63f41a21fc4c1cde9429f93e32a54bc18674e55769992760",
    "math_prepared": "060c858843a09969e5b78214bdddcb0a080a928c784493e5069dbd81a4e843a8",
}
PARSER_SHA = "53dd5f8f8921f78c258f4bde0c51545532a8bf254812737fd28694247173c076"
CORRECT_IDS = [52320, 44840, 151645]
INCORRECT_IDS = [38439, 868, 44840, 151645]
REF_KEYS = ("registry", "development_items", "old_plan", "math_prepared", "profile_spec")
EXTRA_CODE = ("collector", "margin_score", "j1_run_reference", "run_j1",
              "wrapper", "token_plans")
PACKET_KEYS = {"schema", "arm", "registry", "development_items", "old_plan",
               "math_prepared", "profile_spec", "binding", "code"}


def _sha(path):
    return jb.sha256_file(path)


def _load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _hash(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(
            c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be 64 lowercase hex")


def _ref(value, label, pin=None):
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{label} must be a path/sha256 ref")
    if not isinstance(value["path"], str) or not Path(value["path"]).is_absolute():
        raise ValueError(f"{label}.path must be absolute")
    _hash(value["sha256"], f"{label}.sha256")
    path = Path(value["path"]).resolve()
    if not path.is_file() or _sha(path) != value["sha256"]:
        raise ValueError(f"{label} file/hash differs")
    if pin is not None and value["sha256"] != pin:
        raise ValueError(f"{label} differs from the root pin")
    return path


def _exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label} must have exactly {sorted(keys)}")


def _new_out(path):
    out = Path(path)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    out.mkdir(parents=False)
    return out


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1, sort_keys=True)


def validate_binding(binding):
    _exact(binding, {"CORRECT", "INCORRECT"}, "binding")
    if binding["CORRECT"] != CORRECT_IDS or binding["INCORRECT"] != INCORRECT_IDS:
        raise ValueError("binding continuations differ from the frozen pins")
    return j1.validate_binding({
        "canonical_terminal_eos_id": 151645,
        "continuations": {"CORRECT": list(CORRECT_IDS),
                          "INCORRECT": list(INCORRECT_IDS)}})


def _module_map():
    return {
        "j2_export": j2_export, "j2_solve": j2_solve,
        "j2_calibration": j2_calibration, "judge_int4": q,
        "bias_export": b, "derived_w4_verifier": dw,
        "j2_native": n, "judge_compression_eval": ce, "judge_baseline": jb,
        "j1_recover_entry": n.rec, "forward_counter": forward_counter,
        "collector": et, "margin_score": margin_score,
        "j1_run_reference": j1, "run_j1": run_j1,
        "wrapper": sys.modules[__name__], "token_plans": token_plans,
    }


def validate_code(packet):
    _exact(packet["code"], set(n.CODE_KEYS) | set(EXTRA_CODE), "code")
    modules = _module_map()
    for key, digest in packet["code"].items():
        _hash(digest, f"code.{key}")
        module = modules.get(key)
        if module is None or _sha(module.__file__) != digest:
            raise ValueError(f"actual imported {key} source hash differs")
    return True


def validate_packet(packet, packet_sha=None):
    _exact(packet, PACKET_KEYS, "packet")
    if packet["schema"] != SCHEMA or packet["arm"] not in ARMS:
        raise ValueError("packet schema/arm is invalid")
    if packet_sha is not None:
        _hash(packet_sha, "packet_sha256")
        if packet["schema"] != SCHEMA:
            raise ValueError("packet schema differs")
    paths = {key: _ref(packet[key], key, PINNED.get(key)) for key in REF_KEYS}
    binding = validate_binding(packet["binding"])
    validate_code(packet)
    return paths, binding


def validate_math_bundle(bundle, old_plan):
    _exact(bundle, {"kind", "old_plan_sha256", "semantic_panel_sha256",
                    "parser_sha256", "items", "gold", "max_new_tokens",
                    "exact_repeats", "selection_or_new_questions"}, "math bundle")
    if not isinstance(bundle["kind"], str) or not bundle["kind"]:
        raise ValueError("math bundle kind is missing")
    if bundle["old_plan_sha256"] != PINNED["old_plan"]:
        raise ValueError("math bundle old-plan SHA differs")
    if bundle["parser_sha256"] != PARSER_SHA:
        raise ValueError("math parser SHA differs")
    if bundle["max_new_tokens"] != 1024 or bundle["exact_repeats"] != 8:
        raise ValueError("math cap/repeat count differs")
    if bundle["selection_or_new_questions"] is not False:
        raise ValueError("math bundle selects or adds questions")
    if fr.frozen(bundle["items"]) != old_plan["math_items"]:
        raise ValueError("math bundle items differ from the old plan")
    if len(bundle["items"]) != 200 or len(bundle["gold"]) != 200:
        raise ValueError("math bundle requires 200 items/gold entries")
    gold = {}
    for key, value in bundle["gold"].items():
        try:
            gold[key] = value if isinstance(value, Fraction) else Fraction(str(value))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"invalid gold fraction for {key}") from exc
    if set(gold) != {item["problem_id"] for item in bundle["items"]}:
        raise ValueError("math gold keys differ from item ids")
    return bundle, gold


def load_data(paths, binding):
    items = _load(paths["development_items"])
    if not isinstance(items, list) or len(items) != 1800:
        raise ValueError("development_items must contain 1800 items")
    j1.validate_items(items, binding)
    old_plan = j1.validate_old_plan(_load(paths["old_plan"]))
    bundle = _load(paths["math_prepared"])
    bundle, gold = validate_math_bundle(bundle, old_plan)
    profile = _load(paths["profile_spec"])
    return items, old_plan, bundle, gold, profile


def verify_registry(path, expected_sha):
    registry = _load(path)
    if registry.get("kind") != "j2_two_control_registry":
        raise ValueError("registry kind differs")
    if registry.get("ready_for_quality") is not True or registry.get("quality_accepted") is not False:
        raise ValueError("registry readiness/quality flags differ")
    arms = registry.get("arms")
    if not isinstance(arms, dict) or set(arms) != set(ARMS):
        raise ValueError("registry must contain exactly both arms")
    entries = []
    for arm in ARMS:
        entry = arms[arm]
        refs = entry.get("refs")
        if not isinstance(refs, dict) or set(refs) != {"packet", "native_proof", "acceptance"}:
            raise ValueError(f"registry {arm} refs are incomplete")
        for key in refs:
            _ref(refs[key], f"registry.{arm}.{key}")
        if entry.get("packet_sha256") != refs["packet"]["sha256"]:
            raise ValueError(f"registry {arm} packet SHA differs")
        entries.append(refs)
    built = n.build_registry(entries)
    if built != registry:
        raise ValueError("saved registry differs from independent rebuild")
    if _sha(path) != expected_sha:
        raise ValueError("registry SHA differs from packet")
    return registry


def check_input_joins(tokenizer, items, math_items):
    for index, item in enumerate(items):
        text = item.get("text", item.get("prompt"))
        ids = item["input_ids"]
        if text is None or jb.sha256_text(text) != item.get("prompt_sha256", item.get("rendered_input_sha256")):
            raise ValueError(f"judge item {index}: prompt hash join differs")
        if jb.token_hash(ids) != item.get("token_sha256", item.get("prompt_token_sha256")):
            raise ValueError(f"judge item {index}: token hash join differs")
        if [int(t) for t in tokenizer.encode(text, add_special_tokens=False)] != ids:
            raise ValueError(f"judge item {index}: encode join differs")
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        if decoded != text:
            raise ValueError(f"judge item {index}: decode text join differs")
        if [int(t) for t in tokenizer.encode(decoded, add_special_tokens=False)] != ids:
            raise ValueError(f"judge item {index}: decode/encode join differs")
    for index, item in enumerate(math_items):
        text, ids = item["_text"], item["_ids"]
        if jb.sha256_text(text) != item.get("prompt_sha256", jb.sha256_text(text)):
            raise ValueError(f"math item {index}: prompt hash join differs")
        if jb.token_hash(ids) != item.get("token_sha256", jb.token_hash(ids)):
            raise ValueError(f"math item {index}: token hash join differs")
        if [int(t) for t in tokenizer.encode(text, add_special_tokens=False)] != ids:
            raise ValueError(f"math item {index}: encode join differs")
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        if decoded != text:
            raise ValueError(f"math item {index}: decode text join differs")
        if [int(t) for t in tokenizer.encode(decoded, add_special_tokens=False)] != ids:
            raise ValueError(f"math item {index}: decode/encode join differs")
    return True


def _code_hashes():
    return {key: _sha(module.__file__) for key, module in _module_map().items()}


def _input_hashes(paths):
    return {key: _sha(path) for key, path in paths.items()}


def _source_tokenizer_hashes(source_dir, profile):
    names = (profile.get("expect") or {}).get("tokenizer_files_sha256") or {}
    try:
        actual = {name: _sha(Path(source_dir) / name) for name in names}
    except FileNotFoundError as exc:
        raise ValueError(f"source tokenizer file missing: {exc.filename}") from exc
    if actual != names:
        raise ValueError("actual source tokenizer hashes differ from profile")
    return actual


def _info(hf, tokenizer, torch):
    model = hf["model"]
    info = dict(hf["info"])
    info["effective_generation_config"] = hf["gc"].to_dict()
    info["attn_implementation"] = getattr(
        getattr(model, "config", None), "_attn_implementation",
        info.get("attn_implementation"))
    dtypes = {str(p.dtype) for p in model.parameters()}
    info["model_dtype"] = ("torch.bfloat16"
                           if dtypes <= {"torch.bfloat16", "torch.int32"}
                           else "mixed")
    info["torch_deterministic_algorithms"] = bool(
        torch.are_deterministic_algorithms_enabled())
    info["tokenizer_chat_template_sha256"] = ce.sha_json(tokenizer.chat_template)
    return info


def _check_native_facts(facts, accepted_record):
    proof = facts.get("execution_proof") or {}
    recomputed = q.analyze_profile(proof.get("relevant_events") or [])
    if recomputed.get("passed") is not True:
        raise ValueError("live native execution proof did not pass")
    for key in ("passed", "marlin_op_calls", "marlin_cuda_kernel_events",
                "marlin_cuda_kernel_device_time_us"):
        if recomputed.get(key) != proof.get(key):
            raise ValueError(f"live native proof {key} differs from recomputation")
    for key in ("marlin_op_calls", "marlin_cuda_kernel_events",
                "marlin_cuda_kernel_device_time_us"):
        if not isinstance(proof.get(key), (int, float)) or proof[key] <= 0:
            raise ValueError(f"live native proof lacks positive {key}")
    identity = ce.canonical_native_identity(facts.get("native_identity") or {})
    accepted = ce.canonical_native_identity(accepted_record["native_identity"])
    if identity != accepted:
        raise ValueError("live native identity differs from accepted proof")
    return proof


def _first_primary_cache(hf, item, counter, torch):
    ids = torch.tensor([item["input_ids"]], dtype=torch.long, device="cuda:0")
    with counter.phase("cache_prefill"):
        with torch.inference_mode():
            out = hf["model"](input_ids=ids, attention_mask=torch.ones_like(ids),
                              use_cache=True)
    cache = ce.observe_cache_tensors(out.past_key_values, 36)
    ce.check_live_bf16_cuda(cache)
    if cache.get("n_layers") != 36:
        raise ValueError("cache prefill is not 36 layers")
    return cache


def _arm_packet(registry, arm):
    ref = registry["arms"][arm]["refs"]["packet"]
    return n.load_packet(ref["path"], ref["sha256"])


def _initial_process(arm, packet_sha):
    return {"run_id": RUN_ID, "kind": "j2_eval_runner", "arm": arm,
            "completed": False, "accepted_for_native": False,
            "quality_accepted": False, "native_proof_pending": True,
            "packet_sha256": packet_sha, "error": None, "phase": "startup",
            "counter_trace": {}, "counts": {}}


def run_gpu(packet, packet_sha, paths, binding, registry, out_dir,
            out=None, process=None):
    if out is None:
        out = _new_out(out_dir)
        process = _initial_process(packet["arm"], packet_sha)
    else:
        out = Path(out_dir)
        process = process or _initial_process(packet["arm"], packet_sha)
    counter = None
    model = None
    before_bias = after_bias = None
    started = time.monotonic()
    process["started_unix"] = time.time()
    try:
        n.rec._check_slurm(os.environ)
        torch = __import__("torch")
        process["gpu"] = n.rec._gpu_health(torch)
        process["preload"] = n.rec._preload(
            torch, n.rec.LIBRARY_FILE, n.EXPECTED_BINARY_SHA, list(n.rec.REQUIRED_OPS))
        process["phase"] = "preload_done"
        q = sys.modules["judge_int4_001"]
        q.import_gptq_api()
        profile = _load(paths["profile_spec"])
        fingerprint_before = ce.w4_package_fingerprint()
        n.rec._profile_matches(fingerprint_before, profile.get("w4_expect") or {})
        items, old_plan, bundle, gold, profile = load_data(paths, binding)
        registry = verify_registry(paths["registry"], packet["registry"]["sha256"])
        selected = _arm_packet(registry, packet["arm"])
        arm_entry = registry["arms"][packet["arm"]]
        accepted_record = _load(arm_entry["refs"]["native_proof"]["path"])
        verified = n.verify_native(
            selected, accepted_record, arm_entry["packet_sha256"])
        export = verified["export"]
        source_dir = export["export_packet"]["paths"]["source_dir"]
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
        torch.cuda.reset_peak_memory_stats()
        hf, native = ce.load_w4(
            selected["model_dir"], tokenizer,
            {"source_embedding_sha256": export["embedding"]}, torch)
        model = hf["model"]
        process["phase"] = "model_loaded"
        b.assert_no_hooks(model)
        before_bias = b.observe_biases(
            model, export["proof"]["replacements"], require_cuda=True)
        process["bias_before"] = before_bias
        before_source = b.file_manifest(source_dir)
        before_model = b.file_manifest(selected["model_dir"])
        before_code = _code_hashes()
        before_inputs = _input_hashes(paths)
        process.update(
            module_inventory=native["module_inventory"],
            high_precision=native["high_precision"],
            tied_embedding=native["tied_embedding"],
            tied_embedding_errors=native["tied_embedding_errors"],
            runtime_scale_dtypes=native["runtime_scale_dtypes"],
            generation_config_before=hf["gc"].to_dict(),
            source_files_before=before_source, model_files_before=before_model,
            code_before=before_code, input_files_before=before_inputs,
            native_accepted_refs=registry["arms"][packet["arm"]]["refs"],
            export_record_sha256=selected["export_record"]["sha256"],
            tensor_proof_sha256=selected["tensor_proof"]["sha256"])
        counter = forward_counter.ForwardCounter(model)
        cache = _first_primary_cache(hf, items[0], counter, torch)
        info = _info(hf, tokenizer, torch)
        actual_tokenizer = _source_tokenizer_hashes(source_dir, profile)
        check_input_joins(tokenizer, items, bundle["items"])
        observed = ce.observed_profile(jb.runtime_metadata(), info, cache,
                                       actual_tokenizer, fingerprint_before)
        mismatches = ce.profile_mismatches(observed, profile, True)
        if mismatches:
            raise ValueError(f"eval runtime profile mismatches: {mismatches[:5]}")
        process.update(cache=cache, observed_before=observed,
                       observed_profile=observed,
                       runtime=jb.runtime_metadata(), info=info,
                       tokenizer_files=actual_tokenizer,
                       fingerprint_before=fingerprint_before)
        native_facts = {"module_inventory": native["module_inventory"],
                        "high_precision": native["high_precision"],
                        "tied_embedding": native["tied_embedding"],
                        "tied_embedding_errors": native["tied_embedding_errors"],
                        "runtime_scale_dtypes": native["runtime_scale_dtypes"]}
        process["native_facts"] = native_facts
        judge_out = out / "judge"
        math_out = out / "math"
        process["phase"] = "judge"
        judge_started = time.monotonic()
        judge_result = et.collect_judge(
            hf, items, binding, judge_out, counter, native_facts=native_facts)
        process["judge_wall_seconds"] = time.monotonic() - judge_started
        process["judge"] = judge_result
        process["counts"]["judge"] = judge_result["counts"]
        payload_sha = ce.sha_json(
            {row["name"]: row["derived"] for row in export["proof"]["tensors"]})
        identity = {"plan_sha256": PINNED["old_plan"], "arm": packet["arm"],
                    "profile": "j2-eval", "param_sha256": payload_sha,
                    "artifact_sha256": selected["export_record"]["sha256"],
                    "eos_ids": list(hf["eos_ids"]), "gold": gold}
        process["phase"] = "math"
        math_started = time.monotonic()
        math_result = et.collect_math(hf, bundle["items"], math_out, counter,
                                      identity)
        process["math_wall_seconds"] = time.monotonic() - math_started
        process["math"] = math_result
        process["counts"]["math"] = math_result["counts"]
        trace = copy.deepcopy(counter.trace)
        process["counter_trace"] = trace
        counter.close()
        counter = None
        b.assert_no_hooks(model)
        after_bias = b.observe_biases(
            model, export["proof"]["replacements"], require_cuda=True)
        process["bias_after"] = after_bias
        after_source = b.file_manifest(source_dir)
        after_model = b.file_manifest(selected["model_dir"])
        after_code = _code_hashes()
        after_inputs = _input_hashes(paths)
        fingerprint_after = ce.w4_package_fingerprint()
        if after_source != before_source or after_model != before_model:
            raise ValueError("source/model file maps changed")
        if after_code != before_code or after_inputs != before_inputs:
            raise ValueError("code/input file maps changed")
        if after_bias != before_bias:
            raise ValueError("bias observations changed")
        if fingerprint_after != fingerprint_before:
            raise ValueError("W4 fingerprint changed")
        if hf["gc"].to_dict() != process["generation_config_before"]:
            raise ValueError("generation config changed")
        proof = _check_native_facts(native_facts, accepted_record)
        identity_now = ce.canonical_native_identity(q.loaded_native_identity())
        accepted_identity = ce.canonical_native_identity(accepted_record["native_identity"])
        first_identity = ce.canonical_native_identity(native_facts["native_identity"])
        if identity_now != accepted_identity or identity_now != first_identity:
            raise ValueError("final live native identity differs from accepted/profiled identity")
        actual_tokenizer_after = _source_tokenizer_hashes(source_dir, profile)
        if actual_tokenizer_after != actual_tokenizer:
            raise ValueError("source tokenizer hashes changed after collection")
        info_after = _info(hf, tokenizer, torch)
        runtime_after = jb.runtime_metadata()
        observed_after = ce.observed_profile(
            runtime_after, info_after, cache, actual_tokenizer_after,
            fingerprint_after)
        if observed_after != observed:
            raise ValueError("live after profile differs from before")
        if ce.profile_mismatches(observed_after, profile, True):
            raise ValueError("live after profile mismatches the spec")
        process["phase"] = "complete"
        process.update(
            completed=True, native_proof_pending=False,
            judge=judge_result, math=math_result,
            counts={"judge": judge_result["counts"], "math": math_result["counts"]},
            counter_trace=trace,
            bias_before=before_bias, bias_after=after_bias,
            source_files_after=after_source, model_files_after=after_model,
            code_after=after_code, input_files_after=after_inputs,
            fingerprint_after=fingerprint_after,
            observed_after=observed_after, runtime_after=runtime_after,
            info_after=info_after,
            tokenizer_files_after=actual_tokenizer_after,
            generation_config_after=hf["gc"].to_dict(),
            native_identity=identity_now,
            native_execution_proof=proof,
            math_config={**copy.deepcopy(hf["gc"].to_dict()),
                         "max_new_tokens": 1024},
            peak_memory_bytes=torch.cuda.max_memory_allocated())
    except BaseException as exc:
        process["error"] = repr(exc)
        raise
    finally:
        if counter is not None:
            try:
                process["counter_trace"] = copy.deepcopy(counter.trace)
                counter.close()
            except Exception as exc:
                process.setdefault("cleanup_errors", []).append(repr(exc))
                process["completed"] = False
        if model is not None:
            try:
                b.assert_no_hooks(model)
            except Exception as exc:
                process.setdefault("cleanup_errors", []).append(repr(exc))
                process["completed"] = False
        partial = {}
        for name in ("judge", "math"):
            path = out / name / "counts.json"
            if path.is_file():
                partial[name] = {"path": str(path), "sha256": _sha(path)}
        if partial:
            process["partial_counts"] = partial
        process["finished_unix"] = time.time()
        process["wall_seconds"] = time.monotonic() - started
        _write_json(out / "process.json", process)
    return process


def main(argv=None):
    parser = argparse.ArgumentParser(description="J2 native/evaluation wrapper")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    _hash(args.packet_sha256, "packet_sha256")
    if args.verify_only:
        if _sha(args.packet) != args.packet_sha256:
            raise ValueError("packet file SHA differs")
        packet = _load(args.packet)
        paths, binding = validate_packet(packet, args.packet_sha256)
        if args.arm != packet["arm"]:
            raise ValueError("--arm differs from packet arm")
        load_data(paths, binding)
        verify_registry(paths["registry"], packet["registry"]["sha256"])
        if "gptqmodel" in sys.modules:
            raise RuntimeError("verify-only imported GPTQ")
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            raise RuntimeError("verify-only initialized CUDA")
        print(json.dumps({"status": "J2_EVAL_PACKET_VERIFY_ONLY_OK",
                          "arm": packet["arm"]}))
        return 0
    out = _new_out(args.out)
    process = _initial_process(args.arm, args.packet_sha256)
    try:
        if _sha(args.packet) != args.packet_sha256:
            raise ValueError("packet file SHA differs")
        packet = _load(args.packet)
        paths, binding = validate_packet(packet, args.packet_sha256)
        if args.arm != packet["arm"]:
            raise ValueError("--arm differs from packet arm")
        registry = _load(paths["registry"])
    except BaseException as exc:
        process["error"] = repr(exc)
        process["finished_unix"] = time.time()
        _write_json(out / "process.json", process)
        raise
    run_gpu(packet, args.packet_sha256, paths, binding, registry, args.out,
            out=out, process=process)
    return 0


if __name__ == "__main__":
    sys.exit(main())
