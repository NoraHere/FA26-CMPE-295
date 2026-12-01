"""Fixed24-call INT8 layer diagnostic. Every outcome is NO_QUALITY_PROGRESSION."""
import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys
import time

RUN_ID = "precision-ladder-int8-repeat-001"
HELPER_SHA = "46209eedb51eb5b4f83c1e4d32d442b0db42581bd0c502564b9fbdc18839c548"
FAILED_SHA = "4176ca86f416b97c36ff673a2446b81f0724aef6d135b70352ccf17c523b70ea"
PREPARATION_SHA = "2bd3f6a06b2e970f9aa7efd90185683e6316f13b55e8843734a36331c2fd48cf"
MODES = (False, True, False, True, False, True, False, True)
NO_PROGRESSION = "NO_QUALITY_PROGRESSION"


def load_helper(path):
    import hashlib
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != HELPER_SHA:
        raise AssertionError("requires exact frozen46209 helper")
    spec = importlib.util.spec_from_file_location("int8_repeat_frozen_ladder", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def canonical_original(path, prior):
    resolved = str(Path(path).resolve(strict=True))
    if resolved != prior["original_dir"]:
        raise AssertionError("resolved original directory must exactly equal the prior pinned canonical path")
    return resolved


def tensor_state(h, tensor):
    cpu = tensor.detach().to("cpu", copy=True).contiguous()
    storage = tensor.untyped_storage()
    try:
        version = tensor._version
    except RuntimeError as exc:
        version = {"unavailable": str(exc)}  # e.g. inference tensors; raw-byte checks remain mandatory
    return {"raw_sha256": h.tensor_sha(cpu), "dtype": str(tensor.dtype), "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "device": str(tensor.device), "storage_data_ptr": storage.data_ptr(), "storage_nbytes": storage.nbytes(), "storage_offset": tensor.storage_offset(),
            "data_ptr": tensor.data_ptr(), "version": version, "contiguous": tensor.is_contiguous(), "finite": bool(h.torch.isfinite(cpu).all())}


def persistent_state(h, tensors):
    if set(tensors) != {"qweight", "qzeros", "scales", "g_idx"}:
        raise AssertionError("exact four persistent projection tensors required")
    return {n: tensor_state(h, tensor) for n, tensor in tensors.items()}


def same_storage(left, right):
    # Address reuse after a GPU output is released is explicitly NOT an alias.
    # Only compare concurrently live tensors on the same device.
    return left.device == right.device and left.untyped_storage().nbytes() > 0 and right.untyped_storage().nbytes() > 0 \
        and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()


def pairwise(h, rows, tensors):
    pairs = []
    for left, right in itertools.combinations(rows, 2):
        a, b = tensors[left["packet_key"]], tensors[right["packet_key"]]
        delta = a.double() - b.double()
        norm = float(h.torch.linalg.vector_norm(a.double()))
        difference = float(h.torch.linalg.vector_norm(delta))
        category = "cross_mode" if left["profiled"] != right["profiled"] else ("within_profiled" if left["profiled"] else "within_unprofiled")
        pairs.append({"left_call": left["call_index"], "right_call": right["call_index"], "category": category,
                      "raw_exact": h.tensor_sha(a) == h.tensor_sha(b), "numerically_equal": bool(h.torch.equal(a, b)),
                      "changed_values": int(h.torch.count_nonzero(a != b)), "changed_raw_fp16_values": int(h.torch.count_nonzero(a.view(h.torch.int16) != b.view(h.torch.int16))),
                      "max_abs": float(delta.abs().max()), "relative_frobenius": difference / norm if norm else (0.0 if difference == 0 else None),
                      "relative_denominator": "Frobenius norm of left output; undefined if left is zero and difference nonzero"})
    return {"pairs": pairs, "n_pairs": len(pairs), "by_category": {category: {"pairs": sum(p["category"] == category for p in pairs),
            "all_raw_exact": all(p["raw_exact"] for p in pairs if p["category"] == category)} for category in ("within_profiled", "within_unprofiled", "cross_mode")},
            "all_raw_exact": bool(pairs) and all(p["raw_exact"] for p in pairs)}


def collect_calls(h, apply_fn, x_all, refs, persistent, sync, profiler_factory, stream_fact, record, packet, ms=(1, 16, 64)):
    """Small CPU-test seam; production always uses the fixed M1/16/64 schedule."""
    rows, blocks, saved_hashes = record.setdefault("calls", []), record.setdefault("blocks", []), {}
    record["native_stream"] = stream_fact()
    for m in ms:
        x = x_all[:m]  # the SAME contiguous view, object and storage for all8 calls
        if not x.is_contiguous():
            raise AssertionError("fixed input prefix is not contiguous")
        baseline = tensor_state(h, x)
        if "fixed_inputs" in record and baseline["raw_sha256"] != record["fixed_inputs"]["prefix_sha256"][str(m)]:
            raise AssertionError("native input bits differ from frozen failed-proof prefix")
        block = {"M": m, "persistent_before": persistent_state(h, persistent), "input": baseline}
        blocks.append(block)
        block_rows = []
        try:
            for index, profiled in enumerate(MODES):
                before = tensor_state(h, x)
                before_stream = stream_fact()
                if profiled:
                    out, names = h.profile_call(lambda: apply_fn(x), sync, profiler_factory)
                else:
                    sync()
                    out = apply_fn(x)
                    sync()
                    names = None
                after_stream = stream_fact()
                after = tensor_state(h, x)
                output = tensor_state(h, out)
                aliases = (["input"] if same_storage(out, x) else []) + [n for n, t in persistent.items() if same_storage(out, t)]
                # Force an independent CPU FP16 allocation before another call;
                # never retain the possibly reused GPU output tensor as evidence.
                clone = out.detach().to("cpu", copy=True).contiguous().clone()
                key = f"output_M{m}_call{index + 1}"
                packet[key] = clone
                saved_hashes[key] = h.tensor_sha(clone)
                metric = h.parity_metrics(clone, refs[m])
                labels = h.classify_kernels(names, 8) if names is not None else None
                gate = h.kernel_gate(m, labels, True) if labels is not None else None
                row = {"M": m, "call_index": index + 1, "global_call": len(rows) + 1, "profiled": profiled, "packet_key": key,
                       "input_before": before, "input_after": after, "stream_before": before_stream, "stream_after": after_stream,
                       "output": output, "output_aliases_live_input_or_state": aliases, "cpu_clone": tensor_state(h, clone), "output_sha256": saved_hashes[key],
                       "parity": metric, "kernel_events": "COLLECTED_CUDA_DEVICE_ONLY" if profiled else "NOT_COLLECTED", "kernel_names": names,
                       "kernel_labels": labels, "kernel_gate": gate}
                rows.append(row)
                block_rows.append(row)
                del out
                clone_checks = {name: h.tensor_sha(packet[name]) == digest for name, digest in saved_hashes.items()}
                row["saved_clone_hash_checks"] = clone_checks
                if before != baseline or after != baseline or before_stream != record["native_stream"] or after_stream != record["native_stream"] or aliases \
                        or output["raw_sha256"] != saved_hashes[key] or not all(clone_checks.values()):
                    raise AssertionError("input/stream/alias/saved-clone integrity problem")
                if output["dtype"] != "torch.float16" or output["shape"] != [m, refs[m].shape[1]] or not output["finite"] or not before["finite"] or not metric["pass"]:
                    raise AssertionError("nonfinite/dtype/shape/reference-parity failure")
                if profiled and not gate["ok"]:
                    raise AssertionError("missing/wrong-bit/unrecognized CUDA kernel route")
        finally:
            block["persistent_after"] = persistent_state(h, persistent)
            block["persistent_unchanged"] = block["persistent_before"] == block["persistent_after"]
            block["pairwise"] = pairwise(h, block_rows, packet)
            block["saved_clone_hash_checks"] = {name: h.tensor_sha(packet[name]) == digest for name, digest in saved_hashes.items()}
        if not block["persistent_unchanged"] or not all(block["saved_clone_hash_checks"].values()):
            raise AssertionError("persistent projection state or saved clone changed")
    record["measured_layer_calls"] = len(rows)
    record["all_output_reference_parity"] = all(row["parity"]["pass"] for row in rows)
    record["all_exact_within_each_M"] = all(block["pairwise"]["all_raw_exact"] for block in blocks)


def interpretation(record):
    if record.get("error") or not record.get("integrity_complete"):
        return "INTEGRITY_OR_NUMERIC_TECHNICAL_STOP; do not attribute differences to benign atomics"
    blocks = {b["M"]: b for b in record["blocks"]}
    if record["all_exact_within_each_M"]:
        return "NOT_REPRODUCED_UNDER_FIXED_SCHEDULE; prior failed proof remains failed"
    off_diff = any(not blocks[m]["pairwise"]["by_category"]["within_unprofiled"]["all_raw_exact"] for m in (1, 16))
    if off_diff and blocks[64]["pairwise"]["all_raw_exact"]:
        return "SUPPORTS_ROUTE_DEPENDENT_NONDETERMINISM_WITHOUT_PROFILER; does not distinguish atomic rounding from initialization/scheduling or prove installed-build causality"
    if not any(not blocks[m]["pairwise"]["by_category"]["within_unprofiled"]["all_raw_exact"] for m in (1, 16, 64)):
        return "PROFILER_SENSITIVE_EXECUTION_IMPLICATED; not proof profiler is the only cause; unprofiled quality is not authorized"
    return "REPEAT_VARIATION_OBSERVED; fixed route/profiler explanation not uniquely established"


def failed_binding(h, path, expected):
    if expected != FAILED_SHA:
        raise AssertionError("requires preserved108393 INT8 failure, not a replacement proof")
    h.require_hash(path, expected)
    prior = h.read_json(path)
    if (prior.get("run_id"), prior.get("kind"), prior.get("arm"), prior.get("companion_sha256")) != (h.RUN_ID, "engine_proof", "int8", HELPER_SHA) \
            or prior.get("completed") is not False or prior.get("proof_passed") is not False or prior.get("error") != "AssertionError('fixed layer parity/kernel/repeat proof failed before synthetic requests')":
        raise AssertionError("wrong diagnostic failure lineage")
    if [r["M"] for r in prior["layer_parity"]] != [1, 16, 64] or [r["repeat_exact"] for r in prior["layer_parity"]] != [False, False, True]:
        raise AssertionError("prior failure is not the observed packed-repeat defect")
    h.require_pre_forward(prior)  # validate saved pre-forward prerequisites; NOT an old post-call immutability claim
    return prior


def runtime_check(h, llm, tok, rendered, ids, source_pins, original, arm_receipt, inv, facts, canonical, canon_g, prior):
    engine = llm.llm_engine
    rt = h.locate_runtime(llm)
    model, runner = rt["objects"]["model"], rt["objects"]["model_runner"]
    h.assert_no_hooks(model)
    resolved = h.resolve_profile(engine)
    actual_tok = engine.get_tokenizer()
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0, max_tokens=h.SMOKE_NEW_TOKENS, seed=h.SEED)  # observed only; never sent to generation
    params = h.gptq_params(facts)
    mod = model.get_submodule(f"model.layers.{h.PARITY_LAYER}.mlp.down_proj")
    p = {"arm": "int8", "original_dir": prior["original_dir"], "source_pins": source_pins, "source_pins_after": h.verify_source_pins(),
         "readiness": h.artifact_readiness("int8", inv, facts), "runtime": {k: rt[k] for k in ("classes", "problems", "ok", "n_virtual_engines")},
         "no_initial_hooks": True, "profile_errors": h.check_profile(resolved, h.COMMON_ENGINE_PROFILE), "resolved_profile": resolved,
         "attention_backend": str(runner.attn_backend.get_name()), "runtime_facts": h.runtime_facts(), "gptq_params": params,
         "original_tokenizer_files": {n: v for n, v in original["file_sha256"].items() if not n.endswith(".safetensors")},
         "original_verification": original, "arm_verification": arm_receipt, "smoke_prompt": {"token_ids": ids},
         "engine_tokenizer": {"name_or_path": str(Path(actual_tok.name_or_path).resolve()), "eos_token_id": actual_tok.eos_token_id,
                              "smoke_ids_sha256": h.sha_json(list(actual_tok.encode(rendered, add_special_tokens=False)))},
         "effective_sampling": h.sampling_receipt(sp, resolved["generation_config_fields"], tok.eos_token_id),
         "quantized_modules": h.quantized_module_report(model, 36, 8, params["group_size"], params["desc_act"]), "canonical_decode": canonical,
         "g_idx_relationship": h.check_runtime_g_idx(canon_g, mod.g_idx) if params["desc_act"] else {"ok": mod.g_idx.numel() == 0, "runtime_numel": mod.g_idx.numel()}}
    p["imported_sources"] = h.imported_source_receipt(source_pins, "int8")
    p["common_profile_extra"] = h.common_extra(p)
    p["common_profile_sha256"] = h.common_profile_sha(resolved, p["common_profile_extra"])
    for key in ("resolved_profile", "attention_backend", "runtime_facts", "original_tokenizer_files", "engine_tokenizer", "effective_sampling", "imported_sources"):
        p[key + "_after"] = p[key]
    h.require_pre_forward(p)
    if p["common_profile_sha256"] != prior["common_profile_sha256"]:
        raise AssertionError("actual diagnostic runtime/profile differs from failed INT8 proof")
    return p, model, mod


def run(a):
    sys.dont_write_bytecode = True
    h = load_helper(a.helper)
    out = Path(a.output_dir)
    protected = [Path(a.original_dir).resolve(), Path(a.model_dir).resolve(), Path(a.preparation_root).resolve(), Path(a.failed_proof).resolve().parent]
    resolved = out.resolve()
    if out.exists() or out.is_symlink() or any(resolved.is_relative_to(p) or p.is_relative_to(resolved) for p in protected):
        raise AssertionError("new diagnostic output must be disjoint from source/preparation/failed proof")
    out.mkdir(parents=True)
    rec = {"run_id": RUN_ID, "kind": "int8_repeat_diagnostic", "diagnostic_sha256": h.sha_file(__file__), "helper_sha256": HELPER_SHA,
           "failed_proof_sha256": a.expect_failed_proof_sha256, "quality_progression": NO_PROGRESSION, "completed": False, "integrity_complete": False,
           "explicit_generate_requests": 0, "constructor_warmup": "existing LLM initialization may execute forwards; no manual warmups/retries added",
           "created_unix": time.time()}
    packet, llm, model, prior, before, original = {}, None, None, None, None, None
    try:
        if not os.environ.get("SLURM_JOB_ID") or os.environ.get("VLLM_USE_V1") != "0" or any(os.environ.get(k) != "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
            raise AssertionError("fresh allocated old-runtime offline V0 Slurm process required")
        prior = failed_binding(h, a.failed_proof, a.expect_failed_proof_sha256)
        original_dir = canonical_original(a.original_dir, prior)  # BEFORE any tokenizer or model construction
        prep = Path(a.preparation_root)
        h.require_hash(prep / "root-preparation-verification.json", PREPARATION_SHA)
        receipt = h.read_json(prep / "root-preparation-verification.json")
        h.require_hash(prep / "cpu-001/artifact-audit.json", receipt["files"]["artifact-audit.json"])
        audit = h.read_json(prep / "cpu-001/artifact-audit.json")
        if receipt.get("passed") is not True or audit.get("companion_sha256") != HELPER_SHA or audit.get("kind") != "artifact_audit":
            raise AssertionError("approved CPU preparation002 artifact audit missing")
        rec["cpu_preparation"] = {"root_receipt_sha256": PREPARATION_SHA, "artifact_audit_sha256": receipt["files"]["artifact-audit.json"], "question_artifacts_read": False}
        pins = h.verify_source_pins()
        if not pins["ok"]:
            raise AssertionError("installed disk source/binary pins differ")
        preload = h.runtime_facts()
        rec["preload_runtime"] = preload
        if not h.torch.cuda.is_available() or h.torch.cuda.device_count() != 1 or any(preload[k] != prior["runtime_facts"][k] for k in
                ("python", "torch", "torch_build_sha256", "cuda", "vllm", "transformers", "gpu_name", "gpu_capability", "cudnn")):
            raise AssertionError("old A100 software/build/runtime prerequisites differ before loading")
        original = h.verify_artifact("original", a.original_manifest, original_dir, subset_only_nonweights=True)
        before = h.verify_artifact("int8", a.manifest, a.model_dir)
        inv = h.tensor_inventory(a.model_dir, before["file_sha256"])
        facts = h.read_config_facts(a.model_dir)
        ready = h.artifact_readiness("int8", inv, facts)
        rec["source_before"] = {"original": original, "int8": before, "readiness": ready, "config_facts": facts, "tensor_inventory_sha256": h.sha_json(inv)}
        if not ready["ok"] or ready != audit["arms"]["int8"]["readiness"] or before != audit["arms"]["int8"]["verification"]:
            raise AssertionError("own INT8 source/readiness differs from CPU preparation002")
        if original["file_sha256"] != {n: v for n, v in audit["arms"]["original"]["verification"]["file_sha256"].items() if not n.endswith(".safetensors")}:
            raise AssertionError("original tokenizer/config differs from CPU preparation002")
        prefix = f"model.layers.{h.PARITY_LAYER}.mlp.down_proj"
        params = h.gptq_params(facts)
        ref_w, canonical = h.decode_layer(a.model_dir, inv, prefix, 8, params["group_size"], h.zero_offset(params))
        if canonical != prior["canonical_decode"]:
            raise AssertionError("canonical layer differs from failed proof")
        canon_g = h.read_tensors(a.model_dir, inv, [prefix + ".g_idx"])[prefix + ".g_idx"]
        x_cpu, input_receipt = h.parity_input_record(11008)
        if input_receipt != prior["layer_parity_inputs"]:
            raise AssertionError("fixed input draw/prefix hashes differ from failed proof")
        refs = {m: x_cpu[:m].float() @ ref_w for m in h.PARITY_MS}
        if any(h.tensor_observation(refs[r["M"]]) != r["reference"] for r in prior["layer_parity"]):
            raise AssertionError("CPU reference differs from preserved proof")
        packet.update({"input_fp16": x_cpu.clone(), **{f"reference_M{m}_fp32": ref for m, ref in refs.items()}})
        rec["fixed_inputs"], rec["canonical_decode"] = input_receipt, canonical
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(original_dir, local_files_only=True, trust_remote_code=False)
        rendered = tok.apply_chat_template([{"role": "user", "content": h.SMOKE_TEXT}], tokenize=False, add_generation_prompt=True)
        ids = list(tok.encode(rendered, add_special_tokens=False))  # binding only; never passed to inference
        from vllm import LLM
        started = time.monotonic()
        llm = LLM(**h.engine_kwargs("int8", a.model_dir, original_dir))
        rec["constructor_seconds"] = time.monotonic() - started
        binding, model, mod = runtime_check(h, llm, tok, rendered, ids, pins, original, before, inv, facts, canonical, canon_g, prior)
        rec["runtime_before"] = binding
        tensors = {n: getattr(mod, n) for n in ("qweight", "qzeros", "scales", "g_idx")}
        rec["projection_preloaded"] = persistent_state(h, tensors)
        rec["runtime_vs_canonical"] = {n + "_raw_equal": rec["projection_preloaded"][n]["raw_sha256"] == canonical[n + "_sha256"] for n in tensors}
        rec["runtime_vs_canonical"]["note"] = "qweight/g_idx are post-loader shuffle; equality is observed, not assumed or repaired"
        x_all = x_cpu.to("cuda:0")
        # Preserve the frozen layer-call inference context. If an inference
        # tensor lacks a version counter, record that fact; raw hashes still gate.
        with h.torch.inference_mode():
            collect_calls(h, lambda x: mod.quant_method.apply(mod, x, None), x_all, refs, tensors, h._sync_cuda, h.profiler_factory(),
                          lambda: {"device": str(h.torch.cuda.current_stream().device), "cuda_stream": h.torch.cuda.current_stream().cuda_stream}, rec, packet)
        rec["integrity_complete"] = len(rec["calls"]) == 24 and all(len(b["pairwise"]["pairs"]) == 28 for b in rec["blocks"])
        rec["completed"] = rec["integrity_complete"]
    except BaseException as exc:
        rec["error"] = repr(exc)
    finally:
        final_errors = {}
        if model is not None:
            try:
                h.assert_no_hooks(model)
                rec["runtime_after"], _, _ = runtime_check(h, llm, tok, rendered, ids, pins, original, before, inv, facts, canonical, canon_g, prior)
                if rec["runtime_before"] != rec["runtime_after"]:
                    raise AssertionError("runtime/profile/imported sources changed")
            except BaseException as exc:
                final_errors["runtime"] = repr(exc)
        if before is not None:
            try:
                rec["artifact_after"] = h.verify_artifact("int8", a.manifest, a.model_dir)
                rec["original_after"] = h.verify_artifact("original", a.original_manifest, original_dir, subset_only_nonweights=True)
                if rec["artifact_after"] != before or rec["original_after"] != original:
                    raise AssertionError("source files changed")
            except BaseException as exc:
                final_errors["artifacts"] = repr(exc)
        if prior is not None:
            try:
                h.require_hash(a.failed_proof, FAILED_SHA)
                h.require_hash(a.helper, HELPER_SHA)
                if not h.verify_source_pins()["ok"]:
                    raise AssertionError("installed source/binary changed")
                h.require_hash(Path(a.preparation_root) / "root-preparation-verification.json", PREPARATION_SHA)
                if "cpu_preparation" in rec:
                    h.require_hash(Path(a.preparation_root) / "cpu-001/artifact-audit.json", rec["cpu_preparation"]["artifact_audit_sha256"])
            except BaseException as exc:
                final_errors["source_and_evidence"] = repr(exc)
        if final_errors:
            rec["final_integrity_errors"] = final_errors
            rec["integrity_complete"] = rec["completed"] = False
        try:
            if packet:
                from safetensors.torch import save_file
                save_file(packet, str(out / "tensors.safetensors"))
                rec["tensor_packet"] = {"file": "tensors.safetensors", "sha256": h.sha_file(out / "tensors.safetensors"),
                                        "tensors": {n: h.tensor_observation(t) for n, t in packet.items()}}
                if any(rec["tensor_packet"]["tensors"][row["packet_key"]]["raw_sha256"] != row["output_sha256"] for row in rec.get("calls", [])):
                    raise AssertionError("saved output packet differs from measured independent clone hashes")
        except BaseException as exc:
            rec["packet_error"] = repr(exc)
            rec["integrity_complete"] = rec["completed"] = False
        if rec.get("error"):
            rec["integrity_complete"] = rec["completed"] = False
        rec["measured_layer_calls"] = len(rec.get("calls", []))
        rec["interpretation"] = interpretation(rec)
        rec["quality_progression"] = NO_PROGRESSION
        rec["finished_unix"] = time.time()
        h.write_json(out / "diagnostic.json", h._jsonable(rec))
    print(json.dumps({k: rec[k] for k in ("run_id", "completed", "measured_layer_calls", "interpretation", "quality_progression")}))
    return 0 if rec["integrity_complete"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("helper", "failed-proof", "expect-failed-proof-sha256", "preparation-root", "original-dir", "original-manifest", "model-dir", "manifest", "output-dir"):
        parser.add_argument("--" + name, required=True)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
