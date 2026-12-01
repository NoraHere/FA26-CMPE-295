"""Closed two-control J2 native proof, acceptance verifier and registry."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for candidate in (ROOT, ROOT.parent, ROOT.parent / "refs",
                  ROOT.parent / "j2-export001", ROOT.parent / "j2-solve001"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import bias_export_001 as b
import judge_baseline_001 as jb
import judge_compression_eval_001 as ce
import judge_int4_001 as q
import derived_w4_verifier_001 as dw
import j2_export
import j2_solve
import j1_recover_entry as rec
import forward_counter

SCHEMA = "j2-native-packet-v1"
ARMS = ("WIKI_REPLAY", "JUDGE_MIX")
PACKET_KEYS = {"schema", "arm", "export_packet", "export_record", "tensor_proof",
               "model_dir", "profile_spec", "source_manifest", "preload", "code"}
REF_KEYS = {"export_packet", "export_record", "tensor_proof", "profile_spec",
            "source_manifest"}
CODE_KEYS = {"j2_export", "j2_solve", "j2_calibration", "judge_int4",
             "bias_export", "derived_w4_verifier", "j2_native",
             "judge_compression_eval", "judge_baseline", "j1_recover_entry",
             "forward_counter"}
PRELOAD_KEYS = {"path", "sha256", "required_ops"}
EXPECTED_BINARY_SHA = rec.EXPECTED_BINARY_SHA


def _exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label} must have exactly {sorted(keys)}")


def _hash(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be 64 lowercase hex")


def _load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _sha(path):
    return jb.sha256_file(path)


def _ref(value, label):
    _exact(value, {"path", "sha256"}, label)
    if not isinstance(value["path"], str) or not Path(value["path"]).is_absolute():
        raise ValueError(f"{label}.path must be absolute")
    _hash(value["sha256"], f"{label}.sha256")
    if not Path(value["path"]).is_file() or _sha(value["path"]) != value["sha256"]:
        raise ValueError(f"{label} file/hash differs")
    return value


def validate_packet(packet):
    _exact(packet, PACKET_KEYS, "packet")
    if packet["schema"] != SCHEMA or packet["arm"] not in ARMS:
        raise ValueError("packet schema/arm is not the closed native packet")
    for key in REF_KEYS:
        _ref(packet[key], key)
    if not Path(packet["model_dir"]).is_dir():
        raise ValueError("model_dir is missing")
    _exact(packet["preload"], PRELOAD_KEYS, "preload")
    _hash(packet["preload"]["sha256"], "preload.sha256")
    if packet["preload"]["sha256"] != EXPECTED_BINARY_SHA:
        raise ValueError("preload SHA is not the approved 9755 Marlin binary")
    if packet["preload"]["required_ops"] != list(rec.REQUIRED_OPS):
        raise ValueError("preload required_ops differs from the approved four ops")
    if Path(packet["preload"]["path"]).resolve() != Path(rec.LIBRARY_FILE).resolve():
        raise ValueError("preload path is not the approved Marlin library path")
    if not Path(packet["preload"]["path"]).is_file() or _sha(packet["preload"]["path"]) != packet["preload"]["sha256"]:
        raise ValueError("preload library path/hash differs")
    _exact(packet["code"], CODE_KEYS, "code")
    for key in CODE_KEYS:
        _hash(packet["code"][key], f"code.{key}")
    import j2_calibration
    actual = {"j2_export": _sha(j2_export.__file__),
              "j2_solve": _sha(j2_solve.__file__),
              "j2_calibration": _sha(j2_calibration.__file__),
              "judge_int4": _sha(q.__file__), "bias_export": _sha(b.__file__),
              "derived_w4_verifier": _sha(dw.__file__),
              "j2_native": _sha(__file__),
              "judge_compression_eval": _sha(ce.__file__),
              "judge_baseline": _sha(jb.__file__),
              "j1_recover_entry": _sha(rec.__file__),
              "forward_counter": _sha(forward_counter.__file__)}
    for key, digest in actual.items():
        if packet["code"][key] != digest:
            raise ValueError(f"actually imported {key} source hash differs from packet")
    return packet


def load_packet(path, expected_sha):
    _hash(expected_sha, "expected_packet_sha256")
    if _sha(path) != expected_sha:
        raise ValueError("native packet SHA differs from expected")
    return validate_packet(_load(path))


def verify_export(packet):
    export_packet = j2_export.load_packet(packet["export_packet"]["path"],
                                          packet["export_packet"]["sha256"])
    if export_packet["arm"] != packet["arm"]:
        raise ValueError("native arm differs from export packet")
    record = _load(packet["export_record"]["path"])
    if _sha(packet["export_record"]["path"]) != packet["export_record"]["sha256"]:
        raise ValueError("export record hash differs")
    j2_export.verify_export_record(record, Path(packet["tensor_proof"]["path"]))
    if _sha(packet["tensor_proof"]["path"]) != packet["tensor_proof"]["sha256"]:
        raise ValueError("tensor proof hash differs")
    raw = j2_export.raw_lineage(export_packet)
    proof = _load(packet["tensor_proof"]["path"])
    shapes = b.bias_shapes(raw["cfg_json"], n_layers=raw["cfg_json"]["num_hidden_layers"])
    recomputed = b.compare_checkpoints(export_packet["paths"]["raw_dir"],
                                      export_packet["paths"]["source_dir"],
                                      packet["model_dir"], shapes)
    for key in ("tensors", "replacements", "safetensors_metadata",
                "non_weight_files", "derived_files", "derived_headers"):
        if proof.get(key) != recomputed[key]:
            raise ValueError(f"export tensor proof subset differs: {key}")
    for key, path in (("raw_before", export_packet["paths"]["raw_dir"]),
                      ("raw_after", export_packet["paths"]["raw_dir"]),
                      ("source_before", export_packet["paths"]["source_dir"]),
                      ("source_after", export_packet["paths"]["source_dir"])):
        if proof.get(key) != b.file_manifest(path):
            raise ValueError(f"export proof {key} file map differs")
    headers, _ = b.checkpoint_headers(packet["model_dir"])
    inventory = q.check_inventory(headers, raw["cfg_json"],
                                  q.saved_stats_fn(packet["model_dir"], headers))
    if inventory != record.get("derived_inventory"):
        raise ValueError("derived inventory differs from export record")
    embedding = q.saved_tensor_sha(packet["model_dir"], headers, q.EMB_NAME)
    if embedding != record["derived_embedding_sha256"]:
        raise ValueError("derived embedding differs from export record")
    q.check_saved_config(_load(Path(packet["model_dir"]) / "quantize_config.json"),
                         _load(export_packet["paths"]["proposed_config"])["export_config"])
    for key in ("arm", "parent_identity"):
        expected = export_packet[key]
        actual = record.get("calibration_arm" if key == "arm" else key)
        if actual != expected:
            raise ValueError(f"export record {key} join differs")
    joins = {"plan_sha256": "plan", "sealed_provenance_sha256": "sealed_provenance",
             "prepare_proof_sha256": "prepare_proof",
             "proposed_config_sha256": "proposed_config",
             "source_manifest_sha256": "base_manifest",
             "raw_freeze_sha256": "freeze", "raw_record_sha256": "record",
             "raw_return_sha256": "quantize_return", "stdout_sha256": "stdout",
             "stderr_sha256": "stderr"}
    for field, key in joins.items():
        if record.get(field) != export_packet["hashes"][key]:
            raise ValueError(f"export record join differs: {field}")
    return {"export_packet": export_packet, "record": record, "proof": proof,
            "raw": raw, "inventory": inventory, "embedding": embedding}


def _check_native_record(record, export):
    if record.get("run_id") != "j2-native001" or record.get("kind") != "j2_native_proof":
        raise ValueError("not the new J2 native proof")
    if record.get("arm") != export["export_packet"]["arm"] or record.get("completed") is not True:
        raise ValueError("native proof arm/completion differs")
    if record.get("accepted_for_native") is not True or record.get("quality_accepted") is not False:
        raise ValueError("native proof acceptance flags are not truthful")
    if record.get("error") is not None:
        raise ValueError("native proof records an error")
    for key in ("native_packet_sha256", "export_record_sha256",
                "proposed_config_sha256", "source_manifest_sha256"):
        _hash(record.get(key), f"native.{key}")
    if record.get("calibration_arm") != record["arm"]:
        raise ValueError("native calibration arm differs")
    if record.get("export_proof_sha256") != _sha(record["tensor_proof_path"]):
        raise ValueError("native export proof binding differs")
    if record.get("files_before") != record.get("files_after") or record.get("files_before") != b.file_manifest(record["model_dir"]):
        raise ValueError("native model file map changed")
    if (record.get("source_files_before") != record.get("source_files_after")
            or record.get("source_files_before") != export["proof"]["source_before"]):
        raise ValueError("native source file map changed")
    if record["files_before"] != export["record"]["derived_file_sha256"]:
        raise ValueError("native model file map differs from export record")
    if {n: f["sha256"] for n, f in record["source_files_before"].items()} != export["record"]["source_files_sha256"]:
        raise ValueError("native source file map differs from export record")
    if record.get("export_code") != export["record"]["code"]:
        raise ValueError("native export code pins differ")
    if record.get("export_storage") != export["record"]["storage"]:
        raise ValueError("native export storage accounting differs")
    if record.get("export_original_reference") != export["record"]["original_reference"]:
        raise ValueError("native export original reference differs")
    if record.get("export_saved_config") != export["record"]["derived_saved_config"]:
        raise ValueError("native export saved config differs")
    if record.get("hooks_absent") is not True or record.get("attn_implementation") != "sdpa":
        raise ValueError("native hooks/attention evidence invalid")
    inventory = q.check_module_inventory(record.get("module_infos", []),
                                         q.expected_quantized_names())
    if inventory != record.get("module_inventory"):
        raise ValueError("native module inventory summary differs")
    high = q.check_high_precision(record.get("high_precision_parameters", []))
    if high != record.get("high_precision"):
        raise ValueError("native high-precision summary differs")
    q.check_kv(record.get("kv_cache", {}))
    ce.check_live_bf16_cuda(record.get("kv_cache", {}))
    if record.get("kv_cache", {}).get("n_layers") != 36:
        raise ValueError("native cache layer count is not 36")
    if record.get("bias_before") != record.get("bias_after"):
        raise ValueError("loaded bias identity changed across native proof")
    b.check_bias_observation_records(record.get("bias_before", []),
                                     export["proof"]["replacements"])
    b.check_bias_observation_records(record.get("bias_after", []),
                                     export["proof"]["replacements"])
    if record.get("bias_before") != record.get("bias_after"):
        raise ValueError("bias observations changed")
    b.recheck_bias_layout_files(record.get("bias_before", []))
    b.recheck_bias_layout_files(record.get("bias_after", []))
    cfg = export["raw"]["cfg_json"]
    expected_embedding = export["record"]["derived_embedding_sha256"]
    if (q.check_reload_tie(record.get("tied_embedding", {}), expected_embedding,
                           cfg["vocab_size"], cfg["hidden_size"])
            or record.get("tied_embedding_errors") != []):
        raise ValueError("native tied-embedding source/alias proof failed")
    prof = q.analyze_profile(record.get("profile_events", []))
    if prof != record.get("native_execution_proof") or prof.get("passed") is not True:
        raise ValueError("native profiler proof differs or did not pass")
    if q.parity_errors(record.get("mathematical_parity")) or record.get("parity_errors") != []:
        raise ValueError("native parity evidence invalid")
    if record.get("runtime_scale_dtypes") != ["torch.bfloat16"]:
        raise ValueError("runtime scale dtype is not observed BF16")
    if record.get("generation_config_before") != record.get("generation_config_after"):
        raise ValueError("generation config changed during native proof")
    identity = record.get("native_identity") or {}
    values = list((identity.get("loaded_binary_sha256") or {}).values())
    if values != [EXPECTED_BINARY_SHA]:
        raise ValueError("native proof does not show exactly the approved binary")
    if not record.get("generation_config_before") or record["generation_config_before"] != record.get("generation_config_after"):
        raise ValueError("native generation config is empty or changed")
    if record["generation_config_before"].get("max_new_tokens") != 16:
        raise ValueError("native generation config is not max_new_tokens 16")
    if record.get("fingerprint_after") != record.get("fingerprint_before"):
        raise ValueError("native runtime fingerprint changed")
    if record.get("native_proof_pending") is not False:
        raise ValueError("accepted native proof is still pending")
    if record.get("cleanup_errors"):
        raise ValueError("native proof has cleanup errors")
    spec = _load(record.get("profile_spec_path") or "")
    cache = record["kv_cache"]
    obs_before = ce.observed_profile(record["runtime"], record["info_before"], cache,
                                     record["tokenizer_files_actual"],
                                     record["fingerprint_before"])
    obs_after = ce.observed_profile(record["runtime_after"], record["info_after"], cache,
                                    record["tokenizer_files_actual"],
                                    record["fingerprint_after"])
    if obs_before != record.get("observed_before") or obs_after != record.get("observed_after"):
        raise ValueError("native observed profile was not recomputed from raw facts")
    if obs_before != obs_after:
        raise ValueError("native observed profile changed")
    if ce.profile_mismatches(obs_before, spec, True) or ce.profile_mismatches(obs_after, spec, True):
        raise ValueError("native observed profile mismatches")
    identity = record["native_identity"]
    if identity.get("source_sha256") != record["fingerprint_after"].get("w4_native_source_sha256"):
        raise ValueError("native identity source does not match W4 fingerprint")
    if not record.get("counter_trace"):
        raise ValueError("native forward counter trace is empty")
    return True


def verify_native(packet, record, packet_sha=None):
    validate_packet(packet)
    _hash(packet_sha, "native packet SHA")
    if record.get("native_packet_sha256") != packet_sha:
        raise ValueError("native record packet SHA differs")
    if record.get("source_manifest_sha256") != packet["source_manifest"]["sha256"]:
        raise ValueError("native record source manifest differs")
    if record.get("code") != packet["code"]:
        raise ValueError("native record code pins differ")
    if record.get("export_record_sha256") != packet["export_record"]["sha256"]:
        raise ValueError("native record export record differs")
    if record.get("calibration_arm") != packet["arm"]:
        raise ValueError("native record calibration arm differs")
    export = verify_export(packet)
    if packet["source_manifest"]["sha256"] != export["export_packet"]["hashes"]["base_manifest"]:
        raise ValueError("native source manifest differs from export base manifest")
    if Path(packet["source_manifest"]["path"]).resolve() != Path(
            export["export_packet"]["paths"]["base_manifest"]).resolve():
        raise ValueError("native source manifest path differs from export base manifest")
    _check_native_record(record, export)
    if record.get("proposed_config_sha256") != export["export_packet"]["hashes"]["proposed_config"]:
        raise ValueError("native record proposed config differs")
    if record.get("parent_identity") != "original":
        raise ValueError("native record parent is not original")
    if Path(record.get("model_dir", "")).resolve() != Path(packet["model_dir"]).resolve():
        raise ValueError("native record model_dir differs from packet")
    if record.get("tensor_proof_path") != packet["tensor_proof"]["path"]:
        raise ValueError("native record tensor proof path differs")
    if record.get("export_proof_sha256") != packet["tensor_proof"]["sha256"]:
        raise ValueError("native record export proof hash differs")
    if record.get("profile_spec_sha256") != packet["profile_spec"]["sha256"]:
        raise ValueError("native record profile spec differs")
    if record.get("profile_spec_path") != packet["profile_spec"]["path"]:
        raise ValueError("native record profile spec path differs")
    if record.get("source_manifest_sha256") != packet["source_manifest"]["sha256"]:
        raise ValueError("native record source manifest differs")
    if record.get("seed") != 295 or record.get("parity_tolerance") != 0.02:
        raise ValueError("native seed/tolerance differs")
    return {"export": export, "native": record}


def _scientific_runtime(runtime):
    return {k: v for k, v in (runtime or {}).items()
            if k not in ("slurm", "pid", "created_unix", "hostname")}


def build_registry(entries, verifier=verify_native):
    if not isinstance(entries, list) or len(entries) != 2:
        raise ValueError("registry requires exactly two hash-bound native entries")
    by_arm = {}
    for entry in entries:
        _exact(entry, {"packet", "native_proof", "acceptance"}, "registry entry")
        for key in ("packet", "native_proof", "acceptance"):
            _ref(entry[key], f"registry.{key}")
        packet = load_packet(entry["packet"]["path"], entry["packet"]["sha256"])
        proof = _load(entry["native_proof"]["path"])
        acceptance = _load(entry["acceptance"]["path"])
        verifier(packet, proof, entry["packet"]["sha256"])
        if acceptance != proof or proof.get("completed") is not True or proof.get("accepted_for_native") is not True:
            raise ValueError("acceptance is not the verified native proof")
        arm = packet["arm"]
        if arm not in ARMS or arm in by_arm:
            raise ValueError("registry arms must be unique WIKI_REPLAY/JUDGE_MIX")
        if proof.get("parent_identity") != "original" or proof.get("calibration_arm") != arm:
            raise ValueError("registry proof parent/calibration arm differs")
        for key in ("proposed_config_sha256", "source_manifest_sha256"):
            _hash(proof.get(key), f"registry.{key}")
        if not proof.get("code") or not proof.get("preload") or not proof.get("runtime"):
            raise ValueError("registry proof code/preload/runtime is empty")
        observed = proof.get("observed_before")
        if not observed or observed != proof.get("observed_after"):
            raise ValueError("registry proof observed before/after is empty or differs")
        by_arm[arm] = {
            "arm": arm, "parent_identity": proof["parent_identity"],
            "packet_sha256": entry["packet"]["sha256"],
            "native_proof_sha256": entry["native_proof"]["sha256"],
            "acceptance_sha256": entry["acceptance"]["sha256"],
            "proposed_config_sha256": proof["proposed_config_sha256"],
            "source_manifest_sha256": proof["source_manifest_sha256"],
            "calibration_arm": proof["calibration_arm"],
            "code": proof["code"], "preload": proof["preload"],
            "runtime": _scientific_runtime(proof.get("runtime")),
            "observed_profile": observed,
            "versions": proof.get("versions"), "refs": dict(entry),
        }
    if set(by_arm) != set(ARMS):
        raise ValueError("registry is incomplete")
    first = by_arm[ARMS[0]]
    for arm in ARMS[1:]:
        item = by_arm[arm]
        for key in ("parent_identity", "proposed_config_sha256",
                    "source_manifest_sha256", "code", "preload",
                    "observed_profile", "versions"):
            if item.get(key) != first.get(key):
                raise ValueError(f"registry cross-arm mismatch: {key}")
    return {"kind": "j2_two_control_registry", "ready_for_quality": True,
            "arms": by_arm, "quality_accepted": False,
            "native_proof_pending": False}


def _new_output(path):
    out = Path(path)
    if out.exists():
        raise FileExistsError("native output must be fresh/exclusive")
    return out


def run_native(packet, out_dir, packet_sha=None):
    rec._check_slurm(os.environ)
    out = _new_output(out_dir)
    out.mkdir()
    record = {"run_id": "j2-native001", "kind": "j2_native_proof",
              "arm": packet["arm"], "parent_identity": "original",
              "calibration_arm": packet["arm"], "completed": False,
              "accepted_for_native": False, "quality_accepted": False,
              "native_proof_pending": True, "native_packet_sha256": packet_sha,
              "export_proof_sha256": packet["tensor_proof"]["sha256"],
              "tensor_proof_path": packet["tensor_proof"]["path"],
              "export_record_sha256": packet["export_record"]["sha256"],
              "model_dir": packet["model_dir"], "seed": 295,
              "parity_tolerance": 0.02, "code": dict(packet["code"]),
              "profile_spec_path": packet["profile_spec"]["path"],
              "profile_spec_sha256": packet["profile_spec"]["sha256"],
              "source_manifest_sha256": packet["source_manifest"]["sha256"]}
    counter = None
    model = None
    try:
        torch = __import__("torch")
        health = rec._gpu_health(torch)
        preload = rec._preload(torch, packet["preload"]["path"],
                               packet["preload"]["sha256"],
                               packet["preload"]["required_ops"])
        export = verify_export(packet)
        record["proposed_config_sha256"] = export["export_packet"]["hashes"]["proposed_config"]
        record["export_record_sha256"] = packet["export_record"]["sha256"]
        record["calibration_arm"] = export["export_packet"]["arm"]
        record["source_files_before"] = b.file_manifest(export["export_packet"]["paths"]["source_dir"])
        record["export_code"] = export["record"]["code"]
        record["export_storage"] = export["record"]["storage"]
        record["export_original_reference"] = export["record"]["original_reference"]
        record["export_saved_config"] = export["record"]["derived_saved_config"]
        record["export_source_files_sha256"] = export["record"]["source_files_sha256"]
        record["export_derived_file_sha256"] = export["record"]["derived_file_sha256"]
        profile_spec = _load(packet["profile_spec"]["path"])
        fingerprint = ce.w4_package_fingerprint()
        rec._profile_matches(fingerprint, profile_spec.get("w4_expect") or {})
        api = q.import_gptq_api()
        from transformers import AutoTokenizer
        source_dir = export["export_packet"]["paths"]["source_dir"]
        tokenizer = AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
        hf, native = ce.load_w4(packet["model_dir"], tokenizer,
                                {"source_embedding_sha256": export["embedding"]}, torch)
        model = hf["model"]
        b.assert_no_hooks(model)
        before = b.observe_biases(model, export["proof"]["replacements"], require_cuda=True)
        infos, qparams = [], set()
        for name, module in model.named_modules():
            isq = isinstance(module, api.BaseQuantLinear)
            if isq or type(module).__name__ == "MarlinLinear":
                qparams |= {f"{name}.{p}" for p, _ in module.named_parameters()}
                infos.append({"name": name, "cls": type(module).__name__,
                              "is_quant_linear": isq,
                              "qweight_dtype": str(module.qweight.dtype),
                              "bits": getattr(module, "bits", None),
                              "group_size": getattr(module, "group_size", None),
                              "scales_dtype": str(getattr(module, "scales", torch.empty(0)).dtype)})
        params = [{"name": n, "dtype": str(p.dtype), "device": str(p.device)}
                  for n, p in model.named_parameters() if n not in qparams]
        info = dict(hf["info"])
        info["torch_deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
        info["tokenizer_chat_template_sha256"] = ce.sha_json(tokenizer.chat_template)
        tokenizer_files = (profile_spec.get("expect") or {}).get("tokenizer_files_sha256") or {}
        actual_tokenizer = {name: _sha(Path(source_dir) / name)
                            for name in tokenizer_files}
        if actual_tokenizer != tokenizer_files:
            raise ValueError("actual source tokenizer file hashes differ from profile spec")
        record.update(runtime=jb.runtime_metadata(), versions=q.package_versions(),
                      allocated_gpu=health, preload=preload,
                      fingerprint_before=fingerprint, info_before=info,
                      files_before=b.file_manifest(packet["model_dir"]),
                      module_infos=infos, high_precision_parameters=params,
                      hooks_absent=True, attn_implementation=info["attn_implementation"],
                      generation_config_before=hf["gc"].to_dict(),
                      module_inventory=q.check_module_inventory(infos, q.expected_quantized_names()),
                      high_precision=q.check_high_precision(params),
                      tied_embedding=native["tied_embedding"],
                      tied_embedding_errors=native["tied_embedding_errors"],
                      runtime_scale_dtypes=native["runtime_scale_dtypes"],
                      bias_before=before, synthetic_text=q.SMOKE_PROMPT)
        if not record["generation_config_before"]:
            raise ValueError("generation config is empty")
        counter = forward_counter.ForwardCounter(model)
        ids = tokenizer(q.SMOKE_PROMPT, return_tensors="pt")["input_ids"].to("cuda:0")
        mask = tokenizer(q.SMOKE_PROMPT, return_tensors="pt")["attention_mask"].to("cuda:0")
        record["synthetic_ids"] = ids.tolist()
        with torch.inference_mode():
            with counter.phase("native_prefill"):
                forward = model(input_ids=ids, attention_mask=mask, use_cache=True)
            cache = ce.observe_cache_tensors(forward.past_key_values, 36)
            ce.check_live_bf16_cuda(cache)
            if cache.get("error") or cache.get("n_layers") != 36:
                raise ValueError("native cache is not the actual 36-layer cache")
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                with counter.phase("native_generate"):
                    generated = model.generate(input_ids=ids, attention_mask=mask,
                                               generation_config=hf["gc"],
                                               max_new_tokens=16, do_sample=False)
                torch.cuda.synchronize()
        counter.close()
        record["synthetic_generated_ids"] = generated.tolist()
        new_ids = generated[:, ids.shape[1]:]
        record["synthetic_new_ids"] = new_ids.tolist()
        record["synthetic_new_text"] = tokenizer.batch_decode(new_ids, skip_special_tokens=False)
        events = q.aggregate_profile_events(q.raw_profile_events(prof))
        record.update(kv_cache=cache, profile_events=events,
                      native_execution_proof=q.analyze_profile(events),
                      native_identity=q.loaded_native_identity(),
                      mathematical_parity=q.parity_check(api, hf["w4_model"],
                                                         packet["model_dir"],
                                                         q.PARAM_35_DOWN, 0.02))
        if not record["native_execution_proof"].get("passed"):
            raise ValueError("native profiler proof did not pass")
        record["parity_errors"] = q.parity_errors(record["mathematical_parity"])
        record["generation_config_after"] = hf["gc"].to_dict()
        record["fingerprint_after"] = ce.w4_package_fingerprint()
        runtime_after = jb.runtime_metadata()
        info_after = dict(hf["info"])
        info_after["attn_implementation"] = getattr(
            getattr(model, "config", None), "_attn_implementation",
            info_after.get("attn_implementation"))
        info_after["model_dtype"] = str(next(model.parameters()).dtype)
        info_after["effective_generation_config"] = hf["gc"].to_dict()
        info_after["torch_deterministic_algorithms"] = bool(
            torch.are_deterministic_algorithms_enabled())
        info_after["tokenizer_chat_template_sha256"] = ce.sha_json(tokenizer.chat_template)
        record["runtime_after"] = runtime_after
        record["info_after"] = info_after
        record["tokenizer_files_actual"] = actual_tokenizer
        record["observed_before"] = ce.observed_profile(
            record["runtime"], info, cache, actual_tokenizer, fingerprint)
        record["observed_after"] = ce.observed_profile(
            runtime_after, info_after, cache, actual_tokenizer,
            record["fingerprint_after"])
        if ce.profile_mismatches(record["observed_before"], profile_spec, True):
            raise ValueError("native observed profile mismatches")
        if record["observed_before"] != record["observed_after"]:
            raise ValueError("native observed profile changed")
        if record["fingerprint_after"] != record["fingerprint_before"]:
            raise ValueError("W4 runtime fingerprint changed")
        if record["generation_config_after"] != record["generation_config_before"]:
            raise ValueError("generation config changed")
        record["bias_after"] = b.observe_biases(model, export["proof"]["replacements"], require_cuda=True)
        record["files_after"] = b.file_manifest(packet["model_dir"])
        record["source_files_after"] = b.file_manifest(export["export_packet"]["paths"]["source_dir"])
        if record["source_files_after"] != record["source_files_before"]:
            raise ValueError("source file map changed during native proof")
        record["counter_trace"] = counter.trace
        record["native_proof_pending"] = False
        record["completed"] = True
        record["accepted_for_native"] = True
        verify_native(packet, record, packet_sha)
    except BaseException as exc:
        record["completed"] = False
        record["accepted_for_native"] = False
        record["error"] = repr(exc)
        raise
    finally:
        if counter is not None:
            counter.close()
        if model is not None:
            try:
                b.assert_no_hooks(model)
            except Exception as exc:
                record.setdefault("cleanup_errors", []).append(repr(exc))
                record["completed"] = False
                record["accepted_for_native"] = False
        record["finished_unix"] = time.time()
        jb.write_new_json(out / "native_proof.json", record)
        if record.get("completed") is True and record.get("accepted_for_native") is True:
            jb.write_new_json(out / "native_acceptance.json", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description="J2 closed native proof")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    packet = load_packet(args.packet, args.packet_sha256)
    if args.verify_only:
        verify_export(packet)
        if "gptqmodel" in sys.modules:
            raise RuntimeError("verify-only imported the GPTQ package")
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
            raise RuntimeError("verify-only initialized CUDA")
        print(json.dumps({"status": "J2_NATIVE_PACKET_VERIFY_ONLY_OK",
                          "arm": packet["arm"]}))
        return 0
    run_native(packet, args.out, args.packet_sha256)
    return 0


if __name__ == "__main__":
    sys.exit(main())
