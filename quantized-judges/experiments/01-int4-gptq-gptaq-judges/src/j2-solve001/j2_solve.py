"""Focused fresh J2 solve adapter for original BF16 WIKI_REPLAY/JUDGE_MIX arms.

This is not an evaluator, native proof or acceptance adapter. It freezes identity
before load, delegates the unchanged GPTQ recipe to frozen q helpers, preserves
raw failures, and never marks native/quality acceptance.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for candidate in (ROOT, ROOT.parent, ROOT.parent / "refs",
                  ROOT.parent / "j2-calibration001"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import bias_export_001 as b
import judge_baseline_001 as jb
import judge_int4_001 as q
import j2_calibration
import forward_counter

ARMS = ("WIKI_REPLAY", "JUDGE_MIX")
BASE_SHA = "d76beaf87f63dad671cb071e54e8165a05fe24f13acc513500450f98373990ea"
CAL_SHA = "11cadf2acc35713099f1dcf996b891cafe905fd380172995ae32cb0f35b95bb3"
LOGICAL_PARAMS, SEED = 3085938688, 295
EXPECTED_MODULES, SAMPLES, DAMP = 252, 262144, 0.01
INPUT_KEYS = {"source_dir", "base_manifest", "proposed_config", "calibration_plan",
              "sealed_provenance", "prepare_dataset_proof", "expected"}
EXPECTED_KEYS = {"base_manifest_sha256", "proposed_config_sha256",
                 "calibration_plan_sha256", "sealed_provenance_sha256",
                 "prepare_dataset_proof_sha256", "j2_calibration_sha256",
                 "j2_solve_sha256", "judge_int4_001_sha256",
                 "bias_export_001_sha256", "staged_bundle_sha256"}
PREPARE_KEYS = {"status", "arms", "plan_sha256", "base_source_sha256",
                "calibration_source_sha256", "invocation", "gpu_allocated",
                "model_loads", "model_forwards"}
PREPARE_ARM_KEYS = {"rows", "tokens", "prepared_order_ids_and_masks_exact",
                    "canonical_rows_sha256"}
SOLVE_KWARGS = {"calibration_concat_size": None, "calibration_sort": None,
                "batch_size": 1, "backend": "gptq_torch", "adapter": None,
                "adapter_calibration_dataset": None, "calibration_data_min_length": 10,
                "calibration_concat_separator": None, "embed_quant_config": None,
                "embed_quant_mode": None, "checkpoint": None}


def _exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label} must have exactly {sorted(keys)}")


def _hash(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be 64 lowercase hex")


def _load_json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON constant {value}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject)


def _sha(path):
    return jb.sha256_file(path)


def validate_inputs(inputs):
    _exact(inputs, INPUT_KEYS, "inputs")
    expected = inputs["expected"]
    _exact(expected, EXPECTED_KEYS, "expected")
    for key in EXPECTED_KEYS:
        _hash(expected[key], f"expected.{key}")
    paths = {}
    for key in ("source_dir", "base_manifest", "proposed_config", "calibration_plan",
                "sealed_provenance", "prepare_dataset_proof"):
        value = inputs[key]
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
        paths[key] = Path(value).resolve()
    if not paths["source_dir"].is_dir():
        raise ValueError("source_dir must be a directory")
    for key in ("base_manifest", "proposed_config", "calibration_plan",
                "sealed_provenance", "prepare_dataset_proof"):
        if not paths[key].is_file():
            raise ValueError(f"{key} is missing")
        _hash(_sha(paths[key]), key)
    checks = {
        "base_manifest_sha256": paths["base_manifest"],
        "proposed_config_sha256": paths["proposed_config"],
        "calibration_plan_sha256": paths["calibration_plan"],
        "sealed_provenance_sha256": paths["sealed_provenance"],
        "prepare_dataset_proof_sha256": paths["prepare_dataset_proof"],
        "j2_calibration_sha256": Path(j2_calibration.__file__).resolve(),
        "j2_solve_sha256": Path(__file__).resolve(),
        "judge_int4_001_sha256": Path(q.__file__).resolve(),
        "bias_export_001_sha256": Path(b.__file__).resolve(),
    }
    for key, path in checks.items():
        if _sha(path) != expected[key]:
            raise ValueError(f"{key} differs from the root-supplied pin")
    return paths


def validate_prepare_proof(proof, sealed, expected_plan_sha):
    _exact(proof, PREPARE_KEYS, "prepare_dataset_proof")
    if proof["status"] != "ACTUAL_INSTALLED_PREPARE_DATASET_EXACT_TOKEN_PRESERVATION_PASS":
        raise ValueError("prepare proof status is unsupported")
    if proof["plan_sha256"] != expected_plan_sha:
        raise ValueError("prepare proof plan digest differs from the pinned plan")
    if proof["base_source_sha256"] != BASE_SHA or proof["calibration_source_sha256"] != CAL_SHA:
        raise ValueError("prepare proof package source pins differ")
    if not isinstance(proof["invocation"], str) or not proof["invocation"]:
        raise ValueError("prepare proof invocation metadata is missing")
    if proof["gpu_allocated"] is not False or proof["model_loads"] != 0 or proof["model_forwards"] != 0:
        raise ValueError("prepare proof is not the truthful unbound CPU invocation")
    arms = proof["arms"]
    _exact(arms, set(ARMS), "prepare proof arms")
    for arm in ARMS:
        _exact(arms[arm], PREPARE_ARM_KEYS, f"prepare proof arms.{arm}")
        if (arms[arm]["rows"] != 128 or arms[arm]["tokens"] != 262144
                or arms[arm]["prepared_order_ids_and_masks_exact"] is not True):
            raise ValueError(f"prepare proof arms.{arm} does not prove 128x2048/order/mask")
        if arms[arm]["canonical_rows_sha256"] != sealed["plan_canonical_sha256"][arm]:
            raise ValueError(f"prepare proof arms.{arm} canonical digest differs from sealed plan")


def prepare_inputs(inputs, arm):
    if arm not in ARMS:
        raise ValueError(f"unsupported arm {arm!r}")
    if "gptqmodel" in sys.modules:
        raise RuntimeError("gptqmodel imported before GPTQMODEL_DISABLE_GPTQ_CUDA was fixed")
    os.environ["GPTQMODEL_DISABLE_GPTQ_CUDA"] = "1"
    paths = validate_inputs(inputs)
    sealed = _load_json(paths["sealed_provenance"])
    proof = _load_json(paths["prepare_dataset_proof"])
    validate_prepare_proof(proof, sealed, inputs["expected"]["calibration_plan_sha256"])
    calibration = j2_calibration.load_j2_calibration(
        paths["calibration_plan"], inputs["expected"]["calibration_plan_sha256"],
        arm, sealed)
    proposed = _load_json(paths["proposed_config"])
    if _sha(paths["proposed_config"]) != inputs["expected"]["proposed_config_sha256"]:
        raise ValueError("proposed config changed after validation")
    offline = q.enforce_offline_env()
    manifest, entry = jb.load_manifest_entry(paths["base_manifest"])
    source = q.verify_parent(types.SimpleNamespace(parent="original",
                                                   model_dir=str(paths["source_dir"])), entry)
    resolved = q.resolve_source_dir(source["dir"])
    package = q.verify_package_sources(q.find_package_root())
    return {"arm": arm, "paths": paths, "sealed": sealed, "proof": proof,
            "calibration": calibration, "proposed": proposed, "manifest": manifest,
            "entry": entry, "source": source, "resolved_dir": resolved,
            "offline": offline, "package": package}


def _runtime_preflight(torch, runtime_metadata=jb.runtime_metadata):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("SLURM_JOB_ID is required for solve")
    if os.environ.get("SLURM_JOB_GPUS") != "0":
        raise RuntimeError("SLURM_JOB_GPUS must be exactly 0")
    runtime = runtime_metadata()
    if not runtime.get("gpu") or not runtime.get("torch_cuda"):
        raise RuntimeError("runtime metadata shows no allocated CUDA device")
    left = torch.ones((8, 8), device="cuda:0", dtype=torch.bfloat16)
    product = left @ left
    torch.cuda.synchronize()
    if not bool(torch.isfinite(product).all()):
        raise RuntimeError("allocated CUDA health matmul is nonfinite")
    properties = torch.cuda.get_device_properties(0)
    return runtime, {"device": str(torch.cuda.current_device()),
                     "name": torch.cuda.get_device_name(0),
                     "uuid": str(getattr(properties, "uuid", "")),
                     "matmul_finite": True}


def audit_raw_inventory(raw_dir, source_dir, meta, cfg, q_mod, b_mod, stats_fn):
    """Structured raw audit: exact108 F16 biases + nonbias-only q inventory projection."""
    result = {"status": "TECHNICAL", "bias_facts": {}, "nonbias_inventory": None,
              "metadata_projection": "QKV bias dtype F16->BF16 only for nonbias q.check_inventory; raw headers unchanged",
              "error": None}
    try:
        shapes = b_mod.bias_shapes(cfg, n_layers=cfg["num_hidden_layers"])
        raw_headers, raw_metadata = b_mod.checkpoint_headers(raw_dir)
        source_headers, _ = b_mod.checkpoint_headers(source_dir)
        bias_names = {name for name in raw_headers if name.endswith(".bias")}
        if bias_names != set(shapes) or len(shapes) != 108:
            raise AssertionError("raw QKV bias name/count is not the exact108 set")
        facts = {}
        for name in sorted(shapes):
            raw = b_mod.read_tensor(raw_dir, raw_headers, name)
            source = b_mod.read_tensor(source_dir, source_headers, name)
            facts[name] = b_mod.check_bias(raw, source, shapes[name])
        if len(facts) != 108:
            raise AssertionError("structured bias audit did not cover exact108 names")
        projected = copy.deepcopy(meta)
        for name in shapes:
            if name not in projected:
                raise AssertionError(f"raw metadata is missing bias {name}")
            projected[name]["dtype"] = "BF16"
        nonbias = q_mod.check_inventory(projected, cfg, stats_fn)
        result.update(status="PENDING_CANONICAL_EXPORT", bias_facts=facts,
                      nonbias_inventory=nonbias)
    except Exception as exc:
        result["error"] = repr(exc)
    return result


class QSolveBackend:
    def __init__(self, inputs, arm):
        self.inputs, self.arm = inputs, arm

    def prepare(self):
        return prepare_inputs(self.inputs, self.arm)

    def freeze(self, ctx, out, scratch, progress=None):
        progress = progress if progress is not None else {}
        progress["stage"] = "freezing"
        api = q.import_gptq_api()
        torch = api.torch
        cfg = api.GPTQConfig(**q.build_gptq_kwargs(api, str(scratch)))
        cfg_state = q.check_config(cfg, ctx["proposed"], str(scratch))
        cfg_json = _load_json(Path(ctx["resolved_dir"]) / "config.json")
        expected_params = q.logical_params_from_config(cfg_json)
        if expected_params != LOGICAL_PARAMS:
            raise AssertionError(f"config-derived logical parameters {expected_params} != {LOGICAL_PARAMS}")
        runtime, cuda_health = _runtime_preflight(torch)
        helpers = {
            "j2_calibration": _sha(j2_calibration.__file__),
            "j2_solve": _sha(__file__),
            "judge_int4_001": _sha(q.__file__),
            "bias_export_001": _sha(b.__file__),
        }
        freeze = {
            "run_id": "j2-solve001", "kind": "j2_quantize_freeze", "arm": self.arm,
            "created_unix": time.time(), "parent": "original", "source": ctx["source"],
            "package": ctx["package"], "versions": q.package_versions(),
            "tie_api_sources": q.tie_api_source_hashes(), "code": q.code_hashes(),
            "helpers": helpers, "staged_bundle_sha256": self.inputs["expected"]["staged_bundle_sha256"],
            "runtime": runtime, "cuda_health": cuda_health, "offline_env": ctx["offline"],
            "proposed_config_sha256": self.inputs["expected"]["proposed_config_sha256"],
            "calibration_plan_sha256": self.inputs["expected"]["calibration_plan_sha256"],
            "sealed_provenance_sha256": self.inputs["expected"]["sealed_provenance_sha256"],
            "prepare_dataset_proof_sha256": self.inputs["expected"]["prepare_dataset_proof_sha256"],
            "calibration_provenance_sha256": ctx["calibration"].provenance_sha256,
            "prepare_proof_invocation": {k: ctx["proof"][k] for k in
                                         ("status", "invocation", "gpu_allocated",
                                          "model_loads", "model_forwards")},
            "calibration_rows": 128, "attended_tokens": 262144,
            "quantize_kwargs": dict(SOLVE_KWARGS, n_rows=128, tokens=262144),
            "load_kwargs": q.freeze_load_info(ctx["resolved_dir"], ctx["offline"]),
            "effective_config": cfg_state, "logical_parameters_from_config": expected_params,
            "seed": SEED, "solver_env": {"GPTQMODEL_DISABLE_GPTQ_CUDA": "1"},
            "expected": {"quantized_modules": EXPECTED_MODULES, "damp": DAMP,
                         "samples_per_module": SAMPLES},
        }
        progress["runtime"] = runtime
        progress["cuda_health"] = cuda_health
        return {"api": api, "torch": torch, "cfg": cfg, "freeze": freeze,
                "cfg_json": cfg_json, "expected_params": expected_params}

    def solve(self, ctx, state, out, scratch, progress=None):
        progress = progress if progress is not None else {}
        api, torch, cfg = state["api"], state["torch"], state["cfg"]
        torch.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        load_args, load_kwargs = q.dense_load_call(torch, cfg, ctx["resolved_dir"])
        if "local_files_only" in load_kwargs:
            raise AssertionError("local_files_only leaked into dense GPTQModel.load")
        progress["stage"] = "loading"
        load_started = time.monotonic()
        model = api.GPTQModel.load(*load_args, **load_kwargs)
        progress["load_seconds"] = time.monotonic() - load_started
        hf = model.model
        loaded = {"attn_implementation": getattr(hf.config, "_attn_implementation", None),
                  "param_dtypes": sorted({str(p.dtype) for p in hf.parameters()}),
                  "param_devices": sorted({str(p.device) for p in hf.parameters()}),
                  "tie_word_embeddings": getattr(hf.config, "tie_word_embeddings", None),
                  "model_local_path": str(getattr(model, "model_local_path", None)),
                  "class": type(model).__name__}
        progress["loaded"] = loaded
        if (loaded["attn_implementation"] != "sdpa"
                or loaded["param_dtypes"] != ["torch.bfloat16"]
                or os.path.realpath(loaded["model_local_path"]) != str(ctx["resolved_dir"])):
            raise AssertionError(f"loaded model is not BF16/SDPA from the verified source: {loaded}")
        before = q.check_effective_now(model.quantize_config, ctx["proposed"],
                                       str(scratch), "after load, before quantize")
        progress["effective_before_quantize"] = before
        tie = q.establish_tied_embeddings(model, ctx["resolved_dir"], state["cfg_json"],
                                          state["expected_params"], torch)
        progress["tie_proof"] = tie
        n_dense = sum(p.numel() for p in hf.parameters())
        if n_dense != LOGICAL_PARAMS:
            raise AssertionError(f"loaded dense parameters {n_dense} != {LOGICAL_PARAMS}")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(ctx["resolved_dir"]), local_files_only=True)
        counter = forward_counter.ForwardCounter(hf)
        progress["measured"] = {"top_model_forward_trace": counter.trace,
                                "note": "top-model hook only; not all partial/module forwards"}
        progress["stage"] = "quantizing"
        started = time.monotonic()
        try:
            quantize_kwargs = dict(SOLVE_KWARGS)
            quantize_kwargs["backend"] = api.BACKEND.GPTQ_TORCH
            with counter.phase("quantize"):
                result = model.quantize(calibration=ctx["calibration"].rows,
                                        tokenizer=tokenizer, **quantize_kwargs)
            solve_seconds = time.monotonic() - started
            progress["quantize_seconds"] = solve_seconds
            progress["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
            progress["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
            progress["peak_rss_bytes"] = q.rss_max_bytes()
            progress["stage"] = "quantized"
        except BaseException:
            progress["stage"] = "quantize_failed"
            progress["elapsed_seconds"] = time.monotonic() - started
            progress["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
            progress["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
            progress["peak_rss_bytes"] = q.rss_max_bytes()
            raise
        finally:
            counter.close()
            progress["measured"]["top_model_forward_trace"] = counter.trace
        after = q.check_effective_now(model.quantize_config, ctx["proposed"],
                                      str(scratch), "after quantize, before save")
        flat = q.flatten_rows(result)
        (out / "quantize_return.json").write_text(json.dumps(result, default=str, indent=1),
                                                  encoding="utf-8")
        names = sorted(n for n, m in hf.named_modules() if isinstance(m, api.BaseQuantLinear))
        expected_names = sorted(q.expected_quantized_names())
        all_252 = names == expected_names
        violations = q.validate_module_rows(flat, expected_names)
        progress["stage"] = "saving"
        try:
            model.save(str(out / "w4_model"))
        except BaseException:
            progress["stage"] = "save_failed"
            progress["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
            progress["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
            progress["peak_rss_bytes"] = q.rss_max_bytes()
            raise
        progress["stage"] = "saved"
        after_save = q.check_effective_now(model.quantize_config, ctx["proposed"],
                                           str(scratch), "after save")
        saved = {p.name: _sha(p) for p in (out / "w4_model").iterdir() if p.is_file()}
        progress["saved_files_sha256"] = saved
        meta, total = q.saved_headers(out / "w4_model")
        audit = audit_raw_inventory(out / "w4_model", ctx["resolved_dir"], meta,
                                    state["cfg_json"], q, b,
                                    q.saved_stats_fn(out / "w4_model", meta))
        inventory_status = audit["status"]
        inventory_error = audit["error"]
        inventory = audit["nonbias_inventory"]
        saved_embedding = q.saved_tensor_sha(out / "w4_model", meta, q.EMB_NAME)
        qcfg_path = out / "w4_model" / "quantize_config.json"
        qcfg = _load_json(qcfg_path)
        saved_config = q.check_saved_config(qcfg, ctx["proposed"]["export_config"])
        sizes = {name: (out / "w4_model" / name).stat().st_size for name in saved}
        source_unchanged = q.verify_parent(
            types.SimpleNamespace(parent="original", model_dir=str(ctx["paths"]["source_dir"])),
            ctx["entry"])["file_sha256"] == ctx["source"]["file_sha256"]
        config_unchanged = _sha(ctx["paths"]["proposed_config"]) == self.inputs["expected"]["proposed_config_sha256"]
        raw = {
            "run_id": "j2-solve001", "kind": "j2_raw_solve", "arm": self.arm,
            "parent": "original", "loaded": loaded, "tie_proof": tie,
            "logical_parameters": {"dense_model": n_dense, "from_config": state["expected_params"]},
            "config_before_load": state["freeze"]["effective_config"],
            "effective_check_before_quantize": before,
            "effective_check_after_quantize": after,
            "effective_check_after_save": after_save,
            "quantize_seconds": solve_seconds, "quantize_return_file": "quantize_return.json",
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_rss_bytes": q.rss_max_bytes(),
            "quantized_module_names": names, "all_252_replaced": all_252,
            "module_row_count": len(flat), "module_row_violations": violations,
            "module_rows_sha256": hashlib.sha256(json.dumps(flat, sort_keys=True, default=str).encode()).hexdigest(),
            "inventory_status": inventory_status, "inventory_error": inventory_error,
            "inventory": inventory, "bias_audit": audit["bias_facts"],
            "metadata_projection": audit["metadata_projection"],
            "downstream_derived_q_check_inventory_required": True,
            "saved_files_sha256": saved, "saved_file_bytes": sizes,
            "saved_safetensors_bytes": total, "saved_quantize_config": qcfg,
            "saved_config_check": saved_config,
            "saved_embedding_sha256": saved_embedding,
            "saved_embedding_matches_source": saved_embedding == tie["source_embedding_sha256"],
            "byte_accounting": q.byte_accounting(meta, sizes, n_dense),
            "sources_unchanged": source_unchanged, "config_unchanged": config_unchanged,
            "measured": {"top_model_forward_trace": counter.trace,
                         "note": "top-model hook only; not all partial/module forwards"},
            "derived": {"calibration_rows": 128, "attended_tokens": 262144,
                        "module_coverage": 252,
                        "note": "252x262144 is not unique calibration information"},
            "stdout": str(getattr(sys.stdout, "name", "")),
            "stderr": str(getattr(sys.stderr, "name", "")),
            "accepted_for_native": False, "quality_accepted": False,
        }
        progress.update(stage="solved", saved_config=saved_config,
                        saved_embedding=saved_embedding,
                        inventory_status=inventory_status)
        return raw

    def rehash(self, ctx):
        source = q.verify_parent(
            types.SimpleNamespace(parent="original", model_dir=str(ctx["paths"]["source_dir"])),
            ctx["entry"])
        return {"source": source,
                "source_unchanged": source["file_sha256"] == ctx["source"]["file_sha256"],
                "config_sha256": _sha(ctx["paths"]["proposed_config"])}


def run_arm(inputs, arm, out_dir, scratch_dir, backend=None):
    backend = backend or QSolveBackend(inputs, arm)
    ctx = backend.prepare()
    out, scratch = Path(out_dir), Path(scratch_dir)
    if out.exists() or scratch.exists():
        raise FileExistsError("output and scratch must be fresh/exclusive")
    out.mkdir()
    scratch.mkdir()
    record = {"run_id": "j2-solve001", "kind": "j2_solve_record", "arm": arm,
              "parent": "original", "completed": False,
              "accepted_for_native": False, "quality_accepted": False,
              "started_unix": time.time(), "script_sha256": _sha(__file__)}
    progress = {"stage": "prepared", "started_unix": record["started_unix"],
                "measured": {"top_model_forward_trace": None,
                             "note": "top-model hook only; not all partial/module forwards"}}
    record["progress"] = progress
    try:
        state = backend.freeze(ctx, out, scratch, progress)
        jb.write_new_json(out / "quantize_freeze.json", state["freeze"])
        freeze_sha = _sha(out / "quantize_freeze.json")
        record["freeze_sha256"] = freeze_sha
        progress["stage"] = "frozen"
        raw = backend.solve(ctx, state, out, scratch, progress)
        record.update(raw)
        record["inventory_status"] = raw.get("inventory_status")
        record["solve_ready"] = bool(raw.get("all_252_replaced")
                                     and not raw.get("module_row_violations")
                                     and raw.get("sources_unchanged")
                                     and raw.get("config_unchanged")
                                     and raw.get("saved_embedding_matches_source")
                                     and raw.get("saved_config_check")
                                     and raw.get("inventory_status") in ("PASS", "PENDING_CANONICAL_EXPORT"))
        if raw.get("inventory_status") == "TECHNICAL":
            raise AssertionError(f"unknown raw inventory defect: {raw.get('inventory_error')}")
        if not record["solve_ready"]:
            raise AssertionError("raw solve is not ready: rows/source/config/embedding check failed")
        post = backend.rehash(ctx)
        record["source_rehash_after"] = post["source"]
        record["source_unchanged_after"] = post["source_unchanged"]
        record["config_sha256_after"] = post["config_sha256"]
        if not post["source_unchanged"] or post["config_sha256"] != inputs["expected"]["proposed_config_sha256"]:
            raise AssertionError("source or config changed after solve")
    except BaseException as exc:
        record["error"] = repr(exc)
        progress["stage"] = "failed"
        raise
    finally:
        try:
            post = backend.rehash(ctx)
            record["source_rehash_after"] = post["source"]
            record["source_unchanged_after"] = post["source_unchanged"]
            record["config_sha256_after"] = post["config_sha256"]
        except BaseException as exc:
            record["rehash_error"] = repr(exc)
        progress["elapsed_seconds"] = time.time() - record["started_unix"]
        record["progress"] = progress
        record["completed"] = False
        record["finished_unix"] = time.time()
        jb.write_new_json(out / "quantize_record.json", record)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Focused J2 fresh-solve adapter")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scratch", required=True)
    args = parser.parse_args(argv)
    inputs = _load_json(args.inputs)
    return run_arm(inputs, args.arm, args.out, args.scratch)


if __name__ == "__main__":
    sys.exit(main())
