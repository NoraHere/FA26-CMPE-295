"""precision-ladder-001: CPU preparation + bounded synthetic engineering proof (NO quality run, NO reserved bank / CONF reader).

Phases:  audit-artifacts | cast-audit | token-plan | decode-layer      (CPU, root executes)
         engine-proof --arm A                                           (GPU, ONE fresh process per arm, old vLLM 0.8.5.post1 V0 + FP16 profile)
         verify-proofs                                                  (CPU gate that a later quality CLI must require)
Frozen original parser/token contract: input-contracts/evaluate.py (sha pinned below, imported read-only, never changed).
Internal research only: community weight license/parent are unverified; no weight redistribution; public-artifact screen, not a controlled bits-only comparison."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path

try:
    import torch
except Exception:                                                            # noqa: BLE001 -- CPU fixtures skip visibly without torch
    torch = None

HERE = Path(__file__).resolve().parent
RUN_ID = "precision-ladder-001"
EVALUATE_SHA = "70f66b07e66fffe678a0342060ac66620f94ac6cdf66646fd9805e359c7b9ca0"
EVALUATE_PATH = os.environ.get("PRECISION_LADDER_EVALUATE_PATH") or str(HERE.parent / "input-contracts" / "evaluate.py")     # path override ok, sha is not
SEED = 295
ARMS = ("original", "int8", "int4", "int3")
ARM_BITS = {"int8": 8, "int4": 4, "int3": 3}
LICENSE_NOTE = ("Internal research only. Community (irish-quant) weight license and exact parent/calibration are unverified; no original-parent proof, no weight redistribution. "
                "Public-checkpoint comparison is recipe-confounded (not a controlled bits-only comparison). Reserved300 and all private banks untouched.")
PINS = {
    "original": {"repo": "Qwen/Qwen2.5-3B-Instruct", "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1", "role": "bf16",
                 "manifest_sha256": "5ddbe59e70663e62b7cb6c2b25a380ca241f057eda62e59f5b18d34e9e2eedd4"},
    "int4": {"repo": "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4", "revision": "68c4276063d1496cdf13d0b8e8221f899bfa77f7", "role": "int4",
             "manifest_sha256": "5ddbe59e70663e62b7cb6c2b25a380ca241f057eda62e59f5b18d34e9e2eedd4"},
    "int8": {"repo": "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8", "revision": "1fed15cb34975bc0bd699e62b95a539bb06eed42", "role": None,
             "manifest_sha256": "6bb089224aa66e32452b8e61604ad8a26e4b01fc66ac87b732ea398b2be34efb"},
    "int3": {"repo": "irish-quant/Qwen-Qwen2.5-3B-Instruct-3bit", "revision": "dc4973da5111b211c8b4c78b0ff3e5657d487101", "role": None,
             "manifest_sha256": "bb5b47a4c2e86f060af28d5bf0cb37da822bd2f25ce7967c56628f6af644afdb"},
}
VLLM_VERSION, TRANSFORMERS_VERSION = "0.8.5.post1", "4.51.3"
# source/binary pins: first three from the installed-three-bit audit (protocol), the rest from Astra installed-API reviews 001/002 (extracted installed sources)
VLLM_SOURCE_PINS = {
    "model_executor/layers/quantization/gptq.py": "52fbd081c72399ad41597daa884cc40a1012fa892cc9ba42ca5fc88773d12692",
    "_custom_ops.py": "9d27e25ef6dcf891c98a18505b83a42c9ab7532ef861a20bccfd9e07746144b2",
    "_C.abi3.so": "4a68be9e249f248ace9215b8f59f47ae2d6ad42536bec7f8574b2e32f04892e6",
    "config.py": "016f1281a0519c636bace104012ff8d1c199db89aba190d6d9cd810d67c91a48",
    "model_executor/layers/quantization/gptq_marlin.py": "f81bcbadec1c53e055fc962b7364d63790c5a747f1c6010296ce152df000acc5",
    "worker/model_runner.py": "4471a48fba8505e88f23dfc01d746b0b0239c867921c5ffc3115a7ccf4ad2b4c",
    "worker/cache_engine.py": "891ea63450e0054b0662ac7b9012a9401d5442cbfb7be020b01eb73826051884",
    "attention/backends/flash_attn.py": "8821ce7ddb1bef06975e891431ae136c5ab0a18694ffb0da08695b06f36188fb",
    "executor/uniproc_executor.py": "158e174330b566920eb0ea52e520ed5812a519130f2cffb9313c0f8f68a3a2f4",
    "executor/executor_base.py": "592e6e5f16015a5db019b04182a453519822c151623626b298c4439be077af76",
    "worker/worker_base.py": "1a1232c0b19544ee3c35bf7e0b12179cc6efb7c0ab25ac8593167b0001e79aed",
    "attention/backends/utils.py": "52052e3b23723eedd353bd692c75adbc117347cba166b22e9fbcc580530fdbec",
    "model_executor/models/qwen2.py": "42a74d98915c2ccaf079757d714ee5fcd81d102aaef4f059bd87a365b3ba973f",
    "engine/llm_engine.py": "8518fa99df7f8fd6785968c16bb30f74af90e96c4553a6fc92efc3d50b8797ea",      # generation_config_fields (l.268) + sampling-params clone/update (l.823-826)
    "sampling_params.py": "c8fef374c69c75c01f77ff35913a255ae92231bf5363a41a692fced66f10b308",         # update_from_generation_config: EOS/stop sets only
}
# pinned file -> module that must be imported in this process, so the receipt joins to the code actually running (gptq_marlin may be legitimately unimported)
VLLM_SOURCE_MODULES = {
    "model_executor/layers/quantization/gptq.py": "vllm.model_executor.layers.quantization.gptq", "_custom_ops.py": "vllm._custom_ops", "_C.abi3.so": "vllm._C", "config.py": "vllm.config",
    "model_executor/layers/quantization/gptq_marlin.py": "vllm.model_executor.layers.quantization.gptq_marlin", "worker/model_runner.py": "vllm.worker.model_runner",
    "worker/cache_engine.py": "vllm.worker.cache_engine", "attention/backends/flash_attn.py": "vllm.attention.backends.flash_attn", "executor/uniproc_executor.py": "vllm.executor.uniproc_executor",
    "executor/executor_base.py": "vllm.executor.executor_base", "worker/worker_base.py": "vllm.worker.worker_base", "attention/backends/utils.py": "vllm.attention.backends.utils",
    "model_executor/models/qwen2.py": "vllm.model_executor.models.qwen2", "engine/llm_engine.py": "vllm.engine.llm_engine", "sampling_params.py": "vllm.sampling_params",
}
OPTIONAL_IMPORTED = {"model_executor/layers/quantization/gptq_marlin.py"}
EXPECTED_LAYERS = 36
ORIGINAL_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json")
COMMON_ENGINE_PROFILE = {"dtype": "half", "kv_cache_dtype": "auto", "tensor_parallel_size": 1, "pipeline_parallel_size": 1, "distributed_executor_backend": "uni",
                         "enforce_eager": True, "max_model_len": 2048, "max_num_seqs": 16, "max_num_batched_tokens": 4096, "gpu_memory_utilization": 0.85,
                         "enable_prefix_caching": False, "enable_chunked_prefill": False, "seed": SEED, "trust_remote_code": False}
EXPECTED_CLASSES = {"executor": "UniProcExecutor", "driver_worker": "WorkerWrapperBase", "worker": "Worker", "model_runner": "ModelRunner", "model": "Qwen2ForCausalLM"}
PARITY_MS = (1, 16, 64)
PARITY_REL_FRO_MAX = 0.02                     # protocol; no tolerance tuning
PARITY_LAYER = 35
SMOKE_TEXT, SMOKE_N, SMOKE_NEW_TOKENS = "Compute 2 + 2.", 16, 16
MAX_Q_GEMM_ROWS = 50                          # EXPECTED dispatch threshold (vLLM q_gemm.cu); C++ not in the audited excerpts -> recorded, never assumed (see USAGE ambiguities)
MAX_NEW_TOKENS, MAX_MODEL_LEN, BATCH = 1024, 2048, 16
FP16_MAX, FP16_MIN_NORMAL = 65504.0, 6.103515625e-05
QUANT_SUFFIXES = ("qweight", "qzeros", "scales", "g_idx")
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8, "BOOL": 1}
ABSENT = "<absent>"


# =========================================================================== small helpers
def emit(event: str, **values) -> None:
    print(json.dumps({"run_id": RUN_ID, "event": event, **values}, allow_nan=False, default=str), flush=True)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha_json(obj) -> str:
    return sha_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj) -> str:
    """NEW-only ('x'); strict JSON; returns the file sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return sha_file(path)


def is_hex64(x) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def require_hash(path, expected: str) -> None:
    if not Path(path).is_file() or sha_file(path) != expected:
        raise AssertionError(f"{Path(path).name}: sha256 differs from the pinned value")


def need_torch() -> None:
    if torch is None:
        raise RuntimeError("torch is required for this phase")


def tensor_sha(t) -> str:
    need_torch()
    return sha_bytes(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def load_frozen(name: str, path: str, sha: str):
    """Import a frozen source by EXACT path + sha256 (read-only)."""
    p = Path(path).resolve()
    if not p.is_file() or sha_file(p) != sha:
        raise AssertionError(f"{name}: {p} is not the frozen source (missing or sha256 differs)")
    if name in sys.modules:
        if Path(getattr(sys.modules[name], "__file__", "")).resolve() != p:
            raise AssertionError(f"{name} already imported from a different path")
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def frozen_evaluate():
    return load_frozen("ladder_frozen_evaluate", EVALUATE_PATH, EVALUATE_SHA)


# =========================================================================== STAGE 1a: manifests, file trees, headers, inventory
def load_manifest(path, role=None) -> dict:
    doc = read_json(path)
    if "models" in doc and (role is None or role not in doc["models"]):
        raise AssertionError("combined manifest needs a known role")
    m = doc["models"][role] if "models" in doc else doc
    for k in ("repo", "revision", "files"):
        if k not in m:
            raise AssertionError(f"manifest lacks {k}")
    return m


def verify_tree(model_dir, files: dict, exact: bool = True) -> dict:
    """Every manifest file present with exact size and sha256, no symlinks, and (exact) no extra files. Returns {name: sha256}."""
    d = Path(model_dir)
    if d.is_symlink() or not d.is_dir():
        raise AssertionError(f"{d}: not a plain directory")
    if exact and sorted(p.name for p in d.iterdir()) != sorted(files):
        raise AssertionError(f"{d}: file set differs from the manifest")
    out = {}
    for name, rec in files.items():
        p = d / name
        if Path(name).name != name or p.is_symlink() or not p.is_file() or p.stat().st_size != rec["bytes"] or sha_file(p) != rec["sha256"]:
            raise AssertionError(f"{p}: missing / symlink / wrong size or sha256")
        out[name] = rec["sha256"]
    return out


def verify_artifact(arm: str, manifest_path, model_dir, subset_only_nonweights: bool = False) -> dict:
    """Pinned manifest hash + repo/revision, then full file receipts. subset_only_nonweights: hash only non-.safetensors files (tokenizer/config of the original used by other arms)."""
    pin = PINS[arm]
    require_hash(manifest_path, pin["manifest_sha256"])
    m = load_manifest(manifest_path, pin["role"])
    if (m["repo"], m["revision"]) != (pin["repo"], pin["revision"]):
        raise AssertionError(f"{arm}: manifest repo/revision differ from the pins")
    files = {n: r for n, r in m["files"].items() if not (subset_only_nonweights and n.endswith(".safetensors"))}
    receipt = verify_tree(model_dir, files, exact=not subset_only_nonweights)
    return {"arm": arm, "repo": m["repo"], "revision": m["revision"], "manifest_sha256": pin["manifest_sha256"], "file_sha256": receipt,
            "file_bytes": {n: r["bytes"] for n, r in files.items()}, "weights_hashed": not subset_only_nonweights}


def read_st_header(path) -> tuple:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n < 100_000_000:
            raise AssertionError(f"{path}: implausible safetensors header length")
        raw = f.read(n)
    if len(raw) != n:
        raise AssertionError(f"{path}: truncated safetensors header")
    return n, json.loads(raw)


def tensor_inventory(model_dir, names) -> dict:
    """{tensor: {file, dtype, shape, bytes}} from the safetensors HEADERS only (no tensor data read). Duplicates across files are an error."""
    inv = {}
    for fname in sorted(n for n in names if n.endswith(".safetensors")):
        _, hdr = read_st_header(Path(model_dir) / fname)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if k in inv:
                raise AssertionError(f"tensor {k} appears in two files")
            b0, b1 = v["data_offsets"]
            n_el = 1
            for s in v["shape"]:
                n_el *= s
            if v["dtype"] not in DTYPE_BYTES or (b1 - b0) != n_el * DTYPE_BYTES[v["dtype"]]:
                raise AssertionError(f"{k}: dtype/shape/bytes inconsistent")
            inv[k] = {"file": fname, "dtype": v["dtype"], "shape": list(v["shape"]), "bytes": b1 - b0, "numel": n_el}
    idx = Path(model_dir) / "model.safetensors.index.json"
    if idx.is_file():
        wm = read_json(idx)["weight_map"]
        if set(wm) != set(inv) or any(inv[k]["file"] != f for k, f in wm.items()):
            raise AssertionError("weight_map differs from the actual shard headers")
    return inv


def split_module(name: str) -> tuple:
    prefix, _, suffix = name.rpartition(".")
    return prefix, suffix


def summarize_inventory(inv: dict, bits=None, group_size=None) -> dict:
    """Record ACTUAL storage/coverage facts (no uniformity assumed): packed tensors per module, shape/dtype consistency, high-precision exceptions, effective bits."""
    modules, fp = {}, {}
    for name, info in inv.items():
        prefix, suffix = split_module(name)
        if suffix in QUANT_SUFFIXES:
            modules.setdefault(prefix, {})[suffix] = info
        else:
            fp[name] = info
    bytes_by_suffix = {s: sum(m[s]["bytes"] for m in modules.values() if s in m) for s in QUANT_SUFFIXES}
    problems, elements, by_type = [], 0, {}
    for prefix, d in sorted(modules.items()):
        by_type[prefix.rpartition(".")[2]] = by_type.get(prefix.rpartition(".")[2], 0) + 1
        miss = [s for s in ("qweight", "qzeros", "scales") if s not in d]
        if miss:
            problems.append(f"{prefix}: missing {miss}")
            continue
        if bits is None or group_size is None:
            continue
        r, n = d["qweight"]["shape"]
        if (r * 32) % bits:
            problems.append(f"{prefix}: qweight rows {r} not a whole number of {bits}-bit values")
            continue
        k = r * 32 // bits
        g = k // group_size if group_size > 0 else 1
        elements += k * n
        checks = [(d["qweight"]["dtype"] == "I32", "qweight dtype"), (d["qzeros"]["dtype"] == "I32", "qzeros dtype"), (d["scales"]["dtype"] == "F16", "scales dtype"),
                  (k % group_size == 0, "K % group_size"), (d["scales"]["shape"] == [g, n], "scales shape"), (d["qzeros"]["shape"] == [g, n * bits // 32] and (n * bits) % 32 == 0, "qzeros shape")]
        if "g_idx" in d:
            checks += [(d["g_idx"]["dtype"] == "I32", "g_idx dtype"), (d["g_idx"]["shape"] == [k], "g_idx shape")]
        problems += [f"{prefix}: {why}" for ok, why in checks if not ok]
    fp_by_dtype, fp_elements = {}, 0
    for info in fp.values():
        fp_by_dtype[info["dtype"]] = fp_by_dtype.get(info["dtype"], 0) + info["bytes"]
        fp_elements += info["numel"]
    total = sum(i["bytes"] for i in inv.values())
    quant_bytes = sum(bytes_by_suffix.values())
    return {"n_tensors": len(inv), "total_tensor_bytes": total, "n_quantized_modules": len(modules), "quantized_modules_by_type": by_type, "bytes_by_quant_suffix": bytes_by_suffix,
            "has_g_idx_modules": sum("g_idx" in d for d in modules.values()), "fp_exception_tensors": len(fp), "fp_bytes_by_dtype": fp_by_dtype, "fp_elements": fp_elements,
            "fp_exception_names_non_layer": sorted(n for n in fp if not n.startswith("model.layers.")),
            "quantized_weight_elements": elements, "problems": problems[:40], "n_problems": len(problems),
            "effective_bits_per_quantized_weight_packed_only": (8 * quant_bytes / elements) if elements else None,
            "effective_bits_per_parameter_all_tensors": (8 * total / (elements + fp_elements)) if (elements + fp_elements) else None}


def read_config_facts(model_dir) -> dict:
    d = Path(model_dir)
    cfg = read_json(d / "config.json")
    gen = read_json(d / "generation_config.json") if (d / "generation_config.json").is_file() else None
    keys = ("architectures", "model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "vocab_size",
            "max_position_embeddings", "tie_word_embeddings", "torch_dtype", "eos_token_id", "bos_token_id", "pad_token_id", "rms_norm_eps", "rope_theta", "sliding_window",
            "use_sliding_window", "max_window_layers")
    qfile = read_json(d / "quantize_config.json") if (d / "quantize_config.json").is_file() else None
    return {"config": {k: cfg.get(k, ABSENT) for k in keys}, "generation_config": gen, "config_quantization_config": cfg.get("quantization_config"), "quantize_config_json": qfile}


def gptq_params(facts: dict):
    """Actual GPTQ parameters from config.json['quantization_config'] and quantize_config.json; disagreement is recorded, never resolved silently."""
    srcs = [s for s in (facts.get("config_quantization_config"), facts.get("quantize_config_json")) if s]
    if not srcs:
        return None
    out, conflicts = {}, []
    for k in ("bits", "group_size", "desc_act", "sym", "checkpoint_format", "quant_method", "lm_head", "pack_dtype"):
        vals = [s[k] for s in srcs if k in s]
        if len({json.dumps(v, sort_keys=True) for v in vals}) > 1:
            conflicts.append({k: vals})
        out[k] = vals[0] if vals else ABSENT
    out["conflicts"] = conflicts
    out["meta_v2"] = next((s["meta"].get("v2") for s in srcs if isinstance(s.get("meta"), dict) and "v2" in s["meta"]), ABSENT)
    return out


def zero_offset(params: dict) -> int:
    """GPTQv1: stored zero = zero-1 -> add 1 when dequantizing. 'gptq_v2' stores the real zero. Anything else is an explicit ambiguity, not a guess."""
    fmt = params.get("checkpoint_format", ABSENT)
    if fmt in (ABSENT, None, "gptq"):
        return 1
    if fmt == "gptq_v2":
        return 0
    raise ValueError(f"unknown checkpoint_format {fmt!r}: zero convention undetermined (ambiguity, stop)")


def community_requirements(params) -> list:
    if params is None:
        return ["no quantization parameters found"]
    want = {"bits": 3, "group_size": 128, "sym": True, "desc_act": True}
    bad = [f"{k}={params.get(k)!r} != {v!r}" for k, v in want.items() if params.get(k) != v]
    if params.get("checkpoint_format") not in (ABSENT, None, "gptq") or params.get("meta_v2") is True:
        bad.append(f"not GPTQv1: checkpoint_format={params.get('checkpoint_format')!r} meta.v2={params.get('meta_v2')!r}")
    return bad + [f"parameter conflict {c}" for c in params.get("conflicts", [])]


def g_idx_analysis(g, group_size: int) -> dict:
    """Tie-robust facts about a canonical g_idx (1-D int tensor)."""
    need_torch()
    k = int(g.numel())
    g = g.long()
    sequential = bool(torch.equal(g, torch.arange(k) // group_size))
    counts = torch.bincount(g, minlength=max(1, k // group_size)) if k else torch.zeros(0, dtype=torch.long)
    balanced = bool(k % group_size == 0 and counts.numel() == k // group_size and bool((counts == group_size).all()))
    return {"k": k, "sequential": sequential, "balanced_groups": balanced, "permuted_balanced": bool(balanced and not sequential), "min": int(g.min()) if k else None,
            "max": int(g.max()) if k else None}


def check_runtime_g_idx(canonical_g, runtime_g) -> dict:
    """desc_act exllama: runtime g_idx must be a permutation of 0..K-1 that SORTS the canonical g_idx (tie-robust: vLLM uses torch.argsort on GPU, ties may order differently)."""
    need_torch()
    k = int(canonical_g.numel())
    rg = runtime_g.detach().cpu().long()
    is_perm = bool(rg.numel() == k and torch.equal(torch.sort(rg).values, torch.arange(k)))
    sorts = False
    if is_perm:
        arranged = canonical_g.long()[rg]
        sorts = bool((arranged[1:] >= arranged[:-1]).all()) if k > 1 else True
    stable = torch.argsort(canonical_g.long(), stable=True)
    return {"runtime_is_permutation": is_perm, "canonical_sorted_by_runtime": sorts, "equals_cpu_stable_argsort": bool(is_perm and torch.equal(rg, stable)), "ok": bool(is_perm and sorts)}


# =========================================================================== STAGE 1b: BF16 -> FP16 cast audit (shardwise, no clamp)
def cast_chunk_stats(x) -> dict:
    """Native round-to-nearest BF16->FP16 cast (NO saturating clamp). BF16 values inside the FP16 normal range convert exactly; overflow becomes inf, tiny values underflow/lose bits."""
    f = x.float()
    y = x.to(torch.float16)
    yf = y.float()
    finite = torch.isfinite(f)
    out_of_range = finite & (f.abs() > FP16_MAX)
    return {"numel": int(f.numel()), "source_nonfinite": int((~finite).sum()), "source_outside_finite_fp16_range": int(out_of_range.sum()),
            "converted_nonfinite": int((~torch.isfinite(yf)).sum()), "rounded_to_max_finite_magnitude": int((out_of_range & (yf.abs() == FP16_MAX)).sum()),
            "underflow_to_zero": int(((f != 0) & finite & (yf == 0)).sum()), "converted_subnormal": int(((yf != 0) & (yf.abs() < FP16_MIN_NORMAL)).sum()),
            "changed_values": int((finite & torch.isfinite(yf) & (yf != f)).sum())}


def cast_tensor(slice_reader, shape, chunk_elems: int = 1 << 24) -> dict:
    """slice_reader(a, b) -> BF16 rows [a:b] along dim 0. Streams chunks; returns summed counts and the sha256 of the raw FP16 bytes of the whole cast tensor."""
    h = hashlib.sha256()
    total = None
    rows = shape[0] if len(shape) else 1
    row_elems = 1
    for s in shape[1:]:
        row_elems *= s
    step = max(1, chunk_elems // max(1, row_elems))
    a = 0
    while a < rows:
        b = min(rows, a + step)
        x = slice_reader(a, b)
        st = cast_chunk_stats(x)
        total = st if total is None else {k: total[k] + st[k] for k in total}
        h.update(x.to(torch.float16).contiguous().view(torch.uint8).numpy().tobytes())
        a = b
    return {**(total or {}), "cast_fp16_sha256": h.hexdigest()}


def summarize_cast(per_tensor: dict) -> dict:
    keys = ("numel", "source_nonfinite", "source_outside_finite_fp16_range", "converted_nonfinite", "rounded_to_max_finite_magnitude", "underflow_to_zero", "converted_subnormal", "changed_values")
    tot = {k: sum(t[k] for t in per_tensor.values()) for k in keys}
    tot["tensors_with_overflow_or_nonfinite"] = sorted(n for n, t in per_tensor.items() if t["source_nonfinite"] or t["source_outside_finite_fp16_range"] or t["converted_nonfinite"])
    tot["profile_valid"] = not tot["tensors_with_overflow_or_nonfinite"] and tot["rounded_to_max_finite_magnitude"] == 0
    return tot


def run_cast_audit(model_dir, inv: dict) -> dict:
    need_torch()
    from safetensors import safe_open
    per, handles = {}, {}
    try:
        for name in sorted(inv):
            info = inv[name]
            if info["dtype"] != "BF16":
                per[name] = {"error": f"source dtype {info['dtype']} is not BF16 (cast audit is for the original BF16 checkpoint)", "numel": info["numel"], "source_nonfinite": 0,
                             "source_outside_finite_fp16_range": 0, "converted_nonfinite": 0, "rounded_to_max_finite_magnitude": 0, "underflow_to_zero": 0, "converted_subnormal": 0,
                             "changed_values": 0, "cast_fp16_sha256": None}
                continue
            if info["file"] not in handles:
                handles[info["file"]] = safe_open(str(Path(model_dir) / info["file"]), framework="pt", device="cpu")
            sl = handles[info["file"]].get_slice(name)
            per[name] = {"shape": info["shape"], "file": info["file"], **cast_tensor(lambda a, b, sl=sl: sl[a:b], info["shape"])}
            emit("cast_tensor", name=name)
    finally:
        handles.clear()
    wrong = sorted(n for n, t in per.items() if "error" in t)
    summary = summarize_cast(per)
    summary["profile_valid"] = bool(summary["profile_valid"] and not wrong)
    return {"per_tensor": per, "summary": summary, "non_bf16_tensors": wrong}


# =========================================================================== STAGE 1c: common 300-DEV token plan (frozen original parser/token contract)
def build_token_plan(rows: list, tokenizer, ev, max_model_len: int = MAX_MODEL_LEN, max_new: int = MAX_NEW_TOKENS, batch: int = BATCH) -> dict:
    """Original rendering (ev.user_text -> chat template, add_generation_prompt) and original tokenizer ids for ALL arms. Gold goes to a SEPARATE file; nothing here is sent to inference."""
    requests, gold = [], []
    stream = hashlib.sha256()
    ids_seen = set()
    for i, row in enumerate(rows):
        if row["id"] in ids_seen:
            raise AssertionError(f"duplicate id {row['id']!r}")
        ids_seen.add(row["id"])
        text = ev.user_text(row["question"])
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = list(tokenizer.encode(rendered, add_special_tokens=False))
        default_ids = list(tokenizer.encode(rendered))                      # what a string prompt would give the engine (add_special_tokens default)
        stream.update(json.dumps(ids, separators=(",", ":")).encode() + b"\n")
        src_sha = sha_json(row)
        requests.append({"id": row["id"], "row_index": i, "batch_index": i // batch, "position_in_batch": i % batch, "source_row_sha256": src_sha, "user_text_sha256": sha_bytes(text.encode()),
                         "rendered_prompt": rendered, "rendered_prompt_sha256": sha_bytes(rendered.encode()), "prompt_token_ids": ids, "n_prompt_tokens": len(ids),
                         "token_ids_sha256": sha_json(ids), "string_prompt_encoding_equal": ids == default_ids,
                         "fits_context": len(ids) + max_new <= max_model_len})
        gold.append({"id": row["id"], "gold": row["answer"].split("####")[-1].strip(), "reference_answer_sha256": sha_bytes(row["answer"].encode()), "source_row_sha256": src_sha})
    batches = [{"index": b, "offset": b * batch, "ids": [r["id"] for r in requests[b * batch:(b + 1) * batch]]} for b in range((len(requests) + batch - 1) // batch)]
    return {"plan": {"requests": requests, "batches": batches, "token_stream_sha256": stream.hexdigest(), "ids_order_sha256": sha_json([r["id"] for r in requests]),
                     "n": len(requests), "batch_size": batch, "last_batch_size": len(batches[-1]["ids"]) if batches else 0, "max_new_tokens": max_new, "max_model_len": max_model_len,
                     "n_not_fitting_context": sum(not r["fits_context"] for r in requests), "n_string_encoding_differs": sum(not r["string_prompt_encoding_equal"] for r in requests)},
            "gold": gold}


def tokenizer_parity(plan_requests: list, tokenizer, name: str) -> dict:
    """Do the COMMON (original) rendered strings encode identically under this arm's tokenizer? Execution still uses original ids; no native-template equivalence claim."""
    mism, digest = [], hashlib.sha256()
    for r in plan_requests:
        ids = list(tokenizer.encode(r["rendered_prompt"], add_special_tokens=False))
        digest.update(json.dumps(ids, separators=(",", ":")).encode() + b"\n")
        if ids != r["prompt_token_ids"]:
            mism.append(r["row_index"])
    special = {k: getattr(tokenizer, k, ABSENT) for k in ("bos_token_id", "eos_token_id", "pad_token_id", "vocab_size")}
    return {"arm": name, "n": len(plan_requests), "mismatching_rows": mism[:50], "n_mismatching": len(mism), "token_stream_sha256": digest.hexdigest(), "special_tokens": special,
            "identical": not mism}


def read_dev_rows(path, expect_sha: str, expect_n: int = 300) -> list:
    require_hash(path, expect_sha)
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != expect_n or any(not {"id", "question", "answer"} <= set(r) for r in rows):
        raise AssertionError(f"DEV file must have exactly {expect_n} rows with id/question/answer")
    return rows


# =========================================================================== STAGE 2a: canonical GPTQ decoder (3/4/8; LSB-first bitstream along K, hand-checkable)
def unpack_rows(words, bits: int):
    """int32 words [R,N] packed LSB-first along dim 0 as one continuous bitstream (this IS the AutoGPTQ/vLLM layout incl. 3-bit values crossing word boundaries) -> int64 [K,N]."""
    need_torch()
    r, n = words.shape
    if (r * 32) % bits:
        raise ValueError("rows do not hold a whole number of values")
    k = r * 32 // bits
    w = words.to(torch.int64) & 0xFFFFFFFF
    off = torch.arange(k, dtype=torch.int64) * bits
    wi, sh = off // 32, off % 32
    spill = (sh + bits) > 32
    lo = w[wi] >> sh[:, None]
    hi = w[torch.clamp(wi + 1, max=r - 1)] << torch.where(spill, 32 - sh, torch.zeros_like(sh))[:, None]
    return (lo | torch.where(spill[:, None], hi, torch.zeros_like(hi))) & ((1 << bits) - 1)


def pack_rows(q, bits: int):
    """Inverse of unpack_rows (scalar bit placement per value; independent of the vectorized decoder) -> int32 [R,N]."""
    need_torch()
    k, n = q.shape
    if (k * bits) % 32:
        raise ValueError("K*bits not a multiple of 32")
    q = q.to(torch.int64)
    if int(q.min()) < 0 or int(q.max()) >= (1 << bits):
        raise ValueError("value outside the bit width")
    out = torch.zeros(k * bits // 32, n, dtype=torch.int64)
    for i in range(k):
        wi, sh = divmod(i * bits, 32)
        out[wi] |= (q[i] << sh) & 0xFFFFFFFF
        if sh + bits > 32:
            out[wi + 1] |= q[i] >> (32 - sh)
    return torch.where(out >= (1 << 31), out - (1 << 32), out).to(torch.int32)


def unpack_cols(words, bits: int):
    return unpack_rows(words.t().contiguous(), bits).t().contiguous()


def pack_cols(z, bits: int):
    return pack_rows(z.t().contiguous(), bits).t().contiguous()


def dequant_dense(qweight, qzeros, scales, g_idx, bits: int, group_size: int, zero_off: int):
    """Independent dense FP32 W [K,N]: W[k,n] = (q[k,n] - (stored_zero[g,n] + zero_off)) * scale[g,n], g = g_idx[k] (or k//group when no g_idx). FP16 scales are used as given."""
    need_torch()
    q = unpack_rows(qweight, bits)
    k = q.shape[0]
    z = unpack_cols(qzeros, bits) + zero_off
    if group_size <= 0:
        raise ValueError("per-channel (group_size<=0) is not part of this screen")
    gi = (torch.arange(k) // group_size) if g_idx is None else g_idx.long()
    if int(gi.min()) < 0 or int(gi.max()) >= z.shape[0] or z.shape[0] != scales.shape[0]:
        raise ValueError("g_idx / group dimension inconsistent")
    return (q - z[gi]).float() * scales.float()[gi]


def read_tensors(model_dir, inv: dict, names) -> dict:
    from safetensors import safe_open
    out, handles = {}, {}
    for n in names:
        f = inv[n]["file"]
        if f not in handles:
            handles[f] = safe_open(str(Path(model_dir) / f), framework="pt", device="cpu")
        out[n] = handles[f].get_tensor(n)
    return out


def decode_layer(model_dir, inv: dict, prefix: str, bits: int, group_size: int, zero_off: int) -> tuple:
    """Canonical (pre-loader-shuffle) tensors of ONE module -> dense FP32 W [K,N] + facts incl. exact repack round trip of qweight/qzeros."""
    names = [f"{prefix}.{s}" for s in QUANT_SUFFIXES if f"{prefix}.{s}" in inv]
    t = read_tensors(model_dir, inv, names)
    qw, qz, sc = t[f"{prefix}.qweight"], t[f"{prefix}.qzeros"], t[f"{prefix}.scales"]
    gi = t.get(f"{prefix}.g_idx")
    q = unpack_rows(qw, bits)
    z = unpack_cols(qz, bits)
    W = dequant_dense(qw, qz, sc, gi, bits, group_size, zero_off)
    facts = {"prefix": prefix, "bits": bits, "group_size": group_size, "zero_offset": zero_off, "K": int(q.shape[0]), "N": int(q.shape[1]), "qweight_sha256": tensor_sha(qw),
             "qzeros_sha256": tensor_sha(qz), "scales_sha256": tensor_sha(sc), "g_idx_sha256": tensor_sha(gi) if gi is not None else None,
             "q_min": int(q.min()), "q_max": int(q.max()), "stored_zero_min": int(z.min()), "stored_zero_max": int(z.max()),
             "qweight_repack_exact": bool(torch.equal(pack_rows(q, bits), qw)), "qzeros_repack_exact": bool(torch.equal(pack_cols(z, bits), qz)),
             "scales_finite": bool(torch.isfinite(sc).all()), "dense_fp32_finite": bool(torch.isfinite(W).all()), "dense_fp32_sha256": tensor_sha(W),
             "g_idx": g_idx_analysis(gi, group_size) if gi is not None else None}
    return W, facts


# =========================================================================== STAGE 2b: parity metrics, CUDA-event classification
def parity_input_record(k: int, max_m: int = max(PARITY_MS), seed: int = SEED) -> tuple:
    """Astra-fixed construction (prospective, no tuning): CPU torch.Generator seed 295, torch.randn([64,K]) FP32 STANDARD NORMAL (mean 0, sigma 1, not uniform), cast to FP16
    without rescaling; M=1 and M=16 are row prefixes of the M=64 draw. Returns (FP16 tensor, record with raw hashes and dtype/shape/finite facts)."""
    need_torch()
    g = torch.Generator().manual_seed(seed)
    draw = torch.randn(max_m, k, generator=g)
    x = draw.to(torch.float16)
    rec = {"seed": seed, "distribution": "standard normal N(0,1) from CPU torch.Generator via torch.randn in FP32, cast to FP16 without rescaling", "fp32_dtype": str(draw.dtype),
           "dtype": str(x.dtype), "shape": [max_m, k], "finite": bool(torch.isfinite(x.float()).all()), "fp32_draw_sha256": tensor_sha(draw), "fp16_sha256": tensor_sha(x),
           "prefix_sha256": {str(m): tensor_sha(x[:m]) for m in PARITY_MS}}
    return x, rec


def parity_inputs(k: int, max_m: int = max(PARITY_MS), seed: int = SEED):
    return parity_input_record(k, max_m, seed)[0]


def parity_metrics(out_half, ref_fp32) -> dict:
    out = out_half.detach().float().cpu()
    ref = ref_fp32.detach().float().cpu()
    finite = bool(torch.isfinite(out).all())
    if not finite or out.shape != ref.shape:
        return {"finite": finite, "shape_ok": out.shape == ref.shape, "rel_fro": None, "max_abs": None, "pass": False}
    diff = (out.double() - ref.double())
    rel = float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref.double()))
    return {"finite": True, "shape_ok": True, "rel_fro": rel, "max_abs": float(diff.abs().max()), "pass": bool(rel <= PARITY_REL_FRO_MAX)}


def cuda_kernel_names(events) -> list:
    """Names of actual CUDA-device events from a torch profiler event list (CPU op names / class names are NOT evidence)."""
    out = []
    for e in events:
        dev = getattr(e, "device_type", None)
        dev = getattr(dev, "name", dev)
        if str(dev).upper() == "CUDA":
            out.append(str(getattr(e, "name", getattr(e, "key", ""))))
    return out


def classify_kernels(names, bits) -> dict:
    """Label events: packed decode kernel for THIS bit width, reconstruct (dense rebuild), dense GEMM (cuBLAS/cutlass), other."""
    packed_pat = f"gemm_half_q_half_gptq_{bits}bit_kernel" if bits else None
    out = {"packed_decode": [], "reconstruct": [], "dense_gemm": [], "other_gptq": [], "other": []}
    for n in sorted(set(names)):
        low = n.lower()
        if packed_pat and packed_pat in n:
            out["packed_decode"].append(n)
        elif "gemm_half_q_half" in n:
            out["other_gptq"].append(n)                                          # a packed kernel of ANOTHER bit width / variant: recorded, never accepted as this arm's
        elif "reconstruct" in low and "gptq" in low:
            out["reconstruct"].append(n)
        elif any(p in low for p in ("cublas", "gemm", "gemv", "splitk", "cutlass", "xmma")):
            out["dense_gemm"].append(n)
        else:
            out["other"].append(n)
    return out


def kernel_gate(m: int, labels: dict, packed_arm: bool) -> dict:
    """GPTQ M<=16 must show the actual packed decode kernel. Larger M is LABELED honestly (packed, or reconstruct + dense cuBLAS); an unidentified path fails. No hidden substitute."""
    if not packed_arm:
        return {"label": "dense_fp16_reference", "ok": bool(labels["dense_gemm"] or labels["other"]) and not labels["packed_decode"] and not labels["other_gptq"]}
    if labels["packed_decode"]:
        label = "packed_decode" + ("+reconstruct+dense" if labels["reconstruct"] and labels["dense_gemm"] else "")
        return {"label": label, "ok": True}
    if m > 16 and labels["reconstruct"] and labels["dense_gemm"]:
        return {"label": "reconstruct_then_dense_cublas", "ok": True, "note": f"expected above ~{MAX_Q_GEMM_ROWS} rows; labeled, not a packed-decode claim"}
    return {"label": "unidentified", "ok": False}


def profile_call(fn, sync, factory):
    """Run fn() under a profiler built by factory(); returns (result, kernel names). factory() must return a context manager exposing .events()."""
    sync()
    prof = factory()
    with prof:
        result = fn()
        sync()
    return result, cuda_kernel_names(prof.events())


def run_layer_parity(apply_fn, x_all, ref_w, ms, sync, factory, bits, packed_arm: bool) -> list:
    """apply_fn(x_cuda_half)->out. ref_w: dense FP32 [K,N] decoded independently (same FP16 inputs/scales). Each M twice: finite, exact repeat, rel_fro<=0.02, profiled kernels."""
    results = []
    for m in ms:
        x = x_all[:m]
        outs, kernels = [], []
        for _ in range(2):
            out, names = profile_call(lambda: apply_fn(x), sync, factory)
            outs.append(out.detach().clone().cpu())
            kernels.append(names)
        ref = x.detach().cpu().float() @ ref_w
        labels = [classify_kernels(k, bits) for k in kernels]
        gates = [kernel_gate(m, lab, packed_arm) for lab in labels]
        met = parity_metrics(outs[0], ref)
        results.append({"M": m, "parity": met, "repeat_exact": bool(torch.equal(outs[0], outs[1])), "kernel_labels": labels[0], "kernel_gate": gates[0], "kernel_gate_repeat": gates[1],
                        "pass": bool(met["pass"] and torch.equal(outs[0], outs[1]) and all(g["ok"] for g in gates))})
    return results


# =========================================================================== STAGE 2c: read-only observers (activations; actual written KV)
def _first_tensor(x):
    if torch is not None and isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        for y in x:
            if torch is not None and isinstance(y, torch.Tensor):
                return y
    return None


def assert_no_hooks(model) -> None:
    for m in model.modules():
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks:
            raise AssertionError("a hook is registered")


def projection_names(num_layers: int) -> list:
    return [f"model.layers.{i}.{p}" for i in range(num_layers) for p in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")]


class ActivationObserver:
    """Read-only forward hooks (return None) on the projection modules: input/output dtype and finiteness. Installed only around the synthetic batch, then removed."""

    def __init__(self, model, names, label_logits: bool = True):
        self.model, self.names, self.handles, self.rec, self.logits_rec = model, list(names), [], {}, {}
        self.label_logits = label_logits

    def _hook(self, name):
        def hook(module, args, output):
            t_in, t_out = _first_tensor(args), _first_tensor(output)
            r = self.rec.setdefault(name, {"calls": 0, "in_dtypes": set(), "out_dtypes": set(), "flags": [], "missing": 0})
            r["calls"] += 1
            if t_in is None or t_out is None:
                r["missing"] += 1
                return None
            r["in_dtypes"].add(str(t_in.dtype))
            r["out_dtypes"].add(str(t_out.dtype))
            r["flags"].append(torch.isfinite(t_in).all())
            r["flags"].append(torch.isfinite(t_out).all())
            return None
        return hook

    def install(self) -> None:
        for n in self.names:
            self.handles.append(self.model.get_submodule(n).register_forward_hook(self._hook(n)))
        lp = getattr(self.model, "logits_processor", None)
        if self.label_logits and lp is not None:
            def lhook(module, args, output):
                t = _first_tensor(output)
                if t is not None:
                    self.logits_rec.setdefault("dtypes", set()).add(str(t.dtype))
                    self.logits_rec["calls"] = self.logits_rec.get("calls", 0) + 1
                return None
            self.handles.append(lp.register_forward_hook(lhook))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def summary(self, expect_dtype: str = "torch.float16") -> dict:
        per, bad = {}, []
        for n in self.names:
            r = self.rec.get(n)
            if r is None or r["calls"] == 0 or r["missing"]:
                bad.append(f"{n}: not observed / no tensor")
                continue
            fin = bool(torch.stack(r["flags"]).all()) if r["flags"] else False
            per[n] = {"calls": r["calls"], "in_dtypes": sorted(r["in_dtypes"]), "out_dtypes": sorted(r["out_dtypes"]), "finite": fin}
            if r["in_dtypes"] != {expect_dtype} or r["out_dtypes"] != {expect_dtype}:
                bad.append(f"{n}: dtype in={sorted(r['in_dtypes'])} out={sorted(r['out_dtypes'])}")
            if not fin:
                bad.append(f"{n}: nonfinite activation")
        return {"n_modules_expected": len(self.names), "n_modules_observed": len(per), "total_calls": sum(p["calls"] for p in per.values()), "problems": bad[:40], "n_problems": len(bad),
                "all_fp16_finite": not bad, "logits_labeled_separately": {"dtypes": sorted(self.logits_rec.get("dtypes", [])), "calls": self.logits_rec.get("calls", 0),
                                                                           "note": "FP32 logits/reductions may legitimately exist; not part of the FP16 activation claim"}}


def scan_written_kv(kv_caches, slot_mapping, expect_layers: int, expect_kv_heads: int, expect_head_dim: int, expect_device_type: str = "cuda") -> dict:
    """Read ONLY the current non-padding written slots (slot = block*block_size + offset, PAD_SLOT_ID=-1) with semantic indexing (respects strides). Never scans untouched pages."""
    slot = slot_mapping.detach().cpu().long()
    problems = []
    if len(kv_caches) != expect_layers:
        problems.append(f"{len(kv_caches)} cache tensors, expected {expect_layers}")
    valid = slot[slot >= 0]
    pad = int((slot == -1).sum())
    other_negative = int((slot < -1).sum())
    if other_negative:
        problems.append(f"{other_negative} negative slots other than PAD_SLOT_ID=-1")
    layer_ok = {}
    for li, cache in enumerate(kv_caches):
        shape = tuple(cache.shape)
        if len(shape) != 5 or shape[0] != 2 or shape[3] != expect_kv_heads or shape[4] != expect_head_dim:
            problems.append(f"layer {li}: unexpected semantic shape {shape}")
            continue
        if cache.dtype != torch.float16 or cache.device.type != expect_device_type:
            problems.append(f"layer {li}: dtype {cache.dtype} device {cache.device.type}")
            continue
        nb, bs = shape[1], shape[2]
        if valid.numel() and int(valid.max()) >= nb * bs:
            problems.append(f"layer {li}: slot out of bounds (max {int(valid.max())} >= {nb * bs})")
            continue
        blk = (valid // bs).to(cache.device)
        off = (valid % bs).to(cache.device)
        k, v = cache[0][blk, off], cache[1][blk, off]                         # [n, kv_heads, head_dim]
        finite = bool(torch.isfinite(k).all() and torch.isfinite(v).all()) if valid.numel() else True
        layer_ok[li] = finite
        if not finite:
            problems.append(f"layer {li}: nonfinite written KV value")
    return {"valid_slots": int(valid.numel()), "unique_valid_slots": int(torch.unique(valid).numel()), "padding_slots": pad, "layers_checked": len(layer_ok),
            "all_written_finite": bool(layer_ok) and all(layer_ok.values()), "problems": problems,
            "layer0_shape": list(kv_caches[0].shape) if len(kv_caches) else None, "layer0_stride": list(kv_caches[0].stride()) if len(kv_caches) else None,
            "layer0_dtype": str(kv_caches[0].dtype) if len(kv_caches) else None, "slots": valid}


class KVObserver:
    """Instance-scoped wrapper of model_runner.execute_model: snapshot slot_mapping/token counts, call the ORIGINAL bound method once with unchanged args, synchronize, read ONLY written
    slots, return the exact original result, restore in finally. Never alters metadata, caches, model state or the result; problems are recorded, not raised into the engine."""

    def __init__(self, runner, expect_layers, expect_kv_heads, expect_head_dim, sync, profiler_factory=None, device_type="cuda", expect_backend="FLASH_ATTN"):
        self.runner, self.sync, self.factory, self.device_type = runner, sync, profiler_factory, device_type
        self.expect = (expect_layers, expect_kv_heads, expect_head_dim)
        self.expect_backend = expect_backend
        self.orig = self.wrapped = None
        self.steps, self.violations, self.step_kernels, self.slots = [], [], [], []

    def install(self) -> None:
        if "execute_model" in vars(self.runner):
            raise AssertionError("execute_model already shadowed on this runner instance")
        self.orig = self.runner.execute_model

        def wrapped(*args, **kwargs):
            return self._step(args, kwargs)
        self.wrapped = wrapped
        self.runner.execute_model = wrapped

    def remove(self) -> None:
        if vars(self.runner).get("execute_model") is self.wrapped:
            del self.runner.execute_model
        self.wrapped = None

    def removed(self) -> bool:
        return "execute_model" not in vars(self.runner)

    def _snapshot(self, mi, kv, num_steps):
        snap = {"skipped": False}
        if kv is None or len(kv) == 0 or kv[0].numel() == 0:
            snap["skipped"] = True                                              # memory-profile style call: no real writes
            return snap
        md = getattr(mi, "attn_metadata", None)
        if md is None or type(md).__name__ != "FlashAttentionMetadata":
            self.violations.append(f"attention metadata is {type(md).__name__}, not the reviewed FlashAttentionMetadata (integration prerequisite, no improvised indexing)")
            snap["skipped"] = True
            return snap
        backend = getattr(getattr(self.runner, "attn_backend", None), "get_name", lambda: ABSENT)()
        if str(backend).upper() != self.expect_backend:
            self.violations.append(f"attention backend {backend!r} != {self.expect_backend}")
            snap["skipped"] = True
            return snap
        if num_steps != 1:
            self.violations.append(f"num_steps {num_steps} != 1")
        if getattr(getattr(md, "decode_metadata", None), "use_cuda_graph", False):
            self.violations.append("CUDA graph decode metadata (profile requires eager)")
        snap.update(slot=md.slot_mapping.detach().to("cpu", copy=True), prefill=int(md.num_prefill_tokens), decode=int(md.num_decode_tokens))
        return snap

    def _step(self, args, kwargs):
        mi = kwargs["model_input"] if "model_input" in kwargs else (args[0] if args else None)
        kv = kwargs["kv_caches"] if "kv_caches" in kwargs else (args[1] if len(args) > 1 else None)
        try:
            snap = self._snapshot(mi, kv, kwargs.get("num_steps", 1))
        except Exception as exc:                                              # noqa: BLE001 -- observation failure must not change execution
            snap = {"skipped": True}
            self.violations.append(f"snapshot failed: {exc!r}")
        names = None
        if self.factory is not None and not snap.get("skipped"):
            result, names = profile_call(lambda: self.orig(*args, **kwargs), self.sync, self.factory)
        else:
            result = self.orig(*args, **kwargs)
        self.sync()
        if snap.get("skipped"):
            return result
        try:
            scan = scan_written_kv(kv, snap["slot"], *self.expect, expect_device_type=self.device_type)
            self.slots.append(scan.pop("slots"))
            phase = "prefill" if snap["prefill"] > 0 else "decode"
            self.steps.append({"phase": phase, "prefill_tokens": snap["prefill"], "decode_tokens": snap["decode"], **scan})
            if names is not None:
                self.step_kernels.append({"phase": phase, "names": sorted(set(names))})
        except Exception as exc:                                              # noqa: BLE001
            self.violations.append(f"scan failed: {exc!r}")
        return result

    def summary(self) -> dict:
        pre = [s for s in self.steps if s["phase"] == "prefill"]
        dec = [s for s in self.steps if s["phase"] == "decode"]
        problems = list(self.violations) + [p for s in self.steps for p in s["problems"]]
        allslots = sorted({int(x) for t in self.slots for x in t.tolist()}) if self.slots else []
        return {"steps_observed": len(self.steps), "prefill_steps": len(pre), "decode_steps": len(dec), "prefill_valid_slots": sum(s["valid_slots"] for s in pre),
                "decode_valid_slots": sum(s["valid_slots"] for s in dec), "padding_slots_skipped": sum(s["padding_slots"] for s in self.steps), "unique_written_slots_all_steps": len(allslots),
                "layer0_shape": self.steps[0]["layer0_shape"] if self.steps else None, "layer0_stride": self.steps[0]["layer0_stride"] if self.steps else None,
                "layer0_dtype": self.steps[0]["layer0_dtype"] if self.steps else None, "layers_checked": min((s["layers_checked"] for s in self.steps), default=0),
                "problems": problems[:40], "n_problems": len(problems),
                "coverage_ok": bool(pre and dec and sum(s["valid_slots"] for s in pre) > 0 and sum(s["valid_slots"] for s in dec) > 0),
                "all_written_fp16_finite": bool(self.steps) and not problems and all(s["all_written_finite"] for s in self.steps),
                "scope": "sampled synthetic batch only; says nothing about every later token or untouched pages"}


# =========================================================================== STAGE 2d: loaded-tensor mapping (dense cast identity, fused QKV / gate-up, tied head)
def fused_dims(cfg: dict) -> dict:
    heads, kv, hidden = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["hidden_size"]
    hd = hidden // heads
    return {"q": heads * hd, "kv": kv * hd, "inter": cfg["intermediate_size"], "head_dim": hd, "kv_heads": kv}


def map_source_to_loaded(name: str, dims: dict):
    """Source (unfused) tensor name -> (loaded parameter name, (row start, stop) | None), preserving q,k,v and gate,up order."""
    m = re.fullmatch(r"model\.layers\.(\d+)\.self_attn\.([qkv])_proj\.(weight|bias)", name)
    if m:
        start = {"q": 0, "k": dims["q"], "v": dims["q"] + dims["kv"]}[m.group(2)]
        size = dims["q"] if m.group(2) == "q" else dims["kv"]
        return f"model.layers.{m.group(1)}.self_attn.qkv_proj.{m.group(3)}", (start, start + size)
    m = re.fullmatch(r"model\.layers\.(\d+)\.mlp\.(gate|up)_proj\.weight", name)
    if m:
        start = 0 if m.group(2) == "gate" else dims["inter"]
        return f"model.layers.{m.group(1)}.mlp.gate_up_proj.weight", (start, start + dims["inter"])
    return name, None


def check_loaded_dense(named_params: dict, read_source, source_inv: dict, cfg: dict, tied: bool, embed_param: str = "model.embed_tokens.weight", expected_cast_sha: dict = None) -> dict:
    """Every DENSE logical source tensor (not qweight/qzeros/scales/g_idx) cast to FP16 must equal the loaded slice exactly. Fused params are compared slice-by-slice, never to one unfused source."""
    need_torch()
    dims = fused_dims(cfg)
    details, errors, covered = {}, [], set()
    for name in sorted(source_inv):
        if split_module(name)[1] in QUANT_SUFFIXES:
            continue
        if name == "lm_head.weight" and tied:
            src = read_source(name).to(torch.float16)
            emb = named_params.get(embed_param)
            details[name] = {"tied_head_in_source": True, "equals_embedding_cast": bool(emb is not None and torch.equal(src, emb.detach().cpu()))}
            if not details[name]["equals_embedding_cast"]:
                errors.append("tied lm_head.weight in the source differs from the loaded embedding")
            continue
        target, rows = map_source_to_loaded(name, dims)
        p = named_params.get(target)
        if p is None:
            errors.append(f"{name}: loaded parameter {target} missing")
            continue
        loaded = p.detach()
        loaded = (loaded[rows[0]:rows[1]] if rows else loaded).cpu()
        expected = read_source(name).to(torch.float16)
        rec = {"loaded_param": target, "rows": list(rows) if rows else None, "loaded_dtype": str(loaded.dtype), "shape_equal": tuple(loaded.shape) == tuple(expected.shape)}
        rec["equal"] = bool(rec["shape_equal"] and loaded.dtype == torch.float16 and torch.equal(loaded, expected))
        rec["loaded_sha256"] = tensor_sha(loaded)
        if expected_cast_sha is not None and name in expected_cast_sha:
            rec["matches_cast_audit_hash"] = bool(rec["loaded_sha256"] == expected_cast_sha[name])
            if not rec["matches_cast_audit_hash"]:
                errors.append(f"{name}: loaded bytes differ from the cast-audit hash")
        if not rec["equal"]:
            errors.append(f"{name}: loaded {target} differs from the expected FP16 cast")
        details[name] = rec
        covered.add(target)
    return {"compared": len(details), "mismatches": errors[:40], "n_mismatches": len(errors), "all_equal": not errors, "loaded_params_covered": len(covered), "details": details}


def parameter_inventory(named_params: dict) -> dict:
    inv = sorted((n, str(p.dtype), list(p.shape)) for n, p in named_params.items())
    by_dtype = {}
    for _, d, s in inv:
        by_dtype[d] = by_dtype.get(d, 0) + 1
    return {"n_parameters": len(inv), "by_dtype": by_dtype, "inventory_sha256": sha_json(inv), "fp16_parameter_names_sample": [n for n, d, _ in inv if d == "torch.float16"][:5]}


def quantized_module_report(model, num_layers: int, bits: int, group_size: int, desc_act: bool) -> dict:
    """Runtime packed modules: method class must be GPTQLinearMethod (not Marlin), exllama READY, bits/groups; fused QKV/gate-up accounted (4 fused modules per layer for 7 logical)."""
    per, bad = {}, []
    for n in projection_names(num_layers):
        mod = model.get_submodule(n)
        qm = getattr(mod, "quant_method", None)
        st = getattr(mod, "exllama_state", None)
        qcfg = getattr(qm, "quant_config", None)
        rec = {"quant_method": type(qm).__name__, "exllama_state": getattr(st, "name", str(st)), "weight_bits": getattr(qcfg, "weight_bits", None), "group_size": getattr(qcfg, "group_size", None),
               "desc_act": getattr(qcfg, "desc_act", None), "qweight": [str(mod.qweight.dtype), list(mod.qweight.shape)] if hasattr(mod, "qweight") else None,
               "g_idx_numel": int(mod.g_idx.numel()) if hasattr(mod, "g_idx") else None}
        per[n] = rec
        if rec["quant_method"] != "GPTQLinearMethod" or rec["exllama_state"] != "READY" or rec["weight_bits"] != bits or rec["group_size"] != group_size or rec["desc_act"] != desc_act:
            bad.append(f"{n}: {rec}")
    classes = {}
    for r in per.values():
        classes[r["quant_method"]] = classes.get(r["quant_method"], 0) + 1
    return {"n_fused_modules": len(per), "quant_method_counts": classes, "problems": bad[:20], "n_problems": len(bad), "all_gptq_ready": not bad,
            "logical_modules_covered": 7 * num_layers if not bad else None, "layer_example": per.get(f"model.layers.{PARITY_LAYER}.mlp.down_proj")}


# =========================================================================== STAGE 2e: gates, profile, source pins
def check_profile(resolved: dict, expected: dict) -> list:
    errs = []
    for k, want in expected.items():
        got = resolved.get(k, ABSENT)
        if k == "dtype":
            ok = str(got) in ("torch.float16", "half")
        elif k == "distributed_executor_backend":
            ok = got == want or got == "UniProcExecutor"
        else:
            ok = got == want
        if not ok:
            errs.append(f"{k}: resolved {got!r} != frozen {want!r}")
    return errs


def get_attr(obj, name, default=ABSENT):
    return getattr(obj, name, default)


def resolve_profile(engine) -> dict:
    vc = get_attr(engine, "vllm_config")
    mc, cc, sc, pc = (get_attr(vc, n) for n in ("model_config", "cache_config", "scheduler_config", "parallel_config"))
    chunked = get_attr(sc, "chunked_prefill_enabled", get_attr(sc, "enable_chunked_prefill"))
    backend = get_attr(pc, "distributed_executor_backend")
    backend = backend if isinstance(backend, str) else getattr(backend, "__name__", str(backend))
    return {"dtype": str(get_attr(mc, "dtype")), "quantization": get_attr(mc, "quantization"), "max_model_len": get_attr(mc, "max_model_len"), "seed": get_attr(mc, "seed"),
            "trust_remote_code": get_attr(mc, "trust_remote_code"), "enforce_eager": get_attr(mc, "enforce_eager"), "kv_cache_dtype": get_attr(cc, "cache_dtype"),
            "block_size": get_attr(cc, "block_size"), "enable_prefix_caching": get_attr(cc, "enable_prefix_caching"), "gpu_memory_utilization": get_attr(cc, "gpu_memory_utilization"),
            "num_gpu_blocks": get_attr(cc, "num_gpu_blocks"), "max_num_seqs": get_attr(sc, "max_num_seqs"), "max_num_batched_tokens": get_attr(sc, "max_num_batched_tokens"),
            "enable_chunked_prefill": chunked, "tensor_parallel_size": get_attr(pc, "tensor_parallel_size"), "pipeline_parallel_size": get_attr(pc, "pipeline_parallel_size"),
            "distributed_executor_backend": backend,
            "world_size": get_attr(pc, "world_size"), "generation_config_fields": get_attr(engine, "generation_config_fields")}


def common_profile_sha(resolved: dict, extra: dict) -> str:
    """Hash over the fields that must be IDENTICAL across all four arms (quantization method and cache block count legitimately differ)."""
    keep = {k: v for k, v in resolved.items() if k not in ("quantization", "num_gpu_blocks")}
    return sha_json({"resolved": keep, "extra": extra})


def locate_runtime(llm) -> dict:
    """Prove the actual classes of the V0 uniproc access path (attribute chain alone is not enough)."""
    ex = llm.llm_engine.model_executor
    dw = ex.driver_worker
    worker = dw.worker
    runner = worker.model_runner
    model = runner.model
    objs = {"executor": ex, "driver_worker": dw, "worker": worker, "model_runner": runner, "model": model}
    classes = {k: type(v).__name__ for k, v in objs.items()}
    bad = [f"{k}: {classes[k]} != {EXPECTED_CLASSES[k]}" for k in EXPECTED_CLASSES if classes[k] != EXPECTED_CLASSES[k]]
    n_virtual = len(getattr(worker, "gpu_cache", []) or [])
    if n_virtual != 1:
        bad.append(f"virtual engines (gpu_cache entries) = {n_virtual}, expected 1")
    return {"objects": objs, "classes": classes, "problems": bad, "ok": not bad, "n_virtual_engines": n_virtual}


def vllm_dir():
    spec = importlib.util.find_spec("vllm")                                    # locate WITHOUT importing
    if spec is None or not spec.submodule_search_locations:
        raise AssertionError("vllm not installed")
    return Path(list(spec.submodule_search_locations)[0])


def verify_source_pins(root=None, pins: dict = None) -> dict:
    root = Path(root) if root else vllm_dir()
    out, bad = {}, []
    for rel, want in (pins or VLLM_SOURCE_PINS).items():
        p = root / rel
        got = sha_file(p) if p.is_file() else None
        out[rel] = {"sha256": got, "pinned": want, "ok": got == want}
        if got != want:
            bad.append(rel)
    return {"root": str(root), "files": out, "mismatched": bad, "ok": not bad}


def proof_gates(proof: dict) -> dict:
    """The gate table. A proof passes only if EVERY listed gate is true; technical failures stay technical (never accuracy evidence)."""
    g = {}
    g["source_pins"] = bool(proof.get("source_pins", {}).get("ok"))
    g["versions"] = bool(proof.get("versions", {}).get("ok"))
    g["artifact_files_before_after_equal"] = bool(proof.get("artifact_before_after_equal"))
    g["profile_matches_frozen"] = proof.get("profile_errors") == []
    g["runtime_access_classes"] = bool(proof.get("runtime", {}).get("ok"))
    g["no_initial_hooks"] = bool(proof.get("no_initial_hooks"))
    if proof.get("arm") != "original":
        g["packed_modules_gptq_ready"] = bool(proof.get("quantized_modules", {}).get("all_gptq_ready"))
        g["canonical_decoder_roundtrip"] = bool(proof.get("canonical_decode", {}).get("qweight_repack_exact") and proof.get("canonical_decode", {}).get("qzeros_repack_exact"))
        if proof.get("desc_act"):
            g["g_idx_runtime_relationship"] = bool(proof.get("g_idx_relationship", {}).get("ok"))
    g["layer_parity_all"] = bool(proof.get("layer_parity")) and all(r["pass"] for r in proof["layer_parity"])
    g["smoke_prompt_tokens_unchanged"] = bool(proof.get("smoke", {}).get("prompt_tokens_unchanged"))
    g["smoke_cross_run_exact_repeat"] = bool(proof.get("smoke", {}).get("repeat_exact"))
    g["activations_fp16_finite"] = bool(proof.get("activations", {}).get("all_fp16_finite"))
    g["kv_written_fp16_finite_with_coverage"] = bool(proof.get("kv", {}).get("all_written_fp16_finite") and proof.get("kv", {}).get("coverage_ok"))
    g["smoke_kernel_evidence"] = bool(proof.get("smoke", {}).get("kernel_evidence_ok"))
    g["observers_removed"] = bool(proof.get("observers_removed"))
    g["loaded_dense_cast_mapping"] = bool(proof.get("loaded_dense", {}).get("all_equal"))
    if proof.get("arm") == "original":
        g["cast_audit_valid"] = bool(proof.get("cast_audit_binding", {}).get("profile_valid"))
    return g


def verify_proofs(files: dict, expect_sha: dict, companion_sha: str) -> dict:
    """Ladder gate: all four arms completed + passed, same companion, same common profile hash, same effective generation fields. A later quality CLI must refuse without this."""
    errs, proofs = [], {}
    for arm in ARMS:
        if arm not in files or arm not in expect_sha:
            errs.append(f"{arm}: proof file / expected sha missing")
            continue
        try:
            require_hash(files[arm], expect_sha[arm])
        except AssertionError as exc:
            errs.append(f"{arm}: {exc}")
            continue
        p = read_json(files[arm])
        proofs[arm] = p
        if (p.get("run_id"), p.get("kind"), p.get("arm")) != (RUN_ID, "engine_proof", arm):
            errs.append(f"{arm}: wrong proof identity")
        if p.get("completed") is not True or p.get("proof_passed") is not True or not all(proof_gates(p).values()):
            errs.append(f"{arm}: proof incomplete or a gate failed (technical block, not accuracy evidence)")
        if p.get("companion_sha256") != companion_sha:
            errs.append(f"{arm}: proof is from a different companion source")
    profiles = {p.get("common_profile_sha256") for p in proofs.values()}
    if len(proofs) == len(ARMS) and (len(profiles) != 1 or None in profiles):
        errs.append("arms do not share one frozen common effective profile hash")
    return {"run_id": RUN_ID, "kind": "ladder_gate", "quality_allowed": not errs, "errors": errs, "companion_sha256": companion_sha,
            "proof_sha256": {a: expect_sha.get(a) for a in ARMS}, "common_profile_sha256": next(iter(profiles)) if len(profiles) == 1 else None, "license_note": LICENSE_NOTE,
            "created_unix": time.time()}


def require_ladder_gate(path, expect_sha: str) -> dict:
    """For the later quality CLI: refuses absent / altered / failed gate."""
    require_hash(path, expect_sha)
    g = read_json(path)
    if g.get("kind") != "ladder_gate" or g.get("quality_allowed") is not True or g.get("errors"):
        raise AssertionError("ladder gate failed: no quality run")
    return g


# =========================================================================== PHASES (CPU)
def parse_kv(items, what: str) -> dict:
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or k in out:
            raise SystemExit(f"{what}: expected unique ARM=VALUE, got {it!r}")
        out[k] = v
    return out


def do_audit(a) -> int:
    need_torch()
    manifests, dirs = parse_kv(a.manifest, "--manifest"), parse_kv(a.model_dir, "--model-dir")
    report = {"run_id": RUN_ID, "kind": "artifact_audit", "companion_sha256": sha_file(__file__), "license_note": LICENSE_NOTE, "arms": {}, "created_unix": time.time()}
    for arm in a.arm:
        v = verify_artifact(arm, manifests[arm], dirs[arm])
        inv = tensor_inventory(dirs[arm], v["file_sha256"])
        facts = read_config_facts(dirs[arm])
        params = gptq_params(facts)
        entry = {"verification": v, "config_facts": facts, "gptq_params": params, "tensors": None}
        if arm == "original":
            entry["inventory_summary"] = summarize_inventory(inv)
            entry["gate_notes"] = [] if params is None else ["unexpected quantization params in the original"]
        else:
            bits = ARM_BITS[arm]
            if params is None or params.get("bits") != bits:
                entry["gate_notes"] = [f"declared bits {None if params is None else params.get('bits')!r} != expected {bits}"]
            else:
                entry["gate_notes"] = []
            gs = params["group_size"] if params and isinstance(params.get("group_size"), int) else None
            entry["inventory_summary"] = summarize_inventory(inv, bits, gs)
            entry["zero_offset"] = zero_offset(params) if params else None
            g_stats = {"sequential": 0, "permuted_balanced": 0, "other": 0}
            if gs:
                prefixes = sorted({split_module(n)[0] for n in inv if n.endswith(".g_idx")})
                for pre in prefixes:
                    g = read_tensors(dirs[arm], inv, [f"{pre}.g_idx"])[f"{pre}.g_idx"]
                    an = g_idx_analysis(g, gs)
                    g_stats["sequential" if an["sequential"] else ("permuted_balanced" if an["permuted_balanced"] else "other")] += 1
            entry["g_idx_modules"] = g_stats
            entry["desc_act_declared_vs_actual"] = {"declared": params.get("desc_act") if params else None, "any_permuted_g_idx": g_stats["permuted_balanced"] > 0}
            if arm == "int3":
                entry["community_requirements_failures"] = community_requirements(params)
                entry["gate_notes"] += entry["community_requirements_failures"]
        entry["tensor_inventory_sha256"] = sha_json(inv)
        report["arms"][arm] = entry
        emit("audited", arm=arm, notes=entry["gate_notes"])
    if len(report["arms"]) >= 2 and "original" in report["arms"]:
        base = report["arms"]["original"]["inventory_summary"]["total_tensor_bytes"]
        for arm, e in report["arms"].items():
            e["total_tensor_bytes_vs_original"] = e["inventory_summary"]["total_tensor_bytes"] / base
            e["total_file_bytes"] = sum(e["verification"]["file_bytes"].values())
    sha = write_json(a.out, report)
    emit("audit_written", sha256=sha)
    return 0 if all(not e["gate_notes"] for e in report["arms"].values()) else 2


def do_cast_audit(a) -> int:
    need_torch()
    v = verify_artifact("original", a.manifest, a.model_dir)
    inv = tensor_inventory(a.model_dir, v["file_sha256"])
    res = run_cast_audit(a.model_dir, inv)
    rec = {"run_id": RUN_ID, "kind": "cast_audit", "companion_sha256": sha_file(__file__), "verification": v, "cast": "BF16 -> FP16 native round-to-nearest, no saturating clamp",
           "summary": res["summary"], "non_bf16_tensors": res["non_bf16_tensors"], "per_tensor": res["per_tensor"], "license_note": LICENSE_NOTE, "created_unix": time.time()}
    sha = write_json(a.out, rec)
    emit("cast_audit_written", sha256=sha, profile_valid=res["summary"]["profile_valid"])
    return 0 if res["summary"]["profile_valid"] else 2


def do_token_plan(a) -> int:
    from transformers import AutoTokenizer
    ev = frozen_evaluate()
    rows = read_dev_rows(a.dev_jsonl, a.expect_dev_sha256)
    v = verify_artifact("original", a.manifest, a.original_dir, subset_only_nonweights=True)
    tok = AutoTokenizer.from_pretrained(a.original_dir, local_files_only=True, trust_remote_code=False)
    built = build_token_plan(rows, tok, ev)
    parity = []
    for k, d in parse_kv(a.compare_tokenizer, "--compare-tokenizer").items():
        t2 = AutoTokenizer.from_pretrained(d, local_files_only=True, trust_remote_code=False)
        parity.append(tokenizer_parity(built["plan"]["requests"], t2, k))
    plan = {"run_id": RUN_ID, "kind": "common_token_plan", "companion_sha256": sha_file(__file__), "evaluate_py_sha256": EVALUATE_SHA, "dev_sha256": a.expect_dev_sha256,
            "original_tokenizer_files": v["file_sha256"], "execution_tokenizer": "ORIGINAL for all four arms", **built["plan"], "tokenizer_parity": parity,
            "parity_all_identical": all(p["identical"] for p in parity), "gold_in_plan": False, "license_note": LICENSE_NOTE, "created_unix": time.time()}
    sha = write_json(a.out, plan)
    gold_sha = write_json(a.gold_out, {"run_id": RUN_ID, "kind": "gold_joins", "plan_ids_order_sha256": plan["ids_order_sha256"], "rows": built["gold"], "never_sent_to_inference": True})
    emit("token_plan_written", plan_sha256=sha, gold_sha256=gold_sha, n=plan["n"], token_stream_sha256=plan["token_stream_sha256"], ids_order_sha256=plan["ids_order_sha256"],
         not_fitting_context=plan["n_not_fitting_context"], parity_all_identical=plan["parity_all_identical"])
    return 0 if plan["n"] == 300 and plan["n_not_fitting_context"] == 0 and plan["parity_all_identical"] else 2


def do_decode_layer(a) -> int:
    need_torch()
    torch.set_num_threads(4)
    v = verify_artifact(a.arm, a.manifest, a.model_dir)
    inv = tensor_inventory(a.model_dir, v["file_sha256"])
    facts = read_config_facts(a.model_dir)
    params = gptq_params(facts)
    bits, gs = ARM_BITS[a.arm], params["group_size"]
    prefix = f"model.layers.{PARITY_LAYER}.mlp.down_proj"
    _, d = decode_layer(a.model_dir, inv, prefix, bits, gs, zero_offset(params))
    ok = bool(d["qweight_repack_exact"] and d["qzeros_repack_exact"] and d["scales_finite"] and d["dense_fp32_finite"] and params.get("bits") == bits)
    sha = write_json(a.out, {"run_id": RUN_ID, "kind": "canonical_decode", "arm": a.arm, "companion_sha256": sha_file(__file__), "verification": v, "gptq_params": params, "decode": d, "ok": ok})
    emit("decode_written", sha256=sha, ok=ok)
    return 0 if ok else 2


def do_verify_proofs(a) -> int:
    files, shas = parse_kv(a.proof, "--proof"), parse_kv(a.expect_proof_sha256, "--expect-proof-sha256")
    gate = verify_proofs(files, shas, sha_file(__file__))
    sha = write_json(a.out, gate)
    emit("ladder_gate_written", sha256=sha, quality_allowed=gate["quality_allowed"], errors=gate["errors"])
    return 0 if gate["quality_allowed"] else 2


# =========================================================================== PHASE (GPU): one fresh process per arm
def _sync_cuda():
    torch.cuda.synchronize()


def profiler_factory():
    from torch.profiler import ProfilerActivity, profile
    return lambda: profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])


def engine_kwargs(arm: str, model_dir, original_dir) -> dict:
    kw = dict(COMMON_ENGINE_PROFILE)
    kw.update(model=str(model_dir), tokenizer=str(original_dir), generation_config=str(original_dir), quantization=None if arm == "original" else "gptq", disable_log_stats=False)
    return kw


def run_engine_proof(a) -> int:
    """One arm, one fresh process. Order: pins -> files -> engine init -> access/profile/quant checks -> fixed-layer parity+CUDA events -> observers around the 16-request synthetic batch
    (activations, actual written KV, per-step kernel phases) -> observers removed and proven absent -> identical repeat batch -> dense cast mapping -> files/pins re-checked. Fail closed."""
    os.environ["VLLM_USE_V1"] = "0"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    need_torch()
    arm = a.arm
    out_path = Path(a.out)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; proofs are never overwritten")
    proof = {"run_id": RUN_ID, "kind": "engine_proof", "arm": arm, "completed": False, "proof_passed": False, "companion_sha256": sha_file(__file__), "license_note": LICENSE_NOTE,
             "created_unix": time.time(), "env": {"VLLM_USE_V1": os.environ["VLLM_USE_V1"]}, "scope": "synthetic engineering proof; no question data, no answer-accuracy claim"}
    handles = {}
    try:
        proof["source_pins"] = verify_source_pins()
        import importlib.metadata as md
        gpu = torch.cuda.get_device_name(0)
        proof["gpu"] = {"name": gpu, "capability": list(torch.cuda.get_device_capability(0))}
        ver = {"vllm": md.version("vllm"), "torch": torch.__version__, "transformers": md.version("transformers"), "cuda": torch.version.cuda, "gpu_is_a100": "A100" in gpu}
        ver["ok"] = bool(ver["vllm"] == VLLM_VERSION and ver["torch"].startswith("2.6") and str(ver["cuda"]).startswith("12.4") and ver["transformers"] == TRANSFORMERS_VERSION
                         and ver["gpu_is_a100"])
        proof["versions"] = ver
        if not (proof["source_pins"]["ok"] and ver["ok"]):
            raise AssertionError("installed source/binary pins, versions or GPU differ: stop before loading a model")

        original = verify_artifact("original", a.original_manifest, a.original_dir, subset_only_nonweights=(arm != "original"))
        arm_receipt = original if arm == "original" else verify_artifact(arm, a.manifest, a.model_dir)
        proof["artifact_receipt"] = {"original_nonweight_or_full": original["file_sha256"], "arm": arm_receipt["file_sha256"]}
        model_dir = a.original_dir if arm == "original" else a.model_dir
        files_map = arm_receipt["file_sha256"]
        inv = tensor_inventory(model_dir, files_map)
        facts = read_config_facts(model_dir)
        cfg = facts["config"]
        params = gptq_params(facts)
        bits = ARM_BITS.get(arm)
        if arm != "original" and (params is None or params.get("bits") != bits):
            raise AssertionError("declared GPTQ bits differ from the arm")
        proof["config_facts"], proof["gptq_params"] = facts, params
        proof["desc_act"] = bool(params and params.get("desc_act"))

        cast_binding = None
        if a.cast_audit:
            require_hash(a.cast_audit, a.expect_cast_audit_sha256)
            ca = read_json(a.cast_audit)
            cast_binding = {"cast_audit_sha256": a.expect_cast_audit_sha256, "profile_valid": bool(ca["summary"]["profile_valid"])}
            proof["cast_audit_binding"] = cast_binding
        elif arm == "original":
            raise AssertionError("original arm requires --cast-audit/--expect-cast-audit-sha256 (the FP16 profile must be valid first)")

        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.original_dir, local_files_only=True, trust_remote_code=False)
        rendered = tok.apply_chat_template([{"role": "user", "content": SMOKE_TEXT}], tokenize=False, add_generation_prompt=True)
        smoke_ids = list(tok.encode(rendered, add_special_tokens=False))
        proof["smoke_prompt"] = {"text": SMOKE_TEXT, "rendered_sha256": sha_bytes(rendered.encode()), "token_ids": smoke_ids}

        # canonical decode for the fixed layer (CPU, before the engine so the GPU process holds nothing extra)
        prefix = f"model.layers.{PARITY_LAYER}.mlp.down_proj"
        if arm == "original":
            wsrc = read_tensors(model_dir, inv, [f"{prefix}.weight"])[f"{prefix}.weight"]
            ref_w = wsrc.to(torch.float16).float().t().contiguous()                 # dense FP16 reference: the CAST values, distinct from BF16
            canonical = None
        else:
            ref_w, canonical = decode_layer(model_dir, inv, prefix, bits, params["group_size"], zero_offset(params))
            proof["canonical_decode"] = canonical
            canon_g = read_tensors(model_dir, inv, [f"{prefix}.g_idx"])[f"{prefix}.g_idx"] if f"{prefix}.g_idx" in inv else None
            canon_q = read_tensors(model_dir, inv, [f"{prefix}.qweight", f"{prefix}.qzeros", f"{prefix}.scales"])

        from vllm import LLM, SamplingParams
        import vllm
        proof["loaded_binary"] = {"vllm_file": vllm.__file__, "_C_file": getattr(__import__("vllm._C", fromlist=["_C"]), "__file__", None)}
        kw = engine_kwargs(arm, model_dir, a.original_dir)
        proof["engine_kwargs"] = {k: v for k, v in kw.items()}
        t0 = time.monotonic()
        llm = LLM(**kw)
        proof["load_seconds"] = time.monotonic() - t0
        rt = locate_runtime(llm)
        proof["runtime"] = {k: rt[k] for k in ("classes", "problems", "ok", "n_virtual_engines")}
        if not rt["ok"]:
            raise AssertionError("runtime access path differs from the reviewed UniProc/Worker/ModelRunner route")
        engine = llm.llm_engine
        resolved = resolve_profile(engine)
        proof["resolved_profile"] = resolved
        exp = dict(COMMON_ENGINE_PROFILE)
        proof["profile_errors"] = check_profile(resolved, exp)
        if resolved.get("generation_config_fields") in (ABSENT, None):
            proof["profile_errors"].append("effective generation_config fields are not observable on this engine object: original EOS/default carry-over is UNPROVEN (API ambiguity, stop)")
        if arm != "original" and resolved.get("quantization") != "gptq":
            proof["profile_errors"].append(f"quantization resolved to {resolved.get('quantization')!r}, not explicit gptq")
        if arm == "original" and resolved.get("quantization") not in (None, ABSENT):
            proof["profile_errors"].append(f"original resolved quantization {resolved.get('quantization')!r}")
        model, runner = rt["objects"]["model"], rt["objects"]["model_runner"]
        proof["common_profile_sha256"] = common_profile_sha(resolved, {"vllm_use_v1": "0", "attn_backend": str(getattr(getattr(runner, "attn_backend", None), "get_name", lambda: ABSENT)())})
        try:
            assert_no_hooks(model)
            proof["no_initial_hooks"] = True
        except AssertionError:
            proof["no_initial_hooks"] = False
        named = dict(model.named_parameters())
        proof["parameter_inventory"] = parameter_inventory(named)
        num_layers = cfg["num_hidden_layers"]
        if arm != "original":
            proof["quantized_modules"] = quantized_module_report(model, num_layers, bits, params["group_size"], bool(params["desc_act"]))
            mod = model.get_submodule(prefix)
            proof["g_idx_relationship"] = (check_runtime_g_idx(canon_g, mod.g_idx) if proof["desc_act"] and canon_g is not None
                                           else {"ok": bool(mod.g_idx.numel() == 0), "note": "desc_act false: runtime g_idx expected empty"})
            proof["runtime_vs_canonical"] = {"scales_bitwise_equal": bool(torch.equal(mod.scales.detach().cpu(), canon_q[f"{prefix}.scales"])),
                                             "qzeros_bitwise_equal": bool(torch.equal(mod.qzeros.detach().cpu(), canon_q[f"{prefix}.qzeros"])),
                                             "qweight_bitwise_equal": bool(torch.equal(mod.qweight.detach().cpu(), canon_q[f"{prefix}.qweight"])),
                                             "note": "runtime qweight/g_idx are post-gptq_shuffle; equality is NOT expected and not a gate"}
        # fixed-layer parity with actual CUDA events
        mod = model.get_submodule(prefix)
        k_in = ref_w.shape[0]
        x_all = parity_inputs(k_in).to("cuda:0")
        with torch.inference_mode():
            proof["layer_parity"] = run_layer_parity(lambda x: mod.quant_method.apply(mod, x, None), x_all, ref_w, PARITY_MS, _sync_cuda, profiler_factory(), bits, arm != "original")
        proof["layer_parity_inputs"] = {"seed": SEED, "dtype": "float16", "shape": [max(PARITY_MS), k_in], "note": "randn(seed295) rows; M=1/16 are prefixes of the M=64 draw (input scale not specified by protocol)"}

        # synthetic full-model batch with observers
        sp = SamplingParams(temperature=0, max_tokens=SMOKE_NEW_TOKENS, seed=SEED)
        prompts = [{"prompt_token_ids": smoke_ids} for _ in range(SMOKE_N)]

        def gen():
            outs = llm.generate(prompts, sp, use_tqdm=False)
            return [{"prompt_token_ids": list(o.prompt_token_ids), "token_ids": list(o.outputs[0].token_ids), "finish_reason": o.outputs[0].finish_reason,
                     "stop_reason": o.outputs[0].stop_reason} for o in outs]

        act = ActivationObserver(model, projection_names(num_layers))
        kvo = KVObserver(runner, num_layers, cfg["num_key_value_heads"], fused_dims(cfg)["head_dim"], _sync_cuda, profiler_factory())
        handles.update(act=act, kv=kvo)
        act.install()
        kvo.install()
        try:
            first = gen()
        finally:
            act.remove()
            kvo.remove()
        proof["activations"] = act.summary()
        proof["kv"] = kvo.summary()
        try:
            assert_no_hooks(model)
            proof["observers_removed"] = bool(kvo.removed() and not act.handles)
        except AssertionError:
            proof["observers_removed"] = False
        phase_names = {"prefill": set(), "decode": set()}
        for s in kvo.step_kernels:
            phase_names[s["phase"]].update(s["names"])
        labels = {ph: classify_kernels(sorted(n), bits) for ph, n in phase_names.items()}
        proof["smoke_kernels_by_phase"] = labels
        second = gen()                                                            # SAME complete batch again, no observers
        proof["smoke"] = {"n_requests": SMOKE_N, "max_new_tokens": SMOKE_NEW_TOKENS, "first_token_ids_sha256": sha_json([o["token_ids"] for o in first]),
                          "second_token_ids_sha256": sha_json([o["token_ids"] for o in second]), "repeat_exact": first == second,
                          "within_batch_identical_first": all(o == first[0] for o in first), "sample_output_token_ids": first[0]["token_ids"], "finish_reasons": sorted({o["finish_reason"] for o in first}),
                          "prompt_tokens_unchanged": all(o["prompt_token_ids"] == smoke_ids for o in first + second),
                          "kernel_evidence_ok": (bool(labels["decode"]["packed_decode"]) and bool(labels["prefill"]["packed_decode"] or (labels["prefill"]["reconstruct"] and labels["prefill"]["dense_gemm"]))
                                                 if arm != "original" else bool(labels["decode"]["dense_gemm"] and not labels["decode"]["packed_decode"] and not labels["prefill"]["packed_decode"])),
                          "no_accuracy_claim": True}
        # loaded dense cast mapping (CPU compare; the original's cast values, or each quantized arm's own FP exceptions)
        from safetensors import safe_open
        sf = {}

        def read_source(name):
            f = inv[name]["file"]
            if f not in sf:
                sf[f] = safe_open(str(Path(model_dir) / f), framework="pt", device="cpu")
            return sf[f].get_tensor(name)
        audit_hashes = None
        if a.cast_audit and arm == "original":
            audit_hashes = {n: t["cast_fp16_sha256"] for n, t in ca["per_tensor"].items()}
        tied = bool(cfg["tie_word_embeddings"])
        proof["loaded_dense"] = check_loaded_dense(named, read_source, inv, cfg, tied, expected_cast_sha=audit_hashes)
        proof["loaded_dense"]["tied_alias"] = {"tie_word_embeddings": tied, "lm_head_is_embed_tokens": bool(getattr(model, "lm_head", None) is model.model.embed_tokens)}
        if tied and not proof["loaded_dense"]["tied_alias"]["lm_head_is_embed_tokens"]:
            proof["loaded_dense"]["all_equal"] = False
        sf.clear()
        # files / pins unchanged
        after = verify_artifact(arm, a.manifest, a.model_dir) if arm != "original" else verify_artifact("original", a.original_manifest, a.original_dir)
        proof["artifact_before_after_equal"] = bool(after["file_sha256"] == arm_receipt["file_sha256"])
        proof["source_pins_after"] = verify_source_pins()
        proof["source_pins"]["ok"] = bool(proof["source_pins"]["ok"] and proof["source_pins_after"]["ok"])
        proof["gates"] = proof_gates(proof)
        proof["proof_passed"] = bool(all(proof["gates"].values()))
        proof["completed"] = True
    except BaseException as exc:
        proof["error"] = repr(exc)
        raise
    finally:
        for h in handles.values():
            try:
                (h.remove())
            except Exception:                                                     # noqa: BLE001
                pass
        proof["finished_unix"] = time.time()
        try:
            clean = _jsonable(proof)
            write_json(out_path, clean)
        except Exception as exc:                                                  # noqa: BLE001
            print(json.dumps({"event": "proof_write_failed", "error": repr(exc)}))
    emit("engine_proof_done", arm=arm, proof_passed=proof["proof_passed"], gates=proof.get("gates"))
    return 0 if proof["proof_passed"] else 2


def _jsonable(obj):
    """Strict-JSON copy: sets->sorted lists, non-finite floats->None, objects->repr, tensors dropped (they never belong in the proof)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if not (torch is not None and isinstance(v, torch.Tensor))}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_jsonable(v) for v in obj)
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return repr(obj)


# =========================================================================== CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="precision-ladder-001: CPU preparation + bounded synthetic engineering proof (no quality run, no CONF)")
    sub = ap.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("audit-artifacts")
    p.add_argument("--arm", action="append", required=True, choices=ARMS)
    p.add_argument("--manifest", action="append", required=True, help="ARM=PATH (pinned manifest sha)")
    p.add_argument("--model-dir", action="append", required=True, help="ARM=DIR")
    p.add_argument("--out", required=True)
    p = sub.add_parser("cast-audit")
    p.add_argument("--manifest", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("token-plan")
    p.add_argument("--dev-jsonl", required=True)
    p.add_argument("--expect-dev-sha256", required=True)
    p.add_argument("--original-dir", required=True)
    p.add_argument("--manifest", required=True, help="original manifest (pinned)")
    p.add_argument("--compare-tokenizer", action="append", help="ARM=DIR of another arm's tokenizer (encode-equality of the common rendered strings)")
    p.add_argument("--out", required=True)
    p.add_argument("--gold-out", required=True)
    p = sub.add_parser("decode-layer")
    p.add_argument("--arm", required=True, choices=sorted(ARM_BITS))
    p.add_argument("--manifest", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("engine-proof")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--model-dir", help="arm model dir (not needed for original)")
    p.add_argument("--manifest", help="arm manifest (pinned)")
    p.add_argument("--original-dir", required=True, help="ORIGINAL dir: tokenizer + generation_config for ALL arms")
    p.add_argument("--original-manifest", required=True)
    p.add_argument("--cast-audit")
    p.add_argument("--expect-cast-audit-sha256")
    p.add_argument("--out", required=True)
    p = sub.add_parser("verify-proofs")
    p.add_argument("--proof", action="append", required=True, help="ARM=FILE (all four)")
    p.add_argument("--expect-proof-sha256", action="append", required=True, help="ARM=SHA")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.phase == "engine-proof" and a.arm != "original" and not (a.model_dir and a.manifest):
        ap.error("--model-dir and --manifest are required for packed arms")
    return {"audit-artifacts": do_audit, "cast-audit": do_cast_audit, "token-plan": do_token_plan, "decode-layer": do_decode_layer, "engine-proof": run_engine_proof,
            "verify-proofs": do_verify_proofs}[a.phase](a)


if __name__ == "__main__":
    raise SystemExit(main())
