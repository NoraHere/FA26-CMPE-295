"""Phased invented-only local Marlin SM120 readiness harness.

Module import is pure stdlib/NumPy. Torch/GPTQModel/Transformers are imported
only inside guarded build/worker/cache phases.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import fixtures

PLAN_SCHEMA = "j3-local-native-plan-v1"
SOURCE_SCHEMA = "j3-local-native-source-v1"
BUILD_SCHEMA = "j3-local-native-build-v1"
WORKER_SCHEMA = "j3-local-native-worker-v1"
CACHE_SCHEMA = "j3-local-native-cache-v1"
RESULT_SCHEMA = "j3-local-native-result-v1"
VENV = "$HOME/.venvs/direct-int4-j3-local-readiness001"
ROOT = "$HOME/direct-int4-judge-001/local-readiness001"
SHAPES = [(2048, 2048), (2048, 256), (2048, 11008), (11008, 2048)]
TOL = 0.02
EXPECTED_GPUS = {"name": "NVIDIA GeForce RTX 5070", "capability": [12, 0]}


def _canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_once(path, data):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        raise


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _guard(plan_path, plan_sha, source_path, source_sha, require_gpu=True):
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_CLUSTER_NAME"):
        raise ValueError("local-only phase refuses a Slurm/HPC context")
    plan_file, source_file = Path(plan_path), Path(source_path)
    if plan_file.is_symlink() or not plan_file.is_file() or source_file.is_symlink() or not source_file.is_file():
        raise ValueError("plan/source manifest must be regular non-symlink files")
    if _sha_file(plan_file) != plan_sha or _sha_file(source_file) != source_sha:
        raise ValueError("sealed plan/source SHA differs")
    plan = _json(plan_file)
    source = _json(source_file)
    if plan.get("schema") != PLAN_SCHEMA or source.get("schema") != SOURCE_SCHEMA:
        raise ValueError("plan/source schema differs")
    if plan.get("venv") != VENV or not Path(plan.get("root", "")).resolve().is_relative_to(Path(ROOT).resolve()):
        raise ValueError("foreign venv/root")
    if Path(VENV).is_symlink() or not Path(VENV).is_dir():
        raise ValueError("target venv missing/symlink")
    if Path(sys.prefix).resolve() != Path(VENV).resolve():
        raise ValueError("phase is not running inside the target venv")
    if plan.get("shapes") != [list(x) for x in SHAPES] or plan.get("tolerance") != TOL:
        raise ValueError("frozen shape/tolerance differs")
    if source.get("source_root") is None or not Path(source["source_root"]).is_dir():
        raise ValueError("source root missing")
    if source.get("versions", {}).get("gptqmodel") != "7.8.0":
        raise ValueError("GPTQModel source pin differs")
    if source.get("versions", {}).get("torch") != "2.14.1+cu130":
        raise ValueError("Torch pin differs")
    gpu = source.get("gpu")
    if (not isinstance(gpu, dict) or gpu.get("name") != EXPECTED_GPUS["name"]
            or gpu.get("capability") != EXPECTED_GPUS["capability"]):
        raise ValueError("expected local GPU profile differs")
    if require_gpu:
        import torch
        if torch.cuda.device_count() != 1:
            raise ValueError("exactly one local CUDA device is required")
        name = torch.cuda.get_device_name(0)
        cap = list(torch.cuda.get_device_capability(0))
        if name != EXPECTED_GPUS["name"] or cap != EXPECTED_GPUS["capability"]:
            raise ValueError(f"unexpected GPU {name} {cap}")
        if torch.cuda.get_device_properties(0).total_memory <= 0:
            raise ValueError("GPU memory query failed")
    return plan, source


def _source_check(source, require_binary=True):
    pins = source.get("source_pins")
    root = Path(source["source_root"]).resolve()
    if root.is_symlink():
        raise ValueError("source root is a symlink")
    if not isinstance(pins, dict) or not pins:
        raise ValueError("source pins missing")
    for rel, want in pins.items():
        if not isinstance(rel, str) or rel.startswith(("/", "\\")) or ".." in Path(rel).parts:
            raise ValueError(f"source pin escapes: {rel}")
        path = (root / rel)
        current = root
        for part in Path(rel).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"source pin symlink component: {rel}")
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"source pin path/symlink differs: {rel}")
        if _sha_file(path) != want:
            raise ValueError(f"source pin differs: {rel}")
    if require_binary:
        binary = source.get("build", {}).get("binary_path")
        if not binary or not Path(binary).is_file() or _sha_file(binary) != source["build"]["binary_sha256"]:
            raise ValueError("native binary missing/hash differs")


def produce(out, plan, plan_sha, source, source_sha):
    plan_obj, source_obj = _guard(plan, plan_sha, source, source_sha, require_gpu=False)
    manifest = fixtures.produce(out, source_sha, plan_sha)
    return {"status": "FIXTURES_FROZEN", "manifest_sha256": _sha_file(Path(out) / "manifest.json"),
            "families": len(manifest["families"])}


def build(out, plan, plan_sha, source, source_sha):
    plan_obj, source_obj = _guard(plan, plan_sha, source, source_sha, require_gpu=True)
    build_root = Path(plan_obj["root"]) / "native-build"
    if build_root.exists() or build_root.is_symlink():
        raise FileExistsError("isolated native build root already exists")
    source_root = Path(source_obj["source_root"]).resolve()
    venv_root = Path(VENV).resolve()
    if build_root.resolve().is_relative_to(source_root) or build_root.resolve().is_relative_to(venv_root):
        raise ValueError("build root targets immutable source/venv")
    build_root.mkdir(parents=True)
    tool = source_obj.get("toolchain", {})
    tool_hashes = tool.get("sha256") or source_obj.get("toolchain_sha256") or {}
    for key in ("cuda_home", "cxx", "nvcc", "ninja"):
        value = tool.get(key)
        if not value or not Path(value).exists():
            raise ValueError(f"toolchain path missing: {key}")
    for key in ("cxx", "nvcc", "ninja"):
        if tool_hashes.get(key) != _sha_file(tool[key]):
            raise ValueError(f"toolchain file hash differs: {key}")
    env = {
        "CUDA_HOME": str(Path(tool["cuda_home"]).resolve()),
        "CUDA_PATH": str(Path(tool["cuda_home"]).resolve()),
        "TORCH_EXTENSIONS_DIR": str(build_root.resolve()),
        "GPTQMODEL_TORCH_EXTENSIONS_DIR": str(build_root.resolve()),
        "GPTQMODEL_MARLIN_BF16_BUILD_ROOT": str(build_root.resolve()),
        "TORCH_CUDA_ARCH_LIST": "12.0",
        "CXX": str(Path(tool["cxx"]).resolve()),
        "CC": str(Path(tool["cxx"]).resolve()),
        "NVCC": str(Path(tool["nvcc"]).resolve()),
        "PATH": f"{Path(tool['ninja']).parent}:{Path(tool['nvcc']).parent}:{os.environ.get('PATH','')}",
        "GPTQMODEL_MARLIN_USE_FP32": "1",
        "GPTQMODEL_MARLIN_FORCE_REBUILD": "0",
    }
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        import torch
        import gptqmodel
        from gptqmodel.utils.marlin import (prewarm_marlin_extension, marlin_runtime_available,
                                            _MARLIN_BF16_TORCH_OPS_EXTENSION)
        _source_check(source_obj, require_binary=False)
        imported = Path(gptqmodel.__file__).resolve()
        if imported.is_symlink() or not imported.is_relative_to(source_root):
            raise ValueError("imported GPTQModel is not under sealed source root")
        if gptqmodel.__version__ != "7.8.0" or torch.__version__ != "2.14.1+cu130":
            raise ValueError("runtime package versions differ")
        before = set(torch.ops.loaded_libraries)
        ok = prewarm_marlin_extension(torch.bfloat16)
        if not ok or not marlin_runtime_available(torch.bfloat16):
            raise RuntimeError("Marlin BF16 runtime unavailable")
        after = set(torch.ops.loaded_libraries)
        delta = sorted(str(Path(p).resolve()) for p in after - before)
        candidates = [Path(p) for p in delta
                      if Path(p).resolve().is_relative_to(build_root.resolve())
                      and "marlin_bf16" in Path(p).name]
        if not candidates:
            loaded = getattr(_MARLIN_BF16_TORCH_OPS_EXTENSION, "_loaded_prebuilt_library", None)
            if loaded and Path(loaded).resolve().is_relative_to(build_root.resolve()):
                candidates = [Path(loaded).resolve()]
        if len(candidates) != 1:
            raise RuntimeError(f"could not identify one loaded BF16 Marlin binary: {delta}")
        binary = candidates[0]
        if "gptqmodel_marlin_bf16" not in binary.name or not binary.is_file():
            raise RuntimeError("loaded binary is not the expected BF16 Marlin library")
        _source_check(source_obj, require_binary=False)
        ninjas = sorted(build_root.rglob("build.ninja"))
        if not ninjas:
            raise RuntimeError("actual build.ninja missing")
        actual_gpu = {"name": torch.cuda.get_device_name(0),
                      "capability": list(torch.cuda.get_device_capability(0)),
                      "memory": int(torch.cuda.get_device_properties(0).total_memory),
                      "torch_cuda": torch.version.cuda}
        receipt = {"schema": BUILD_SCHEMA, "status": "BUILD_LOADED_NO_GEMM",
                   "plan_sha256": plan_sha, "source_sha256": source_sha,
                   "binary_path": str(binary), "binary_sha256": _sha_file(binary),
                   "build_root": str(build_root.resolve()),
                   "loaded_libraries_delta": delta,
                   "build_ninja_sha256": _sha_file(ninjas[0]),
                   "declared_toolchain": tool,
                   "toolchain_sha256": {k: _sha_file(tool[k]) for k in ("cxx", "nvcc", "ninja")},
                   "environment": env, "declared_gpu": source_obj["gpu"],
                   "observed_gpu": actual_gpu,
                   "native_gemm_forwards": 0, "torch": torch.__version__,
                   "gptqmodel": gptqmodel.__version__,
                   "fp32_reduce": True, "atomics": False, "ready_for_real_fit": False}
        out = Path(out)
        if out.resolve().is_relative_to(source_root) or out.resolve().is_relative_to(venv_root):
            raise ValueError("build receipt targets immutable source/venv")
        if out.exists():
            raise FileExistsError("build receipt exists")
        _write_once(out, _canonical(receipt))
        return receipt
    except BaseException as exc:
        _write_once(build_root / "failure.json", _canonical({
            "schema": "j3-local-native-build-failure-v1",
            "error_type": type(exc).__name__, "error": str(exc),
            "build_root": str(build_root), "environment": env}))
        raise
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _bf16_tensor(bits, device):
    import torch
    bits = np.asarray(bits, dtype=np.uint16)
    return torch.frombuffer(bits.tobytes(), dtype=torch.bfloat16).reshape(tuple(bits.shape)).clone().to(device)


def _output_bits(t):
    import torch
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def worker(out_root, plan, plan_sha, source, source_sha, fixtures_root, worker_id):
    plan_obj, source_obj = _guard(plan, plan_sha, source, source_sha, require_gpu=True)
    _source_check(source_obj)
    import torch
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.models._const import DEVICE
    from gptqmodel.utils.marlin import (marlin_pad_dim, marlin_pad_scales,
                                        marlin_permute_bias, marlin_permute_scales)
    out_root = Path(out_root)
    if out_root.exists():
        raise FileExistsError("worker output exists")
    out_root.mkdir(parents=True)
    manifest = _json(Path(fixtures_root) / "manifest.json")
    if manifest.get("plan_sha256") != plan_sha or manifest.get("source_manifest_sha256") != source_sha:
        raise ValueError("fixture binding differs")
    device = torch.device("cuda:0")
    result = {"schema": WORKER_SCHEMA, "worker_id": worker_id,
              "plan_sha256": plan_sha, "source_sha256": source_sha,
              "binary_sha256": _sha_file(source_obj["build"]["binary_path"]),
              "cases": [], "native_gemm_forwards": 0, "ready_for_real_fit": False}
    input_hashes_before = {p: _sha_file(p) for p in Path(fixtures_root).rglob("*") if p.is_file()}
    for family in fixtures.FAMILIES:
        meta = manifest["families"][family]
        root = Path(fixtures_root) / family
        codes = np.load(root / "codes.npy")
        g_idx = np.load(root / "g_idx.npy")
        scales_bf16 = np.load(root / "scales_bf16_bits.npy")
        bias_bits = np.load(root / "bias_bf16_bits.npy")
        qweight = np.load(root / "qweight_packed.npy")
        qzeros = np.load(root / "qzeros_packed.npy")
        if not np.array_equal(fixtures.unpack_codes(qweight), codes):
            raise ValueError("fixture packing proof failed")
        if any(not np.all(((qzeros >> (4 * j)) & 0xF) == 8) for j in range(8)):
            raise ValueError("fixture qzeros is not canonical 8")
        for m in fixtures.M_VALUES:
            module = MarlinLinear(bits=4, group_size=128, desc_act=False, sym=True,
                                  in_features=meta["K"], out_features=meta["N"],
                                  bias=True, dtype=torch.bfloat16, device=DEVICE.CUDA)
            module.to(device)
            module.qweight.data = torch.from_numpy(qweight).to(device)
            module.qzeros.data = torch.from_numpy(qzeros).to(device)
            module.scales.data = _bf16_tensor(scales_bf16, device)
            module.g_idx.data = torch.from_numpy(g_idx).to(device)
            bias_raw = _bf16_tensor(bias_bits, device)
            scales_raw = _bf16_tensor(scales_bf16, device)
            module.bias.data = bias_raw
            module.post_init()
            padded = module._marlin_tile_padding
            padded_n, padded_k = padded if padded is not None else (meta["N"], meta["K"])
            expected_scales = marlin_permute_scales(
                marlin_pad_scales(scales_raw, meta["N"], meta["K"], padded_n, padded_k, 128),
                size_k=padded_k, size_n=padded_n, group_size=128)
            expected_bias = marlin_permute_bias(
                marlin_pad_dim(bias_raw, meta["N"], padded_n))
            scale_layout_ok = bool(torch.equal(module.scales, expected_scales))
            bias_ok = bool(torch.equal(module.bias, expected_bias))
            module.eval()
            x = _bf16_tensor(np.load(root / f"input_m{m}_bf16_bits.npy"), device)
            outputs = []
            for call in range(3):
                if call == 2:
                    start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
                    start.record()
                with torch.no_grad():
                    y = module(x)
                if call == 2:
                    end.record(); torch.cuda.synchronize()
                    elapsed = start.elapsed_time(end)
                else:
                    elapsed = None
                bits = _output_bits(y)
                rel = f"{family}_m{m}_call{call}.npy"
                np.save(out_root / rel, bits)
                outputs.append({"call": call, "file": rel, "shape": list(bits.shape),
                                "sha256": _sha_file(out_root / rel),
                                "finite": bool(np.all(np.isfinite(y.to(torch.float32).cpu().numpy()))),
                                "profiled_ms": elapsed})
                result["native_gemm_forwards"] += 1
            result["cases"].append({"family": family, "K": meta["K"], "N": meta["N"],
                                    "M": m, "calls": outputs,
                                    "p64_scale_forward_layout_checked": scale_layout_ok,
                                    "p64_inverse_verified": False,
                                    "bias_permutation_checked": bias_ok})
            del module
            torch.cuda.empty_cache()
    input_hashes_after = {p: _sha_file(p) for p in Path(fixtures_root).rglob("*") if p.is_file()}
    if input_hashes_before != input_hashes_after:
        raise ValueError("fixture/source inputs changed")
    result["fixture_hashes_unchanged"] = True
    result["binary_sha256_after"] = _sha_file(source_obj["build"]["binary_path"])
    if result["binary_sha256_after"] != result["binary_sha256"]:
        raise ValueError("native binary changed")
    _write_once(out_root / "result.json", _canonical(result))
    return {"status": "WORKER_COMPLETE", "worker_id": worker_id,
            "calls": result["native_gemm_forwards"], "result_sha256": _sha_file(out_root / "result.json")}


def cache(out, plan, plan_sha, source, source_sha):
    plan_obj, source_obj = _guard(plan, plan_sha, source, source_sha, require_gpu=True)
    import torch
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
    cfg = dict(plan_obj["tiny_config"])
    prompt = list(plan_obj["prompt"])
    config = Qwen2Config(**cfg)
    torch.manual_seed(295)
    model = Qwen2Model(config).to("cuda").to(torch.bfloat16).eval()
    ids = torch.tensor([prompt], dtype=torch.long, device="cuda")
    with torch.no_grad():
        first = model(input_ids=ids, use_cache=True)
        cache_obj = first.past_key_values
        next_id = int(plan_obj["suffixes"]["CORRECT"][0])
        second = model(input_ids=torch.tensor([[next_id]], dtype=torch.long, device="cuda"),
                       past_key_values=cache_obj, use_cache=True)
    keys = getattr(cache_obj, "key_cache", None)
    vals = getattr(cache_obj, "value_cache", None)
    if keys is None or vals is None:
        raise RuntimeError("cache API did not expose key/value caches")
    if len(keys) != 2 or len(vals) != 2:
        raise ValueError("expected two cache layers")
    checks = []
    for i, (k, v) in enumerate(zip(keys, vals)):
        if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16 or not k.is_cuda or not v.is_cuda:
            raise ValueError(f"layer {i} cache dtype/device differs")
        if not torch.isfinite(k).all() or not torch.isfinite(v).all():
            raise ValueError(f"layer {i} cache is non-finite")
        if k.shape[-2] != len(prompt) + 1 or v.shape[-2] != len(prompt) + 1:
            raise ValueError(f"layer {i} cache length differs")
        checks.append({"layer": i, "shape": list(k.shape), "dtype": "bfloat16"})
    receipt = {"schema": CACHE_SCHEMA, "status": "TINY_BF16_CACHE_SMOKE_PASS",
               "plan_sha256": plan_sha, "source_sha256": source_sha,
               "forwards": 2, "prompt_len": len(prompt), "next_token": next_id,
               "layers": checks, "ready_for_real_fit": False}
    out = Path(out)
    if out.exists():
        raise FileExistsError("cache receipt exists")
    _write_once(out, _canonical(receipt))
    return receipt


def _load_worker(path):
    result = _json(Path(path) / "result.json")
    if result.get("schema") != WORKER_SCHEMA or result.get("native_gemm_forwards") != 24:
        raise ValueError("worker result schema/count differs")
    if len(result.get("cases")) != 8:
        raise ValueError("worker case count differs")
    return result


def validate(plan, plan_sha, source, source_sha, fixtures_root, workers, out, cache_receipt=None):
    if os.environ.get("SLURM_JOB_ID"):
        raise ValueError("local-only validation refuses Slurm")
    if _sha_file(plan) != plan_sha or _sha_file(source) != source_sha:
        raise ValueError("plan/source changed")
    plan_obj, source_obj = _json(plan), _json(source)
    fixture_manifest = _json(Path(fixtures_root) / "manifest.json")
    if fixture_manifest.get("plan_sha256") != plan_sha or fixture_manifest.get("source_manifest_sha256") != source_sha:
        raise ValueError("fixture binding differs")
    results = [_load_worker(w) for w in workers]
    if len(results) != 2 or results[0]["worker_id"] == results[1]["worker_id"]:
        raise ValueError("two distinct fresh workers required")
    reference = {}
    case_bits = {}
    diagnostics = []
    for family in fixtures.FAMILIES:
        meta = fixture_manifest["families"][family]
        for m in fixtures.M_VALUES:
            ref, weight = fixtures.reference(fixtures_root, family, m)
            norm = float(np.linalg.norm(ref))
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("reference norm is zero/non-finite")
            reference[(family, m)] = (ref, norm)
            fp16_weight = fixtures.effective_weight_bits(fixtures_root, family, fp16=True)
            fp16_weight = fp16_weight.view(np.float16).astype(np.float32)
            for worker in results:
                case = next(c for c in worker["cases"] if c["family"] == family and c["M"] == m)
                if len(case["calls"]) != 3:
                    raise ValueError("case does not have three calls")
                if case.get("p64_scale_forward_layout_checked") is not True or case.get("bias_permutation_checked") is not True:
                    raise ValueError("runtime scale/bias layout check failed")
                bits = []
                for call in case["calls"]:
                    p = Path(workers[results.index(worker)]) / call["file"]
                    if _sha_file(p) != call["sha256"]:
                        raise ValueError("worker output hash differs")
                    b = np.load(p)
                    if b.dtype != np.uint16 or list(b.shape) != [m, meta["N"]]:
                        raise ValueError("worker output shape/dtype differs")
                    if not np.all(np.isfinite(fixtures.bf16_bits_to_f32(b))):
                        raise ValueError("worker output is non-finite")
                    bits.append(b)
                if not (np.array_equal(bits[0], bits[1]) and np.array_equal(bits[1], bits[2])):
                    raise ValueError("native calls differ within a case")
                key = (worker["worker_id"], family, m)
                case_bits[key] = bits[0]
                native = fixtures.bf16_bits_to_f32(bits[0]).astype(np.float32)
                rel = float(np.linalg.norm(native - ref) / norm)
                if rel > TOL:
                    raise ValueError(f"relative Frobenius exceeds tolerance: {family} M{m} {rel}")
                fp16_ref = fixtures.bf16_bits_to_f32(
                    np.load(Path(fixtures_root) / family / f"input_m{m}_bf16_bits.npy"))
                fp16_ref = fp16_ref @ fp16_weight.T
                diagnostics.append({"family": family, "M": m, "worker": worker["worker_id"],
                                    "relative_frobenius": rel,
                                    "max_abs": float(np.max(np.abs(native - ref))),
                                    "fp16_decoded_max_abs": float(np.max(np.abs(native - fp16_ref)))})
    for family in fixtures.FAMILIES:
        for m in fixtures.M_VALUES:
            a = case_bits[(results[0]["worker_id"], family, m)]
            b = case_bits[(results[1]["worker_id"], family, m)]
            if not np.array_equal(a, b):
                raise ValueError(f"fresh-process output bits differ: {family} M{m}")
    if source_obj.get("build", {}).get("binary_sha256") != results[0]["binary_sha256"] or results[0]["binary_sha256"] != results[1]["binary_sha256"]:
        raise ValueError("worker binary differs from sealed build")
    if cache_receipt is not None:
        c = _json(cache_receipt)
        if c.get("schema") != CACHE_SCHEMA or c.get("forwards") != 2:
            raise ValueError("cache receipt differs")
    proof = {"schema": RESULT_SCHEMA, "status": "VALIDATED_READINESS_PENDING",
             "plan_sha256": plan_sha, "source_sha256": source_sha,
             "workers": [r["worker_id"] for r in results],
             "native_gemm_forwards": 48, "diagnostics": diagnostics,
             "cache_checked": cache_receipt is not None,
             "ready_for_real_fit": False, "full_native_qualified": False}
    out = Path(out)
    if out.exists():
        raise FileExistsError("validation exists")
    _write_once(out, _canonical(proof))
    return proof


def finalize(validation, out):
    v = _json(validation)
    if v.get("schema") != RESULT_SCHEMA or v.get("native_gemm_forwards") != 48:
        raise ValueError("validation schema/count differs")
    if not v.get("cache_checked"):
        raise ValueError("tiny cache smoke missing")
    proof = {**v, "status": "LOCAL_INVENTED_MARLIN_SM120_READINESS_PASS",
             "ready_for_real_fit": False, "full_native_qualified": False}
    out = Path(out)
    if out.exists():
        raise FileExistsError("final result exists")
    _write_once(out, _canonical(proof))
    return proof


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="phase", required=True)
    def common(sp):
        sp.add_argument("--plan", required=True); sp.add_argument("--plan-sha256", required=True)
        sp.add_argument("--source-manifest", required=True); sp.add_argument("--source-sha256", required=True)
    sp = sub.add_parser("produce"); common(sp); sp.add_argument("--out", required=True)
    sp = sub.add_parser("build"); common(sp); sp.add_argument("--out", required=True)
    sp = sub.add_parser("worker"); common(sp); sp.add_argument("--out", required=True)
    sp.add_argument("--fixtures", required=True); sp.add_argument("--worker-id", required=True)
    sp = sub.add_parser("cache"); common(sp); sp.add_argument("--out", required=True)
    sp = sub.add_parser("validate"); common(sp); sp.add_argument("--fixtures", required=True)
    sp.add_argument("--workers", nargs=2, required=True); sp.add_argument("--out", required=True)
    sp.add_argument("--cache-receipt")
    sp = sub.add_parser("finalize"); sp.add_argument("--validation", required=True); sp.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        if a.phase == "produce":
            r = produce(a.out, a.plan, a.plan_sha256, a.source_manifest, a.source_sha256)
        elif a.phase == "build":
            r = build(a.out, a.plan, a.plan_sha256, a.source_manifest, a.source_sha256)
        elif a.phase == "worker":
            r = worker(a.out, a.plan, a.plan_sha256, a.source_manifest, a.source_sha256,
                       a.fixtures, a.worker_id)
        elif a.phase == "cache":
            r = cache(a.out, a.plan, a.plan_sha256, a.source_manifest, a.source_sha256)
        elif a.phase == "validate":
            r = validate(a.plan, a.plan_sha256, a.source_manifest, a.source_sha256,
                         a.fixtures, a.workers, a.out, a.cache_receipt)
        else:
            r = finalize(a.validation, a.out)
        print(json.dumps(r, sort_keys=True))
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
