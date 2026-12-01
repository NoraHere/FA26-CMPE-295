"""Invented tiny LOCAL_SURROGATE proof A.

Not a real checkpoint, FIT, native qualification or submission.  Production
runtime/model code is deliberately inside main() and is never executed by CPU
fixtures.  It refuses placeholder plans/profiles and any Slurm context.
"""
import csv
import hashlib
import importlib.metadata
import io
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def path_count_gate(paths_count, calls_count, expected=34):
    """Both independent counts must equal the frozen expected count."""
    return paths_count == expected and calls_count == expected


def _write_new(path, doc):
    with Path(path).open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())


def main():
    import local_guard
    plan = _load(HERE / "plan037.json")
    if plan.get("ready_for_submission") is not True:
        raise RuntimeError("tiny local plan is not frozen/ready")
    if plan.get("kind") != "J3_LOCAL_TINY_INVENTED_PROOF_A":
        raise RuntimeError("tiny local plan kind differs")
    if os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURMD_NODENAME"):
        raise RuntimeError("local proof refuses a Slurm context")
    if _sha(__file__) != plan["script_sha256"]:
        raise RuntimeError("tiny local script SHA differs from frozen plan")
    if os.environ.get("J3_BIAS037_PLAN_SHA256") != _sha(HERE / "plan037.json"):
        raise RuntimeError("external frozen local plan hash differs")
    output = HERE / "output"
    if output.exists() or (HERE / "failure").exists():
        raise RuntimeError("observed stage already exists; never rerun")
    source_root = Path(plan["source_root"]).resolve()
    if source_root.name != "code-002" or HERE.parent != source_root:
        raise RuntimeError("staged source_root layout differs")
    for rel, want in plan["code_files"].items():
        path = (source_root / rel).resolve()
        if not path.is_relative_to(source_root) or not path.is_file() or _sha(path) != want:
            raise RuntimeError(f"staged core/helper source differs: {rel}")
    if not plan.get("nvml_receipt") or not Path(plan["nvml_receipt"]).is_file():
        raise RuntimeError("actual root NVML receipt is required before model")
    if _sha(plan["nvml_receipt"]) != plan["nvml_receipt_sha256"]:
        raise RuntimeError("NVML receipt SHA differs from frozen plan")
    nvml = _load(plan["nvml_receipt"])
    if nvml.get("kind") == "ROOT_NVML_LOCAL_PROFILE_METADATA_ONLY":
        rows = list(csv.reader(io.StringIO("\n".join(nvml["raw_rows"]))))
        if len(rows) != 1 or len(rows[0]) != 7:
            raise RuntimeError("actual NVML raw row shape differs")
        row = [v.strip() for v in rows[0]]
        nvml_view = {"index": int(row[0]), "uuid": row[1], "name": row[2],
                     "driver": row[3], "total_memory_mib": int(row[4]),
                     "free_memory_mib": int(row[5]),
                     "capability": [int(x) for x in row[6].split(".")]}
    elif nvml.get("kind") == "ROOT_LOCAL_NVML_RECEIPT" and nvml.get("status") == "PASS":
        nvml_view = {key: nvml[key] for key in
                     ("index", "uuid", "name", "driver", "total_memory_mib",
                      "free_memory_mib", "capability")}
    else:
        raise RuntimeError("actual NVML receipt kind is not accepted")
    expected = local_guard.load_expected(plan["expected_local_profile"])
    if _sha(plan["expected_local_profile"]) != plan["expected_local_profile_sha256"]:
        raise RuntimeError("expected local profile SHA differs from frozen plan")

    import local_surrogate_037 as ls
    import torch
    import transformers.models.qwen2.modeling_qwen2 as qwen_module
    import transformers.modeling_layers as layers_module
    import transformers.modeling_utils as utils_module
    import torch.utils.checkpoint as checkpoint_module
    from safetensors.torch import save_file
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    for folder in ("j3-scale-core001", "j3-quant-linear001",
                   "j3-causal-core001", "j3-surrogate-model001"):
        sys.path.insert(0, str(source_root / folder))
    import causal_score as cs
    import scale_core as sc
    import surrogate_model as sm

    source_modules = {
        "transformers/models/qwen2/modeling_qwen2.py": qwen_module,
        "transformers/modeling_layers.py": layers_module,
        "transformers/modeling_utils.py": utils_module,
        "torch/utils/checkpoint.py": checkpoint_module,
    }
    imports = {}
    for rel in local_guard.SOURCE_PINS:
        path = Path(source_modules[rel].__file__).resolve()
        imports[rel] = {"path": str(path), "sha256": _sha(path)}
    planned = {entry["path"]: entry["sha256"] for entry in plan["source_pins"]}
    if planned != local_guard.SOURCE_PINS or planned != {
            rel: entry["sha256"] for rel, entry in imports.items()}:
        raise RuntimeError("plan/imported source pins differ")
    if importlib.metadata.version("torch") != local_guard.TORCH_VERSION:
        raise RuntimeError("local Torch version differs")
    if importlib.metadata.version("transformers") != local_guard.TRANSFORMERS_VERSION:
        raise RuntimeError("local Transformers version differs")
    if importlib.metadata.version("gptqmodel") != local_guard.GPTQMODEL_VERSION:
        raise RuntimeError("local GPTQModel version differs")
    prop = torch.cuda.get_device_properties(0)
    runtime = {
        "allow_bf16_reduced_precision_reduction": getattr(
            torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None),
        "allow_fp16_reduced_precision_reduction": getattr(
            torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", None),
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
    }
    observation = {
        "kind": local_guard.PROFILE_KIND, "slurm_context": False,
        "native_marlin_required": False, "python": "%d.%d.%d" % sys.version_info[:3],
        "torch": importlib.metadata.version("torch"),
        "transformers": importlib.metadata.version("transformers"),
        "gptqmodel": importlib.metadata.version("gptqmodel"),
        "cuda": str(torch.version.cuda), "device_count": torch.cuda.device_count(),
        "device_name": prop.name, "capability": list(torch.cuda.get_device_capability(0)),
        "torch_total_memory_bytes": int(prop.total_memory),
        "nvml_total_memory_mib": int(nvml_view["total_memory_mib"]),
        "uuid": str(prop.uuid), "driver": nvml_view["driver"],
        "packages": dict(local_guard.PACKAGES),
        "source_imports": imports, "runtime_flags": runtime,
        "nvml_receipt_sha256": _sha(plan["nvml_receipt"]),
    }
    local_surrogate_profile = ls.set_local_profile(observation, expected)
    if local_guard.canonical_uuid(str(prop.uuid)) != \
            local_guard.canonical_uuid(nvml_view["uuid"]) or \
            local_guard.canonical_uuid(str(prop.uuid)) != \
            local_guard.canonical_uuid(expected["uuid"]):
        raise RuntimeError("Torch/NVML/expected UUID join differs")
    if observation["nvml_total_memory_mib"] != nvml_view["total_memory_mib"] or \
            observation["nvml_total_memory_mib"] != expected["total_memory_mib"]:
        raise RuntimeError("NVML/expected memory join differs")
    if prop.name != nvml_view["name"] or prop.name != expected["device_name"]:
        raise RuntimeError("Torch/NVML/expected device name join differs")
    if list(torch.cuda.get_device_capability(0)) != nvml_view["capability"] or \
            list(torch.cuda.get_device_capability(0)) != expected["capability"]:
        raise RuntimeError("Torch/NVML/expected capability join differs")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one local CUDA device is required")
    if (torch.tensor([1.0], device="cuda:0") * 2).item() != 2.0:
        raise RuntimeError("local CUDA health vector failed")
    torch.cuda.synchronize()
    free_before, total_before = torch.cuda.mem_get_info(0)
    pre = {
        "schema": "j3-local-tiny-pre-model-profile-v1",
        "profile_sha256": local_guard.profile_sha(local_surrogate_profile),
        "uuid": str(prop.uuid), "name": prop.name,
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch_total_memory_bytes": int(prop.total_memory),
        "nvml_total_memory_mib": int(nvml_view["total_memory_mib"]),
        "free_before": int(free_before),
        "total_before": int(total_before), "runtime_flags": runtime,
        "source_imports": imports, "nvml_receipt_sha256": _sha(plan["nvml_receipt"]),
        "actual_checkpoint_loads": 0, "actual_FIT_gradients": 0,
        "native_qualified": False, "ready_for_fit": False,
    }
    _write_new(HERE / "pre-model-profile.json", pre)
    pre_sha = _sha(HERE / "pre-model-profile.json")

    torch.set_num_threads(4)
    torch.manual_seed(295)
    config = Qwen2Config(**plan["tiny_config"])
    config._attn_implementation = "sdpa"
    h, i, v = config.hidden_size, config.intermediate_size, config.vocab_size
    reader = {"model.embed_tokens.weight": (torch.randn((v, h)) * .1).bfloat16(),
              "model.norm.weight": torch.ones(h, dtype=torch.bfloat16)}
    bounds = {}
    shapes = {"self_attn.q_proj": (h, h, True),
              "self_attn.k_proj": (h, h // 2, True),
              "self_attn.v_proj": (h, h // 2, True),
              "self_attn.o_proj": (h, h, False),
              "mlp.gate_proj": (h, i, False),
              "mlp.up_proj": (h, i, False),
              "mlp.down_proj": (i, h, False)}
    for layer in range(config.num_hidden_layers):
        for norm in ("input_layernorm", "post_attention_layernorm"):
            reader[f"model.layers.{layer}.{norm}.weight"] = torch.ones(
                h, dtype=torch.bfloat16)
        for suffix, (k, n, bias) in shapes.items():
            name = f"model.layers.{layer}.{suffix}"
            codes = torch.randint(0, 16, (k, n), dtype=torch.int64)
            packed = torch.zeros((k // 8, n), dtype=torch.int64)
            for shift in range(8):
                packed |= codes[shift::8] << (4 * shift)
            parent = torch.full((k // 128, n), .02, dtype=torch.float16)
            reader[name + ".qweight"] = packed.to(torch.int32)
            reader[name + ".qzeros"] = torch.full(
                (k // 128, n // 8), -2004318072, dtype=torch.int32)
            reader[name + ".g_idx"] = torch.arange(k, dtype=torch.int32) // 128
            reader[name + ".scales"] = parent
            if bias:
                reader[name + ".bias"] = torch.zeros(n, dtype=torch.bfloat16)
            bounds[name + ".scales"] = sc.make_bounds(parent)
    built = ls.build_surrogate(
        lambda c: Qwen2ForCausalLM(c), config, reader, bounds, ls.PARENT_ID,
        target_device="cuda:0", rotary_factory=lambda c: Qwen2RotaryEmbedding(c))
    model = built["model"]
    names = sorted(built["a"])
    if len(names) != 14 or len(built["quant_names"]) != 14:
        raise RuntimeError("tiny quant module count differs")
    for name in built["quant_names"]:
        suffix = name.split(".", 3)[3]
        k, n, _ = shapes[suffix]
        mod = model.get_submodule(name)
        if (mod.in_features, mod.out_features) != (k, n):
            raise RuntimeError("tiny quant shape differs")
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("tiny tied head differs")

    def raw(t):
        return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()

    def state_hash():
        return {n: hashlib.sha256(raw(t)).hexdigest()
                for n, t in list(model.named_parameters()) +
                list(model.named_buffers()) if not n.endswith(".a")}
    frozen_before = state_hash()
    for name in names:
        mod = model.get_submodule(name.removesuffix(".scales"))
        if raw(mod.parent) != raw(reader[name]):
            raise RuntimeError("tiny parent bytes differ")
        for key in ("L16", "U16", "alo", "ahi", "a0"):
            if raw(mod.binding.bounds[key]) != raw(bounds[name][key]):
                raise RuntimeError("tiny bounds bytes differ")
    with torch.no_grad():
        for a in built["a"].values():
            a.fill_(.01)
    model.train()
    ls.configure_checkpointing(model, enabled=False)
    prompts = plan["prompts"]
    suffixes = plan["suffixes"]
    phase = {"name": "full_reference"}
    events, paths, model_calls, evidence = [], [], [], {}
    timings = []

    def hook(layer):
        def observe(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            events.append({"phase": phase["name"], "layer": layer,
                           "requires_grad": hidden.requires_grad,
                           "dtype": str(hidden.dtype),
                           "checkpoint": module.gradient_checkpointing,
                           "cuda_autocast_enabled": torch.is_autocast_enabled("cuda")})
        return observe
    handles = [layer.register_forward_pre_hook(hook(j), with_kwargs=True)
               for j, layer in enumerate(model.model.layers)]

    def model_pre(module, args, kwargs):
        if kwargs["use_cache"] is not False or kwargs["past_key_values"] is not None:
            raise RuntimeError("tiny model cache/state differs")
        ids = kwargs["input_ids"]
        keep = kwargs["logits_to_keep"]
        model_calls.append({"phase": phase["name"],
                            "ids": ids[0].detach().cpu().tolist(),
                            "positions": 0 if isinstance(keep, int) else
                            keep.detach().cpu().tolist(),
                            "use_cache": False, "past_key_values": None,
                            "cuda_autocast_enabled": torch.is_autocast_enabled("cuda")})
    handles.append(model.register_forward_pre_hook(model_pre, with_kwargs=True))
    full = {}
    with torch.no_grad():
        for label in ("CORRECT", "INCORRECT"):
            suffix = suffixes[label]
            ids = torch.tensor([prompts[0] + suffix[:-1]], dtype=torch.long,
                               device="cuda:0")
            positions = torch.arange(len(prompts[0]) - 1,
                                     len(prompts[0]) - 1 + len(suffix),
                                     device="cuda:0")
            start = time.perf_counter()
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=False, past_key_values=None, return_dict=True,
                        logits_to_keep=0)
            torch.cuda.synchronize()
            timings.append({"phase": "full_reference_" + label,
                            "seconds": time.perf_counter() - start})
            logits = out.logits[0, positions].float()
            target = torch.tensor(suffix, device="cuda:0")
            full[label] = torch.log_softmax(logits, dim=-1).gather(
                1, target[:, None]).squeeze(1)
            evidence["full_reference_" + label] = full[label].detach().clone()
            paths.append({"phase": "full_reference", "label": label,
                          "tokens": ids.numel()})

    def callback(stage, **facts):
        if stage == "before":
            paths.append({"phase": phase["name"], **facts})

    def run(checkpoint):
        if all(a.grad is not None for a in built["a"].values()):
            raise RuntimeError("tiny gradients were not cleared")
        margins, scores = [], []
        for prompt in prompts:
            phase["name"] = "checkpoint_forward" if checkpoint else "baseline_forward"
            with torch.utils.checkpoint.set_checkpoint_early_stop(False):
                start = time.perf_counter()
                result = cs.score_causal(model, prompt, suffixes, device="cuda:0",
                                         callback=callback)
                loss = cs.margin_loss(result["margin"], .5) / 8
                torch.cuda.synchronize()
                timings.append({"phase": phase["name"],
                                "seconds": time.perf_counter() - start})
            margins.append(result["margin"].detach().clone())
            scores.append(torch.cat([result["correct_logprobs"],
                                     result["incorrect_logprobs"]]).detach().clone())
            phase["name"] = "checkpoint_backward" if checkpoint else "baseline_backward"
            evidence[phase["name"] + ".margin." + str(len(margins) - 1)] = margins[-1]
            evidence[phase["name"] + ".scores." + str(len(scores) - 1)] = scores[-1]
            start = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize()
            timings.append({"phase": phase["name"],
                            "seconds": time.perf_counter() - start})
        data_grad = {}
        label = "checkpoint" if checkpoint else "baseline"
        for name in names:
            g = built["a"][name].grad
            if g is None or g.dtype != torch.float32 or not torch.isfinite(g).all() or g.abs().sum() <= 0:
                raise RuntimeError("tiny data gradient is missing/nonfinite")
            data_grad[name] = g.detach().clone()
            evidence[label + ".data_gradient." + name] = data_grad[name]
        stored = {}
        for name in names:
            mod = model.get_submodule(name.removesuffix(".scales"))
            if built["a"][name] is not mod.a or built["parent"][name] is not mod.parent:
                raise RuntimeError("tiny parameter alias differs")
            stored[name] = sc.ste_stored_scale(mod.parent, mod.a, mod.binding)
        regularizer = sc.regularizer(stored, built["parent"])
        (.001 * regularizer).backward()
        torch.cuda.synchronize()
        gradients = {name: built["a"][name].grad.detach().clone() for name in names}
        for name, g in gradients.items():
            if g.dtype != torch.float32 or not torch.isfinite(g).all() or g.abs().sum() <= 0:
                raise RuntimeError("tiny final gradient is missing/nonfinite")
            evidence[label + ".final_gradient." + name] = g
        return (torch.stack(margins), torch.stack(scores), data_grad,
                gradients, regularizer.detach().clone())
    base_margin, base_scores, base_data, base_grad, base_reg = run(False)
    if not torch.equal(base_scores[0], torch.cat([full["CORRECT"], full["INCORRECT"]])):
        raise RuntimeError("tiny full-reference selected-head differs")
    for a in built["a"].values():
        a.grad = None
    ls.configure_checkpointing(model)
    ck_margin, ck_scores, ck_data, ck_grad, ck_reg = run(True)
    if not (torch.equal(base_margin, ck_margin) and
            torch.equal(base_scores, ck_scores) and torch.equal(base_reg, ck_reg)):
        raise RuntimeError("tiny checkpoint comparison differs")
    for name in names:
        torch.testing.assert_close(ck_data[name], base_data[name],
                                   rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(ck_grad[name], base_grad[name],
                                   rtol=1e-5, atol=1e-6)
    if state_hash() != frozen_before:
        raise RuntimeError("tiny frozen state changed")
    counts = dict(Counter(e["phase"] for e in events))
    if counts != plan["expected_block_invocations"]:
        raise RuntimeError("tiny block invocation counts differ")
    if not path_count_gate(len(paths), len(model_calls),
                           plan["expected_path_forwards"]):
        raise RuntimeError("tiny path forward counts differ")
    expected_calls = []
    for phase_name, selected, prompt_set in (
            ("full_reference", False, [prompts[0]]),
            ("baseline_forward", True, prompts),
            ("checkpoint_forward", True, prompts)):
        for prompt in prompt_set:
            for label in ("CORRECT", "INCORRECT"):
                suffix = suffixes[label]
                expected_calls.append({
                    "phase": phase_name, "ids": prompt + suffix[:-1],
                    "positions": list(range(len(prompt) - 1,
                                            len(prompt) - 1 + len(suffix)))
                    if selected else 0, "use_cache": False,
                    "past_key_values": None,
                    "cuda_autocast_enabled": runtime["cuda_autocast_enabled"]})
    if model_calls != expected_calls:
        raise RuntimeError("tiny model call sequence differs")
    if not all(e["dtype"] == "torch.bfloat16" for e in events):
        raise RuntimeError("tiny block dtype differs")
    if not all(e["checkpoint"] == e["phase"].startswith("checkpoint_")
               for e in events):
        raise RuntimeError("tiny checkpoint flag differs")
    runtime_after = {
        "allow_bf16_reduced_precision_reduction": getattr(
            torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None),
        "allow_fp16_reduced_precision_reduction": getattr(
            torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", None),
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
    }
    if runtime_after != runtime:
        raise RuntimeError("local runtime flags changed during proof")
    local_guard.validate_local_profile(observation, expected)
    peak_alloc = int(torch.cuda.max_memory_allocated(0))
    peak_reserved = int(torch.cuda.max_memory_reserved(0))
    free_after, _ = torch.cuda.mem_get_info(0)
    for handle in handles:
        handle.remove()
    output.mkdir()
    arrays = {"baseline_margin": base_margin, "checkpoint_margin": ck_margin,
              "baseline_token_scores": base_scores,
              "checkpoint_token_scores": ck_scores,
              "baseline_R": base_reg, "checkpoint_R": ck_reg}
    for name in names:
        arrays[name + ".baseline_gradient"] = base_grad[name]
        arrays[name + ".checkpoint_gradient"] = ck_grad[name]
        arrays[name + ".baseline_data_gradient"] = base_data[name]
        arrays[name + ".checkpoint_data_gradient"] = ck_data[name]
    arrays.update({"full_reference_CORRECT": full["CORRECT"],
                   "full_reference_INCORRECT": full["INCORRECT"]})
    save_file({k: v.cpu().contiguous() for k, v in arrays.items()},
              str(output / "raw.safetensors"))
    receipt = {
        "status": "PASS_LOCAL_INVENTED_TINY_PROOF_A_ONLY",
        "plan_sha256": _sha(HERE / "plan037.json"),
        "profile_sha256": local_guard.profile_sha(local_surrogate_profile),
        "source": plan["code_files"], "source_pins": plan["source_pins"],
        "actual_imported_sources": imports, "counts": built["counts"],
        "block_invocations": counts, "path_forwards": len(paths),
        "runtime_before": runtime, "runtime_after": runtime_after,
        "gpu": {"name": prop.name, "uuid": str(prop.uuid),
                "capability": list(torch.cuda.get_device_capability(0)),
                "total_memory": int(prop.total_memory)},
        "peak_cuda_allocated": peak_alloc, "peak_cuda_reserved": peak_reserved,
        "free_after": int(free_after), "timings": timings,
        "pre_model_receipt_sha256": pre_sha,
        "actual_checkpoint_loads": 0, "actual_FIT_gradients": 0,
        "native_qualified": False, "ready_for_fit": False,
    }
    _write_new(output / "receipt.json", receipt)
    print(json.dumps({"status": receipt["status"],
                      "gradient_tensors": len(names),
                      "blocks": counts, "path_forwards": len(paths)}))


if __name__ == "__main__":
    if (HERE / "output").exists() or (HERE / "failure").exists():
        raise SystemExit("never rerun an observed local tiny stage")
    try:
        main()
    except BaseException as exc:
        failure = HERE / "failure"
        failure.mkdir(exist_ok=False)
        _write_new(failure / "receipt.json", {
            "status": "FAIL_LOCAL_INVENTED_TINY_PROOF_A",
            "error": repr(exc), "traceback": traceback.format_exc(),
            "actual_checkpoint_loads": 0, "actual_FIT_gradients": 0,
            "native_qualified": False, "ready_for_fit": False,
        })
        raise

