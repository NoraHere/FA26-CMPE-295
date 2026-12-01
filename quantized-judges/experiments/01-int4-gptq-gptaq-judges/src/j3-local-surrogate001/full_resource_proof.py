"""B-only invented full-resource proof.

CPU preparation and GPU execution are separate entry points.  Importing this
module does not import Torch/HF/GPTQ and allocates nothing.  The GPU path is
never called by CPU tests and is not executed here.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _object_sha(obj):
    return hashlib.sha256(_canonical(obj)).hexdigest()


def _write_new(path, doc):
    with Path(path).open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())


def validate_plan(plan, plan_path=None):
    if not isinstance(plan, dict):
        raise ValueError("B plan is missing")
    if plan.get("kind") != "J3_LOCAL_B_FULL_RESOURCE_PROOF":
        raise ValueError("B plan kind differs")
    if plan.get("ready_for_submission") is not True:
        raise ValueError("B plan is pending/unusable")
    for key in ("script_sha256", "source_root", "source_manifest",
                "source_manifest_sha256", "inputs_manifest",
                "inputs_manifest_sha256", "expected_local_profile",
                "expected_local_profile_sha256", "nvml_receipt",
                "nvml_receipt_sha256", "parent_packet", "output_root",
                "allowed_root"):
        value = plan.get(key)
        if not isinstance(value, str) or not value or "PENDING" in value:
            raise ValueError(f"B plan input is pending: {key}")
    if _sha(__file__) != plan["script_sha256"]:
        raise ValueError("B script SHA differs from plan")
    if plan_path is not None:
        if os.environ.get("J3_B_PLAN_SHA256") != _sha(plan_path):
            raise ValueError("external B plan SHA differs")
    for key in ("source_manifest", "inputs_manifest", "expected_local_profile",
                "nvml_receipt", "parent_packet"):
        if not Path(plan[key]).is_file():
            raise ValueError(f"B input file missing: {key}")
    for path_key, sha_key in (("source_manifest", "source_manifest_sha256"),
                              ("inputs_manifest", "inputs_manifest_sha256"),
                              ("expected_local_profile",
                               "expected_local_profile_sha256"),
                              ("nvml_receipt", "nvml_receipt_sha256")):
        if _sha(plan[path_key]) != plan[sha_key]:
            raise ValueError(f"B input SHA differs: {path_key}")
    source_root = Path(plan["source_root"]).resolve()
    if source_root.name != "code-002" or HERE.parent != source_root:
        raise ValueError("B source_root layout differs")
    required = {
        "j3-local-surrogate001/local_guard.py":
            "9a492115ba4586391115f9fc6f362e01e094b912cc0edba5d5f8b1d3787a7c25",
        "j3-local-surrogate001/quant_linear_037.py":
            "55c3faeda289820cc8535c4469ebd6464dafd0c37aec8be4e802917d9a9dd5e1",
        "j3-local-surrogate001/local_surrogate_037.py":
            "75f745f97ecd9a4498d56bffdead2abc88906171322c584c36d9ce43c7a31b56",
        "refs/j3-fit-contract030/frozen/trainer_engine.py":
            "5891cd99069ec0dbfb96ddf68accc77ffdf0123c5350e39aaa4196ff136823ab",
        "refs/j3-fit-contract030/frozen/journal_controller.py":
            "4ea10e091cf03d591ee57172f264c16e5e5042c4eea98f02998c0cb59c6c436a",
        "refs/j3-fit-contract030/frozen/state_schema.py":
            "c835dca78ce36961a8d0ef240ef4c83861fe7679ad3ffc72180d3974993518db",
        "refs/j3-fit-contract030/frozen/state_storage.py":
            "e79d7d65c23339ff80dd8f28ebfbc0368a753b18ad2149f25ba29afb8994c4dc",
    }
    for rel, want in plan.get("code_files", {}).items():
        path = (source_root / rel).resolve()
        if not path.is_relative_to(source_root) or not path.is_file() or \
                _sha(path) != want:
            raise ValueError(f"B staged source differs: {rel}")
    for rel, want in required.items():
        if plan.get("code_files", {}).get(rel) != want:
            raise ValueError(f"B required 037 source binding differs: {rel}")
    if Path(plan["output_root"]).exists():
        raise ValueError("B output root already exists; restart is forbidden")
    if not Path(plan["allowed_root"]).is_dir():
        raise ValueError("B allowed root is not an existing directory")
    return plan


def validate_prep_plan(prep, prep_path=None):
    if prep.get("kind") != "J3_LOCAL_B_CPU_PREP_PLAN":
        raise ValueError("B CPU prep plan kind differs")
    if prep.get("ready_for_submission") is not True:
        raise ValueError("B CPU prep plan is pending")
    for key in ("script_sha256", "generator_sha256", "source_root",
                "source_manifest", "inputs_manifest", "output_root"):
        value = prep.get(key)
        if not isinstance(value, str) or not value or "PENDING" in value:
            raise ValueError(f"B prep plan field is pending: {key}")
    if _sha(__file__) != prep["script_sha256"]:
        raise ValueError("B prep script SHA differs")
    if _sha(HERE / "synthetic_resource_inputs.py") != prep["generator_sha256"]:
        raise ValueError("B prep generator SHA differs")
    if prep_path is not None and \
            os.environ.get("J3_B_PREP_PLAN_SHA256") != _sha(prep_path):
        raise ValueError("external B prep plan SHA differs")
    source_root = Path(prep["source_root"]).resolve()
    if source_root.name != "code-002" or HERE.parent != source_root:
        raise ValueError("B prep source_root layout differs")
    output = Path(prep["output_root"]).resolve()
    if output.exists():
        raise ValueError("B prep output root already exists")
    for key in ("source_manifest", "inputs_manifest"):
        path = Path(prep[key]).resolve()
        if not path.is_relative_to(output):
            raise ValueError(f"B prep path is not confined: {key}")
    cfg = SimpleNamespace(**prep["architecture"])
    expected = {"num_hidden_layers": 36, "hidden_size": 2048,
                "intermediate_size": 11008, "num_attention_heads": 16,
                "num_key_value_heads": 2, "vocab_size": 151936}
    if {k: getattr(cfg, k) for k in expected} != expected:
        raise ValueError("B prep architecture differs")
    if prep.get("seed") != 295 or prep.get("chunk_rows") != 128:
        raise ValueError("B prep seed/chunk order differs")
    return prep


def prepare(plan_path):
    """CPU-only source/input preparation; no model construction or CUDA."""
    import synthetic_resource_inputs as si
    from types import SimpleNamespace
    wrapper = _load(plan_path)
    prep = wrapper.get("prep") if wrapper.get("kind") == \
        "J3_LOCAL_B_PLAN_TEMPLATES" else wrapper
    prep = validate_prep_plan(prep, plan_path)
    cfg = SimpleNamespace(**prep["architecture"])
    counts = si.full_counts(cfg)
    if counts != {"source_tensors": 1190, "quantized_modules": 252,
                  "scale_entries": 21676032, "frozen_biases": 108,
                  "nonquant_bf16_tensors": 182}:
        raise ValueError("B architecture counts differ")
    output = Path(prep["output_root"])
    output.mkdir(parents=True)
    manifest = si.prepare_source(Path(prep["source_manifest"]).parent, cfg,
                                 seed=295, chunk_rows=prep["chunk_rows"],
                                 approved=True)
    inputs = si.input_manifest(vocab=cfg.vocab_size, seed=295)
    _write_new(Path(prep["inputs_manifest"]), inputs)
    if manifest["counts"] != counts:
        raise ValueError("B prepared source counts differ")
    return {"status": "PREPARED_CPU_ONLY",
            "source_manifest": prep["source_manifest"],
            "source_manifest_sha256": _sha(Path(prep["source_manifest"])),
            "inputs_manifest": prep["inputs_manifest"],
            "inputs_manifest_sha256": _sha(Path(prep["inputs_manifest"])),
            "parent_packet": str(Path(prep["source_manifest"]).parent /
                                 "parent-scales.safetensors"),
            "counts": counts, "actual_GPU_model_calls": 0,
            "actual_checkpoint_loads": 0, "ready_for_fit": False}


def context_bindings(source_sha, inputs_sha, profile_sha, parent_sha,
                     code_sha, numerical_sha, ordered):
    import state_schema as schema
    return {
        "parent_model": parent_sha,
        "model_filemap": source_sha,
        "packed_frozen": parent_sha,
        "bounds_packet": parent_sha,
        "bounds_payload": parent_sha,
        "endpoint_proof": parent_sha,
        "schedule": schema._schedule_sha(ordered)[0],
        "fit_targets": inputs_sha,
        "code_bundle": code_sha,
        "runtime_profile": profile_sha,
        "numerical_spec": numerical_sha,
    }


class SyntheticProvider:
    """Same interface as ProductionProvider/ToyProvider, synthetic only."""
    def __init__(self, loaded, inputs, source_sha, inputs_sha, profile_sha,
                 parent_sha, code_sha, numerical_sha, device="cuda:0"):
        import numpy as np
        import torch
        import causal_score as cs
        import state_schema as schema
        import scale_core as sc
        self._np, self._torch, self._cs, self._schema, self._sc = (
            np, torch, cs, schema, sc)
        self.model = loaded["model"]
        self.device = torch.device(device)
        self.names = sorted(loaded["a"])
        self.a, self.parent, self.bindings = (
            loaded["a"], loaded["parent"],
            {n: self.model.get_submodule(n[:-7]).binding for n in self.names})
        self.bounds = loaded["bounds"]
        self.rows = {row["item_id"]: {"prompt_ids": list(row["input_ids"]),
                                      "teacher_margin": row["teacher_margin"]}
                     for row in inputs["rows"]}
        self.ordered = list(inputs["schedule_ids"])
        if len(self.ordered) != 1200 or self.ordered[:8] != \
                [row["item_id"] for row in inputs["rows"]]:
            raise ValueError("synthetic schedule metadata differs")
        self.binding = {k: list(v) for k, v in inputs["suffixes"].items()}
        self.program = inputs["program"]
        self._parent_sha = parent_sha
        self._inputs_sha = inputs_sha
        self._profile_sha = profile_sha
        self._code_sha = code_sha
        self._numerical_sha = numerical_sha
        self.program_allowlist = (self.program,)
        self.run_id = "INVENTED-B-RUN"
        self.trial_id = "INVENTED-B-TRIAL"
        self.source_bundle_sha256 = source_sha
        self.parent_np = {n: np.ascontiguousarray(
            self.parent[n].detach().cpu().numpy(), dtype="<f2")
            for n in self.names}
        self.bounds_np = {n: {k: np.ascontiguousarray(
            v.detach().cpu().numpy(), dtype=("<f2" if k in ("L16", "U16")
                                             else "<f4"))
            for k, v in self.bounds[n].items()} for n in self.names}
        self._counters = [0] * len(self.model.model.layers)
        for i, layer in enumerate(self.model.model.layers):
            layer.register_forward_hook(self._hook(i))
        self._parent_raw = {n: self._raw(self.parent[n]) for n in self.names}
        self._binding_raw = {n: {k: self._raw(v)
                                 for k, v in self.bounds[n].items()}
                             for n in self.names}
        self._immutable = self.immutable_sha()
        self._state = None

    def _raw(self, tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous()
                              .view(self._torch.uint8).numpy().tobytes()).hexdigest()

    def _hook(self, i):
        def hook(module, inputs, output):
            self._counters[i] += 1
        return hook

    def _context(self):
        state_schema, parent_hashes, bound_hashes = {}, {}, {}
        for n in self.names:
            shape = list(self.parent[n].shape)
            for prefix in ("a", "m", "v"):
                state_schema[f"{prefix}::{n}"] = shape
                parent_hashes[f"{prefix}::{n}"] = self._raw(self.parent[n])
                bound_hashes[f"{prefix}::{n}"] = {
                    k: self._raw(v) for k, v in self.bounds[n].items()}
        bindings = context_bindings(
            self.source_bundle_sha256, self._inputs_sha, self._profile_sha,
            self._parent_sha, self._code_sha, self._numerical_sha, self.ordered)
        return {"schema": "j3-state-storage-context-v1", "version": 1,
                "run_id": self.run_id, "trial_id": self.trial_id,
                "program": self.program, "state_schema": state_schema,
                "bindings": bindings, "parent_raw_hashes": parent_hashes,
                "bound_raw_hashes": bound_hashes}

    def init_state(self):
        if self._state is not None:
            return
        self.m = {f"m::{n}": self._torch.zeros_like(self.a[n])
                  for n in self.names}
        self.v = {f"v::{n}": self._torch.zeros_like(self.a[n])
                  for n in self.names}
        self.last_packet = {n: self.parent[n].detach().clone()
                            for n in self.names}
        self.context = self._context()
        zeros = {}
        for n in self.names:
            shape = tuple(self.parent[n].shape)
            for prefix in ("a", "m", "v"):
                zeros[f"{prefix}::{n}"] = self._np.zeros(shape, dtype="<f4")
        st = self._schema.validate_state(
            zeros, expected_schema={k: tuple(v) for k, v in
                                    self.context["state_schema"].items()},
            initial=True)
        self.init_state_hash = st["state_digest"]
        self.init = {"run_id": self.run_id, "trial_id": self.trial_id,
                     "claim": "0" * 64, "program": self.program,
                     "initial_state_hash": st["state_digest"],
                     "schedule_ids": list(self.ordered),
                     "schedule_sha256": self._schema._schedule_sha(self.ordered)[0]}
        self._state = True

    def arrays(self):
        out = {}
        for n in self.names:
            out[f"a::{n}"] = self._np.ascontiguousarray(
                self.a[n].detach().cpu().numpy(), dtype="<f4")
            out[f"m::{n}"] = self._np.ascontiguousarray(
                self.m[f"m::{n}"].detach().cpu().numpy(), dtype="<f4")
            out[f"v::{n}"] = self._np.ascontiguousarray(
                self.v[f"v::{n}"].detach().cpu().numpy(), dtype="<f4")
        return out

    def stored(self):
        return {n: self._sc.stored_scale_export(self.parent[n], self.a[n],
                                                self.bindings[n])
                for n in self.names}

    def layer_calls(self):
        return list(self._counters)

    def immutable_sha(self):
        h = hashlib.sha256()
        for name, value in sorted(self.model.state_dict().items()):
            if name.endswith(".a"):
                continue
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous()
                     .view(self._torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def verify_live(self):
        if self.immutable_sha() != self._immutable:
            raise ValueError("synthetic immutable tensors changed")
        for n in self.names:
            module = self.model.get_submodule(n[:-7])
            if module.a is not self.a[n] or module.parent is not self.parent[n]:
                raise ValueError("synthetic a/parent identity changed")
            if self._raw(self.parent[n]) != self._parent_raw[n]:
                raise ValueError("synthetic parent bytes changed")
            if {k: self._raw(v) for k, v in self.bounds[n].items()} != \
                    self._binding_raw[n]:
                raise ValueError("synthetic bounds bytes changed")


def _profile_observation(torch, importlib_metadata, nvml, source_root):
    import local_guard
    modules = {}
    import transformers.models.qwen2.modeling_qwen2 as qwen
    import transformers.modeling_layers as layers
    import transformers.modeling_utils as utils
    import torch.utils.checkpoint as checkpoint
    for rel, module in (("transformers/models/qwen2/modeling_qwen2.py", qwen),
                        ("transformers/modeling_layers.py", layers),
                        ("transformers/modeling_utils.py", utils),
                        ("torch/utils/checkpoint.py", checkpoint)):
        path = Path(module.__file__).resolve()
        modules[rel] = {"path": str(path), "sha256": _sha(path)}
    prop = torch.cuda.get_device_properties(0)
    flags = {"cudnn_benchmark": torch.backends.cudnn.benchmark,
             "cudnn_deterministic": torch.backends.cudnn.deterministic,
             "cuda_autocast_enabled": torch.is_autocast_enabled("cuda"),
             "cpu_autocast_enabled": torch.is_autocast_enabled("cpu"),
             "torch_deterministic_algorithms":
                 torch.are_deterministic_algorithms_enabled(),
             "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
             "cudnn_tf32": torch.backends.cudnn.allow_tf32,
             "float32_matmul_precision": torch.get_float32_matmul_precision(),
             "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
             "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
             "math_sdp": torch.backends.cuda.math_sdp_enabled(),
             "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
             "allow_bf16_reduced_precision_reduction": getattr(
                 torch.backends.cuda.matmul,
                 "allow_bf16_reduced_precision_reduction", None),
             "allow_fp16_reduced_precision_reduction": getattr(
                 torch.backends.cuda.matmul,
                 "allow_fp16_reduced_precision_reduction", None)}
    return {"kind": local_guard.PROFILE_KIND, "slurm_context": False,
            "native_marlin_required": False,
            "python": "%d.%d.%d" % sys.version_info[:3],
            "torch": importlib_metadata.version("torch"),
            "transformers": importlib_metadata.version("transformers"),
            "gptqmodel": importlib_metadata.version("gptqmodel"),
            "cuda": str(torch.version.cuda), "device_count": torch.cuda.device_count(),
            "device_name": prop.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch_total_memory_bytes": int(prop.total_memory),
            "nvml_total_memory_mib": int(nvml["total_memory_mib"]),
            "uuid": str(prop.uuid), "driver": nvml["driver"],
            "packages": dict(local_guard.PACKAGES),
            "source_imports": modules, "runtime_flags": flags,
            "nvml_receipt_sha256": ""}


def run(plan_path):
    """Actual GPU execution path; not called by CPU tests or this task."""
    import local_guard
    plan = validate_plan(_load(plan_path), plan_path)
    source_root = Path(plan["source_root"]).resolve()
    for folder in ("j3-scale-core001", "j3-quant-linear001",
                   "j3-causal-core001", "j3-surrogate-model001",
                   "refs/j3-fit-contract030/frozen"):
        sys.path.insert(0, str(source_root / folder))
    import local_surrogate_037 as ls
    import torch
    import trainer_engine as te
    import synthetic_resource_inputs as si
    if _sha(Path(ls.ql.__file__)) != ls.QUANT_LINEAR_SHA or \
            ls.QUANT_LINEAR_SHA != plan["code_files"].get(
                "j3-local-surrogate001/quant_linear_037.py"):
        raise ValueError("B actual 037 quant source binding differs")
    nvml = _load(plan["nvml_receipt"])
    if nvml.get("kind") != "ROOT_NVML_LOCAL_PROFILE_METADATA_ONLY":
        raise ValueError("B requires the actual root NVML metadata receipt")
    row = [v.strip() for v in nvml["raw_rows"][0].split(",")]
    if len(row) != 7:
        raise ValueError("B NVML raw row differs")
    nvml_view = {"uuid": row[1], "name": row[2], "driver": row[3],
                 "total_memory_mib": int(row[4]),
                 "capability": [int(x) for x in row[6].split(".")]}
    expected = local_guard.load_expected(plan["expected_local_profile"])
    observation = _profile_observation(torch, importlib.metadata, nvml_view,
                                       source_root)
    observation["nvml_receipt_sha256"] = _sha(plan["nvml_receipt"])
    ls.set_local_profile(observation, expected)
    if local_guard.canonical_uuid(str(torch.cuda.get_device_properties(0).uuid)) != \
            local_guard.canonical_uuid(nvml_view["uuid"]):
        raise ValueError("B Torch/NVML UUID join differs")
    if observation["nvml_total_memory_mib"] != nvml_view["total_memory_mib"] or \
            observation["nvml_total_memory_mib"] != expected["total_memory_mib"]:
        raise ValueError("B NVML/expected memory join differs")
    source = si.validate_prepared_source(plan["source_manifest"])
    if source["counts"] != {"source_tensors": 1190,
                            "quantized_modules": 252,
                            "scale_entries": 21676032,
                            "frozen_biases": 108,
                            "nonquant_bf16_tensors": 182}:
        raise ValueError("B source counts differ")
    inputs = _load(plan["inputs_manifest"])
    if inputs.get("kind") != "J3_LOCAL_B_INVENTED_INPUTS" or \
            len(inputs["rows"]) != 8 or \
            any(len(r["input_ids"]) != 564 for r in inputs["rows"]):
        raise ValueError("B invented inputs differ")
    output = Path(plan["output_root"])
    output.mkdir(parents=True)
    if (torch.tensor([1.0], device="cuda:0") * 2).item() != 2.0:
        raise RuntimeError("B local CUDA health vector failed")
    torch.cuda.synchronize(0)
    torch.cuda.reset_peak_memory_stats(0)
    free_before, total_before = torch.cuda.mem_get_info(0)
    pre_model = {"schema": "j3-local-B-pre-model-profile-v1",
                 "profile": observation,
                 "profile_sha256": local_guard.profile_sha(observation),
                 "plan_sha256": _sha(plan_path),
                 "source_manifest_sha256": _sha(plan["source_manifest"]),
                 "inputs_manifest_sha256": _sha(plan["inputs_manifest"]),
                 "parent_packet_sha256": _sha(plan["parent_packet"]),
                 "free_gpu_bytes": int(free_before),
                 "total_gpu_bytes": int(total_before),
                 "runtime_before": observation["runtime_flags"],
                 "actual_checkpoint_loads": 0, "actual_FIT_gradients": 0,
                 "ready_for_fit": False}
    _write_new(output / "pre-model-profile.json", pre_model)
    pre_model_sha = _sha(output / "pre-model-profile.json")
    start = time.perf_counter()
    reader, bounds, manifest = si.load_prepared(plan["source_manifest"])
    from types import SimpleNamespace
    cfg = SimpleNamespace(**manifest["architecture"])
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    config = Qwen2Config(**cfg.__dict__)
    config._attn_implementation = "sdpa"
    built = ls.build_surrogate(
        lambda c: Qwen2ForCausalLM(c), config, reader, bounds, ls.PARENT_ID,
        target_device="cuda:0", rotary_factory=lambda c: Qwen2RotaryEmbedding(c))
    if built["counts"] != source["counts"]:
        raise ValueError("B built counts differ")
    model = built["model"]
    model.train()
    ls.configure_checkpointing(model)
    provider = SyntheticProvider(
        built, inputs, source["source_manifest_sha256"],
        plan["inputs_manifest_sha256"], local_guard.profile_sha(observation),
        _sha(plan["parent_packet"]), _sha(Path(__file__)),
        _object_sha({"sigma": 12.155303389461697, "teacher": 0.5,
                     "program": inputs["program"]}))
    trainer = te.Trainer(provider, str(output / "trial"),
                         str(Path(plan["allowed_root"])))
    trainer.create(plan["parent_packet"])
    result = trainer.run(provider.program, 1)
    torch.cuda.synchronize(0)
    runtime_after = _profile_observation(torch, importlib.metadata, nvml_view,
                                         source_root)
    if runtime_after["runtime_flags"] != observation["runtime_flags"]:
        raise ValueError("B runtime flags changed during proof")
    local_guard.validate_local_profile(observation, expected)
    snapshot = te.storage.read_snapshot(
        output / "trial", 1, provider.parent_np, provider.bounds_np)
    receipt = {"status": "PASS_LOCAL_INVENTED_B_ONE_UPDATE",
               "update": result, "counts": built["counts"],
               "profile": observation,
               "profile_sha256": local_guard.profile_sha(observation),
               "runtime_before": observation["runtime_flags"],
               "runtime_after": runtime_after["runtime_flags"],
               "plan_sha256": _sha(plan_path),
               "source_manifest_sha256": _sha(plan["source_manifest"]),
               "inputs_manifest_sha256": _sha(plan["inputs_manifest"]),
               "parent_packet_sha256": _sha(plan["parent_packet"]),
               "pre_model_receipt_sha256": pre_model_sha,
               "journal_sha256": _sha(output / "trial" / "journal.frames"),
               "snapshot_state_digest": snapshot["state_digest"],
               "timings": {"total_seconds": time.perf_counter() - start},
               "peak_cuda_allocated": int(torch.cuda.max_memory_allocated(0)),
               "peak_cuda_reserved": int(torch.cuda.max_memory_reserved(0)),
               "free_before": int(free_before), "total_before": int(total_before),
               "free_after": int(torch.cuda.mem_get_info(0)[0]),
               "host_maxrss": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
               "actual_parent_bytes": 0, "actual_FIT_gradients": 0,
               "invented_backwards": 8, "real_FIT_ceiling": 2048,
               "scientific_slot": False, "ready_for_fit": False}
    _write_new(output / "receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    plan = _load(args.prepare)
    if args.run:
        try:
            return run(args.prepare)
        except BaseException as exc:
            root = Path(plan.get("output_root", HERE / "failed-output"))
            root.mkdir(parents=True, exist_ok=True)
            failure = root / "failure"
            failure.mkdir(exist_ok=False)
            _write_new(failure / "receipt.json", {
                "status": "FAIL_LOCAL_INVENTED_B", "error": repr(exc),
                "traceback": traceback.format_exc(),
                "actual_parent_bytes": 0, "actual_FIT_gradients": 0,
                "ready_for_fit": False})
            raise
    try:
        return prepare(args.prepare)
    except BaseException as exc:
        prep = plan.get("prep", plan)
        root = Path(prep.get("output_root", HERE / "failed-prep"))
        root.mkdir(parents=True, exist_ok=True)
        failure = root / "failure"
        failure.mkdir(exist_ok=False)
        _write_new(failure / "receipt.json", {
            "status": "FAIL_LOCAL_B_CPU_PREP", "error": repr(exc),
            "traceback": traceback.format_exc(),
            "actual_GPU_model_calls": 0, "actual_checkpoint_loads": 0,
            "ready_for_fit": False})
        raise


if __name__ == "__main__":
    main()
