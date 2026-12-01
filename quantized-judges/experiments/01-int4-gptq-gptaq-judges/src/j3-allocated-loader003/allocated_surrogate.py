"""Meta-initialized Qwen2 surrogate builder with canonical packed quant linears."""
import functools
import hashlib
import importlib.metadata
import inspect
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CODE = ROOT.parent
for candidate in (CODE / "j3-scale-core001", CODE / "j3-quant-linear001"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import scale_core as sc
import quant_linear as ql
import allocation_guard as allocation

_ALLOCATION_RECEIPT = None
_ALLOCATION_OBSERVATION = None


def set_allocation_observation(obs):
    """Worker-supplied raw observation; no environment/CUDA inference here."""
    global _ALLOCATION_RECEIPT, _ALLOCATION_OBSERVATION
    receipt = allocation.validate(obs)
    _ALLOCATION_RECEIPT = receipt
    _ALLOCATION_OBSERVATION = obs
    return receipt


def _require_allocation():
    if _ALLOCATION_RECEIPT is None or _ALLOCATION_OBSERVATION is None:
        raise RuntimeError("current cs003 single-GPU allocation observation is missing")
    try:
        again = allocation.validate(_ALLOCATION_OBSERVATION)
        job = os.environ.get("SLURM_JOB_ID", "")
        if not job or job != _ALLOCATION_RECEIPT["job_id"]:
            raise ValueError("live Slurm job differs from allocation receipt")
        if os.environ.get("SLURMD_NODENAME") != "cs003":
            raise ValueError("live node name is not exactly cs003")
        nodelist = os.environ.get("SLURM_JOB_NODELIST", os.environ.get("SLURM_NODELIST", ""))
        if nodelist != "cs003":
            raise ValueError("live Slurm nodelist is not exactly one cs003 node")
        plan = os.environ.get("J3_STAGE_PLAN_SHA256", "")
        source = os.environ.get("J3_STAGE_SOURCE_MANIFEST_SHA256", "")
        for label, value in (("stage plan", plan), ("source manifest", source)):
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"external {label} hash is missing/invalid")
        if plan != _ALLOCATION_RECEIPT["stage_plan_sha256"]:
            raise ValueError("external stage plan hash differs from allocation receipt")
        if source != _ALLOCATION_RECEIPT["source_manifest_sha256"]:
            raise ValueError("external source manifest hash differs from allocation receipt")
        raw = os.environ.get("SLURM_JOB_GPUS", "")
        parts = [p for p in raw.split(",") if p]
        if len(parts) != 1 or not parts[0].isdigit() or not 0 <= int(parts[0]) <= 3:
            raise ValueError("live Slurm allocation is not exactly one physical GPU")
        if int(parts[0]) != _ALLOCATION_RECEIPT["physical_index"]:
            raise ValueError("live physical allocation differs from receipt")
        if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
            raise ValueError("live CUDA visibility is not exactly one logical device")
        live_uuid = str(torch.cuda.get_device_properties(0).uuid)
        if live_uuid != _ALLOCATION_RECEIPT["uuid"]:
            raise ValueError("live CUDA UUID differs from allocated UUID")
    except ValueError as exc:
        raise RuntimeError(f"allocation binding failed: {exc}") from exc
    if again != _ALLOCATION_RECEIPT:
        raise RuntimeError("allocation binding changed during loader/checkpoint use")
    return _ALLOCATION_RECEIPT

QUANT_SUFFIXES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                  "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                  "mlp.down_proj")
PARENT_ID = "bd6f58457096de133f878cbc3abca71746d93a3f94b4783b61712829a8307978"
PAYLOAD_SHA = "3634eeed8c216bdd9aef1dbc868940706c1af4ebc3878ea93f078460b96127c1"
BOUNDS_SHA = "bfd291ff2ab18d0b3fa3f20613b3a578a8649de65ca669de0d066e30c86f71b2"
SCALE_CORE_SHA = "cf56f7d85c674c969f7de115cc150b73ca1029a340bbcf4439ba81f44f3b37b0"
QUANT_LINEAR_SHA = "3cc7a228c6df352cd4edcdb9dce117c12f19384a419ec916dedfa74486904ba7"
CAUSAL_SCORE_SHA = "15f839b8dc84fb0151ed18c65c96ad684470acaa0e68f447d23aa4f5baeed6b0"
PARENT_FILEMAP = {
    "chat_template.jinja": (2507, "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"),
    "config.json": (2886, "1ec626722135c024ceb15137165a5a3407c7f5908e90b84fd8496f37378e070a"),
    "generation_config.json": (243, "5118a1c1ab42e0bb70e8033b5c89140fc003c0156957b95975270ace4146a3fb"),
    "model.safetensors": (2067756632, PARENT_ID),
    "quant_log.csv": (13431, "f275dc355b9c4901277613635e1727d76bec5fad587268ea21e9f43093d2a8a2"),
    "quantize_config.json": (1215, "19421b127af84b780ff9d5ff5e0bcecfbdc5b2efe4d59b2cf74e7d5258c220e6"),
    "tokenizer.json": (11421892, "3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8"),
    "tokenizer_config.json": (695, "a7aaa6f49c3ef0c5b366c764c7e0b6ac857464c79617ab38aa15ae88eebda97f"),
}
SOURCE_PINS = {
    "transformers": {
        "transformers/models/qwen2/modeling_qwen2.py": "1ca484d22356b2efd13ce03faaad818a5fe95d6b374a2192a90709d87b0ec463",
        "transformers/modeling_layers.py": "30fb87c5ddbd6634fdd8cb483441d3a94cd9eafe223c45908e35254702516dc2",
        "transformers/modeling_utils.py": "553412f58334f65abba617f3b344828698dbf63615e109159fd03dafd3422d38",
    },
    "torch": {
        "torch/utils/checkpoint.py": "86a3d3ce928f5e302996e5a4f185dd47d42bdfe55021355cec90c37259b89887",
    },
}


def _quant_names(config):
    n = int(config.num_hidden_layers)
    return [f"model.layers.{i}.{suffix}" for i in range(n) for suffix in QUANT_SUFFIXES]


def _set_submodule(model, name, module):
    parent_name, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, attr, module)


def _set_frozen(model, name, tensor, device):
    parent_name, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    tensor = tensor.to(device=device)
    if tensor.is_floating_point() and not bool(torch.all(torch.isfinite(tensor))):
        raise ValueError(f"frozen tensor must be finite: {name}")
    current = parent._parameters.get(attr) if attr in parent._parameters else None
    if current is not None:
        if tuple(current.shape) != tuple(tensor.shape):
            raise ValueError(f"frozen destination shape differs: {name}")
        parent._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
    elif attr in parent._buffers:
        if parent._buffers[attr] is not None and tuple(parent._buffers[attr].shape) != tuple(tensor.shape):
            raise ValueError(f"frozen buffer shape differs: {name}")
        parent._buffers[attr] = tensor
    else:
        raise ValueError(f"source tensor has no destination: {name}")


def _move_binding(binding_cpu, device):
    """Transfer a CPU-validated binding without recomputing logs on target."""
    moved = object.__new__(sc.BoundBinding)
    moved.parent = binding_cpu.parent.to(device=device)
    moved.bounds = {k: v.to(device=device) for k, v in binding_cpu.bounds.items()}
    return moved


class QuantScaleLinear(nn.Module):
    def __init__(self, in_features, out_features, qweight, qzeros, g_idx, parent,
                 bias, binding, device="cpu"):
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
        dev = torch.device(device)
        self.register_buffer("qweight", qweight.to(dev).clone(), persistent=True)
        self.register_buffer("qzeros", qzeros.to(dev).clone(), persistent=True)
        self.register_buffer("g_idx", g_idx.to(dev).clone(), persistent=True)
        self.register_buffer("parent", parent.to(dev).clone(), persistent=True)
        self.a = nn.Parameter(torch.zeros(parent.shape, dtype=torch.float32, device=dev))
        self.binding = binding
        if bias is None:
            self.register_buffer("bias", None, persistent=True)
        else:
            self.register_buffer("bias", bias.to(dev).clone(), persistent=True)

    def effective(self):
        return sc.ste_effective_scale(self.parent, self.a, self.binding)

    def forward(self, x):
        return ql.quant_linear(x, self.effective(), self.qweight,
                               self.qzeros, self.g_idx, self.bias)


def _reader_get(reader, name):
    if hasattr(reader, "get_tensor"):
        return reader.get_tensor(name)
    return reader[name]


def _reader_keys(reader):
    if hasattr(reader, "keys"):
        return set(reader.keys())
    return set(reader)


def _is_persistent(model, name):
    parent_name, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    return attr not in getattr(parent, "_non_persistent_buffers_set", set())


def _validate_quant_source(name, qweight, qzeros, g_idx, parent, binding):
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise ValueError(f"{name}: qweight/qzeros must be int32")
    if g_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name}: g_idx dtype")
    if parent.dtype != torch.float16 or parent.ndim != 2:
        raise ValueError(f"{name}: parent must be FP16 2D")
    if not bool(torch.all(torch.isfinite(parent))) or bool(torch.any(parent <= 0)):
        raise ValueError(f"{name}: parent must be positive finite")
    k = g_idx.numel()
    n = parent.shape[1]
    if qweight.shape != (k // 8, n) or qzeros.shape != (k // 128, n // 8):
        raise ValueError(f"{name}: packed shapes")
    if not torch.equal(g_idx.to(torch.int64), torch.arange(k, device=g_idx.device) // 128):
        raise ValueError(f"{name}: g_idx must be floor(k/128)")
    shifts = torch.arange(0, 32, 4, device=qzeros.device, dtype=torch.int64)
    if not bool(torch.all(((qzeros.to(torch.int64)[..., None] >> shifts) & 15) == 8)):
        raise ValueError(f"{name}: qzeros must be all 8")
    sc.validate_bounds(parent, binding.bounds)


def build_surrogate(factory, config, reader, bounds_packet, parent_identity,
                    target_device="cpu", source_sha=None, rotary_factory=None,
                    rotary_name="model.rotary_emb"):
    """Generic CPU-testable builder; production wrapper fixes real constants."""
    if parent_identity != PARENT_ID:
        raise ValueError("parent identity differs from the frozen parent")
    if source_sha is not None and source_sha != PAYLOAD_SHA:
        raise ValueError("source payload SHA differs")
    device = torch.device(target_device)
    with torch.device("meta"):
        model = factory(config)
    for p in model.parameters():
        p.requires_grad_(False)
    quant_names = _quant_names(config)
    expected = set()
    for name in quant_names:
        linear = model.get_submodule(name)
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"{name}: expected nn.Linear")
        expected |= {f"{name}.qweight", f"{name}.qzeros",
                     f"{name}.g_idx", f"{name}.scales"}
        if linear.bias is not None:
            expected.add(f"{name}.bias")
    for name, _ in model.named_parameters():
        if name == "lm_head.weight" and getattr(config, "tie_word_embeddings", False):
            continue
        if not any(name == q + ".weight" for q in quant_names):
            expected.add(name)
    for name, _ in model.named_buffers():
        if (not any(name.startswith(q + ".") for q in quant_names)
                and _is_persistent(model, name)):
            expected.add(name)
    if _reader_keys(reader) != expected:
        raise ValueError("source keys differ from exact consumed set")
    for name in quant_names:
        linear = model.get_submodule(name)
        qweight = _reader_get(reader, f"{name}.qweight")
        qzeros = _reader_get(reader, f"{name}.qzeros")
        g_idx = _reader_get(reader, f"{name}.g_idx")
        parent = _reader_get(reader, f"{name}.scales")
        key = f"{name}.scales"
        packet = bounds_packet.get(key)
        if not isinstance(packet, dict):
            raise ValueError(f"{name}: missing bounds packet")
        binding_cpu = sc.BoundBinding(parent)
        for k in ("L16", "U16", "alo", "ahi", "a0"):
            if not torch.equal(packet[k], binding_cpu.bounds[k]):
                raise ValueError(f"{name}: bounds packet differs from parent")
        if packet["L16"].dtype != torch.float16 or packet["alo"].dtype != torch.float32:
            raise ValueError(f"{name}: bounds packet dtypes differ")
        k, n = int(g_idx.numel()), int(parent.shape[1])
        if k != linear.in_features or n != linear.out_features:
            raise ValueError(f"{name}: K/N differ from original Linear")
        if k % 128 or n % 64 or parent.shape != (k // 128, n):
            raise ValueError(f"{name}: scale shape family differs")
        _validate_quant_source(name, qweight, qzeros, g_idx, parent, binding_cpu)
        bias = (_reader_get(reader, f"{name}.bias")
                if linear.bias is not None else None)
        if bias is not None and (bias.dtype != torch.bfloat16
                                 or bias.shape != (linear.out_features,)):
            raise ValueError(f"{name}: bias dtype/shape")
        binding = _move_binding(binding_cpu, device)
        module = QuantScaleLinear(linear.in_features, linear.out_features,
                                  qweight, qzeros, g_idx, binding.parent,
                                  bias, binding, device)
        _set_submodule(model, name, module)
    for name in sorted(expected):
        if any(name.startswith(q + ".") for q in quant_names):
            continue
        tensor = _reader_get(reader, name)
        if tensor.dtype != torch.bfloat16 and "rotary" not in name:
            raise ValueError(f"{name}: frozen source must be BF16")
        _set_frozen(model, name, tensor, device)
    if rotary_factory is not None:
        rotary = rotary_factory(config)
        rotary = rotary.to(device=device)
        _set_submodule(model, rotary_name, rotary)
    # Retie the head to the loaded embedding and assert the alias.
    embed = model.get_submodule("model.embed_tokens").weight
    head = model.get_submodule("lm_head")
    if head.weight is not embed:
        head.weight = embed
    if head.weight is not embed or head.weight.requires_grad:
        raise ValueError("tied frozen head alias failed")
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.device.type == "meta":
            raise ValueError(f"meta leftover: {name}")
        if tensor.device != device:
            raise ValueError(f"target-device mismatch: {name}")
        if name.endswith(".a"):
            if tensor.dtype != torch.float32:
                raise ValueError(f"a must be FP32: {name}")
        elif name.endswith(".parent"):
            if tensor.dtype != torch.float16:
                raise ValueError(f"parent must be FP16: {name}")
        elif name.endswith(".qweight") or name.endswith(".qzeros"):
            if tensor.dtype != torch.int32:
                raise ValueError(f"packed metadata must be int32: {name}")
        elif name.endswith(".g_idx"):
            if tensor.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"g_idx dtype: {name}")
        elif "rotary" in name:
            if tensor.dtype != torch.float32:
                raise ValueError(f"rotary buffers must be FP32: {name}")
        elif tensor.dtype != torch.bfloat16:
            raise ValueError(f"frozen tensor must be BF16: {name}")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    expected_a = {f"{name}.a" for name in quant_names}
    if trainable != expected_a:
        raise ValueError("trainable set must equal all quant a parameters")
    for name in quant_names:
        mod = model.get_submodule(name)
        if mod.binding.parent.device != device or not torch.equal(mod.binding.parent, mod.parent):
            raise ValueError(f"binding parent device/bits: {name}")
        for key, value in mod.binding.bounds.items():
            if value.device != device:
                raise ValueError(f"binding bounds device: {name}:{key}")
        if bool(torch.any(mod.binding.bounds["a0"] != 0)):
            raise ValueError(f"frozen a0 must be zero: {name}")
    a_map = {f"{name}.scales": model.get_submodule(name).a for name in quant_names}
    parent_map = {f"{name}.scales": model.get_submodule(name).parent for name in quant_names}
    bound_map = {f"{name}.scales": model.get_submodule(name).binding.bounds
                 for name in quant_names}
    if any(bool(torch.any(v != 0)) for v in a_map.values()):
        raise ValueError("latent a must initialize exactly zero")
    quant_count = len(quant_names)
    scale_entries = sum(v.numel() for v in parent_map.values())
    frozen_bias_count = sum(1 for name in quant_names
                            if model.get_submodule(name).bias is not None)
    packed_suffixes = (".qweight", ".qzeros", ".g_idx", ".scales")
    nonquant = [n for n in expected if not n.endswith(packed_suffixes)]
    return {"model": model, "a": a_map, "parent": parent_map, "bounds": bound_map,
            "quant_names": quant_names, "ready_for_fit": False,
            "trainable": [n for n, p in model.named_parameters() if p.requires_grad],
            "counts": {"source_tensors": len(expected),
                       "quantized_modules": quant_count,
                       "scale_entries": scale_entries,
                       "frozen_biases": frozen_bias_count,
                       "nonquant_bf16_tensors": len(nonquant)}}


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class _SafeReader:
    def __init__(self, paths):
        from safetensors import safe_open
        self.paths = [str(p) for p in paths]
        self._keys = set()
        for path in self.paths:
            with safe_open(path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                if self._keys & keys:
                    raise ValueError("duplicate source tensor key across files")
                self._keys |= keys

    def keys(self):
        return set(self._keys)

    def get_tensor(self, name):
        from safetensors import safe_open
        for path in self.paths:
            with safe_open(path, framework="pt", device="cpu") as f:
                if name in f.keys():
                    return f.get_tensor(name)
        raise KeyError(name)


def _verify_pinned_checkpoint_sources():
    _require_allocation()
    if os.environ.get("SLURM_JOB_ID") is None:
        raise RuntimeError("checkpoint source verification requires current Slurm job context")
    for dist, entries in SOURCE_PINS.items():
        distribution = importlib.metadata.distribution(dist)
        for rel, want in entries.items():
            path = Path(distribution.locate_file(rel)).resolve()
            if not path.is_file() or _sha_file(path) != want:
                raise RuntimeError(f"installed source pin differs: {dist}:{rel}")
    import torch
    from transformers.modeling_layers import GradientCheckpointingLayer
    from transformers.models.qwen2 import modeling_qwen2
    if not hasattr(modeling_qwen2, "Qwen2ForCausalLM"):
        raise RuntimeError("pinned Qwen2 source API missing")
    if _sha_file(inspect.getsourcefile(GradientCheckpointingLayer)) != SOURCE_PINS[
            "transformers"]["transformers/modeling_layers.py"]:
        raise RuntimeError("actual GradientCheckpointingLayer source differs")
    return GradientCheckpointingLayer


def _verify_bound_checkpoint_sources(setter):
    import torch
    setter_file = inspect.getsourcefile(inspect.unwrap(setter))
    checkpoint_file = inspect.getsourcefile(inspect.unwrap(torch.utils.checkpoint.checkpoint))
    if _sha_file(setter_file) != SOURCE_PINS["transformers"]["transformers/modeling_utils.py"]:
        raise RuntimeError("actual private setter source differs")
    if _sha_file(checkpoint_file) != SOURCE_PINS["torch"]["torch/utils/checkpoint.py"]:
        raise RuntimeError("actual checkpoint source differs")


def _hook_inventory(module):
    return (tuple(sorted(module._forward_hooks)),
            tuple(sorted(module._forward_pre_hooks)),
            tuple(sorted(getattr(module, "_require_grads_hooks", ()) or ())))


def configure_checkpointing(model, enabled=True):
    if getattr(model.config, "attention_dropout", None) not in (0, 0.0):
        raise ValueError("checkpointing requires attention_dropout=0")
    if getattr(model, "peft_config", None) is not None or getattr(
            model, "_hf_peft_config_loaded", False):
        raise ValueError("PEFT state is not supported")
    if getattr(model, "is_loaded_in_8bit", False) or getattr(model, "is_loaded_in_4bit", False):
        raise ValueError("offloaded quantized model is not supported")
    if type(enabled) is not bool:
        raise ValueError("enabled must be bool")
    layer_cls = _verify_pinned_checkpoint_sources()
    setter = getattr(model, "_set_gradient_checkpointing", None)
    if setter is None:
        raise ValueError("pinned private checkpoint setter missing")
    params = list(inspect.signature(setter).parameters)
    if params != ["enable", "gradient_checkpointing_func", "every_n_layers"]:
        raise ValueError("private checkpoint setter signature differs")
    import torch
    checkpoint_func = functools.partial(
        torch.utils.checkpoint.checkpoint, use_reentrant=False,
        preserve_rng_state=True)
    _verify_bound_checkpoint_sources(setter)
    embedding = model.get_input_embeddings()
    if getattr(model, "_require_grads_hook", None) is not None:
        raise ValueError("model has an existing input-require-grad hook")
    if getattr(model, "_require_grads_hooks", None):
        raise ValueError("model has existing input-require-grad hooks")
    if model.lm_head.weight is not embedding.weight:
        raise ValueError("head is not tied to embedding before configuration")
    before_hooks = _hook_inventory(embedding)
    if any(before_hooks):
        raise ValueError("input embedding already has hooks; use a fresh model")
    before_flags = {n: p.requires_grad for n, p in model.named_parameters()}
    before_names = set(before_flags)
    head_before = model.lm_head.weight
    model.train()
    setter(enable=enabled, gradient_checkpointing_func=checkpoint_func,
           every_n_layers=1)
    if _hook_inventory(embedding) != before_hooks:
        raise ValueError("checkpoint configuration changed input hook inventory")
    after_flags = {n: p.requires_grad for n, p in model.named_parameters()}
    if set(after_flags) != before_names:
        raise ValueError("checkpoint configuration changed parameter name set")
    if any(after_flags[n] != before_flags[n] for n in before_names):
        raise ValueError("checkpoint configuration changed parameter grad flags")
    if model.lm_head.weight is not head_before:
        raise ValueError("checkpoint configuration changed tied head")
    for layer in model.model.layers:
        if not isinstance(layer, layer_cls):
            raise ValueError("decoder layer is not pinned GradientCheckpointingLayer")
        if bool(layer.gradient_checkpointing) is not bool(enabled):
            raise ValueError("decoder layer checkpoint flag differs")
        if getattr(layer, "_gradient_checkpointing_func", None) is not checkpoint_func:
            raise ValueError("decoder layer checkpoint function differs")
        if layer._gradient_checkpointing_func.func is not torch.utils.checkpoint.checkpoint:
            raise ValueError("decoder layer checkpoint callable differs")
        if layer._gradient_checkpointing_func.keywords != {
                "use_reentrant": False, "preserve_rng_state": True}:
            raise ValueError("decoder layer checkpoint kwargs differ")
    if getattr(model, "gradient_checkpointing", None) not in (None, bool(enabled)):
        raise ValueError("model checkpoint flag differs")
    return {"enabled": bool(enabled), "use_reentrant": False,
            "preserve_rng_state": True, "every_n_layers": 1,
            "checkpoint_func": checkpoint_func, "training": True,
            "dropout": 0.0, "input_hooks_unchanged": True,
            "parameter_flags_unchanged": True}


def _raw_sha(tensor):
    t = tensor.detach().cpu().contiguous()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def _verify_parent_filemap(parent_dir):
    root = Path(parent_dir).resolve()
    files = {}
    for name, (size, digest) in PARENT_FILEMAP.items():
        raw = root / name
        if raw.is_symlink():
            raise RuntimeError(f"parent file is a symlink: {name}")
        path = raw.resolve()
        if not path.is_relative_to(root):
            raise RuntimeError(f"parent file escapes: {name}")
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(f"parent file missing/size differs: {name}")
        if _sha_file(path) != digest:
            raise RuntimeError(f"parent file SHA differs: {name}")
        files[name] = str(path)
    return root, files


def _verify_source_pins():
    for dist, entries in SOURCE_PINS.items():
        distribution = importlib.metadata.distribution(dist)
        for rel, want in entries.items():
            path = Path(distribution.locate_file(rel)).resolve()
            if not path.is_file() or _sha_file(path) != want:
                raise RuntimeError(f"installed source pin differs: {dist}:{rel}")


def _load_bounds_payload(bounds_packet_path, bounds_payload_path,
                         expected_packet_sha=BOUNDS_SHA,
                         expected_payload_sha=PAYLOAD_SHA,
                         expected_parent=PARENT_ID, expected_tensors=1008,
                         expected_modules=252, expected_entries=21676032):
    if _sha_file(bounds_packet_path) != expected_packet_sha:
        raise RuntimeError("bounds packet SHA differs")
    if _sha_file(bounds_payload_path) != expected_payload_sha:
        raise RuntimeError("bounds payload SHA differs")
    packet = json.loads(Path(bounds_packet_path).read_text(encoding="utf-8"))
    if (packet.get("parent_model_sha256") != expected_parent
            or packet.get("bounds_payload_sha256") != expected_payload_sha
            or packet.get("tensor_count") != expected_tensors
            or packet.get("parent_scale_tensors") != expected_modules
            or packet.get("parent_entries") != expected_entries):
        raise RuntimeError("bounds packet metadata differs from frozen contract")
    modules = packet.get("modules")
    if not isinstance(modules, list) or len(modules) != expected_modules:
        raise RuntimeError("bounds packet module count differs")
    names = [m.get("name") for m in modules]
    if len(set(names)) != expected_modules or any(not isinstance(n, str) for n in names):
        raise RuntimeError("bounds packet module names not unique")
    from safetensors import safe_open
    out = {}
    with safe_open(str(bounds_payload_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        expected = {f"{m['name']}.__bounds__.{k}" for m in modules
                    for k in ("L16", "U16", "alo", "ahi")}
        if keys != expected:
            raise RuntimeError("bounds payload keys differ from metadata")
        for m in modules:
            name, shape = m["name"], tuple(m["shape"])
            vals = {}
            for k, dtype in (("L16", torch.float16), ("U16", torch.float16),
                             ("alo", torch.float32), ("ahi", torch.float32)):
                t = f.get_tensor(f"{name}.__bounds__.{k}")
                if tuple(t.shape) != shape or t.dtype != dtype:
                    raise RuntimeError(f"bounds field shape/dtype: {name}:{k}")
                if _raw_sha(t) != m["endpoint_hashes"][k]:
                    raise RuntimeError(f"bounds field hash: {name}:{k}")
                vals[k] = t
            a0 = torch.zeros(shape, dtype=torch.float32)
            if _raw_sha(a0) != m["endpoint_hashes"]["a0"]:
                raise RuntimeError(f"bounds a0 hash: {name}")
            vals["a0"] = a0
            vals["__raw_sha256__"] = m["parent_scale_raw_sha256"]
            out[name] = vals
    return out


def load_surrogate(parent_dir=None, bounds_packet_path=None,
                   bounds_payload_path=None, target_device="cuda:0"):
    """Production loader; all guards precede lazy HF/CUDA imports."""
    _require_allocation()
    if os.environ.get("SLURM_JOB_ID") is None:
        raise RuntimeError("current SLURM_JOB_ID is required before HF import")
    if target_device != "cuda:0":
        raise RuntimeError("target device must be cuda:0")
    if parent_dir is None or bounds_packet_path is None or bounds_payload_path is None:
        raise RuntimeError("parent_dir/bounds packet/payload are required")
    import torch as _torch
    if not str(_torch.__version__).startswith("2.14.1"):
        raise RuntimeError("unsupported Torch runtime")
    if _torch.version.cuda not in ("13.0", "13.0.0"):
        raise RuntimeError("unsupported CUDA runtime")
    if importlib.metadata.version("transformers") != "5.20.2":
        raise RuntimeError("unsupported Transformers runtime")
    root, files = _verify_parent_filemap(parent_dir)
    _verify_source_pins()
    for core, want in ((Path(sc.__file__), SCALE_CORE_SHA),
                       (Path(ql.__file__), QUANT_LINEAR_SHA),
                       (CODE / "j3-causal-core001" / "causal_score.py", CAUSAL_SCORE_SHA)):
        if not core.is_file() or _sha_file(core) != want:
            raise RuntimeError(f"frozen core source differs: {core}")
    bounds = _load_bounds_payload(bounds_packet_path, bounds_payload_path)
    # Lazy pinned HF imports only after all stdlib/source guards.
    from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    config_json = json.loads((root / "config.json").read_text(encoding="utf-8"))
    config = Qwen2Config(**config_json)
    if (config.hidden_size, config.intermediate_size, config.num_hidden_layers,
            config.num_attention_heads, config.num_key_value_heads,
            config.vocab_size, config.tie_word_embeddings,
            config.attention_dropout) != (2048, 11008, 36, 16, 2, 151936, True, 0.0):
        raise RuntimeError("config differs from frozen Qwen2 profile")
    config._attn_implementation = "sdpa"
    reader = _SafeReader([files["model.safetensors"]])
    if len(reader.keys()) != 1190:
        raise RuntimeError("source tensor count differs from 1190")
    for name, meta in bounds.items():
        if _raw_sha(reader.get_tensor(name)) != meta["__raw_sha256__"]:
            raise RuntimeError(f"parent scale raw SHA differs: {name}")
    built = build_surrogate(
        lambda c: Qwen2ForCausalLM(c), config, reader, bounds, PARENT_ID,
        target_device=target_device, source_sha=PAYLOAD_SHA,
        rotary_factory=lambda c: Qwen2RotaryEmbedding(c))
    generation = GenerationConfig.from_dict(
        json.loads((root / "generation_config.json").read_text(encoding="utf-8")))
    expected_counts = {"source_tensors": 1190, "quantized_modules": 252,
                       "scale_entries": 21676032, "frozen_biases": 108,
                       "nonquant_bf16_tensors": 182}
    if built["counts"] != expected_counts:
        raise RuntimeError(f"built counts differ from frozen profile: {built['counts']}")
    built["generation_config"] = generation
    built["parent_identity"] = PARENT_ID
    built["source_files"] = dict(files)
    built["ready_for_fit"] = False
    return built
