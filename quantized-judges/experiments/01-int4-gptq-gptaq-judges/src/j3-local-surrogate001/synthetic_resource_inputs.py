"""B-only synthetic resource inputs.

All tensors are invented.  No parent, FIT row, teacher target, checkpoint or
scientific slot is read.  Full-size generation is a separate, explicitly
approved CPU preparation phase; importing this module allocates nothing.
"""
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

SEED = 295
TEACHER_MARGIN = 0.5
SCALE_VALUE = 2.0 ** -10
QZERO_VALUE = -2004318072
SUFFIXES = {"CORRECT": [52320, 44840, 151645],
            "INCORRECT": [38439, 868, 44840, 151645]}
PROMPT_LENGTH = 564
PROMPT_COUNT = 8
PROGRAM = "A_COHERENCE_050"
SCHEDULE_METADATA_COUNT = 1200
EMBEDDING_DENOMINATOR = 5120.0
EMBEDDING_OFFSET = 500
QUANT_SUFFIXES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                  "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                  "mlp.down_proj")


def _sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def module_shapes(config):
    layers = int(config.num_hidden_layers)
    h = int(config.hidden_size)
    i = int(config.intermediate_size)
    head_dim = h // int(config.num_attention_heads)
    kv_dim = int(config.num_key_value_heads) * head_dim
    shapes = {"self_attn.q_proj": (h, h, True),
              "self_attn.k_proj": (h, kv_dim, True),
              "self_attn.v_proj": (h, kv_dim, True),
              "self_attn.o_proj": (h, h, False),
              "mlp.gate_proj": (h, i, False),
              "mlp.up_proj": (h, i, False),
              "mlp.down_proj": (i, h, False)}
    return layers, h, i, shapes


def full_architecture(config):
    return {
        "architectures": ["Qwen2ForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "hidden_act": "silu",
        "hidden_size": int(config.hidden_size),
        "initializer_range": 0.02,
        "intermediate_size": int(config.intermediate_size),
        "layer_types": ["full_attention"] * int(config.num_hidden_layers),
        "max_position_embeddings": 32768,
        "max_window_layers": 70,
        "model_type": "qwen2",
        "num_attention_heads": int(config.num_attention_heads),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_key_value_heads": int(config.num_key_value_heads),
        "pad_token_id": 151643,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 1000000.0,
                            "rope_type": "default"},
        "sliding_window": None,
        "tie_word_embeddings": True,
        "transformers_version": "5.20.2",
        "use_cache": False,
        "use_sliding_window": False,
        "vocab_size": int(config.vocab_size),
        "attn_implementation": "sdpa",
    }


def full_counts(config):
    layers, h, i, shapes = module_shapes(config)
    quant = layers * len(QUANT_SUFFIXES)
    scale_entries = sum((k // 128) * n for k, n, _ in shapes.values()) * layers
    frozen_biases = sum(1 for _, _, bias in shapes.values() if bias) * layers
    nonquant = 1 + 1 + 2 * layers + frozen_biases
    return {"source_tensors": quant * 4 + nonquant,
            "quantized_modules": quant, "scale_entries": scale_entries,
            "frozen_biases": frozen_biases,
            "nonquant_bf16_tensors": nonquant}


def make_prompts(seed=SEED, count=PROMPT_COUNT, length=PROMPT_LENGTH,
                 vocab=151936):
    if count != 8 or length != 564:
        raise ValueError("invented prompt shape is frozen at 8x564")
    return [[(seed + 1000 * i + 37 * j) % vocab for j in range(length)]
            for i in range(count)]


def schedule_metadata(seed=SEED):
    """1200 schema-compatible IDs; only the first eight are ever executed."""
    executed = [f"INVENTED-{i:02d}" for i in range(8)]
    metadata = [f"INVENTED-META-{i:04d}" for i in range(8, SCHEDULE_METADATA_COUNT)]
    return executed + metadata


def input_manifest(vocab=151936, seed=SEED):
    prompts = make_prompts(seed, vocab=vocab)
    rows = [{"item_id": f"INVENTED-{i:02d}", "input_ids": prompt,
             "teacher_margin": TEACHER_MARGIN} for i, prompt in enumerate(prompts)]
    body = {"kind": "J3_LOCAL_B_INVENTED_INPUTS",
            "program": PROGRAM, "seed": seed, "rows": rows,
            "schedule_ids": schedule_metadata(seed),
            "executed_schedule_prefix": 8,
            "suffixes": SUFFIXES, "prompt_length": PROMPT_LENGTH,
            "max_sequence_positions": PROMPT_LENGTH + max(map(len, SUFFIXES.values())),
            "actual_parent_bytes": 0, "actual_FIT_targets": 0,
            "scientific_slot": False, "ready_for_fit": False}
    body["inputs_sha256"] = _sha_bytes(_canonical(body))
    return body


def _module_tensors(k, n, chunk_rows=128):
    import torch
    if k % 128 or n % 64 or chunk_rows % 8:
        raise ValueError("invented quant shape/chunk family differs")
    packed = torch.empty((k // 8, n), dtype=torch.int64)
    for start in range(0, k, chunk_rows):
        rows = min(chunk_rows, k - start)
        idx = (torch.arange(start * n, (start + rows) * n,
                            dtype=torch.int64).reshape(rows, n) % 16)
        block = torch.zeros((rows // 8, n), dtype=torch.int64)
        for shift in range(8):
            block |= idx[shift::8] << (4 * shift)
        packed[start // 8:(start + rows) // 8] = block
    return {
        "qweight": packed.to(torch.int32),
        "qzeros": torch.full((k // 128, n // 8), QZERO_VALUE,
                             dtype=torch.int32),
        "g_idx": (torch.arange(k, dtype=torch.int32) // 128),
        "scales": torch.full((k // 128, n), SCALE_VALUE, dtype=torch.float16),
    }


def _misc_tensors(config):
    import torch
    layers, h, _, shapes = module_shapes(config)
    out = {"model.embed_tokens.weight": None,
           "model.norm.weight": torch.ones(h, dtype=torch.bfloat16)}
    for layer in range(layers):
        for norm in ("input_layernorm", "post_attention_layernorm"):
            out[f"model.layers.{layer}.{norm}.weight"] = torch.ones(
                h, dtype=torch.bfloat16)
        for suffix, (_, n, bias) in shapes.items():
            if bias:
                out[f"model.layers.{layer}.{suffix}.bias"] = torch.zeros(
                    n, dtype=torch.bfloat16)
    return out


def _embedding_chunks(config, seed, chunk_rows):
    """Exact bounded formula, no RNG: values in [-0.1, 0.0998]."""
    import torch
    _, h, _, _ = module_shapes(config)
    v = int(config.vocab_size)
    chunks = []
    for start in range(0, v, chunk_rows):
        rows = min(chunk_rows, v - start)
        idx = torch.arange(start * h, (start + rows) * h,
                           dtype=torch.int64).reshape(rows, h)
        block = (((idx * 37 + seed) % 1000) - EMBEDDING_OFFSET)
        block = (block.to(torch.float32) / EMBEDDING_DENOMINATOR).bfloat16()
        chunks.append((start, block))
    return chunks


def make_reader(config, seed=SEED, chunk_rows=128):
    """Small/full in-memory reader; full execution is not performed by tests."""
    import torch
    layers, h, i, shapes = module_shapes(config)
    reader, bounds, tensor_hashes = {}, {}, {}
    for layer in range(layers):
        for suffix, (k, n, _) in shapes.items():
            name = f"model.layers.{layer}.{suffix}"
            for key, tensor in _module_tensors(k, n, chunk_rows).items():
                reader[f"{name}.{key}"] = tensor
                tensor_hashes[f"{name}.{key}"] = _sha_bytes(
                    tensor.contiguous().view(torch.uint8).numpy().tobytes())
            parent = reader[f"{name}.scales"]
            bounds[f"{name}.scales"] = _bounds(parent)
    for key, tensor in _misc_tensors(config).items():
        if key == "model.embed_tokens.weight":
            continue
        reader[key] = tensor
        tensor_hashes[key] = _sha_bytes(
            tensor.contiguous().view(torch.uint8).numpy().tobytes())
    embed = torch.cat([block for _, block in
                       _embedding_chunks(config, seed, chunk_rows)], dim=0)
    reader["model.embed_tokens.weight"] = embed
    tensor_hashes["model.embed_tokens.weight"] = _sha_bytes(
        embed.contiguous().view(torch.uint8).numpy().tobytes())
    manifest = {"kind": "J3_LOCAL_B_SYNTHETIC_SOURCE_MANIFEST",
                "seed": seed, "chunk_rows": chunk_rows,
                "counts": full_counts(config), "tensor_hashes": tensor_hashes,
                "source_tensors": len(reader),
                "actual_parent_bytes": 0, "actual_FIT_targets": 0,
                "ready_for_fit": False}
    manifest["source_manifest_sha256"] = _sha_bytes(_canonical(manifest))
    return reader, bounds, manifest


def _bounds(parent):
    import scale_core as sc
    return sc.make_bounds(parent)


class PreparedReader:
    """Logical reader over retained per-module/chunk safetensors files."""
    def __init__(self, manifest_path):
        self.root = Path(manifest_path).parent
        self.manifest = json.loads(Path(manifest_path).read_text())
        self.index = self.manifest["tensor_index"]
        self.embedding = self.manifest["embedding_chunks"]
        self._keys = set(self.index) | {"model.embed_tokens.weight"}

    def keys(self):
        return set(self._keys)

    def get_tensor(self, name):
        from safetensors import safe_open
        import torch
        if name == "model.embed_tokens.weight":
            parts = []
            for entry in self.embedding:
                with safe_open(str(self.root / entry["path"]),
                               framework="pt", device="cpu") as f:
                    parts.append(f.get_tensor(entry["key"]))
            return torch.cat(parts, dim=0)
        entry = self.index[name]
        with safe_open(str(self.root / entry["path"]),
                       framework="pt", device="cpu") as f:
            return f.get_tensor(entry["key"])


def _file_meta(path):
    return {"size": int(path.stat().st_size), "sha256": _sha_file(path)}


def _manifest_self_sha(manifest):
    body = {k: v for k, v in manifest.items() if k != "source_manifest_sha256"}
    return _sha_bytes(_canonical(body))


def _tensor_meta(value):
    import torch
    return {"sha256": _sha_bytes(
                value.contiguous().view(torch.uint8).numpy().tobytes()),
            "dtype": str(value.dtype).replace("torch.", ""),
            "shape": list(value.shape)}


def prepare_source(output_dir, config, seed=SEED, chunk_rows=128,
                   approved=False):
    """Retain synthetic payload + manifest.  Full-size requires explicit approval."""
    import torch
    from safetensors.torch import save_file
    if not approved:
        raise ValueError("synthetic full-source preparation is not approved")
    root = Path(output_dir)
    if root.exists():
        raise ValueError("synthetic source root already exists")
    root.mkdir(parents=True)
    layers, h, i, shapes = module_shapes(config)
    index, files, parent_packet = {}, {}, {}
    for layer in range(layers):
        for suffix, (k, n, _) in shapes.items():
            name = f"model.layers.{layer}.{suffix}"
            tensors = _module_tensors(k, n, chunk_rows)
            path = f"module-{layer:02d}-{suffix.replace('.', '-')}.safetensors"
            save_file({key: value.contiguous() for key, value in tensors.items()},
                      str(root / path))
            files[path] = _file_meta(root / path)
            for key, value in tensors.items():
                logical = f"{name}.{key}"
                index[logical] = {"path": path, "key": key, **_tensor_meta(value)}
            parent_packet[f"{name}.scales"] = tensors["scales"]
    misc = _misc_tensors(config)
    misc.pop("model.embed_tokens.weight")
    save_file({key: value.contiguous() for key, value in misc.items()},
              str(root / "misc.safetensors"))
    files["misc.safetensors"] = _file_meta(root / "misc.safetensors")
    for key, value in misc.items():
        index[key] = {"path": "misc.safetensors", "key": key,
                      **_tensor_meta(value)}
    embedding = []
    for number, (start, block) in enumerate(
            _embedding_chunks(config, seed, chunk_rows)):
        path = f"embedding-{number:03d}.safetensors"
        key = f"model.embed_tokens.weight.chunk{number:03d}"
        save_file({key: block.contiguous()}, str(root / path))
        files[path] = _file_meta(root / path)
        embedding.append({"path": path, "key": key, "start": start,
                          "rows": int(block.shape[0]),
                          "shape": list(block.shape), "dtype": "bfloat16",
                          **_file_meta(root / path)})
    save_file({key: value.contiguous() for key, value in parent_packet.items()},
              str(root / "parent-scales.safetensors"))
    files["parent-scales.safetensors"] = _file_meta(
        root / "parent-scales.safetensors")
    architecture = full_architecture(config)
    manifest = {"kind": "J3_LOCAL_B_SYNTHETIC_SOURCE_MANIFEST",
                "seed": seed, "chunk_rows": chunk_rows,
                "embedding_formula":
                    "((idx*37+seed)%1000-500)/5120 bfloat16, idx=global row*h+col",
                "architecture": architecture,
                "counts": full_counts(config), "tensor_index": index,
                "files": files, "embedding_chunks": embedding,
                "parent_packet": {"path": "parent-scales.safetensors",
                                  "tensors": len(parent_packet),
                                  **_file_meta(root / "parent-scales.safetensors")},
                "source_tensors": len(index) + 1,
                "actual_parent_bytes": 0, "actual_FIT_targets": 0,
                "ready_for_fit": False}
    manifest["source_manifest_sha256"] = _manifest_self_sha(manifest)
    (root / "source-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def _safe_rel(root, rel):
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or \
            ".." in Path(rel).parts:
        raise ValueError("synthetic source path is not confined")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("synthetic source path escapes/symlink")
    return path


def validate_prepared_source(manifest_path):
    import torch
    from safetensors import safe_open
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("kind") != "J3_LOCAL_B_SYNTHETIC_SOURCE_MANIFEST":
        raise ValueError("synthetic source manifest kind differs")
    if manifest.get("actual_parent_bytes") != 0 or \
            manifest.get("actual_FIT_targets") != 0:
        raise ValueError("synthetic source claims actual parent/FIT bytes")
    if manifest.get("source_manifest_sha256") != _manifest_self_sha(manifest):
        raise ValueError("synthetic source manifest self-hash differs")
    arch = manifest.get("architecture", {})
    expected_arch = full_architecture(SimpleNamespace(
        num_hidden_layers=36, hidden_size=2048, intermediate_size=11008,
        num_attention_heads=16, num_key_value_heads=2, vocab_size=151936))
    if arch != expected_arch:
        raise ValueError("synthetic architecture differs from frozen B")
    if manifest.get("counts") != {"source_tensors": 1190,
                                  "quantized_modules": 252,
                                  "scale_entries": 21676032,
                                  "frozen_biases": 108,
                                  "nonquant_bf16_tensors": 182}:
        raise ValueError("synthetic source counts differ")
    root = Path(manifest_path).parent
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) != 252 + 1 + \
            len(manifest.get("embedding_chunks", [])) + 1:
        raise ValueError("synthetic file manifest differs")
    for rel, entry in files.items():
        path = _safe_rel(root, rel)
        if not path.is_file() or path.stat().st_size != entry["size"] or \
                _sha_file(path) != entry["sha256"]:
            raise ValueError(f"synthetic payload file differs: {rel}")
    index = manifest.get("tensor_index")
    if not isinstance(index, dict) or len(index) != 1189:
        raise ValueError("synthetic tensor index differs")
    for name, entry in index.items():
        path = _safe_rel(root, entry["path"])
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if entry["key"] not in f.keys():
                raise ValueError(f"synthetic tensor missing: {name}")
            value = f.get_tensor(entry["key"])
        if list(value.shape) != entry["shape"] or \
                str(value.dtype).replace("torch.", "") != entry["dtype"]:
            raise ValueError(f"synthetic tensor shape/dtype differs: {name}")
        if _sha_bytes(value.contiguous().view(torch.uint8).numpy().tobytes()) != \
                entry["sha256"]:
            raise ValueError(f"synthetic tensor bytes differ: {name}")
    chunks = manifest.get("embedding_chunks", [])
    start = 0
    for entry in chunks:
        path = _safe_rel(root, entry["path"])
        if entry["start"] != start or entry["rows"] <= 0 or \
                entry["shape"] != [entry["rows"], 2048] or \
                entry["dtype"] != "bfloat16":
            raise ValueError("synthetic embedding chunk metadata differs")
        if path.stat().st_size != entry["size"] or \
                _sha_file(path) != entry["sha256"]:
            raise ValueError("synthetic embedding chunk file differs")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            value = f.get_tensor(entry["key"])
        if list(value.shape) != entry["shape"] or value.dtype != torch.bfloat16:
            raise ValueError("synthetic embedding chunk tensor differs")
        start += entry["rows"]
    if start != 151936:
        raise ValueError("synthetic embedding row count differs")
    parent = manifest.get("parent_packet", {})
    path = _safe_rel(root, parent["path"])
    if parent.get("tensors") != 252 or path.stat().st_size != parent["size"] or \
            _sha_file(path) != parent["sha256"]:
        raise ValueError("synthetic parent packet differs")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if len(f.keys()) != 252:
            raise ValueError("synthetic parent packet count differs")
        for key in f.keys():
            value = f.get_tensor(key)
            if value.dtype != torch.float16 or \
                    not bool((value == SCALE_VALUE).all()):
                raise ValueError("synthetic parent scale differs")
    if manifest.get("source_tensors") != len(index) + 1:
        raise ValueError("synthetic source tensor count differs")
    return manifest


def load_prepared(manifest_path):
    import scale_core as sc
    manifest = validate_prepared_source(manifest_path)
    reader = PreparedReader(manifest_path)
    bounds = {}
    for name in reader.keys():
        if name.endswith(".scales"):
            bounds[name] = sc.make_bounds(reader.get_tensor(name))
    return reader, bounds, manifest
