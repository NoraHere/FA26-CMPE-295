"""Source-exact BF16 attention-bias derived export, independent of the FAILED raw GPTQ parent.
CPU export never fits, calibrates, repacks or forwards a model. All writes are new-only.
Ordinary quantize_record/quantize_accepted files are never rewritten or fabricated.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import stat
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

RUN_ID = "bias-derived-export-001"
ACCEPTANCE_KIND = "gptq_bf16_bias_export_acceptance"
HELPER_SHA = "2b5e2d8e26313ccdedd866a994b0a51d7ad163c60cb4877c1e24de94d2d8c93d"
BASELINE_SHA = "0a825b863dcbd426f9ed7e2227ba2af7c1083a34fe96821a3f5682b52ecbf814"
LOGICAL_PARAMETERS = 3085938688
CRITICAL_SOURCES = {"looper/gptq_processor.py": "9f1980325638a71a171d1faf4033d15020b68db183b3e9b6894bb1a68163820a",
                    "looper/stage_layer.py": "8b4719664a0fd3c6db099c81cdaa90cc2a0e28f8e15fdfa4312a7910c3054fc1",
                    "nn_modules/qlinear/__init__.py": "e693c0db74fd1a0475721d033fe4eaf4b5a01c53a60ead7ee83ea172ff0e3177",
                    "utils/model.py": "b0ae37d16aeb337d10de7517c9c5e7bb383785df182d9f9a974134c910323fb1"}
ORIGINAL_AUDITS = {"audit": "b4818ca9f06f02848ca3597bb2af2521d09310dc7f853dfa116fd0d9e68cc41a",
                   "addendum": "14ee974b57b8652eb9b00ca486487b238bb9ca6c19277732b7a3fe0ae6bea645",
                   "finite": "462fccd79e2c3a5a14055c5ec6eed4542d3a5978ae550b8dffe235f795089cd5"}
ORIGINAL_RAW_SHA = "18ef0594713a84c0f33a28b4fc6be2bdea2ba156d2e23e67470d97726560aba8"


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return sha_file(path)


def require_hash(path, expected):
    if not Path(path).is_file() or sha_file(path) != expected:
        raise AssertionError(f"missing/changed evidence: {Path(path).name}")


CLUSTER_ROOTS = ("/home", "/fs/atipa/home")


def _trusted_infrastructure_directory(path):
    facts = path.lstat()
    if not stat.S_ISDIR(facts.st_mode) or facts.st_uid != 0 or facts.st_mode & 0o022:
        raise AssertionError(f"unsafe real infrastructure directory {path}: uid={facts.st_uid} gid={facts.st_gid} mode={oct(stat.S_IMODE(facts.st_mode))}")


def _validate_cluster_alias(path, facts):
    """The only symlink exception: an exact root-owned administrative alias to the other real named root."""
    if os.name != "posix" or str(path) not in CLUSTER_ROOTS or facts.st_uid != 0:
        raise AssertionError(f"symlink component is not an approved root-owned cluster root: {path}")
    other = Path(CLUSTER_ROOTS[1] if str(path) == CLUSTER_ROOTS[0] else CLUSTER_ROOTS[0])
    literal = Path(os.readlink(path))
    target = literal if literal.is_absolute() else path.parent / literal
    if ".." in target.parts or Path(os.path.normpath(str(target))) != other:
        raise AssertionError(f"cluster root {path} has an unapproved/ambiguous direct target: {literal}")
    # lstat requires the direct target to be a REAL directory; this rules out chains and two-root cycles.
    for component in {other, *other.parents, *path.parents}:
        _trusted_infrastructure_directory(component)
    if path.resolve(strict=True) != other.resolve(strict=True) or not os.path.samefile(path, other):
        raise AssertionError(f"cluster roots do not resolve to the same real directory: {path}, {other}")


def _inspect_components(path, allow_missing):
    for component in reversed((path, *path.parents)):
        try:
            facts = component.lstat()
        except FileNotFoundError:
            if allow_missing:
                continue
            raise
        if stat.S_ISLNK(facts.st_mode):
            _validate_cluster_alias(component, facts)


def validated_path(path, must_exist=True):
    """Inspect lexical components BEFORE resolve, then the resolved components. No arbitrary allowlist/override."""
    lexical = Path(path)
    if ".." in lexical.parts:
        raise AssertionError("ambiguous '..' traversal is not permitted")
    lexical = lexical.absolute()
    _inspect_components(lexical, not must_exist)
    # Recheck the infrastructure alias even if this host's caller spelling names the real side of the pair.
    if os.name == "posix" and any(lexical == Path(root) or lexical.is_relative_to(Path(root)) for root in CLUSTER_ROOTS):
        for name in CLUSTER_ROOTS:
            root = Path(name)
            try:
                facts = root.lstat()
            except FileNotFoundError:
                continue  # ordinary non-cluster POSIX paths do not need an absent alternate root
            if stat.S_ISLNK(facts.st_mode):
                _validate_cluster_alias(root, facts)
    resolved = lexical.resolve(strict=must_exist)
    _inspect_components(resolved, not must_exist)
    return lexical, resolved


def safe_directory(path):
    _, p = validated_path(path)
    if not p.is_dir():
        raise AssertionError("checkpoint path is not a directory")
    return p


def file_manifest(directory):
    root = safe_directory(directory)
    out = {}
    for p in sorted(root.iterdir()):
        if p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1:
            raise AssertionError("checkpoint must contain regular, unaliased files only")
        out[p.name] = {"bytes": p.stat().st_size, "sha256": sha_file(p)}
    if not out:
        raise AssertionError("empty checkpoint")
    return out


def new_disjoint_output(path, protected):
    out, resolved = validated_path(path, must_exist=False)
    roots = [safe_directory(p) for p in protected]
    # lstat sees existing and dangling symlink leaves, unlike exists(). Reject BEFORE mkdir or failure-record writes.
    try:
        out.lstat()
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("output already exists (including a symlink leaf)")
    if any(resolved.is_relative_to(root) or root.is_relative_to(resolved) for root in roots):
        raise AssertionError("output must be new, unaliased and disjoint from every protected source/model/parent")
    return out


def load_helper(path):
    path = Path(path).resolve(strict=True)
    require_hash(path, HELPER_SHA)
    baseline = path.parent / "judge_baseline_001.py"
    require_hash(baseline, BASELINE_SHA)
    existing = sys.modules.get("judge_baseline_001")
    if existing is not None and Path(existing.__file__).resolve() != baseline:
        raise RuntimeError("different baseline helper already imported; use a fresh process")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("bias_export_frozen_int4", path)
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    return q


def bias_shapes(config, n_layers=36):
    h, heads, kv = config["hidden_size"], config["num_attention_heads"], config["num_key_value_heads"]
    hd = config.get("head_dim") or h // heads
    return {f"model.layers.{layer}.self_attn.{name}_proj.bias": [heads * hd if name == "q" else kv * hd]
            for layer in range(n_layers) for name in ("q", "k", "v")}


def tensor_fact(tensor):
    import torch
    cpu = tensor.detach().contiguous()
    if cpu.device.type != "cpu":
        raise AssertionError("serializer/native observer hashing requires an explicit CPU copy")
    return {"dtype": str(cpu.dtype), "shape": list(cpu.shape), "raw_sha256": hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "payload_bytes": cpu.numel() * cpu.element_size()}


def _pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise AssertionError("duplicate safetensors header key")
        d[k] = v
    return d


def checkpoint_headers(directory):
    """Reject duplicate names, header metadata changes and inconsistent index/payload totals."""
    from safetensors import safe_open
    root, tensors, metadata = safe_directory(directory), {}, {}
    for path in sorted(root.glob("*.safetensors")):
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise AssertionError("invalid safetensors header")
            length = struct.unpack("<Q", length_bytes)[0]
            if length > 100 * 1024 * 1024:
                raise AssertionError("unreasonably large safetensors header")
            header = json.loads(stream.read(length), object_pairs_hook=_pairs)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            metadata[path.name] = f.metadata()
            for name in f.keys():
                if name in tensors:
                    raise AssertionError("duplicate tensor across shards")
                item = header[name]
                begin, end = item["data_offsets"]
                tensors[name] = {"file": path.name, "dtype": item["dtype"], "shape": item["shape"], "payload_bytes": end - begin}
        if path.stat().st_size != 8 + length + max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0):
            raise AssertionError("safetensors file/payload size mismatch")
    if not tensors:
        raise AssertionError("checkpoint contains no safetensors tensors")
    index = root / "model.safetensors.index.json"
    if index.exists():
        idx = read_json(index)
        if idx.get("weight_map") != {n: t["file"] for n, t in tensors.items()}:
            raise AssertionError("checkpoint index mapping differs from actual tensor keys/shards")
        if idx.get("metadata", {}).get("total_size") != sum(t["payload_bytes"] for t in tensors.values()):
            raise AssertionError("checkpoint index total_size differs from actual tensor payload")
    return tensors, metadata


def read_tensor(directory, headers, name):
    from safetensors import safe_open
    with safe_open(str(Path(directory) / headers[name]["file"]), framework="pt", device="cpu") as stream:
        return stream.get_tensor(name)


def check_bias(raw, source, shape):
    import torch
    if raw.dtype != torch.float16 or source.dtype != torch.bfloat16 or list(raw.shape) != shape or list(source.shape) != shape:
        raise AssertionError("only expected F16 raw/source BF16 attention bias shapes are allowed")
    if not torch.isfinite(raw).all() or not torch.isfinite(source).all():
        raise AssertionError("nonfinite source/raw bias")
    if tensor_fact(raw)["raw_sha256"] != tensor_fact(source.to(torch.float16))["raw_sha256"]:
        raise AssertionError("raw F16 bias is not exactly the source BF16.to(F16) bits")
    delta = (source.float() - raw.to(torch.bfloat16).float()).abs()
    return {"source": tensor_fact(source), "raw": tensor_fact(raw), "cast_back_changed_values": int(torch.count_nonzero(delta)),
            "cast_back_max_absolute": float(delta.max()), "source_min": float(source.min()), "source_max": float(source.max()),
            "raw_min": float(raw.min()), "raw_max": float(raw.max())}


def compare_checkpoints(raw_dir, source_dir, derived_dir, shapes):
    raw_headers, raw_metadata = checkpoint_headers(raw_dir)
    source_headers, _ = checkpoint_headers(source_dir)
    derived_headers, derived_metadata = checkpoint_headers(derived_dir)
    if set(raw_headers) != set(derived_headers) or raw_metadata != derived_metadata:
        raise AssertionError("derived tensor keys/safetensors metadata changed")
    if {n for n in raw_headers if n.endswith(".bias")} != set(shapes):
        raise AssertionError("unexpected/missing raw bias set")
    entries, replacements = [], []
    for name in sorted(raw_headers):
        raw = read_tensor(raw_dir, raw_headers, name)
        derived = read_tensor(derived_dir, derived_headers, name)
        before, after = tensor_fact(raw), tensor_fact(derived)
        entry = {"name": name, "raw_file": raw_headers[name]["file"], "derived_file": derived_headers[name]["file"], "raw": before, "derived": after}
        if entry["raw_file"] != entry["derived_file"]:
            raise AssertionError("tensor shard mapping changed")
        if name in shapes:
            source = read_tensor(source_dir, source_headers, name)
            check = check_bias(raw, source, shapes[name])
            if after != check["source"]:
                raise AssertionError("derived bias differs from exact BF16 source (cast-back is forbidden)")
            entry.update(classification="source_exact_bf16_bias", source=check["source"], cast_back_changed_values=check["cast_back_changed_values"],
                         cast_back_max_absolute=check["cast_back_max_absolute"])
            replacements.append({"name": name, **check, "derived": after})
        elif before != after:
            raise AssertionError(f"non-bias tensor changed: {name}")
        else:
            entry["classification"] = "unchanged"
        entries.append(entry)
    raw_files, new_files = file_manifest(raw_dir), file_manifest(derived_dir)
    if set(raw_files) != set(new_files):
        raise AssertionError("derived model file set changed")
    unchanged = {}
    for name, fact in raw_files.items():
        if not name.endswith(".safetensors"):
            if fact != new_files[name]:
                raise AssertionError(f"non-weight file changed: {name}")
            unchanged[name] = fact
    return {"tensors": entries, "replacements": replacements, "safetensors_metadata": raw_metadata, "non_weight_files": unchanged,
            "derived_files": new_files, "derived_headers": derived_headers}


def derive_checkpoint(raw_dir, source_dir, output_dir, shapes):
    """Bounded one-shard CPU serializer. The CLI alone supplies the fixed 108-name production policy."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    raw_dir, source_dir = safe_directory(raw_dir), safe_directory(source_dir)
    out = new_disjoint_output(output_dir, (raw_dir, source_dir))
    before_raw, before_source = file_manifest(raw_dir), file_manifest(source_dir)
    headers, metadata = checkpoint_headers(raw_dir)
    source_headers, _ = checkpoint_headers(source_dir)
    if {n for n in headers if n.endswith(".bias")} != set(shapes) or not set(shapes) <= set(source_headers):
        raise AssertionError("missing/unexpected source or raw attention bias")
    # Validate ALL substitutions before creating any output file.
    for name, shape in sorted(shapes.items()):
        check_bias(read_tensor(raw_dir, headers, name), read_tensor(source_dir, source_headers, name), shape)
    out.mkdir(parents=True)
    for name in before_raw:
        if not name.endswith(".safetensors"):
            shutil.copyfile(raw_dir / name, out / name)
    for path in sorted(raw_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as stream:
            shard = {name: stream.get_tensor(name) for name in stream.keys()}
        for name in list(shard):
            if name in shapes:
                shard[name] = read_tensor(source_dir, source_headers, name).detach().contiguous()
        save_file(shard, str(out / path.name), metadata=metadata[path.name])
        del shard
    proof = compare_checkpoints(raw_dir, source_dir, out, shapes)
    if file_manifest(raw_dir) != before_raw or file_manifest(source_dir) != before_source:
        raise AssertionError("source/raw checkpoint mutated during deterministic export")
    proof.update(raw_before=before_raw, raw_after=file_manifest(raw_dir), source_before=before_source, source_after=file_manifest(source_dir))
    return proof


def parent_log_gate(q, text, freeze_sha, error_repr, error_text):
    scan = q.scan_log_text(text)
    if set(scan) != {"traceback"} or scan["traceback"]["count"] != 1:
        raise AssertionError("parent log has missing/unrelated traceback or prohibited fallback/recovery")
    terminal = "ValueError: " + error_text
    exception_lines = [line for line in text.splitlines() if re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception):", line)]
    if exception_lines != [terminal]:
        raise AssertionError("parent terminal exception is not exactly the reproduced bias inventory error")
    events = [e for e in q.log_events(text) if e.get("freeze_sha256") == freeze_sha and e.get("event") in ("quantize_start", "quantize_done")]
    if [e["event"] for e in events] != ["quantize_start", "quantize_done"] or events[-1].get("completed") is not False or events[-1].get("error") != error_repr:
        raise AssertionError("parent failed log boundaries/error do not bind this failed freeze")
    return {"scan": scan, "events": events, "sole_failure": "source BF16 attention biases cast to F16 during export"}


def load_inputs(path, expected):
    require_hash(path, expected)
    inputs = read_json(path)
    required = {"arm", "helper", "package_root", "parent_run_dir", "raw_model_dir", "source_args", "base_manifest", "calibration_dir", "proposed_config", "files", "audits"}
    if not required <= set(inputs) or inputs["arm"] not in ("original", "candidate2", "control"):
        raise AssertionError("missing explicit root-sealed export input evidence")
    for name in ("freeze", "record", "return", "log", "base_manifest", "proposed_config"):
        entry = inputs["files"].get(name)
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise AssertionError(f"missing sealed {name} input")
        require_hash(entry["path"], entry["sha256"])
    for key in ("audit", "addendum", "finite"):
        entry = inputs["audits"].get(key)
        if not isinstance(entry, dict) or not entry.get("sha256"):
            raise AssertionError("missing sealed cast-only evidence")
        require_hash(entry["path"], entry["sha256"])
        if inputs["arm"] == "original" and entry["sha256"] != ORIGINAL_AUDITS[key]:
            raise AssertionError("original diagnostic packet differs from Astra-bound evidence")
    if Path(inputs["files"]["base_manifest"]["path"]).resolve() != Path(inputs["base_manifest"]).resolve() or Path(inputs["files"]["proposed_config"]["path"]).resolve() != Path(inputs["proposed_config"]).resolve():
        raise AssertionError("source/config path does not identify its sealed input")
    parent = safe_directory(inputs["parent_run_dir"])
    for key, name in (("freeze", "quantize_freeze.json"), ("record", "quantize_record.json"), ("return", "quantize_return.json")):
        if Path(inputs["files"][key]["path"]).resolve() != parent / name:
            raise AssertionError("parent evidence path/record identity mismatch")
    if (parent / "quantize_accepted.json").exists():
        raise AssertionError("this companion requires an unaccepted failed raw parent")
    return inputs


def verify_parent_evidence(inputs, q):
    freeze, record, returned = (read_json(inputs["files"][key]["path"]) for key in ("freeze", "record", "return"))
    freeze_sha = inputs["files"]["freeze"]["sha256"]
    arm = inputs["arm"]
    if freeze.get("run_id") != "judge-int4-001" or freeze.get("kind") != "quantize_freeze" or record.get("kind") != "quantize_record" or freeze.get("parent") != arm or record.get("parent") != arm \
            or record.get("completed") is not False or record.get("freeze_sha256") != freeze_sha or not record.get("error"):
        raise AssertionError("not the exact failed, unaccepted quantization lineage")
    raw = safe_directory(inputs["raw_model_dir"])
    if raw != safe_directory(inputs["parent_run_dir"]) / "w4_model":
        raise AssertionError("raw checkpoint does not belong to parent run")
    _, entry = q.jb.load_manifest_entry(inputs["base_manifest"])
    args = SimpleNamespace(**inputs["source_args"])
    if args.parent != arm:
        raise AssertionError("own BF16 source identity differs from requested arm")
    source = q.verify_parent(args, entry)
    if source.get("file_sha256") != freeze.get("source", {}).get("file_sha256"):
        raise AssertionError("own BF16 source files differ from parent quantization freeze")
    package = q.verify_package_sources(inputs["package_root"])
    if freeze.get("package", {}).get("all_match") is not True or freeze.get("package", {}).get("files") != package["files"] or freeze.get("solver_env") != {"GPTQMODEL_DISABLE_GPTQ_CUDA": "1"}:
        raise AssertionError("parent source-package/solver environment differs from reviewed frozen branch")
    for name, sha in CRITICAL_SOURCES.items():
        require_hash(Path(inputs["package_root"]) / name, sha)
    addendum = read_json(inputs["audits"]["addendum"]["path"])
    for name, item in addendum.get("actual_hpc_package_sources", {}).items():
        require_hash(Path(inputs["package_root"]) / name, item["sha256"])
    required_names = {"hooked_linear.py", "writer.py", "base.py", "offload.py"}
    if not required_names <= {Path(n).name for n in addendum.get("actual_hpc_package_sources", {})}:
        raise AssertionError("missing inspected package replay/writer/offload source evidence")
    proposed = read_json(inputs["proposed_config"])
    if proposed.get("status") != q.PROPOSED_STATUS:
        raise AssertionError("not the independently frozen effective configuration proposal")
    effective = freeze.get("effective_config", {})
    scratch = effective.get("dataclass", {}).get("offload_to_disk_path")
    dc, ex = q.expected_state(proposed, scratch)
    if q.diff_json(effective, {"dataclass": dc, "export_config": ex}) or freeze.get("proposed_config_sha256") != inputs["files"]["proposed_config"]["sha256"]:
        raise AssertionError("effective quantization recipe differs from frozen proposal")
    _, cal, cal_sha = q.load_calibration(inputs["calibration_dir"], entry)
    if (cal_sha, cal["rows_sha256"], cal["rows_file_sha256"]) != (freeze.get("calibration_provenance_sha256"), freeze.get("calibration_rows_sha256"), freeze.get("calibration_rows_file_sha256")):
        raise AssertionError("calibration evidence differs from parent freeze")
    rows = q.flatten_rows(returned)
    if len(rows) != 252 or q.validate_module_rows(rows, q.expected_quantized_names()) or record.get("module_row_violations") != [] or record.get("quantized_module_names") != sorted(q.expected_quantized_names()):
        raise AssertionError("missing/changed/failed 252 module solve records")
    if any(record.get(k) is not True for k in ("config_verified_before_load", "all_252_replaced", "tie_proof_ok")) or record.get("effective_check_after_quantize", {}).get("algorithm_differences") != []:
        raise AssertionError("pre-solve config/replacement/tie/algorithm evidence missing")
    if record.get("loaded", {}).get("param_dtypes") != ["torch.bfloat16"] or record.get("loaded", {}).get("attn_implementation") != "sdpa" or not freeze.get("runtime", {}).get("gpu"):
        raise AssertionError("parent BF16/SDPA/runtime precision evidence missing")
    cfg = read_json(Path(args.model_dir) / "config.json")
    if q.logical_params_from_config(cfg) != LOGICAL_PARAMETERS or cfg.get("num_hidden_layers") != 36 or cfg.get("hidden_size") != 2048:
        raise AssertionError("not the frozen Qwen 3B logical model")
    shapes = bias_shapes(cfg)
    if len(shapes) != 108 or sorted(set(tuple(v) for v in shapes.values())) != [(256,), (2048,)]:
        raise AssertionError("attention bias shapes differ from the 108-name contract")
    lp, tie = record.get("logical_parameters", {}), record.get("tie_proof", {})
    if lp.get("dense_model") != LOGICAL_PARAMETERS or lp.get("from_config") != LOGICAL_PARAMETERS or tie.get("ok") is not True or tie.get("logical_count_after_tie") != LOGICAL_PARAMETERS:
        raise AssertionError("pre-solve tied embedding/logical-count evidence incomplete")
    headers, _ = checkpoint_headers(raw)
    if {n for n in headers if n.endswith(".bias")} != set(shapes) or any(headers[n]["dtype"] != "F16" for n in shapes):
        raise AssertionError("raw defect is not exactly 108 F16 attention biases")
    meta = {n: {k: v for k, v in h.items() if k in ("dtype", "shape", "file")} for n, h in headers.items()}
    try:
        q.check_inventory(meta, cfg, q.saved_stats_fn(raw, meta))
    except ValueError as exc:
        error_repr, error_text = repr(exc), str(exc)
    else:
        raise AssertionError("raw artifact unexpectedly passes ordinary inventory; wrong recovery state")
    if record["error"] != error_repr:
        raise AssertionError("record failure is not the reproduced exact raw inventory exception")
    review_meta = copy.deepcopy(meta)
    for name in shapes:
        review_meta[name]["dtype"] = "BF16"
    q.check_inventory(review_meta, cfg, q.saved_stats_fn(raw, meta))  # diagnostic prerequisites only, NEVER final acceptance
    if q.saved_tensor_sha(raw, meta, q.EMB_NAME) != tie.get("source_embedding_sha256"):
        raise AssertionError("saved tied embedding is not source-exact")
    q.check_saved_config(read_json(raw / "quantize_config.json"), proposed["export_config"])
    log = parent_log_gate(q, Path(inputs["files"]["log"]["path"]).read_text(encoding="utf-8", errors="replace"), freeze_sha, error_repr, error_text)
    raw_files = file_manifest(raw)
    if raw_files != addendum.get("failed_saved_files"):
        raise AssertionError("raw files differ from independently sealed audit")
    if arm == "original" and raw_files.get("model.safetensors") != {"bytes": 2067756936, "sha256": ORIGINAL_RAW_SHA}:
        raise AssertionError("wrong original failed canonical checkpoint")
    return {"freeze": freeze, "record": record, "source": source, "source_args": vars(args), "config": cfg, "shapes": shapes, "parent_log": log,
            "raw_files": raw_files, "source_file_sha256": source["file_sha256"], "n_solved_modules": 252, "original_completed": False}


def validate_audit_values(inputs, proof):
    audit = read_json(inputs["audits"]["audit"]["path"])
    finite = read_json(inputs["audits"]["finite"]["path"])
    if audit.get("original_run_completed") is not False or audit.get("record_sha256") != inputs["files"]["record"]["sha256"] or audit.get("freeze_sha256") != inputs["files"]["freeze"]["sha256"]:
        raise AssertionError("diagnostic source/failed-record joins differ")
    by_name = {v["name"]: v for v in proof["replacements"]}
    for records, variant in ((audit.get("biases", []), "audit"), (finite.get("biases", []), "finite")):
        if len(records) != len(by_name) or len({v["name"] for v in records}) != len(by_name) or {v["name"] for v in records} != set(by_name):
            raise AssertionError("diagnostic bias inventory differs from fresh tensor reads")
        for v in records:
            actual = by_name[v["name"]]
            if variant == "audit":
                if (v.get("source_sha256"), v.get("saved_sha256"), v.get("source_shape"), v.get("cast_back_changed_values")) != \
                        (actual["source"]["raw_sha256"], actual["raw"]["raw_sha256"], actual["source"]["shape"], actual["cast_back_changed_values"]):
                    raise AssertionError("fresh source/raw bias hashes differ from diagnostic packet")
            elif (v.get("shape"), v.get("cast_back_changes"), v.get("cast_back_max_abs")) != \
                    (actual["source"]["shape"], actual["cast_back_changed_values"], actual["cast_back_max_absolute"]):
                raise AssertionError("fresh cast-back discrepancy differs from diagnostic packet")


def do_export(a):
    inputs = load_inputs(a.inputs, a.expect_inputs_sha256)
    q = load_helper(inputs["helper"])
    facts = verify_parent_evidence(inputs, q)
    out = new_disjoint_output(a.output_dir, (inputs["parent_run_dir"], facts["source"]["dir"]))
    out.mkdir(parents=True)
    record = {"run_id": RUN_ID, "kind": "source_exact_bf16_bias_export", "version": 1, "arm": inputs["arm"], "accepted": False,
              "status": "DERIVE_INCOMPLETE", "original_completed": False, "inputs_sha256": a.expect_inputs_sha256, "inputs_path": str(Path(a.inputs).resolve()),
              "serializer_sha256": sha_file(__file__), "helper_sha256": HELPER_SHA, "baseline_sha256": BASELINE_SHA, "parent_facts": facts,
              "created_unix": time.time(), "description": "classical GPTQ with source-exact BF16 bias export correction"}
    start = time.monotonic()
    try:
        proof = derive_checkpoint(inputs["raw_model_dir"], facts["source"]["dir"], out / "model", facts["shapes"])
        validate_audit_values(inputs, proof)
        meta, _ = q.saved_headers(out / "model")
        inventory = q.check_inventory(meta, facts["config"], q.saved_stats_fn(out / "model", meta))
        if inventory.get("n_quantized_modules") != 252 or inventory.get("n_high_precision_tensors") != 182 or not inventory.get("layer35_down_quantized"):
            raise AssertionError("full actual derived inventory does not meet fixed native precision contract")
        tensor_sha = write_json(out / "tensor_proof.json", proof)
        record.update(status="EXPORT_VERIFIED_PENDING_NATIVE", tensor_proof_sha256=tensor_sha, inventory=inventory, derived_files=proof["derived_files"],
                      storage=q.byte_accounting(meta, {n: f["bytes"] for n, f in proof["derived_files"].items()}, LOGICAL_PARAMETERS),
                      replacement_count=len(proof["replacements"]), export_seconds=time.monotonic() - start, peak_rss_bytes=q.rss_max_bytes())
        # Revalidate every parent input/hash/source after serialization; never change the original record.
        load_inputs(a.inputs, a.expect_inputs_sha256)
        verify_parent_evidence(inputs, q)
    except BaseException as exc:
        record.update(status="DERIVE_FAILED_PARENT_SOLVE_UNCHANGED", error=repr(exc))
        raise
    finally:
        record["finished_unix"] = time.time()
        write_json(out / "export_proof.json", record)
    return 0


def verify_export(directory, expected_sha):
    root = safe_directory(directory)
    require_hash(root / "export_proof.json", expected_sha)
    export = read_json(root / "export_proof.json")
    if export.get("run_id") != RUN_ID or export.get("kind") != "source_exact_bf16_bias_export" or export.get("accepted") is not False or export.get("status") != "EXPORT_VERIFIED_PENDING_NATIVE" \
            or export.get("error") or export.get("original_completed") is not False or export.get("serializer_sha256") != sha_file(__file__) or export.get("helper_sha256") != HELPER_SHA or export.get("baseline_sha256") != BASELINE_SHA:
        raise AssertionError("export proof state/source is incomplete or changed")
    inputs = load_inputs(export["inputs_path"], export["inputs_sha256"])
    q = load_helper(inputs["helper"])
    facts = verify_parent_evidence(inputs, q)
    if facts != export.get("parent_facts") or inputs["arm"] != export.get("arm"):
        raise AssertionError("parent/export/source join changed")
    require_hash(root / "tensor_proof.json", export["tensor_proof_sha256"])
    tensor_proof = read_json(root / "tensor_proof.json")
    actual = compare_checkpoints(inputs["raw_model_dir"], facts["source"]["dir"], root / "model", facts["shapes"])
    for key, value in actual.items():
        if tensor_proof.get(key) != value:
            raise AssertionError(f"fresh exhaustive tensor/export proof mismatch: {key}")
    for key, path in (("raw", inputs["raw_model_dir"]), ("source", facts["source"]["dir"])):
        now = file_manifest(path)
        if tensor_proof.get(key + "_before") != now or tensor_proof.get(key + "_after") != now:
            raise AssertionError("source/raw preservation proof no longer holds")
    validate_audit_values(inputs, actual)
    if actual["derived_files"] != export.get("derived_files") or len(actual["replacements"]) != 108 or export.get("replacement_count") != 108:
        raise AssertionError("export file/replacement identity changed")
    meta, _ = q.saved_headers(root / "model")
    inventory = q.check_inventory(meta, facts["config"], q.saved_stats_fn(root / "model", meta))
    storage = q.byte_accounting(meta, {n: v["bytes"] for n, v in actual["derived_files"].items()}, LOGICAL_PARAMETERS)
    if inventory != export.get("inventory") or storage != export.get("storage"):
        raise AssertionError("actual full inventory/storage does not match export proof")
    return export, inputs, q, actual


BIAS_PERMUTATION = [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)]
BIAS_LAYOUT_SOURCES = {"nn_modules/qlinear/marlin.py": "058f409325213e0839e33480b81bb46ffd6d52bafbe2fa919508d27f0c2513c3",
                       "utils/marlin.py": "a63219ac1f3c557d0974200aa3341789c3424a61c4da3232229b095fe0ab8c8d"}


def bias_layout_policy():
    return {"id": "marlin-single32-inverse-observed-canonical-bf16-exact-no-padding-v1", "observer_sha256": sha_file(__file__),
            "permutation": list(BIAS_PERMUTATION), "implementation_source_sha256": dict(BIAS_LAYOUT_SOURCES)}


def actual_bias_layout_sources():
    """Validate actual imported implementations once per BEFORE/AFTER invocation, never a nominated package copy."""
    import inspect
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils.marlin import get_scale_perms
    actual = {"nn_modules/qlinear/marlin.py": inspect.getsourcefile(MarlinLinear), "utils/marlin.py": inspect.getsourcefile(get_scale_perms)}
    sources = {}
    for name, path in actual.items():
        if not path:
            raise AssertionError("actual imported Marlin layout implementation source is unavailable")
        require_hash(path, BIAS_LAYOUT_SOURCES[name])
        sources[name] = {"path": str(Path(path).absolute()), "sha256": BIAS_LAYOUT_SOURCES[name]}
    if len(BIAS_PERMUTATION) != 32 or sorted(BIAS_PERMUTATION) != list(range(32)) or get_scale_perms()[1] != BIAS_PERMUTATION:
        raise AssertionError("actual imported Marlin bias permutation differs from fixed independent formula")
    return MarlinLinear, sources


def canonical_bias_copy(runtime_copy):
    """Independent CPU-only observation arithmetic. Never returns a live model buffer or modifies the input copy."""
    import torch
    if runtime_copy.device.type != "cpu" or runtime_copy.dtype != torch.bfloat16 or runtime_copy.ndim != 1 or runtime_copy.numel() % 32:
        raise AssertionError("canonical bias observation requires a BF16 aligned CPU vector")
    if not bool(torch.isfinite(runtime_copy).all()):
        raise AssertionError("nonfinite runtime bias")
    inverse = torch.argsort(torch.tensor(BIAS_PERMUTATION, dtype=torch.long))
    canonical = runtime_copy.reshape(-1, 32)[:, inverse].reshape(runtime_copy.shape).contiguous()
    roundtrip = canonical.reshape(-1, 32)[:, BIAS_PERMUTATION].reshape(runtime_copy.shape).contiguous()
    if tensor_fact(roundtrip) != tensor_fact(runtime_copy):
        raise AssertionError("exact raw-bit bias layout roundtrip failed")
    return canonical


def check_bias_observation_records(rows, replacements, require_cuda=True):
    """Pure shared schema/source checker for native acceptance, evaluator validation and summary loading."""
    expected = {r["name"]: r["source"] for r in replacements}
    if len(expected) != len(replacements) or len(rows) != len(expected) or len({r.get("name") for r in rows}) != len(expected) or {r.get("name") for r in rows} != set(expected):
        raise AssertionError("bias observations lack the exact unique own-source name set")
    policy, source_paths = bias_layout_policy(), None
    for row in rows:
        if set(row) != {"name", "device", "is_meta", "layout_policy", "layout_sources", "module", "canonical", "runtime"} or row["layout_policy"] != policy or row["is_meta"] is not False:
            raise AssertionError("legacy/incomplete bias observation or wrong canonical-layout policy")
        if require_cuda and not re.fullmatch(r"cuda(?::[0-9]+)?", str(row["device"])):
            raise AssertionError("observed bias is not on CUDA")
        wanted = expected[row["name"]]
        n = wanted["shape"][0]
        match = re.fullmatch(r"model\.layers\.([0-9]+)\.self_attn\.([qkv])_proj\.bias", row["name"])
        if not match or not 0 <= int(match[1]) < 36 or n != (2048 if match[2] == "q" else 256):
            raise AssertionError("bias name/vector width is outside the exact108 QKV policy")
        if type(n) is not int or n not in (256, 2048) or wanted["shape"] != [n] or wanted["dtype"] != "torch.bfloat16" or type(wanted["payload_bytes"]) is not int or wanted["payload_bytes"] != n * 2 or row["canonical"] != wanted:
            raise AssertionError("inverse-observed canonical bias is not exact own-source BF16")
        runtime = row["runtime"]
        if set(runtime) != {"dtype", "shape", "raw_sha256", "payload_bytes"} or runtime["dtype"] != "torch.bfloat16" or runtime["shape"] != [n] or any(type(v) is not int for v in runtime["shape"]) or type(runtime["payload_bytes"]) is not int or runtime["payload_bytes"] != n * 2:
            raise AssertionError("runtime bias dtype/vector/payload evidence is incomplete")
        if any(not re.fullmatch(r"[0-9a-f]{64}", str(facts.get("raw_sha256"))) for facts in (wanted, runtime)):
            raise AssertionError("canonical/runtime raw hash evidence missing")
        if row["module"] != {"class": "MarlinLinear", "N": n, "K": 2048, "requested_group_size": 128, "group_size": 128,
                             "compute_dtype": "torch.bfloat16", "marlin_tile_padding": None}:
            raise AssertionError("unsupported native bias module/padding metadata")
        if any(type(row["module"][k]) is not int for k in ("N", "K", "requested_group_size", "group_size")):
            raise AssertionError("native module dimensions/group metadata must be integer observations")
        sources = row["layout_sources"]
        if set(sources) != set(BIAS_LAYOUT_SOURCES) or any(set(sources[k]) != {"path", "sha256"} or sources[k].get("sha256") != digest or not isinstance(sources[k].get("path"), str) or not sources[k]["path"] for k, digest in BIAS_LAYOUT_SOURCES.items()):
            raise AssertionError("actual imported bias layout source pins missing/changed")
        if source_paths is not None and sources != source_paths:
            raise AssertionError("one observation invocation reported inconsistent imported source identities")
        source_paths = sources


def recheck_bias_layout_files(rows):
    if not rows:
        raise AssertionError("missing bias layout source evidence")
    for entry in rows[0]["layout_sources"].values():
        require_hash(entry["path"], entry["sha256"])


def observe_biases(hf, replacements, require_cuda=True):
    """Observe the native single32 bias layout through detached CPU inverse permutation; NEVER changes a model value."""
    import torch
    marlin_class, layout_sources = actual_bias_layout_sources()
    policy = bias_layout_policy()
    expected = {r["name"]: r["source"] for r in replacements}
    if len(expected) != len(replacements):
        raise AssertionError("duplicate expected native bias identity")
    facts = []
    for name, wanted in sorted(expected.items()):
        module_name, attribute = name.rsplit(".", 1)
        module = hf.get_submodule(module_name)
        bias = getattr(module, attribute, None)
        n = wanted["shape"][0]
        metadata = {"class": type(module).__name__, "N": getattr(module, "out_features", None), "K": getattr(module, "in_features", None),
                    "requested_group_size": getattr(module, "requested_group_size", None), "group_size": getattr(module, "group_size", None),
                    "compute_dtype": str(getattr(module, "compute_dtype", None)), "marlin_tile_padding": getattr(module, "_marlin_tile_padding", "MISSING")}
        if type(module) is not marlin_class or metadata != {"class": "MarlinLinear", "N": n, "K": 2048, "requested_group_size": 128, "group_size": 128,
                                                           "compute_dtype": "torch.bfloat16", "marlin_tile_padding": None}:
            raise AssertionError(f"unsupported native bias class/metadata/padding: {name}")
        if bias is None or bias.is_meta or bias.dtype != torch.bfloat16 or list(bias.shape) != wanted["shape"] or n not in (256, 2048) or (require_cuda and bias.device.type != "cuda"):
            raise AssertionError(f"loaded bias dtype/meta/shape/device changed before acceptance: {name}")
        runtime_copy = bias.detach().cpu().clone()
        canonical = canonical_bias_copy(runtime_copy)
        if tensor_fact(canonical) != wanted:
            raise AssertionError(f"inverse-observed loaded bias differs from exact source BF16 raw bytes: {name}")
        facts.append({"name": name, "device": str(bias.device), "is_meta": False, "layout_policy": policy, "layout_sources": layout_sources,
                      "module": metadata, "canonical": tensor_fact(canonical), "runtime": tensor_fact(runtime_copy)})
    check_bias_observation_records(facts, replacements, require_cuda)
    return facts


def guarded_native_sequence(hf, replacements, sequence, require_cuda=True):
    before = observe_biases(hf, replacements, require_cuda)
    result = sequence()
    after = observe_biases(hf, replacements, require_cuda)
    if before != after:
        raise AssertionError("loaded bias identity/device changed across native sequence")
    return before, result, after


def assert_no_hooks(hf):
    if any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in hf.modules()):
        raise AssertionError("persistent model hooks are not permitted")


def do_native(a):
    # Freeze-derived proof is checked BEFORE import/load; every check remains separate from ordinary parent acceptance.
    export, inputs, q, tensor_proof = verify_export(a.derived_dir, a.expect_export_sha256)
    out = new_disjoint_output(a.output_dir, (inputs["parent_run_dir"], export["parent_facts"]["source"]["dir"], Path(a.derived_dir) / "model"))
    q.enforce_offline_env()
    api = q.import_gptq_api()
    torch = api.torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("native proof requires a Slurm/local CUDA device with capability >=8")
    model_dir = safe_directory(Path(a.derived_dir) / "model")
    before_files = file_manifest(model_dir)
    record = {"run_id": RUN_ID, "kind": "derived_bias_native_proof", "arm": export["arm"], "accepted": False, "completed": False,
              "export_proof_sha256": a.expect_export_sha256, "script_sha256": sha_file(__file__), "helper_sha256": HELPER_SHA,
              "files_before": before_files, "created_unix": time.time(), "seed": 295, "parity_tolerance": 0.02}
    record["bias_layout_policy"] = bias_layout_policy()
    out.mkdir(parents=True)
    start = time.monotonic()
    try:
        torch.manual_seed(295)
        torch.cuda.reset_peak_memory_stats()
        record.update(runtime=q.jb.runtime_metadata(), versions=q.package_versions(), tie_api_sources=q.tie_api_source_hashes())
        model = api.GPTQModel.load(str(model_dir), backend=api.BACKEND.GPTQ_MARLIN, device="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
                                   trust_remote_code=False, local_files_only=True)
        hf = model.model
        hf.eval()
        record["load_seconds"] = time.monotonic() - start
        assert_no_hooks(hf)
        record["hooks_absent"] = True
        record["attn_implementation"] = getattr(hf.config, "_attn_implementation", None)
        if record["attn_implementation"] != "sdpa":
            raise AssertionError("native attention is not SDPA")
        infos, quant_params = [], set()
        for name, module in hf.named_modules():
            is_quant = isinstance(module, api.BaseQuantLinear)
            if is_quant or type(module).__name__ == "MarlinLinear":
                quant_params |= {f"{name}.{p}" for p, _ in module.named_parameters()}
                infos.append({"name": name, "cls": type(module).__name__, "is_quant_linear": is_quant, "qweight_dtype": str(module.qweight.dtype),
                              "bits": module.bits, "group_size": module.group_size})
        record["module_infos"] = infos
        record["module_inventory"] = q.check_module_inventory(infos, q.expected_quantized_names())
        params = [{"name": n, "dtype": str(p.dtype), "device": str(p.device)} for n, p in hf.named_parameters() if n not in quant_params]
        record["high_precision_parameters"] = params
        record["high_precision"] = q.check_high_precision(params)
        cfg = export["parent_facts"]["config"]
        expected_embedding = export["parent_facts"]["record"]["tie_proof"]["source_embedding_sha256"]
        record["tied_embedding"] = q.reload_tie_facts(hf)
        record["tied_embedding_errors"] = q.check_reload_tie(record["tied_embedding"], expected_embedding, cfg["vocab_size"], cfg["hidden_size"])
        if record["tied_embedding_errors"]:
            raise AssertionError("native tied-embedding source/alias proof failed")

        def sequence():
            # This callable cannot run until all108 loaded biases have passed the BEFORE observer.
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            enc = tokenizer(q.SMOKE_PROMPT, return_tensors="pt")
            ids, mask = enc["input_ids"].to("cuda:0"), enc["attention_mask"].to("cuda:0")
            from torch.profiler import ProfilerActivity, profile
            with torch.inference_mode():
                forward = hf(input_ids=ids, attention_mask=mask, use_cache=True)
                cache = q.jb.cache_dtype_info(forward.past_key_values)
                q.check_kv(cache)
                del forward
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    generated = hf.generate(input_ids=ids, attention_mask=mask, max_new_tokens=16, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None)
                    torch.cuda.synchronize()
            events = q.aggregate_profile_events(q.raw_profile_events(prof))
            native = q.analyze_profile(events)
            identity = q.loaded_native_identity()
            parity = q.parity_check(api, model, model_dir, q.PARAM_35_DOWN, 0.02)
            new_ids = generated[0, ids.shape[1]:].tolist()
            return {"kv_cache": cache, "profile_events": events, "native_execution_proof": native, "native_identity": identity,
                    "mathematical_parity": parity, "parity_errors": q.parity_errors(parity),
                    "generation": {"new_token_ids": new_ids, "text": tokenizer.decode(new_ids, skip_special_tokens=True), "prompt": q.SMOKE_PROMPT},
                    "scientific_screen": False}

        before, results, after = guarded_native_sequence(hf, tensor_proof["replacements"], sequence)
        record.update(bias_before=before, bias_after=after, **results)
        assert_no_hooks(hf)
        record["files_after"] = file_manifest(model_dir)
        record.update(native_seconds=time.monotonic() - start, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(), peak_rss_bytes=q.rss_max_bytes())
        # Revalidate originals/export AFTER sequence as well; no live repair or hidden source mutation.
        verify_export(a.derived_dir, a.expect_export_sha256)
        native_gate(q, record, export, tensor_proof, a.expect_export_sha256)
        record["completed"] = True
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        record["finished_unix"] = time.time()
        write_json(out / "native_proof.json", record)
    return 0


def native_gate(q, native, export, tensor_proof, export_sha, require_completed=False):
    if native.get("run_id") != RUN_ID or native.get("kind") != "derived_bias_native_proof" or native.get("arm") != export["arm"] or native.get("accepted") is not False \
            or native.get("error") or native.get("export_proof_sha256") != export_sha or native.get("script_sha256") != sha_file(__file__) or native.get("helper_sha256") != HELPER_SHA \
            or native.get("seed") != 295 or native.get("parity_tolerance") != 0.02 or (require_completed and native.get("completed") is not True):
        raise AssertionError("native proof identity/state/export/source binding is incomplete")
    if native.get("bias_layout_policy") != bias_layout_policy():
        raise AssertionError("native proof uses legacy/missing canonical bias layout policy")
    if native.get("files_before") != export["derived_files"] or native.get("files_after") != export["derived_files"] or native.get("hooks_absent") is not True or native.get("attn_implementation") != "sdpa":
        raise AssertionError("native files/hooks/attention mismatch")
    if q.check_module_inventory(native.get("module_infos", []), q.expected_quantized_names()) != native.get("module_inventory"):
        raise AssertionError("actual native252-module inventory differs from saved proof")
    params = native.get("high_precision_parameters")
    if not params or q.check_high_precision(params) != native.get("high_precision"):
        raise AssertionError("native BF16 high-precision evidence absent/changed")
    q.check_kv(native.get("kv_cache", {}))
    cfg = export["parent_facts"]["config"]
    expected_embedding = export["parent_facts"]["record"]["tie_proof"]["source_embedding_sha256"]
    if q.check_reload_tie(native.get("tied_embedding", {}), expected_embedding, cfg["vocab_size"], cfg["hidden_size"]) or native.get("tied_embedding_errors") != []:
        raise AssertionError("native source embedding/object+storage alias evidence failed")
    actual_execution = q.analyze_profile(native.get("profile_events", []))
    if actual_execution != native.get("native_execution_proof") or not actual_execution["passed"] or q.parity_errors(native.get("mathematical_parity")) or native.get("parity_errors") != []:
        raise AssertionError("native CUDA execution/canonical parity evidence incomplete")
    identity = native.get("native_identity") or {}
    if not identity.get("loaded_binary_sha256") or not identity.get("source_sha256"):
        raise AssertionError("actual loaded native binary/source identity missing")
    rt = native.get("runtime") or {}
    if not rt.get("gpu") or not rt.get("torch_cuda") or not rt.get("nvidia_smi") or str(rt.get("nvidia_smi")).startswith("unavailable") or not native.get("versions") or not native.get("tie_api_sources"):
        raise AssertionError("native runtime/package/API source identity incomplete")
    expected = {r["name"]: r["source"] for r in tensor_proof["replacements"]}
    for phase in ("bias_before", "bias_after"):
        rows = native.get(phase, [])
        if len(rows) != 108 or len({r.get("name") for r in rows}) != 108 or {r.get("name") for r in rows} != set(expected):
            raise AssertionError("native exact108 before/after bias observations absent")
        check_bias_observation_records(rows, tensor_proof["replacements"])
        recheck_bias_layout_files(rows)
    if native["bias_before"] != native["bias_after"]:
        raise AssertionError("loaded biases changed during native sequence")


def do_accept(a):
    # Revalidate before creating any acceptance directory, including an eventual rejection record.
    export, inputs, q, tensor_proof = verify_export(a.derived_dir, a.expect_export_sha256)
    out = new_disjoint_output(a.output_dir, (inputs["parent_run_dir"], export["parent_facts"]["source"]["dir"], Path(a.derived_dir) / "model"))
    record = {"run_id": RUN_ID, "kind": ACCEPTANCE_KIND, "accepted": False, "status": "REJECTED_OR_INCOMPLETE", "script_sha256": sha_file(__file__),
              "export_proof_sha256": a.expect_export_sha256, "native_proof_sha256": a.expect_native_sha256, "created_unix": time.time(),
              "description": "classical GPTQ with source-exact BF16 bias export correction"}
    out.mkdir(parents=True)
    try:
        require_hash(a.native_proof, a.expect_native_sha256)
        native = read_json(a.native_proof)
        native_gate(q, native, export, tensor_proof, a.expect_export_sha256, require_completed=True)
        # Files used for code/binary identity must still be present with those bytes; acceptance runs on compute-visible shared storage.
        for path, sha in native["native_identity"]["loaded_binary_sha256"].items():
            require_hash(path, sha)
        for name, sha in native["native_identity"]["source_sha256"].items():
            require_hash(Path(inputs["package_root"]) / name, sha)
        for value in native["tie_api_sources"].values():
            require_hash(value["path"], value["sha256"])
        facts = export["parent_facts"]
        record.update(accepted=True, status="DERIVED_EXPORT_ACCEPTED", arm=export["arm"], helper_sha256=HELPER_SHA, inputs_sha256=export["inputs_sha256"],
                      raw_parent={"original_completed": False, "files": inputs["files"], "raw_files": facts["raw_files"]},
                      derived_files=export["derived_files"], source=facts["source"], config=facts["freeze"]["effective_config"],
                      calibration={k: facts["freeze"][k] for k in ("calibration_provenance_sha256", "calibration_rows_sha256", "calibration_rows_file_sha256")},
                      quantization_runtime=facts["freeze"]["runtime"], quantization_precision=facts["record"]["loaded"],
                      original_solve_cost={k: facts["record"].get(k) for k in ("quantize_seconds", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "peak_rss_bytes")},
                      deterministic_export_cost={k: export.get(k) for k in ("export_seconds", "peak_rss_bytes")},
                      native_cost={k: native.get(k) for k in ("load_seconds", "native_seconds", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "peak_rss_bytes")},
                      inventory=export["inventory"], storage=export["storage"], native_runtime=native["runtime"], native_identity=native["native_identity"],
                      bias_layout_policy=native["bias_layout_policy"],
                      source_embedding_sha256=facts["record"]["tie_proof"]["source_embedding_sha256"])
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        record["finished_unix"] = time.time()
        write_json(out / "derived_acceptance.json", record)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("export")
    for name in ("inputs", "expect-inputs-sha256", "output-dir"):
        p.add_argument("--" + name, required=True)
    for phase in ("native-proof", "accept"):
        p = sub.add_parser(phase)
        for name in ("derived-dir", "expect-export-sha256", "output-dir"):
            p.add_argument("--" + name, required=True)
        if phase == "accept":
            for name in ("native-proof", "expect-native-sha256"):
                p.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    return {"export": do_export, "native-proof": do_native, "accept": do_accept}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
