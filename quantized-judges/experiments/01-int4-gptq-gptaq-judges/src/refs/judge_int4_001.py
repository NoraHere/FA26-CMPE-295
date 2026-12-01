"""judge-int4-001, SECTION B ENGINEERING PART 1 ONLY (Astra protocol Section B + w4-api-review.txt): calibration, native smoke / reload proof,
and ONE matched GPTQ quantization arm. No four-arm evaluation, no conventional control, no scientific claim. Heavy dependencies (torch, gptqmodel,
safetensors, pyarrow) are imported lazily INSIDE the GPU/IO commands so the pure logic is CPU-testable.

  prepare-calibration  pinned WikiText-2 raw-v1 train parquet (+README) -> exactly 128 non-overlapping complete 2048-token windows, joined with
                       two newlines, tokenized WITHOUT special tokens, windows containing any evaluation question verbatim (after normalization)
                       skipped and recorded; hash-verified frozen rows (input_ids + all-ones attention_mask) + provenance
  smoke-native         GPTQModel.load(any packed checkpoint, BACKEND.GPTQ_MARLIN, BF16, SDPA, offline); 'Compute 2 + 2.' greedy max 16; NOT a screen.
                       Proves 252 MarlinLinear modules, int32 4-bit g128 qweight, BF16 exceptions, BF16 KV and an actual Marlin kernel on the GPU.
  quantize             ONE arm (original, candidate2 or approved control): verified sources, DIRECT GPTQConfig built from Astra's list and compared with the root-built
                       effective config, frozen BEFORE any model call, instance .quantize(), fresh .save(), tensor inventory, source-hash re-check
  validate-log         the accepted result requires the captured stdout/stderr scan + per-module records, never just exit 0
  reload-proof         smoke-native bound to an ACCEPTED quantize record (fresh process after save), optional canonical-dequant parity for one layer

Nothing here retunes any parameter: a failed arm is a technical/recipe failure, never a prompt to change damping or calibration.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import enum
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_baseline_001 as jb  # noqa: E402  (no import-time side effects; judge_edit/fresh are deliberately NOT imported: they cap OMP threads)

RUN_ID = "judge-int4-001"
SEED = 295
N_ROWS, SEQ_LEN, N_LAYERS = 128, 2048, 36
LAYER_MODULES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
EXPECTED_QUANTIZED = N_LAYERS * len(LAYER_MODULES)                       # 252
EXPECTED_TOKENS = N_ROWS * SEQ_LEN                                       # 262,144
PARAM_35_DOWN = "model.layers.35.mlp.down_proj"
SMOKE_PROMPT = "Compute 2 + 2."
PROPOSED_STATUS = "CONFIG_CONSTRUCTION_PASS_NO_EXECUTION"
PROFILE_MIN_CALLS = EXPECTED_QUANTIZED
PARITY_TOLERANCE = 0.02              # fixed engineering guard for the bound reload proof; reload-proof REFUSES any other value
V2_SYM4_ZERO_PACKED_SIGNED = 0x88888888 - (1 << 32)   # GPTQ_V2 symmetric 4-bit: decoded zero point 8 (quantizer.py: (maxq+1)/2), eight nibbles per int32 = 0x88888888
PINNED_WIKITEXT = {"repo": "Salesforce/wikitext", "revision": "b08601e04326c79dfdd32d625aee71d232d685c3", "config": "wikitext-2-raw-v1", "split": "train",
                   "files": {"README.md": {"bytes": 10464, "sha256": "d5aabf145d341366745ac703b5844c442c143943b6c77929481395c822b1c28c"},
                             "wikitext-2-raw-v1/train-00000-of-00001.parquet": {"bytes": 6357543,
                                                                                 "sha256": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"}}}
# Dataclass fields that are operational (device / scratch / bookkeeping metadata) and may legitimately differ after GPTQModel.load. EVERYTHING else
# (all algorithm fields, nested Hessian, every disabled transform) must still equal the reviewed recipe; operational differences are recorded, not hidden.
OPERATIONAL_DATACLASS_FIELDS = ("device", "offload_to_disk_path", "_offload_temp_dir", "meta", "telemetry")
# Algorithm-defining keys of the exported / serialized quantize_config (top level) and of its 'meta' block.
SAVED_ALGO_TOP = ("bits", "group_size", "desc_act", "lm_head", "method", "quant_method", "format", "checkpoint_format", "pack_dtype", "sym")
SAVED_ALGO_META = ("fallback", "gptaq", "mse", "mock_quantization", "act_group_aware", "hessian")
REVIEWED_SOURCE_SHA256 = {                                               # w4-api-review.txt, installed GPTQModel 7.8
    "quantization/config.py": "b864c349cc87fff6daefc30cd2fbc172f6ea64e6708933881d36d7bb5225a15e",
    "quantization/gptq.py": "e8bf1306248b8af1b17dfe3f44214cf01141b829dd3d3a038e4f8d9b32ee83cb",
    "models/base.py": "d76beaf87f63dad671cb071e54e8165a05fe24f13acc513500450f98373990ea",
    "models/definitions/llama.py": "2eb6cf9decf6710edb8a435f2b5a9c885a77d88f8d34f31a9b1d9497e9f8cc52",
    "models/definitions/qwen2.py": "7736a45a1fb93a8279b90f907b74092c4290c4e3d8fb0c078cd045c460cc79da",
    "utils/calibration.py": "11cadf2acc35713099f1dcf996b891cafe905fd380172995ae32cb0f35b95bb3",
    "looper/module_looper.py": "9eb176838a6c8045337c92d154f24e9d440640312edad553b642ae87d0fb7473",
    "nn_modules/qlinear/marlin.py": "058f409325213e0839e33480b81bb46ffd6d52bafbe2fa919508d27f0c2513c3"}
# Hidden fallback / recovery / sanitation events that put an arm OUTSIDE the frozen recipe (Astra review). Case-insensitive; all must have zero matches.
FORBIDDEN_LOG = {
    "hessian_cholesky_failure": r"Hessian Cholesky failed",
    "hessian_diagonal_floor": r"Hessian diagonal floor",
    "hessian_recovery_failure": r"remained non positive-definite",
    "damp_recovery": r"damp recovery",
    "hessian_non_finite_or_degenerate": r"Hessian contains non-finite|Hessian diagonal is degenerate|Hessian is not exactly symmetric",
    "cpu_fallback_after_oom": r"CUDA OOM during|falling back to CPU|fell back to CPU Hessian|CPU fallback complete",
    "zero_scale_bypassed": r"zero scale found and bypassed",
    "rtn_or_failsafe_or_mock_retry": r"fail safe mode|mock quantization retry|fallback quantization \(observed|fallback\(|Failed due to `NaN` loss|data_independent_fallback",
    "sentinel_loss": r"\b999999999\b",
    "traceback": r"Traceback \(most recent call last\)",
    "cuda_out_of_memory": r"CUDA out of memory|OutOfMemoryError"}
TOKENIZER_NOTE = "all non-weight files of the BF16 manifest entry (tokenizer, vocab, merges, config) are hash-verified"


# =========================================================================== small helpers
def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def normalize(s: str) -> str:
    """Same rule as the fresh/semantic exclusion machinery: NFKC, casefold, whitespace collapse."""
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def new_path(path) -> Path:
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"{p} exists; this command writes NEW locations only")
    return p


def emit(event: str, **kw) -> None:
    print(json.dumps({"event": event, **kw}, default=str), flush=True)


def code_hashes() -> dict:
    return {"script_sha256": jb.sha256_file(__file__), "baseline_helper_sha256": jb.sha256_file(jb.__file__)}


def json_state(x):
    """Complete JSON-safe state of a (possibly nested) config object. Unknown objects become an explicit marker so a comparison fails loudly."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: json_state(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, enum.Enum):
        return json_state(x.value)
    if type(x).__name__ == "dtype" and str(x).startswith("torch."):
        return str(x)
    torch = sys.modules.get("torch")                       # NO import here: the pure helper must not pull in torch / CUDA / GPTQModel
    if torch is not None and isinstance(x, torch.device):  # a REAL torch.device only (a look-alike class stays unserializable); str keeps the index
        return str(x)                                      # 'cpu', 'cuda', 'cuda:0', 'cuda:1' are distinct canonical strings
    if isinstance(x, (list, tuple)):
        return [json_state(v) for v in x]
    if isinstance(x, dict):
        return {str(k): json_state(v) for k, v in x.items()}
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return {"__unserializable__": type(x).__name__}


def diff_json(actual, expected, path: str = "") -> list:
    """Every difference between two JSON structures (missing / extra keys, type or value changes); [] means identical."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        out = [f"{path}/{k}: missing" for k in expected if k not in actual] + [f"{path}/{k}: unexpected field" for k in actual if k not in expected]
        for k in expected:
            if k in actual:
                out += diff_json(actual[k], expected[k], f"{path}/{k}")
        return out
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return [f"{path}: length {len(actual)} != {len(expected)}"]
        return [d for i, (a, b) in enumerate(zip(actual, expected)) for d in diff_json(a, b, f"{path}[{i}]")]
    if isinstance(actual, bool) or isinstance(expected, bool):
        same = type(actual) is type(expected) and actual == expected           # True must not equal 1
    elif isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        same = actual == expected                                               # 0 == 0.0 (JSON round trip)
    else:
        same = type(actual) is type(expected) and actual == expected
    return [] if same else [f"{path}: {actual!r} != {expected!r}"]


# =========================================================================== 1. calibration
def verify_wikitext_source(manifest: dict, source_dir, pinned: dict = None) -> dict:
    """The supplied manifest must BE the pinned TRAIN raw-v1 source (repo/revision/config/split and the exact file set, sizes, hashes), not merely carry fields."""
    pinned = PINNED_WIKITEXT if pinned is None else pinned
    for k in ("repo", "revision", "config", "split", "files", "license_tags"):
        if k not in manifest:
            raise AssertionError(f"wikitext source manifest lacks {k!r}")
    for k in ("repo", "revision", "config", "split"):
        if manifest[k] != pinned[k]:
            raise AssertionError(f"wikitext manifest {k} {manifest[k]!r} != pinned {pinned[k]!r}")
    if set(manifest["files"]) != set(pinned["files"]):
        raise AssertionError(f"wikitext manifest file set {sorted(manifest['files'])} != pinned {sorted(pinned['files'])}")
    for rel, want in pinned["files"].items():
        ent = manifest["files"][rel]
        if ent.get("bytes") != want["bytes"] or ent.get("sha256") != want["sha256"]:
            raise AssertionError(f"wikitext manifest entry {rel} differs from the pinned size/sha256")
    out = {}
    for rel, ent in manifest["files"].items():
        p = Path(source_dir) / Path(ent["local_path"]).name
        if not p.is_file():
            raise AssertionError(f"{p} is missing")
        if p.stat().st_size != ent["bytes"]:
            raise AssertionError(f"{p}: {p.stat().st_size} bytes != pinned {ent['bytes']}")
        if jb.sha256_file(p) != ent["sha256"]:
            raise AssertionError(f"{p}: sha256 differs from the pinned manifest")
        out[rel] = {"path": str(p), "bytes": ent["bytes"], "sha256": ent["sha256"]}
    if not any(r.endswith(".parquet") for r in out):
        raise AssertionError("no parquet file in the manifest")
    return out


def verify_non_weight_files(model_dir, entry: dict) -> dict:
    """Tokenizer / config files of the BF16 manifest entry (everything except the weight shards), byte size + sha256."""
    out = {}
    for name, want in sorted(entry["files"].items()):
        if name.endswith(".safetensors"):
            continue
        p = Path(model_dir) / name
        if not p.is_file() or p.stat().st_size != want["bytes"] or jb.sha256_file(p) != want["sha256"]:
            raise AssertionError(f"{p}: missing or differs from the BF16 manifest")
        out[name] = want["sha256"]
    if "tokenizer.json" not in out and "vocab.json" not in out:
        raise AssertionError("manifest entry has no tokenizer files")
    return out


def read_parquet_texts(path) -> list:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:   # pragma: no cover
        raise RuntimeError("pyarrow is required to read the pinned WikiText parquet") from e
    return pq.read_table(str(path), columns=["text"]).column("text").to_pylist()


def join_texts(texts: list) -> tuple:
    """Nonempty raw entries (literally text != '', NOT stripped) joined with two newlines. Whitespace-only entries are counted so root can see whether
    the literal reading of 'nonempty' matters."""
    kept = [t for t in texts if t != ""]
    return "\n\n".join(kept), {"n_entries": len(texts), "n_nonempty": len(kept), "n_whitespace_only_kept": sum(1 for t in kept if not t.strip())}


def make_windows(ids: list, seq_len: int = SEQ_LEN) -> list:
    """Consecutive NON-overlapping COMPLETE windows from token 0; a final partial window is dropped."""
    return [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]


def load_question_norms(paths: list) -> tuple:
    """{sha256(normalized question): normalized question} from jsonl files whose rows carry a 'question' (panel / bank files, passed at run time)."""
    norms, files = {}, []
    for p in paths:
        rows = jb.read_jsonl(p)
        if not rows:
            raise ValueError(f"{p}: no rows")
        for r in rows:
            if not isinstance(r, dict) or not isinstance(r.get("question"), str) or not normalize(r["question"]):
                raise ValueError(f"{p}: a row has no non-empty 'question'")
            n = normalize(r["question"])
            norms[sha_text(n)] = n
        files.append({"name": Path(p).name, "sha256": jb.sha256_file(p), "n_rows": len(rows)})
    if not norms:
        raise ValueError("no evaluation questions supplied; the verbatim-exclusion check cannot be skipped")
    return norms, files


def select_windows(windows: list, decode, norms: dict, n_rows: int = N_ROWS) -> tuple:
    """First n_rows windows in order, skipping (and recording) any window whose normalized decoded text contains a normalized evaluation question."""
    selected, skipped = [], []
    for idx, w in enumerate(windows):
        if len(selected) == n_rows:
            break
        text = normalize(decode(w))
        hits = sorted(h for h, q in norms.items() if q in text)
        if hits:
            skipped.append({"window_index": idx, "token_sha256": jb.token_hash(w), "matched_question_sha256": hits})
        else:
            selected.append({"window_index": idx, "row": len(selected), "token_sha256": jb.token_hash(w), "ids": w})
    if len(selected) < n_rows:
        raise ValueError(f"only {len(selected)} usable complete windows < {n_rows} required ({len(skipped)} skipped)")
    return selected, skipped


def build_calibration(texts: list, tokenizer, norms: dict, n_rows: int = N_ROWS, seq_len: int = SEQ_LEN) -> tuple:
    joined, stats = join_texts(texts)
    ids = [int(t) for t in tokenizer(joined, add_special_tokens=False)["input_ids"]]
    specials = sorted({int(t) for t in getattr(tokenizer, "all_special_ids", [])})
    windows = make_windows(ids, seq_len)
    selected, skipped = select_windows(windows, lambda w: tokenizer.decode(w, skip_special_tokens=False), norms, n_rows)
    used = [t for s in selected for t in s["ids"]]
    if set(used) & set(specials):
        raise ValueError("a calibration window contains a special-token id (a literal special string in the text?)")
    stats.update(joined_text_sha256=sha_text(joined), n_tokens=len(ids), n_complete_windows=len(windows), special_token_ids=specials)
    return selected, skipped, stats


def rows_document(selected: list, seq_len: int = SEQ_LEN) -> dict:
    return {"input_ids": [s["ids"] for s in selected], "attention_mask": [[1] * seq_len for _ in selected]}


def rows_digest(token_hashes: list) -> str:
    return sha_text(json.dumps(token_hashes))


def validate_calibration(doc: dict, prov: dict, n_rows: int = N_ROWS, seq_len: int = SEQ_LEN) -> list:
    """Independent re-check of the frozen rows against their provenance: count, shape, mask, order, non-overlap, hashes, special ids. Returns rows."""
    errs = []
    ids, mask = doc.get("input_ids"), doc.get("attention_mask")
    if set(doc) != {"input_ids", "attention_mask"} or not isinstance(ids, list) or not isinstance(mask, list):
        raise ValueError("calibration rows: schema must be exactly {input_ids, attention_mask}")
    if len(ids) != n_rows or len(mask) != n_rows:
        errs.append(f"{len(ids)} rows / {len(mask)} masks != {n_rows}")
    for i, (r, m) in enumerate(zip(ids, mask)):
        if len(r) != seq_len or not all(type(t) is int for t in r):
            errs.append(f"row {i}: not {seq_len} int token ids")
        if m != [1] * seq_len:
            errs.append(f"row {i}: attention_mask is not all ones")
    jb._raise_if(errs, "calibration validation failed")
    hashes = [jb.token_hash(r) for r in ids]
    sel = prov["selected_windows"]
    if hashes != [s["token_sha256"] for s in sel] or [s["row"] for s in sel] != list(range(n_rows)):
        errs.append("row token hashes / order differ from the provenance")
    widx = [s["window_index"] for s in sel]
    skipped = [s["window_index"] for s in prov["skipped_windows"]]
    if widx != sorted(set(widx)) or set(widx) & set(skipped) or sorted(widx + skipped) != list(range(max(widx) + 1)):
        errs.append("selected + skipped windows are not the consecutive non-overlapping prefix of complete windows")
    if rows_digest(hashes) != prov["rows_sha256"] or prov["total_attended_tokens"] != n_rows * seq_len or sum(len(r) for r in ids) != n_rows * seq_len:
        errs.append("rows digest / attended token total differ from the provenance")
    if set(t for r in ids for t in r) & set(prov["special_token_ids"]):
        errs.append("a row contains a special-token id (BOS/EOS insertion)")
    jb._raise_if(errs, "calibration validation failed")
    return [{"input_ids": r, "attention_mask": m} for r, m in zip(ids, mask)]


def load_calibration(cal_dir, entry: dict = None, n_rows: int = N_ROWS, seq_len: int = SEQ_LEN) -> tuple:
    d = Path(cal_dir)
    prov_path = d / "calibration_provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if prov.get("run_id") != RUN_ID or jb.sha256_file(d / "calibration_rows.json") != prov["rows_file_sha256"]:
        raise AssertionError("calibration rows file differs from its provenance (tampered or wrong run)")
    rows = validate_calibration(json.loads((d / "calibration_rows.json").read_text(encoding="utf-8")), prov, n_rows, seq_len)
    if entry is not None:
        want = {n: v["sha256"] for n, v in entry["files"].items() if not n.endswith(".safetensors")}
        if prov["tokenizer_files_sha256"] != want:
            raise AssertionError("calibration was tokenized with a tokenizer that differs from the BF16 manifest")
    return rows, prov, jb.sha256_file(prov_path)


def do_prepare_calibration(a, tokenizer=None, texts=None, pinned=None) -> int:
    out = new_path(a.output_dir)
    manifest = json.loads(Path(a.source_manifest).read_text(encoding="utf-8"))
    src = verify_wikitext_source(manifest, a.source_dir, pinned)
    _, entry = jb.load_manifest_entry(a.base_manifest)
    tok_files = verify_non_weight_files(a.model_dir, entry)
    norms, qfiles = load_question_norms(a.question_file)
    if texts is None:
        texts = read_parquet_texts(next(v["path"] for k, v in src.items() if k.endswith(".parquet")))
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(a.model_dir), local_files_only=True)
    selected, skipped, stats = build_calibration(texts, tokenizer, norms)
    doc = rows_document(selected)
    hashes = [s["token_sha256"] for s in selected]
    out.mkdir(parents=True)
    (out / "calibration_rows.json").write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    prov = {"run_id": RUN_ID, "created_unix": time.time(), **code_hashes(), "seed": SEED, "seed_note": "recorded; tokenization/windowing are deterministic",
            "source": {"repo": manifest["repo"], "revision": manifest["revision"], "config": manifest["config"], "split": manifest["split"],
                       "license_tags": manifest["license_tags"], "files": src, "manifest_sha256": jb.sha256_file(a.source_manifest)},
            "tokenizer_files_sha256": tok_files, "tokenizer_note": TOKENIZER_NOTE, "tokenizer_class": type(tokenizer).__name__,
            "join": "nonempty raw entries (text != '') joined with two newlines; not stripped; add_special_tokens=False", **stats,
            "n_rows": N_ROWS, "seq_len": SEQ_LEN, "batch_size": 1, "total_attended_tokens": N_ROWS * SEQ_LEN, "selected_windows": [{k: v for k, v in s.items() if k != "ids"} for s in selected],
            "skipped_windows": skipped, "rows_sha256": rows_digest(hashes), "rows_file_sha256": jb.sha256_file(out / "calibration_rows.json"),
            "evaluation_question_files": qfiles, "n_evaluation_questions": len(norms), "evaluation_questions_digest": sha_text(json.dumps(sorted(norms))),
            "no_labels_no_generation": True}
    validate_calibration(doc, prov)
    jb.write_new_json(out / "calibration_provenance.json", prov)
    emit("calibration_prepared", out=str(out), rows=N_ROWS, tokens=prov["total_attended_tokens"], skipped=[s["window_index"] for s in skipped], n_nonempty=stats["n_nonempty"],
         n_whitespace_only_kept=stats["n_whitespace_only_kept"], rows_sha256=prov["rows_sha256"])
    return 0


# =========================================================================== effective config (Astra list; DIRECT construction)
def build_gptq_kwargs(api, scratch: str) -> dict:
    """Exactly w4-api-review.txt (algorithm fields) + the shared operational/memory choices. Every key is passed explicitly to GPTQConfig(**kw),
    a dataclass: an unknown field raises TypeError, nothing is filtered or ignored."""
    return {"bits": 4, "group_size": 128, "sym": True, "desc_act": False, "act_group_aware": False, "true_sequential": True, "static_groups": False,
            "damp_percent": 0.01, "damp_auto_increment": 0.0, "mse": 0.0, "fallback": None, "method": api.METHOD.GPTQ, "format": api.FORMAT.GPTQ_V2,
            "pack_dtype": api.torch.int32, "activation": None, "lm_head": False, "dynamic": None, "adapter": None, "rotation": None, "preprocessors": [],
            "smoother": None, "smooth": None, "gptaq": None, "foem": None, "gsq": None, "gsq_training": None, "mock_quantization": False,
            "hessian": api.HessianConfig(staging_dtype=api.torch.float32, chunk_size=None, chunk_bytes=None, dedup_shared_inputs=False),
            "device": "cuda:0", "calibration_data_device": "cpu", "auto_forward_data_parallel": False, "pack_impl": "cpu",
            "wait_for_submodule_finalizers": True, "offload_to_disk": True, "offload_to_disk_path": scratch}


def expected_state(proposed: dict, scratch: str) -> tuple:
    """The root-built effective config with ONLY the operational scratch path substituted (nothing else is normalized)."""
    dc, ex = copy.deepcopy(proposed["dataclass"]), copy.deepcopy(proposed["export_config"])
    dc["offload_to_disk_path"] = scratch
    ex["meta"]["offload_to_disk_path"] = scratch
    return dc, ex


def compare_effective(state: dict, export: dict, want_dc: dict, want_ex: dict) -> tuple:
    """(algorithm_diffs, operational_diffs). Operational dataclass fields are split off by NAME only (OPERATIONAL_DATACLASS_FIELDS); an unexpected extra field,
    any algorithm field, nested Hessian or disabled transform that differs is an algorithm diff. The exported config is compared on its algorithm keys."""
    keep = lambda d: {k: v for k, v in d.items() if k not in OPERATIONAL_DATACLASS_FIELDS}
    algo = [f"dataclass{d}" for d in diff_json(keep(state), keep(want_dc))]
    ops = [f"dataclass{d}" for d in diff_json({k: state[k] for k in OPERATIONAL_DATACLASS_FIELDS if k in state},
                                              {k: want_dc[k] for k in OPERATIONAL_DATACLASS_FIELDS if k in want_dc})]
    for k in SAVED_ALGO_TOP:
        algo += [f"export_config{d}" for d in diff_json(export.get(k, {"__missing__": 1}), want_ex.get(k, {"__missing__": 1}), f"/{k}")]
    meta, want_meta = export.get("meta") or {}, want_ex.get("meta") or {}
    for k in SAVED_ALGO_META:
        algo += [f"export_config{d}" for d in diff_json(meta.get(k, {"__missing__": 1}), want_meta.get(k, {"__missing__": 1}), f"/meta/{k}")]
    return algo, ops


def check_effective_now(cfg, proposed: dict, scratch: str, where: str) -> dict:
    """Assert the algorithm of the LIVE config object (dataclass state + to_dict export) equals the reviewed recipe; used before load, after load (immediately
    before quantize) and after quantize. Operational device/scratch/bookkeeping differences are recorded."""
    want_dc, want_ex = expected_state(proposed, scratch)
    algo, ops = compare_effective(json_state(cfg), json_state(cfg.to_dict()), want_dc, want_ex)
    if algo:
        raise AssertionError(f"effective algorithm differs from the reviewed recipe {where}: " + "; ".join(algo[:20]))
    return {"where": where, "algorithm_differences": [], "operational_differences": ops}


def check_saved_config(qcfg, proposed_export: dict) -> dict:
    """The SERIALIZED quantize_config.json must exist and be a real GPTQ_V2 config with the reviewed algorithm keys and disabled options (extra bookkeeping
    keys such as quantizer/uri are recorded, never required)."""
    if not isinstance(qcfg, dict) or not qcfg:
        raise AssertionError("saved quantize_config.json is missing or empty")
    errs = []
    for lit, want in (("checkpoint_format", "gptq_v2"), ("format", "gptq_v2"), ("method", "gptq"), ("quant_method", "gptq")):
        if qcfg.get(lit) != want:
            errs.append(f"saved {lit} {qcfg.get(lit)!r} != {want!r}")
    for k in SAVED_ALGO_TOP:
        errs += [f"saved{d}" for d in diff_json(qcfg.get(k, {"__missing__": 1}), proposed_export.get(k, {"__missing__": 1}), f"/{k}")]
    meta, want_meta = qcfg.get("meta") or {}, proposed_export.get("meta") or {}
    for k in SAVED_ALGO_META:
        errs += [f"saved{d}" for d in diff_json(meta.get(k, {"__missing__": 1}), want_meta.get(k, {"__missing__": 1}), f"/meta/{k}")]
    jb._raise_if(errs, "saved quantize_config.json is not the reviewed GPTQ_V2 recipe")
    return {"checked_top": list(SAVED_ALGO_TOP), "checked_meta": list(SAVED_ALGO_META), "extra_top_keys": sorted(set(qcfg) - set(SAVED_ALGO_TOP) - {"meta"})}


def check_config(cfg, proposed: dict, scratch: str) -> dict:
    """Assert every requested effective field including nested configs (dataclass state AND exported config) equals the root-built proposal."""
    if proposed.get("status") != PROPOSED_STATUS or "dataclass" not in proposed or "export_config" not in proposed:
        raise AssertionError("proposed effective config is not the root-constructed CONFIG_CONSTRUCTION_PASS_NO_EXECUTION record")
    want_dc, want_ex = expected_state(proposed, scratch)
    state, export = json_state(cfg), json_state(cfg.to_dict())
    diffs = [f"dataclass{d}" for d in diff_json(state, want_dc)] + [f"export_config{d}" for d in diff_json(export, want_ex)]
    if diffs:
        raise AssertionError("effective GPTQConfig differs from the frozen proposal: " + "; ".join(diffs[:20]))
    return {"dataclass": state, "export_config": export}


# =========================================================================== package / source verification
def find_package_root(name: str = "gptqmodel") -> Path:
    spec = importlib.util.find_spec(name)         # does not import the package (the solver flag must be set first)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"{name} is not installed")
    return Path(list(spec.submodule_search_locations)[0])


def verify_package_sources(root, allow_difference: bool = False, expected: dict = None) -> dict:
    expected = REVIEWED_SOURCE_SHA256 if expected is None else expected
    files, bad = {}, []
    for rel, want in expected.items():
        p = Path(root) / rel
        got = jb.sha256_file(p) if p.is_file() else None
        files[rel] = {"sha256": got, "reviewed_sha256": want, "match": got == want}
        if got != want:
            bad.append(rel)
    if bad and not allow_difference:
        raise AssertionError(f"installed GPTQModel sources differ from the reviewed revision: {bad}")
    return {"all_match": not bad, "differences_allowed_by_flag": bool(bad), "files": files}


def package_versions() -> dict:
    import importlib.metadata as md
    out = {}
    for n in ("gptqmodel", "torch", "transformers", "safetensors", "numpy", "pyarrow", "tokenicer", "triton"):
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    return out


def tie_api_source_hashes() -> dict:
    """Installed implementation evidence for the lazy loader and HF tying APIs; no package import or model call."""
    files = {"gptqmodel": ("utils/structure.py", "utils/hf.py", "models/base.py"),
             "transformers": ("modeling_utils.py", "models/qwen2/modeling_qwen2.py")}
    out = {}
    for package, names in files.items():
        root = find_package_root(package)
        for name in names:
            path = root / name
            if not path.is_file():
                raise AssertionError(f"required tie API source is missing: {path}")
            out[f"{package}/{name}"] = {"path": str(path), "sha256": jb.sha256_file(path)}
    return out


def verify_dir_record(d, recorded: dict) -> dict:
    d = Path(d)
    names = sorted(p.name for p in d.iterdir())
    if names != sorted(recorded):
        raise AssertionError(f"{d}: file set {names} != recorded {sorted(recorded)}")
    out = {}
    for n in names:
        p = d / n
        if p.is_symlink() or not p.is_file() or jb.sha256_file(p) != recorded[n]:
            raise AssertionError(f"{p}: not a regular file with the recorded sha256")
        out[n] = recorded[n]
    return out


def tensor_sha(t) -> str:
    import torch
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def verify_parent(a, entry: dict) -> dict:
    """original: every BF16-manifest file. candidate2: the materialization record's files + all non-shard files equal to the manifest + the edited tensor."""
    if a.parent == "original":
        return {"parent": "original", "dir": str(a.model_dir), "file_sha256": jb.verify_model_dir(a.model_dir, entry)}
    if a.parent not in ("candidate2", "control"):
        raise ValueError(f"unsupported parent {a.parent!r}")
    mrec = json.loads(Path(a.materialization).read_text(encoding="utf-8"))
    edited = mrec["edited_param_sha256"]
    control_chain = None
    if a.parent == "control":
        rd = Path(a.control_run_dir)
        if Path(a.materialization).resolve() != (rd / "control_materialization.json").resolve() or jb.sha256_file(a.materialization) != a.expect_control_materialization_sha256:
            raise AssertionError("control materialization is not the exact root-sealed control record")
        names = {"freeze": "control_freeze.json", "fit": "control_fit.json", "cap": "control_cap.json", "materialization": "control_materialization.json"}
        hashes = {k: jb.sha256_file(rd / name) for k, name in names.items()}
        records = {k: json.loads((rd / name).read_text(encoding="utf-8")) for k, name in names.items()}
        control_chain = check_control_parent_records(records, hashes, entry)
    elif mrec.get("run_id") != "judge-bf16-edit-002" or mrec["spec"].get("candidate") != "judge-bf16-edit-002" or edited != CANDIDATE2_EDITED_SHA256:
        raise AssertionError("materialization record is not the frozen candidate2")
    expected_sha = CONTROL_EDITED_SHA256 if a.parent == "control" else CANDIDATE2_EDITED_SHA256
    got = verify_dir_record(a.model_dir, mrec["output_file_sha256"])
    for n, h in got.items():
        if n != mrec["modified_shard"] and h != entry["files"][n]["sha256"]:
            raise AssertionError(f"{n}: {a.parent} config/tokenizer/unchanged shard must equal the BF16 manifest")
    from safetensors import safe_open
    idx = json.loads((Path(a.model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    with safe_open(str(Path(a.model_dir) / idx[SOURCE_PARAM]), framework="pt", device="cpu") as f:
        edited_now = tensor_sha(f.get_tensor(SOURCE_PARAM))
    if edited_now != expected_sha or idx[SOURCE_PARAM] != mrec["modified_shard"]:
        raise AssertionError(f"edited layer-35 down_proj tensor/shard differs from the frozen {a.parent}")
    result = {"parent": a.parent, "dir": str(a.model_dir), "file_sha256": got, "materialization_sha256": jb.sha256_file(a.materialization),
              "edited_param_sha256": edited_now}
    if control_chain is not None:
        result["control_chain"] = control_chain
    return result


SOURCE_PARAM = "model.layers.35.mlp.down_proj.weight"
CANDIDATE2_EDITED_SHA256 = "3b73ce9e62683eeb55ee0fd6f2d80c2e9201e20d2a5861a320ce9e9810b0467d"
CONTROL_EDITED_SHA256 = "f11b037112393dbf2fb2f3e2d33f1ba176244dd563889b749aa99a5eb006e4cd"
ORIGINAL_SOURCE_SHA256 = "ca8a90022cb3584a90927030c8b71214a51a9cd49a1355688edce3a5cde7713b"
CONTROL_CAP_B = 1.4464123900485397


def check_control_parent_records(records: dict, hashes: dict, entry: dict) -> dict:
    """Read-only approved control chain binding; never imports control/edit code or recomputes an intervention."""
    freeze, fit, cap, mat = (records[k] for k in ("freeze", "fit", "cap", "materialization"))
    errs = []
    for k, rec in records.items():
        if rec.get("run_id") != "judge-control-001" or rec.get("kind") != ("control_materialization" if k == "materialization" else f"control_{k}"):
            errs.append(f"{k}: not the approved control record")
        if k != "freeze" and (rec.get("completed") is not True or rec.get("freeze_sha256") != hashes["freeze"]):
            errs.append(f"{k}: incomplete or wrong freeze")
    if cap.get("fit_record_sha256") != hashes["fit"] or mat.get("cap_record_sha256") != hashes["cap"]:
        errs.append("freeze/fit/cap/materialization chain differs")
    if mat.get("edited_param_sha256") != CONTROL_EDITED_SHA256 or cap.get("expected_patched_parameter_raw_sha256") != CONTROL_EDITED_SHA256 \
            or mat.get("parameter") != SOURCE_PARAM or mat.get("changed_tensors") != [SOURCE_PARAM] or mat.get("source_parameter_raw_sha256") != ORIGINAL_SOURCE_SHA256:
        errs.append("control parameter/source/changed-tensor identity differs")
    source_files = {n: v["sha256"] for n, v in entry["files"].items()}
    if mat.get("source_file_sha256") != source_files or not mat.get("output_file_sha256") or set(mat["output_file_sha256"]) != set(source_files):
        errs.append("control source/output file set differs from original manifest")
    st = mat.get("stats") or {}
    norm = st.get("actual_norm")
    if not isinstance(norm, (float, int)) or isinstance(norm, bool) or not math.isfinite(norm) or not 0 < norm <= CONTROL_CAP_B \
            or mat.get("cap_B") != CONTROL_CAP_B or not st.get("changed_bf16_values") or cap.get("stats") != st:
        errs.append("actual rounded control cap/stats are not the approved values")
    if not mat.get("control_factors_file_sha256") or mat.get("control_factors_file_sha256") != cap.get("control_factors_file_sha256"):
        errs.append("control factor hash chain differs")
    code_paths = {"script_sha256": "judge_control_001.py", "judge_baseline_001": "judge_baseline_001.py", "judge_edit_001": "judge_edit_001.py", "judge_followup_001": "judge_followup_001.py"}
    code = {k: jb.sha256_file(Path(__file__).resolve().parent / name) for k, name in code_paths.items()}
    if any(r.get("code") != code for r in records.values()):
        errs.append("control implementation source hashes differ from recorded approved chain")
    jb._raise_if(errs, "control quantization parent")
    return {"record_sha256": hashes, "code": code, "cap_B": CONTROL_CAP_B, "actual_norm": norm, "edited_param_sha256": CONTROL_EDITED_SHA256}


# =========================================================================== saved-checkpoint inventory (pure)
def expected_quantized_names(n_layers: int = N_LAYERS) -> list:
    return [f"model.layers.{i}.{m}" for i in range(n_layers) for m in LAYER_MODULES]


def linear_dims(cfg: dict) -> dict:
    h, inter, heads, kv = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or h // heads
    return {"self_attn.q_proj": (h, heads * hd), "self_attn.k_proj": (h, kv * hd), "self_attn.v_proj": (h, kv * hd), "self_attn.o_proj": (heads * hd, h),
            "mlp.gate_proj": (h, inter), "mlp.up_proj": (h, inter), "mlp.down_proj": (inter, h)}


def expected_exception_names(n_layers: int, tied: bool) -> set:
    names = {"model.embed_tokens.weight", "model.norm.weight"} | (set() if tied else {"lm_head.weight"})
    for i in range(n_layers):
        names |= {f"model.layers.{i}.input_layernorm.weight", f"model.layers.{i}.post_attention_layernorm.weight"}
        names |= {f"model.layers.{i}.self_attn.{p}_proj.bias" for p in "qkv"}
    return names


def check_inventory(meta: dict, cfg: dict, stats_fn=None, n_layers: int = N_LAYERS, group: int = 128) -> dict:
    """meta: {tensor name: {'dtype': 'I32'|'BF16'|'F16', 'shape': [...]}} from the SAVED checkpoint headers. Fails closed on any missing / extra /
    wrongly typed tensor. Quantized: qweight/qzeros/g_idx int32, scales finite POSITIVE + canonical g_idx + exact GPTQ_V2 symmetric zero point 8 (packed 0x88888888) via stats_fn, all 252 modules incl. layer-35 down_proj with NO .weight left.
    Everything else (tied embedding/head, norms, attention biases) must be BF16 -- the same declared precision in both arms."""
    errs, dims, tied = [], linear_dims(cfg), bool(cfg.get("tie_word_embeddings", True))
    quant = expected_quantized_names(n_layers)
    used = set()
    for name in quant:
        in_f, out_f = dims[name.split(".", 3)[3]]
        want = {"qweight": ("I32", [in_f // 8, out_f]), "qzeros": ("I32", [in_f // group, out_f // 8]), "g_idx": ("I32", [in_f])}
        for suf, (dt, shape) in want.items():
            m = meta.get(f"{name}.{suf}")
            used.add(f"{name}.{suf}")
            if m is None or m["dtype"] != dt or list(m["shape"]) != shape:
                errs.append(f"{name}.{suf}: {m} != {dt}{shape}")
        s = meta.get(f"{name}.scales")
        used.add(f"{name}.scales")
        if s is None or s["dtype"] not in ("F16", "BF16") or list(s["shape"]) != [in_f // group, out_f]:
            errs.append(f"{name}.scales: {s} unexpected")
        if f"{name}.weight" in meta:
            errs.append(f"{name}.weight present: the module was not quantized (a BF16 exception is not allowed, incl. layer-35 down_proj)")
        if stats_fn is not None:
            st = stats_fn(name)
            if not st.get("scales_finite_positive") or not st.get("g_idx_canonical") or not st.get("qzeros_v2_zero8"):
                errs.append(f"{name}: tensor content check failed {st}")
    exc_expected = expected_exception_names(n_layers, tied)
    exc = {k: v for k, v in meta.items() if k not in used}
    if set(exc) != exc_expected:
        errs.append(f"high-precision tensor set differs: missing {sorted(exc_expected - set(exc))[:5]} extra {sorted(set(exc) - exc_expected)[:5]}")
    errs += [f"{k}: {v['dtype']} is not BF16" for k, v in exc.items() if v["dtype"] != "BF16"]
    jb._raise_if(errs, "saved checkpoint inventory failed")
    return {"n_quantized_modules": len(quant), "layer35_down_quantized": f"{PARAM_35_DOWN}" in quant, "n_high_precision_tensors": len(exc), "tied": tied,
            "high_precision_dtypes": sorted({v["dtype"] for v in exc.values()}), "scale_dtypes": sorted({meta[f"{n}.scales"]["dtype"] for n in quant})}


def logical_params_from_config(cfg: dict, n_layers: int = None) -> int:
    """Independent dense parameter count of a Qwen2-style checkpoint from config.json alone (tied embedding counted once; q/k/v biases; RMSNorm weights)."""
    h, inter, heads, kv, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["vocab_size"]
    n_layers = cfg["num_hidden_layers"] if n_layers is None else n_layers
    hd = cfg.get("head_dim") or h // heads
    attn = h * heads * hd + h * kv * hd * 2 + heads * hd * h + (heads * hd + 2 * kv * hd)     # q,k,v,o weights + q,k,v biases
    mlp = 3 * h * inter
    total = vocab * h + n_layers * (attn + mlp + 2 * h) + h
    return total if cfg.get("tie_word_embeddings", True) else total + vocab * h


def byte_accounting(meta: dict, file_bytes: dict, n_logical_params: int) -> dict:
    """Actual storage / effective bits (NOT a borrowed cap). file_bytes = {name: bytes} of ALL files saved for the model (safetensors AND config / quantize
    config / tokenizer / generation metadata). The headline figure uses ALL saved files; the safetensors-only and tensor-payload figures are labeled separately."""
    if not isinstance(n_logical_params, int) or n_logical_params <= 0:
        raise ValueError("logical parameter count (tied weights once) is required for effective-bit accounting")
    size = {"I32": 4, "F16": 2, "BF16": 2, "F32": 4}
    quant_suffix = ("qweight", "qzeros", "scales", "g_idx")
    qb = sum(math.prod(v["shape"]) * size[v["dtype"]] for k, v in meta.items() if k.rsplit(".", 1)[-1] in quant_suffix)
    hb = sum(math.prod(v["shape"]) * size[v["dtype"]] for k, v in meta.items() if k.rsplit(".", 1)[-1] not in quant_suffix)
    st = sum(b for n, b in file_bytes.items() if n.endswith(".safetensors"))
    total = sum(file_bytes.values())
    return {"all_saved_files_bytes": total, "safetensors_files_bytes": st, "non_safetensors_files_bytes": total - st, "files": dict(file_bytes),
            "tensor_payload_bytes_quantized": qb, "tensor_payload_bytes_high_precision": hb, "logical_parameters": n_logical_params,
            "effective_bits_per_logical_parameter_all_saved_files": 8.0 * total / n_logical_params,
            "effective_bits_per_logical_parameter_safetensors_only": 8.0 * st / n_logical_params,
            "high_precision_exception_fraction_of_tensor_payload": hb / (qb + hb) if qb + hb else None,
            "note": "tied embedding is stored once on disk and counted once in logical_parameters; no external bpw cap is used"}


# =========================================================================== log / record validation (pure)
def scan_log_text(text: str) -> dict:
    hits = {}
    for name, pat in FORBIDDEN_LOG.items():
        rx = re.compile(pat, re.IGNORECASE)
        lines = [ln.strip()[:240] for ln in text.splitlines() if rx.search(ln)]
        if lines:
            hits[name] = {"count": len(lines), "examples": lines[:3]}
    return hits


def log_events(text: str) -> list:
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.startswith("{") and '"event"' in ln:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


def flatten_rows(result) -> list:
    """Per-module quantize-return rows from the return value of .quantize() (ASSUMED: dict[str, list[row dict]]; a bare list is also accepted).
    Anything else yields no rows, which the validators then report as 252 missing records (never a silent pass)."""
    if isinstance(result, dict):
        return [r for v in result.values() if isinstance(v, list) for r in v if isinstance(r, dict)]
    return [r for r in result if isinstance(r, dict)] if isinstance(result, list) else []


def validate_module_rows(rows: list, expected_names: list, damp: float = 0.01, samples: int = EXPECTED_TOKENS) -> list:
    """Per-module quantize-return rows: exactly one per expected module, finite numeric loss (no sentinel / fallback label), damp exactly 0.01,
    full expected calibration coverage. Returns the list of violations."""
    errs, seen = [], {}
    last = {m.split(".")[-1]: m for m in LAYER_MODULES}
    for r in (r for r in rows if isinstance(r, dict) and "module" in r and "layer" in r):
        leaf = str(r["module"]).split(".")[-1]
        if leaf not in last:
            errs.append(f"unexpected module {r['module']!r}")
            continue
        name = f"model.layers.{int(r['layer'])}.{last[leaf]}"
        if name in seen:
            errs.append(f"{name}: duplicate row")
        seen[name] = r
    errs += [f"{n}: no quantize record" for n in expected_names if n not in seen] + [f"{n}: not an expected module" for n in seen if n not in set(expected_names)]
    for name, r in seen.items():
        try:
            loss = float(r["loss"])
        except (TypeError, ValueError):
            errs.append(f"{name}: non-numeric loss {r.get('loss')!r} (fallback/unknown)")
            loss = None
        if loss is not None and (not math.isfinite(loss) or loss < 0 or loss == 999999999):
            errs.append(f"{name}: loss {loss} is non-finite/negative/sentinel")
        try:
            d = float(r["damp"])
            if abs(d - damp) > 1e-9:
                errs.append(f"{name}: effective damp {d} != {damp}")
        except (TypeError, ValueError, KeyError):
            errs.append(f"{name}: damp missing")
        try:
            if int(float(r["samples"])) != samples:
                errs.append(f"{name}: samples {r['samples']} != {samples}")
        except (TypeError, ValueError, KeyError):
            errs.append(f"{name}: samples missing")
    return errs


def check_log_events(events: list, freeze_sha: str) -> list:
    """Events of THIS frozen run: exactly one quantize_start followed by exactly one quantize_done with completed=True and no error. A missing boundary
    plus unrelated events cannot pass (the required events must be present, not merely 'not a proper subset')."""
    ev = [e for e in events if isinstance(e, dict) and e.get("freeze_sha256") == freeze_sha and e.get("event") in ("quantize_start", "quantize_done")]
    kinds = [e["event"] for e in ev]
    if kinds != ["quantize_start", "quantize_done"]:
        return [f"captured log must contain exactly one quantize_start then one quantize_done of this frozen run; found {kinds} (wrong, truncated or duplicated log)"]
    if ev[1].get("completed") is not True or ev[1].get("error"):
        return ["quantize_done event does not report completed=True without an error"]
    return []


def check_accounting_record(record: dict) -> list:
    """Runtime and storage accounting required for acceptance: actual GPU/CUDA runtime, logical parameter count (dense model == config-derived), and the
    byte accounting over ALL saved files that reproduces the recorded file bytes."""
    errs = []
    rt = record.get("runtime")
    if not isinstance(rt, dict) or not rt.get("gpu") or not rt.get("torch_cuda") or not rt.get("nvidia_smi") or str(rt.get("nvidia_smi")).startswith("unavailable"):
        errs.append("record lacks runtime metadata (GPU / CUDA / driver)")
    lp = record.get("logical_parameters")
    if not isinstance(lp, dict) or not isinstance(lp.get("dense_model"), int) or lp.get("dense_model") != lp.get("from_config") or lp["dense_model"] <= 0:
        errs.append("logical parameter count missing or dense-model count != config-derived count")
    ba, sizes = record.get("byte_accounting"), record.get("saved_file_bytes")
    if not isinstance(ba, dict) or not isinstance(sizes, dict) or ba.get("files") != sizes or ba.get("all_saved_files_bytes") != sum(sizes.values()) \
            or not isinstance(lp, dict) or ba.get("logical_parameters") != lp.get("dense_model"):
        errs.append("byte accounting missing or inconsistent with the saved file bytes / logical parameter count")
    return errs


def validate_run(record: dict, freeze_sha: str, return_rows: list, log_text: str, saved_hashes_now: dict, expected_samples: int = EXPECTED_TOKENS) -> dict:
    """The accepted result: record + per-module rows + captured log + unchanged saved files. Never just exit status 0."""
    errs = []
    if record.get("completed") is not True or record.get("error") or record.get("freeze_sha256") != freeze_sha:
        errs.append("record not completed / has an error / is not bound to the frozen config")
    for k in ("sources_unchanged", "inventory_ok", "config_verified_before_load", "all_252_replaced", "tie_proof_ok", "saved_embedding_matches_source"):
        if record.get(k) is not True:
            errs.append(f"record flag {k} is not true")
    tp = record.get("tie_proof")
    src_emb = tp.get("source_embedding_sha256") if isinstance(tp, dict) else None
    if not src_emb or src_emb != record.get("saved_embedding_sha256") or not (isinstance(tp, dict) and tp.get("ok") is True):
        errs.append("tied-embedding proof missing or the saved embedding hash differs from the source embedding hash")
    if record.get("quantized_module_names") != sorted(expected_quantized_names()):
        errs.append("the quantized module set is not exactly the 252 expected modules")
    errs += validate_module_rows(return_rows, expected_quantized_names(), samples=expected_samples)
    scan = scan_log_text(log_text)
    errs += [f"forbidden log event {k}: {v['count']} x {v['examples'][0]}" for k, v in scan.items()]
    errs += check_log_events(log_events(log_text), freeze_sha)
    if saved_hashes_now != record.get("saved_files_sha256"):
        errs.append("saved model files differ from the recorded hashes")
    errs += check_accounting_record(record)
    return {"accepted": not errs, "errors": errs, "log_scan": scan, "n_module_rows": len(return_rows)}


# =========================================================================== native proof (pure parts)
def check_module_inventory(infos: list, expected_names: list, marlin_cls: str = "MarlinLinear") -> dict:
    errs = []
    marlin = [i for i in infos if i["cls"] == marlin_cls]
    other_q = [i["name"] for i in infos if i["is_quant_linear"] and i["cls"] != marlin_cls]
    if sorted(i["name"] for i in marlin) != sorted(expected_names):
        errs.append(f"{len(marlin)} MarlinLinear modules != the expected {len(expected_names)} names")
    if other_q:
        errs.append(f"non-Marlin quantized linear modules present: {other_q[:5]}")
    for i in marlin:
        if i["qweight_dtype"] != "torch.int32" or i["bits"] != 4 or i["group_size"] != 128:
            errs.append(f"{i['name']}: qweight {i['qweight_dtype']} bits {i['bits']} group {i['group_size']}")
    jb._raise_if(errs, "native module inventory failed")
    return {"n_marlin_modules": len(marlin), "qweight_dtype": "torch.int32", "bits": 4, "group_size": 128}


def check_high_precision(params: list) -> dict:
    """Ordinary (non-quantized-module) parameters: all BF16 on CUDA, listed by dtype."""
    bad = [p["name"] for p in params if p["dtype"] != "torch.bfloat16" or not p["device"].startswith("cuda")]
    if bad:
        raise AssertionError(f"high-precision exceptions not BF16-on-CUDA: {bad[:5]}")
    return {"n_parameters": len(params), "dtypes": sorted({p["dtype"] for p in params})}


def norm_device_type(dt) -> str:
    """'CPU' / 'CUDA' / other from a torch DeviceType enum or string; None/unknown -> 'UNKNOWN' (never treated as CUDA)."""
    if dt is None:
        return "UNKNOWN"
    return str(getattr(dt, "name", dt)).split(".")[-1].upper()


def aggregate_profile_events(raw: list) -> list:
    """raw: [{name, device_type, device_time_us}] one per profiler event -> aggregated [{name, device_type, count, device_time_us}] keyed by (name, device_type)."""
    agg = {}
    for e in raw:
        key = (e["name"], norm_device_type(e.get("device_type")))
        a = agg.setdefault(key, {"name": key[0], "device_type": key[1], "count": 0, "device_time_us": 0.0})
        a["count"] += 1
        a["device_time_us"] += float(e.get("device_time_us") or 0.0)
    return sorted(agg.values(), key=lambda a: (-a["device_time_us"], a["name"], a["device_type"]))


def raw_profile_events(prof) -> list:
    """One record per torch.profiler FunctionEvent (prof.events(), NOT key_averages: aggregates would merge CPU custom-op rows that carry child device time
    with real device rows). Device time: device_time_total, else the deprecated cuda_time_total."""
    out = []
    for e in prof.events():
        t = getattr(e, "device_time_total", None)
        if t is None:
            t = getattr(e, "cuda_time_total", 0)
        out.append({"name": e.name, "device_type": getattr(e, "device_type", None), "device_time_us": float(t or 0.0)})
    return out


def analyze_profile(events: list, min_calls: int = PROFILE_MIN_CALLS, keep: int = 25) -> dict:
    """events: aggregated [{name, device_type, count, device_time_us}]. Native proof needs BOTH
      (a) the CPU-side torch custom op 'gptq_marlin_gemm' called >= min_calls times (its device_time is only an aggregate of child CUDA work and is ignored here), and
      (b) at least one ACTUAL CUDA-device event ('CUDA' device type) with 'marlin' in its name and nonzero device time.
    A CPU row, or a row of unknown device type, can never satisfy (b). The raw relevant rows are kept verbatim (names / types / counts / times)."""
    ops = [e for e in events if e.get("device_type") == "CPU" and "gptq_marlin_gemm" in e["name"].lower()]
    kernels = [e for e in events if e.get("device_type") == "CUDA" and "marlin" in e["name"].lower() and e.get("device_time_us", 0) > 0]
    cuda = [e for e in events if e.get("device_type") == "CUDA"]
    res = {"marlin_op_calls": sum(e["count"] for e in ops), "marlin_op_names": sorted({e["name"] for e in ops})[:5],
           "marlin_cuda_kernel_events": sum(e["count"] for e in kernels), "marlin_cuda_kernel_names": sorted({e["name"] for e in kernels})[:5],
           "marlin_cuda_kernel_device_time_us": sum(e["device_time_us"] for e in kernels), "n_cuda_events": sum(e["count"] for e in cuda),
           "device_types_seen": sorted({e.get("device_type", "UNKNOWN") for e in events}), "min_calls_required": min_calls,
           "relevant_events": [e for e in events if "marlin" in e["name"].lower()][:keep], "top_cuda_events_by_time": sorted(cuda, key=lambda e: -e["device_time_us"])[:keep]}
    res["passed"] = bool(res["marlin_op_calls"] >= min_calls and res["marlin_cuda_kernel_events"] >= 1 and res["marlin_cuda_kernel_device_time_us"] > 0)
    return res


def check_kv(info: dict) -> None:
    if info.get("error") or info.get("key_dtypes") != ["torch.bfloat16"] or info.get("value_dtypes") != ["torch.bfloat16"]:
        raise AssertionError(f"KV cache is not ordinary BF16: {info}")


# =========================================================================== GPU / IO commands
def import_gptq_api():
    import torch
    from gptqmodel import GPTQModel
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization.config import FORMAT, METHOD, GPTQConfig, HessianConfig
    from gptqmodel.utils.backend import BACKEND
    return SimpleNamespace(torch=torch, GPTQModel=GPTQModel, GPTQConfig=GPTQConfig, HessianConfig=HessianConfig, FORMAT=FORMAT, METHOD=METHOD,
                           BACKEND=BACKEND, BaseQuantLinear=BaseQuantLinear)


def saved_headers(d) -> tuple:
    """(meta, total safetensors bytes) of a saved checkpoint directory from the safetensors headers only."""
    from safetensors import safe_open
    meta, total = {}, 0
    for p in sorted(Path(d).glob("*.safetensors")):
        total += p.stat().st_size
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                s = f.get_slice(k)
                if k in meta:
                    raise AssertionError(f"tensor {k} appears in more than one shard")
                meta[k] = {"dtype": s.get_dtype(), "shape": list(s.get_shape()), "file": p.name}
    return meta, total


def saved_stats_fn(d, meta: dict, group: int = 128):
    import torch
    from safetensors import safe_open
    handles = {}

    def get(name):
        fn = meta[name]["file"]
        if fn not in handles:
            handles[fn] = safe_open(str(Path(d) / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(name)

    def stats(mod):
        s, z, g = get(f"{mod}.scales").float(), get(f"{mod}.qzeros"), get(f"{mod}.g_idx")
        canon = torch.arange(g.numel(), dtype=torch.int64) // group
        return {"scales_finite_positive": bool(torch.isfinite(s).all() and (s.min() > 0)), "g_idx_canonical": bool(torch.equal(g.long(), canon)),
                "qzeros_v2_zero8": bool(z.dtype == torch.int32 and (z == V2_SYM4_ZERO_PACKED_SIGNED).all()),          # every nibble 8 => packed 0x88888888
                "qzeros_packed_value_first": int(z.flatten()[0]) & 0xFFFFFFFF, "min_scale": float(s.min())}
    return stats


def saved_tensor_sha(d, meta: dict, name: str) -> str:
    """Raw sha256 of ONE saved tensor (bounded read of that tensor only)."""
    from safetensors import safe_open
    with safe_open(str(Path(d) / meta[name]["file"]), framework="pt", device="cpu") as f:
        return tensor_sha(f.get_tensor(name))


def rss_max_bytes() -> int:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def enforce_offline_env(env=None, loaded_modules=None) -> dict:
    """REAL offline enforcement: both variables are FORCED to '1' (setdefault would keep an inherited '0'). The inherited values are recorded. If an HF library that reads
    them at import time is already imported while an inherited value was not '1', its constants are already fixed to online: refuse (run in a fresh process)."""
    env = os.environ if env is None else env
    loaded = sys.modules if loaded_modules is None else loaded_modules
    inherited = {k: env.get(k) for k in OFFLINE_ENV}
    if any(v != "1" for v in inherited.values()) and any(m in loaded for m in ("huggingface_hub", "transformers")):
        raise RuntimeError(f"HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE were {inherited} and huggingface_hub/transformers is already imported; run quantize in a fresh process")
    for k in OFFLINE_ENV:
        env[k] = "1"
    if any(env.get(k) != "1" for k in OFFLINE_ENV):
        raise RuntimeError("offline environment could not be enforced")
    return {"inherited": inherited, "enforced": {k: env[k] for k in OFFLINE_ENV}}


def resolve_source_dir(path) -> Path:
    """Existing absolute local directory (symlinks resolved) holding config.json; the dense loader is given THIS path, so no hub lookup can be attempted."""
    p = Path(path).resolve(strict=True)
    if not p.is_dir() or not (p / "config.json").is_file():
        raise AssertionError(f"{p} is not a local model directory with config.json")
    return p


def dense_load_call(torch, quantize_config, resolved_dir) -> tuple:
    """(args, kwargs) of the DENSE GPTQModel.load call. local_files_only is deliberately OMITTED: GPTQModel's loader keeps it in model_init_kwargs and the disk-offload shell
    builder forwards it to AutoModelForCausalLM.from_config, which hands it to Qwen2ForCausalLM.__init__ (TypeError). Offline-ness comes from the enforced environment
    plus the absolute local path. Everything else is unchanged."""
    p = Path(resolved_dir)
    if not p.is_absolute():
        raise AssertionError(f"dense source path {p} is not absolute")
    return (str(p),), {"quantize_config": quantize_config, "dtype": torch.bfloat16, "attn_implementation": "sdpa", "trust_remote_code": False}


def freeze_load_info(resolved_dir, offline: dict) -> dict:
    """Accurate record of how the dense model is loaded (replaces the former, false 'local_files_only: True' entry for this call)."""
    return {"dense_loader_kwargs": {"dtype": "torch.bfloat16", "attn_implementation": "sdpa", "trust_remote_code": False, "quantize_config": "frozen effective GPTQConfig"},
            "dense_loader_omitted_kwargs": ["local_files_only"], "dense_loader_path": str(resolved_dir),
            "tokenizer_kwargs": {"local_files_only": True}, "offline_env": offline,
            "note": "local_files_only omitted from the dense GPTQModel.load only (it leaks into the model constructor); offline is enforced by the environment and the absolute local path"}


# =========================================================================== tied-embedding proof (Astra astra-tied-shell-investigation.txt)
EMB_NAME, HEAD_NAME = "model.embed_tokens.weight", "lm_head.weight"
TIE_MAPPING = {HEAD_NAME: EMB_NAME}                  # the ONLY declared tie accepted: lm_head.weight -> model.embed_tokens.weight
EMB_MODULE_PATH = "model.embed_tokens"


def alias_groups(records: list) -> list:
    """Groups (sorted names, only groups with >1 member) of named parameters that are the SAME Python object, from records carrying 'name' and 'id'."""
    by = {}
    for r in records:
        by.setdefault(r["id"], []).append(r["name"])
    return sorted(sorted(g) for g in by.values() if len(g) > 1)


def param_records(model) -> list:
    """named_parameters(remove_duplicate=False): every NAME with shape/dtype/device/meta flag and object identity (tied names map to one id)."""
    return [{"name": n, "shape": list(p.shape), "dtype": str(p.dtype), "device": str(p.device), "is_meta": bool(p.is_meta), "id": id(p)}
            for n, p in model.named_parameters(remove_duplicate=False)]


def source_embedding_header(src_dir) -> dict:
    """Source checkpoint index + safetensors HEADER only (no tensor data): where the embedding lives and that no head tensor is stored."""
    from safetensors import safe_open
    src = Path(src_dir)
    wm = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    out = {"embedding_in_index": EMB_NAME in wm, "head_in_index": HEAD_NAME in wm, "embedding_shard": wm.get(EMB_NAME)}
    if out["embedding_in_index"]:
        with safe_open(str(src / wm[EMB_NAME]), framework="pt", device="cpu") as f:
            sl = f.get_slice(EMB_NAME)
            out["dtype"], out["shape"] = sl.get_dtype(), list(sl.get_shape())
            out["head_in_shard_header"] = HEAD_NAME in set(f.keys())
    return out


def source_embedding_sha(src_dir, header: dict) -> str:
    """Read only the indexed embedding on CPU, from the shard established by the header reader."""
    from safetensors import safe_open
    if not header.get("embedding_in_index") or not header.get("embedding_shard"):
        raise AssertionError("source embedding is missing from the verified checkpoint index")
    root = Path(src_dir).resolve(strict=True)
    shard = (root / header["embedding_shard"]).resolve(strict=True)
    if not shard.is_relative_to(root) or not shard.is_file():
        raise AssertionError("source embedding shard escapes the source directory or is not a file")
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return tensor_sha(f.get_tensor(EMB_NAME))


def check_tie_preconditions(pre: dict, header: dict, vocab: int, hidden: int, source_sha: str) -> str:
    """Pure gate BEFORE touching the shell. Returns the action: 'materialize' (lazy shell, embedding/head still meta or head unequal-checked) or 'already_tied'
    (one non-meta shared object). Anything else stops before the solve; nothing is guessed, discarded or arithmetic-adjusted."""
    errs = []
    if header.get("embedding_in_index") is not True or header.get("dtype") != "BF16" or header.get("shape") != [vocab, hidden]:
        errs.append(f"source embedding header {header.get('dtype')} {header.get('shape')} != BF16 [{vocab}, {hidden}] (or missing from the index)")
    if header.get("head_in_index") or header.get("head_in_shard_header"):
        errs.append("the source checkpoint stores a separate lm_head tensor: stop for review (a head tensor is never discarded)")
    if pre.get("tie_word_embeddings") is not True:
        errs.append(f"tie_word_embeddings is {pre.get('tie_word_embeddings')!r}, expected True")
    if pre.get("expanded_tied_weights_keys") != TIE_MAPPING:
        errs.append(f"declared tied weights {pre.get('expanded_tied_weights_keys')!r} != {TIE_MAPPING!r}")
    if not pre.get("turtle_class") or pre.get("turtle_is_lazy_checkpoint_source") is not True:
        errs.append(f"turtle source {pre.get('turtle_class')!r} is not the established lazy checkpoint-backed branch")
    names = set(pre.get("names", []))
    if EMB_NAME not in names or HEAD_NAME not in names:
        errs.append("the shell does not expose both model.embed_tokens.weight and lm_head.weight")
    other = [g for g in pre.get("alias_groups", []) if g != sorted([EMB_NAME, HEAD_NAME])]
    if other:
        errs.append(f"unexpected tied/aliased parameter groups: {other[:3]}")
    if not pre.get("head_is_meta", True) and not pre.get("same_object", False) and pre.get("head_sha256") != source_sha:
        errs.append("a non-meta lm_head already exists and is NOT equal to the source embedding: stop before tying (real tensors are never overridden)")
    jb._raise_if(errs, "tied-shell preconditions")
    if pre.get("same_object") and not pre.get("embedding_is_meta", True) and not pre.get("head_is_meta", True):
        return "already_tied"
    return "materialize"


def embedding_alias_facts(emb, head) -> dict:
    """Actual alias proof on two tensors: object identity, meta flags, dtype/shape, storage pointer + offset. Two meta tensors (data_ptr 0) prove NOTHING."""
    facts = {"same_object": head is emb, "both_non_meta": (not emb.is_meta) and (not head.is_meta), "dtype": str(emb.dtype), "head_dtype": str(head.dtype),
             "shape": list(emb.shape), "head_shape": list(head.shape), "storage_ptr_equal": False, "storage_offset_equal": False, "storage_ptr": None}
    if facts["both_non_meta"]:
        pe, ph = emb.untyped_storage().data_ptr(), head.untyped_storage().data_ptr()
        facts.update(storage_ptr=pe, storage_ptr_equal=bool(pe != 0 and pe == ph), storage_offset_equal=emb.storage_offset() == head.storage_offset())
    return facts


def check_tie_postconditions(post: dict, source_sha: str, vocab: int, hidden: int, expected_params: int) -> None:
    errs = []
    f = post["alias"]
    if not (f["same_object"] and f["both_non_meta"] and f["storage_ptr_equal"] and f["storage_offset_equal"]):
        errs.append(f"input/output embeddings are not one non-meta tensor with equal storage: {f}")
    if f["dtype"] != "torch.bfloat16" or f["head_dtype"] != "torch.bfloat16" or f["shape"] != [vocab, hidden] or f["head_shape"] != [vocab, hidden]:
        errs.append(f"embedding dtype/shape {f['dtype']} {f['shape']} != torch.bfloat16 [{vocab}, {hidden}]")
    if post.get("embedding_sha256") != source_sha:
        errs.append("materialized embedding raw sha256 differs from the original source embedding")
    if post.get("alias_groups") != [sorted([EMB_NAME, HEAD_NAME])]:
        errs.append(f"alias groups after tying {post.get('alias_groups')} != exactly the embedding/head pair")
    if post.get("count_distinct_objects") != expected_params:
        errs.append(f"deduplicated logical parameter count {post.get('count_distinct_objects')} != {expected_params}")
    jb._raise_if(errs, "tied-shell postconditions")


def shell_facts(model, turtle) -> dict:
    """Facts of the live shell: names/shapes/dtypes/devices/aliases, counts, tie flag, declared tie mapping, turtle identity. No tensor data is read."""
    recs = param_records(model)
    by = {r["name"]: r for r in recs}
    get = getattr(model, "get_expanded_tied_weights_keys", None)
    if get is None:
        raise AssertionError("installed transformers model has no get_expanded_tied_weights_keys: the declared tie cannot be verified (stop for review)")
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    return {"tie_word_embeddings": getattr(model.config, "tie_word_embeddings", None), "expanded_tied_weights_keys": dict(get(all_submodels=True)),
            "turtle_class": None if turtle is None else type(turtle).__name__, "turtle_is_lazy_checkpoint_source": getattr(turtle, "is_lazy_checkpoint_source", None),
            "names": sorted(by), "parameters": [{k: v for k, v in r.items() if k != "id"} for r in recs], "alias_groups": alias_groups(recs),
            "count_distinct_objects": sum(p.numel() for p in model.parameters()), "count_named_no_dedup": sum(math.prod(r["shape"]) for r in recs),
            "embedding_is_meta": bool(emb.is_meta), "head_is_meta": bool(head.is_meta), "same_object": head is emb, "both_meta": bool(emb.is_meta and head.is_meta),
            "alias": embedding_alias_facts(emb, head)}


def establish_tied_embeddings(model, src_dir, cfg_json: dict, expected_params: int, torch) -> dict:
    """Pre-solve tied-head repair for the lazy checkpoint-backed shell (Astra): record the shell, verify the source header + declared mapping, call the installed
    LazyTurtle.materialize_submodule on the input embedding ONLY (bounded CPU read of one source tensor, tie_weights=True = the package's own tying step), then PROVE
    one non-meta tensor shared by input/output embeddings, source-equal raw hash, and the exact logical parameter count. Any failed premise stops before the solve."""
    hf, turtle = model.model, getattr(model, "turtle_model", None)
    vocab, hidden = cfg_json["vocab_size"], cfg_json["hidden_size"]
    header = source_embedding_header(src_dir)
    source_sha = source_embedding_sha(src_dir, header)
    pre = shell_facts(hf, turtle)
    if not pre["head_is_meta"] and not pre["same_object"]:
        pre["head_sha256"] = tensor_sha(hf.get_output_embeddings().weight.detach().cpu())
    action = check_tie_preconditions(pre, header, vocab, hidden, source_sha)
    if action == "materialize":
        turtle.materialize_submodule(target_model=hf, target_submodule=hf.get_input_embeddings(), device=torch.device("cpu"), module_path=EMB_MODULE_PATH, recurse=True,
                                     tie_weights=True)
    post = shell_facts(hf, turtle)
    emb = hf.get_input_embeddings().weight
    post["embedding_sha256"] = None if emb.is_meta else tensor_sha(emb.detach().cpu())
    check_tie_postconditions(post, source_sha, vocab, hidden, expected_params)
    keep = lambda d: {k: v for k, v in d.items() if k not in ("parameters",)}            # the full per-parameter table is stored once (pre), compactly
    return {"action": action, "source_header": header, "source_embedding_sha256": source_sha, "pre": pre, "post": keep(post),
            "raw_shell_count_before_tie": pre["count_distinct_objects"], "logical_count_after_tie": post["count_distinct_objects"], "ok": True}


def check_reload_tie(facts: dict, expected_sha: str, vocab: int, hidden: int) -> list:
    """Bound reload gate: tie_word_embeddings True, the input/output embedding weights are ONE non-meta tensor with equal storage, and the embedding equals the
    source-equivalent hash recorded by the accepted quantization. Returns the violations (empty = pass)."""
    errs = []
    if facts.get("tie_word_embeddings") is not True:
        errs.append(f"reloaded tie_word_embeddings is {facts.get('tie_word_embeddings')!r}")
    f = facts.get("alias") or {}
    if not (f.get("same_object") and f.get("both_non_meta") and f.get("storage_ptr_equal") and f.get("storage_offset_equal")):
        errs.append(f"reloaded input/output embeddings are not one non-meta tensor with equal storage: {f}")
    if f.get("dtype") != "torch.bfloat16" or f.get("shape") != [vocab, hidden]:
        errs.append(f"reloaded embedding {f.get('dtype')} {f.get('shape')} != torch.bfloat16 [{vocab}, {hidden}]")
    if not expected_sha or facts.get("embedding_sha256") != expected_sha:
        errs.append("reloaded embedding raw sha256 differs from the source-equivalent hash of the accepted quantization")
    return errs


def reload_tie_facts(hf) -> dict:
    """Facts of a reloaded model's tied state: config flag, actual object/storage alias of input vs output embedding weights, raw hash of the embedding."""
    emb, head = hf.get_input_embeddings().weight, hf.get_output_embeddings().weight
    return {"tie_word_embeddings": getattr(hf.config, "tie_word_embeddings", None), "alias": embedding_alias_facts(emb, head),
            "embedding_sha256": None if emb.is_meta else tensor_sha(emb.detach().cpu())}


def do_quantize(a) -> int:
    out, scratch = new_path(a.output_dir), new_path(a.scratch_dir)
    if "gptqmodel" in sys.modules:
        raise RuntimeError("gptqmodel was imported before GPTQMODEL_DISABLE_GPTQ_CUDA could be fixed; run quantize in a fresh process")
    os.environ["GPTQMODEL_DISABLE_GPTQ_CUDA"] = "1"
    offline = enforce_offline_env()                                              # forced '1' BEFORE any transformers / gptqmodel import
    pkg = verify_package_sources(find_package_root(), a.allow_source_difference)
    bm, entry = jb.load_manifest_entry(a.base_manifest)
    src = verify_parent(a, entry)
    resolved_dir = resolve_source_dir(src["dir"])
    rows, cal_prov, cal_prov_sha = load_calibration(a.calibration_dir, entry)
    proposed = json.loads(Path(a.proposed_config).read_text(encoding="utf-8"))
    api = import_gptq_api()
    torch = api.torch
    out.mkdir(parents=True)
    scratch.mkdir(parents=True)
    cfg = api.GPTQConfig(**build_gptq_kwargs(api, str(scratch)))                 # TypeError on any unknown field
    cfg_state = check_config(cfg, proposed, str(scratch))                       # AssertionError on ANY difference from the frozen proposal
    cfg_json = json.loads((Path(src["dir"]) / "config.json").read_text(encoding="utf-8"))
    runtime = jb.runtime_metadata()
    if not runtime.get("gpu") or not runtime.get("torch_cuda"):
        raise RuntimeError("quantize needs a CUDA GPU; runtime metadata shows none")
    expected_params = logical_params_from_config(cfg_json)
    if a.logical_parameters and a.logical_parameters != expected_params:
        raise ValueError(f"--logical-parameters {a.logical_parameters} != config-derived dense count {expected_params}")
    freeze = {"run_id": RUN_ID, "kind": "quantize_freeze", "created_unix": time.time(), **code_hashes(), "parent": src["parent"], "source": src,
              "package": pkg, "tie_api_sources": tie_api_source_hashes(), "versions": package_versions(), "runtime": runtime, "logical_parameters_from_config": expected_params,
              "operational_dataclass_fields": list(OPERATIONAL_DATACLASS_FIELDS), "solver_env": {"GPTQMODEL_DISABLE_GPTQ_CUDA": os.environ["GPTQMODEL_DISABLE_GPTQ_CUDA"]},
              "proposed_config_sha256": jb.sha256_file(a.proposed_config), "effective_config": cfg_state, "calibration_provenance_sha256": cal_prov_sha,
              "calibration_rows_sha256": cal_prov["rows_sha256"], "calibration_rows_file_sha256": cal_prov["rows_file_sha256"],
              "quantize_kwargs": {"calibration_concat_size": None, "calibration_sort": None, "batch_size": 1, "backend": "gptq_torch", "adapter": None,
                                  "calibration_data_min_length": 10, "calibration_concat_separator": None, "embed_quant_config": None, "embed_quant_mode": None,
                                  "checkpoint": None, "n_rows": len(rows), "tokens": EXPECTED_TOKENS},
              "load_kwargs": freeze_load_info(resolved_dir, offline), "source_path_resolved": str(resolved_dir),
              "seed": SEED, "expected": {"quantized_modules": EXPECTED_QUANTIZED, "damp": 0.01, "samples_per_module": EXPECTED_TOKENS},
              "model_config": {k: cfg_json.get(k) for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "tie_word_embeddings",
                                                              "num_hidden_layers", "torch_dtype", "model_type")}}
    jb.write_new_json(out / "quantize_freeze.json", freeze)                     # FROZEN before any model call
    freeze_sha = jb.sha256_file(out / "quantize_freeze.json")
    emit("quantize_start", freeze_sha256=freeze_sha, parent=src["parent"], scratch=str(scratch))
    rec = {"run_id": RUN_ID, "kind": "quantize_record", "parent": src["parent"], "freeze_sha256": freeze_sha, "completed": False, "started_unix": time.time(),
           "config_verified_before_load": True,        # check_config() above ran (and the freeze was written) before any model call
           "script_sha256": jb.sha256_file(__file__), "runtime": runtime}
    try:
        torch.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        load_args, load_kwargs = dense_load_call(torch, cfg, resolved_dir)
        model = api.GPTQModel.load(*load_args, **load_kwargs)                    # NO local_files_only here (see dense_load_call)
        hf = model.model
        rec["loaded"] = {"attn_implementation": getattr(hf.config, "_attn_implementation", None), "param_dtypes": sorted({str(p.dtype) for p in hf.parameters()}),
                         "param_devices": sorted({str(p.device) for p in hf.parameters()}), "tie_word_embeddings": getattr(hf.config, "tie_word_embeddings", None),
                         "model_local_path": str(getattr(model, "model_local_path", None)), "class": type(model).__name__}
        if rec["loaded"]["attn_implementation"] != "sdpa" or rec["loaded"]["param_dtypes"] != ["torch.bfloat16"] \
                or os.path.realpath(rec["loaded"]["model_local_path"]) != str(resolved_dir):
            raise AssertionError(f"loaded model is not BF16/SDPA from the verified source: {rec['loaded']}")
        rec["config_after_load"] = json_state(model.quantize_config)
        rec["effective_check_before_quantize"] = check_effective_now(model.quantize_config, proposed, str(scratch), "after load, immediately before quantize")
        rec["tie_proof"] = establish_tied_embeddings(model, resolved_dir, cfg_json, expected_params, torch)     # stops before the solve if any premise fails
        rec["tie_proof_ok"] = True
        n_dense = sum(p.numel() for p in hf.parameters())                         # parameters() de-duplicates: the (now really) tied embedding/head counts once
        rec["logical_parameters"] = {"dense_model": n_dense, "from_config": expected_params, "cli_cross_check": a.logical_parameters or None,
                                     "raw_shell_count_before_tie": rec["tie_proof"]["raw_shell_count_before_tie"], "post_tie_deduplicated": n_dense}
        if n_dense != expected_params:
            raise AssertionError(f"loaded dense parameter count {n_dense} != config-derived {expected_params}")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(src["dir"]), local_files_only=True)
        t0 = time.monotonic()
        result = model.quantize(calibration=rows, calibration_concat_size=None, calibration_sort=None, batch_size=1, tokenizer=tok,
                                backend=api.BACKEND.GPTQ_TORCH, adapter=None, adapter_calibration_dataset=None, calibration_data_min_length=10,
                                calibration_concat_separator=None, embed_quant_config=None, embed_quant_mode=None, checkpoint=None)
        rec["quantize_seconds"] = time.monotonic() - t0
        rec["peak_gpu_allocated_bytes"], rec["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        rec["peak_rss_bytes"] = rss_max_bytes()
        rec["effective_check_after_quantize"] = check_effective_now(model.quantize_config, proposed, str(scratch), "after quantize, before save")
        flat = flatten_rows(result)
        (out / "quantize_return.json").write_text(json.dumps(result, default=str, indent=1), encoding="utf-8")
        names = sorted(n for n, m in hf.named_modules() if isinstance(m, api.BaseQuantLinear))
        rec["quantized_module_names"] = names
        rec["all_252_replaced"] = names == sorted(expected_quantized_names())
        rec["module_row_violations"] = validate_module_rows(flat, expected_quantized_names())
        model.save(str(out / "w4_model"))                                         # fresh save API on the quantized instance
        saved = verify_dir_record(out / "w4_model", {p.name: jb.sha256_file(p) for p in (out / "w4_model").iterdir() if p.is_file()})
        meta, total = saved_headers(out / "w4_model")
        inv = check_inventory(meta, cfg_json, saved_stats_fn(out / "w4_model", meta))
        saved_emb_sha = saved_tensor_sha(out / "w4_model", meta, EMB_NAME)                  # the ONE saved embedding must be the source embedding, bit for bit
        rec["saved_embedding_sha256"] = saved_emb_sha
        rec["saved_embedding_matches_source"] = saved_emb_sha == rec["tie_proof"]["source_embedding_sha256"]
        if not rec["saved_embedding_matches_source"]:
            raise AssertionError("saved embedding raw sha256 differs from the original source embedding")
        qpath = out / "w4_model" / "quantize_config.json"
        if not qpath.is_file():
            raise AssertionError("model.save did not write quantize_config.json")
        qcfg = json.loads(qpath.read_text(encoding="utf-8"))
        rec["saved_config_check"] = check_saved_config(qcfg, proposed["export_config"])
        sizes = {n: (out / "w4_model" / n).stat().st_size for n in saved}
        rec.update(saved_files_sha256=saved, saved_file_bytes=sizes, saved_safetensors_bytes=total, inventory=inv, saved_quantize_config=qcfg, inventory_ok=True,
                   byte_accounting=byte_accounting(meta, sizes, n_dense))
        rec["sources_unchanged"] = bool(verify_parent(a, entry)["file_sha256"] == src["file_sha256"])
        (out / "inventory.json").write_text(json.dumps({"tensors": meta, "summary": inv}, indent=1), encoding="utf-8")
        rec["completed"] = bool(rec["all_252_replaced"] and not rec["module_row_violations"] and rec["sources_unchanged"])
    except BaseException as e:
        rec["error"] = repr(e)
        raise
    finally:
        rec["finished_unix"] = time.time()
        jb.write_new_json(out / "quantize_record.json", rec)
        emit("quantize_done", freeze_sha256=freeze_sha, completed=rec["completed"], error=rec.get("error"))
    return 0 if rec["completed"] else 2


def do_validate_log(a) -> int:
    d = Path(a.run_dir)
    acc = new_path(d / "quantize_accepted.json")
    freeze_sha = jb.sha256_file(d / "quantize_freeze.json")
    rec = json.loads((d / "quantize_record.json").read_text(encoding="utf-8"))
    ret = json.loads((d / "quantize_return.json").read_text(encoding="utf-8"))
    flat = flatten_rows(ret)
    text = "\n".join(Path(p).read_text(encoding="utf-8", errors="replace") for p in a.log)
    now = {p.name: jb.sha256_file(p) for p in (d / "w4_model").iterdir() if p.is_file()}
    res = validate_run(rec, freeze_sha, flat, text, now, a.expected_samples)
    res.update(source_embedding_sha256=(rec.get("tie_proof") or {}).get("source_embedding_sha256"), run_id=RUN_ID, parent=rec.get("parent"), freeze_sha256=freeze_sha, log_files=[{"name": Path(p).name, "sha256": jb.sha256_file(p)} for p in a.log],
               saved_files_sha256=now)
    if not res["accepted"]:
        jb.write_new_json(d / "quantize_rejected.json", res)
        raise ValueError("quantization NOT accepted: " + "; ".join(res["errors"][:10]))
    jb.write_new_json(acc, res)
    emit("quantize_accepted", out=str(acc), freeze_sha256=freeze_sha)
    return 0


def parity_check(api, model, saved_dir, layer: str, tol: float, seed: int = SEED) -> dict:
    """Narrow canonical-dequant vs Marlin parity for ONE layer of an OUR-OWN GPTQ_V2 checkpoint via the installed format-aware TorchLinear (never a copied decoder).
    Best effort: any API surprise is reported as status 'error', never as a pass."""
    try:
        import torch
        from safetensors import safe_open
        from gptqmodel.nn_modules.qlinear.torch import TorchLinear
        qcfg = json.loads((Path(saved_dir) / "quantize_config.json").read_text(encoding="utf-8"))
        if str(qcfg.get("checkpoint_format", qcfg.get("format"))) != "gptq_v2":
            return {"status": "skipped_not_gptq_v2", "format": qcfg.get("checkpoint_format", qcfg.get("format"))}
        meta, _ = saved_headers(saved_dir)
        t = {}
        for suf in ("qweight", "qzeros", "scales", "g_idx"):
            k = f"{layer}.{suf}"
            with safe_open(str(Path(saved_dir) / meta[k]["file"]), framework="pt", device="cpu") as f:
                t[suf] = f.get_tensor(k)
        in_f, out_f = t["qweight"].shape[0] * 8, t["qweight"].shape[1]
        ref = TorchLinear(bits=4, group_size=128, sym=True, desc_act=False, in_features=in_f, out_features=out_f, bias=False, pack_dtype=torch.int32,
                          register_buffers=True, format=api.FORMAT.GPTQ_V2)
        for suf, v in t.items():
            getattr(ref, suf).data = v.to(getattr(ref, suf).dtype)
        w = ref.dequantize_weight().float()
        w = w.T if tuple(w.shape) == (in_f, out_f) else w                         # -> (out, in)
        mod = dict(model.model.named_modules())[layer]
        scales_before = str(mod.scales.dtype)
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(4, in_f, generator=g).to("cuda", torch.bfloat16)
        with torch.inference_mode():
            y_native = mod(x).float().cpu()
        y_ref = (x.float().cpu() @ w.cpu().T)
        rel = float(torch.linalg.norm(y_native - y_ref) / torch.linalg.norm(y_ref))
        return {"status": "passed" if (math.isfinite(rel) and rel <= tol) else "failed", "layer": layer, "relative_frobenius_error": rel, "tolerance": tol,
                "weight_shape_from_dequant": list(w.shape), "saved_scales_dtype": str(t["scales"].dtype), "marlin_runtime_scales_dtype_before_call": scales_before,
                "marlin_runtime_scales_dtype": str(mod.scales.dtype), "reference_dequant_dtype": str(ref.dequantize_weight().dtype),
                "note": "engineering guard; the reference is the saved-format TorchLinear dequant in FP32, the native path runs BF16 activations with the runtime scale dtype above"}
    except Exception as e:   # noqa: BLE001
        return {"status": f"error: {e!r}", "layer": layer}


def parity_errors(par, tol: float = PARITY_TOLERANCE) -> list:
    """Why a parity record does NOT count as passed for the bound reload proof (empty list = passed). Every non-'passed' status (failed / error / skipped /
    not_run / missing) is an error; the error must be finite and within the FIXED tolerance; scale dtypes must be reported separately."""
    if not isinstance(par, dict):
        return ["mathematical parity record missing"]
    errs = []
    if par.get("status") != "passed":
        errs.append(f"mathematical parity status {par.get('status')!r} != 'passed'")
    rel = par.get("relative_frobenius_error")
    if not isinstance(rel, (int, float)) or isinstance(rel, bool) or not math.isfinite(rel):
        errs.append("parity error is missing or not finite")
    elif rel > tol:
        errs.append(f"parity error {rel} > tolerance {tol}")
    if par.get("tolerance") != tol or tol != PARITY_TOLERANCE:
        errs.append(f"parity tolerance {par.get('tolerance')} / {tol} is not the fixed {PARITY_TOLERANCE}")
    for k in ("saved_scales_dtype", "marlin_runtime_scales_dtype"):
        if not isinstance(par.get(k), str) or not par.get(k):
            errs.append(f"parity record lacks {k}")
    return errs


def native_completion(files_unchanged: bool, parity_errs: list, bound: bool) -> bool:
    """Completion of smoke / reload proof. Bound (accepted GPTQ_V2 artifact): unchanged files AND a fully passed parity. Unbound official smoke: unchanged files
    (parity, if requested, is reported separately and may be omitted)."""
    return bool(files_unchanged and (not bound or not parity_errs))


def loaded_native_identity(loaded_modules=None, maps_text=None, source_path=None) -> dict:
    """Hash only Marlin binaries actually loaded in this process, plus the installed linear implementation source.
    Scanning an extension cache alone cannot establish which build this process executed. Optional inputs support CPU fixtures."""
    modules = sys.modules if loaded_modules is None else loaded_modules
    paths = set()
    for name, module in list(modules.items()):
        value = getattr(module, "__file__", None)
        if value and "marlin" in (name + str(value)).lower() and str(value).endswith((".so", ".pyd", ".dll")):
            paths.add(Path(value))
    if maps_text is None:
        proc_maps = Path("/proc/self/maps")
        maps_text = proc_maps.read_text(encoding="utf-8") if proc_maps.is_file() else ""
    for line in maps_text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and "marlin" in fields[5].lower() and ".so" in fields[5] and not fields[5].endswith(" (deleted)"):
            paths.add(Path(fields[5]))
    binaries = {str(p.resolve()): jb.sha256_file(p) for p in sorted(paths) if p.is_file()}
    src = find_package_root() / "nn_modules/qlinear/marlin.py" if source_path is None else Path(source_path)
    if not binaries or not src.is_file():
        raise AssertionError("actual loaded Marlin binary/source identity is incomplete")
    return {"loaded_binary_sha256": binaries, "source_sha256": {"nn_modules/qlinear/marlin.py": jb.sha256_file(src)}}


def do_native(a, bound: bool) -> int:
    if bound and a.parity_tolerance != PARITY_TOLERANCE:
        raise ValueError(f"reload-proof uses the fixed parity tolerance {PARITY_TOLERANCE}; --parity-tolerance {a.parity_tolerance} is refused")
    out = new_path(a.output_dir)
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(k, "1")
    mdir = Path(a.model_dir)
    if bound:
        acc = json.loads(Path(a.accepted).read_text(encoding="utf-8"))
        if acc.get("accepted") is not True:
            raise AssertionError("reload-proof requires an ACCEPTED quantize record")
    before = {p.name: jb.sha256_file(p) for p in sorted(mdir.iterdir()) if p.is_file()}
    if bound and before != acc["saved_files_sha256"]:
        raise AssertionError("model directory differs from the accepted quantize record")
    api = import_gptq_api()
    torch = api.torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("Marlin needs a CUDA GPU with compute capability >= 8.0")
    out.mkdir(parents=True)
    rec = {"run_id": RUN_ID, "kind": "reload_proof" if bound else "smoke_native", "label": a.label, "model_dir": str(mdir), "started_unix": time.time(),
           "script_sha256": jb.sha256_file(__file__), "versions": package_versions(), "runtime": jb.runtime_metadata(), "files_sha256_before": before,
           "completed": False, "scientific_screen": False, "prompt": SMOKE_PROMPT}
    qcfg_file = mdir / "quantize_config.json"
    rec["quantize_config_file_before"] = json.loads(qcfg_file.read_text(encoding="utf-8")) if qcfg_file.is_file() else None
    cfg_json = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    try:
        rec["stage"] = "load"
        model = api.GPTQModel.load(str(mdir), backend=api.BACKEND.GPTQ_MARLIN, device="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
                                   trust_remote_code=False, local_files_only=True)
        hf = model.model
        rec["quantize_config_after_load"] = json_state(getattr(model, "quantize_config", None))
        rec["attn_implementation"] = getattr(hf.config, "_attn_implementation", None)
        if rec["attn_implementation"] != "sdpa":
            raise AssertionError(f"attention implementation {rec['attn_implementation']!r} != 'sdpa'")
        rec["stage"] = "inventory"
        infos, qparams = [], set()
        for n, m in hf.named_modules():
            isq = isinstance(m, api.BaseQuantLinear)
            if isq or type(m).__name__ == "MarlinLinear":
                qparams |= {f"{n}.{pn}" for pn, _ in m.named_parameters()}
                infos.append({"name": n, "cls": type(m).__name__, "is_quant_linear": isq, "qweight_dtype": str(m.qweight.dtype), "bits": getattr(m, "bits", None),
                              "group_size": getattr(m, "group_size", None)})
        rec["class_counts"] = dict(Counter(type(m).__name__ for m in hf.modules()))
        rec["module_inventory"] = check_module_inventory(infos, expected_quantized_names())
        rec["high_precision"] = check_high_precision([{"name": n, "dtype": str(p.dtype), "device": str(p.device)} for n, p in hf.named_parameters() if n not in qparams])
        rec["stage"] = "tied-embedding"
        rec["tied_embedding"] = reload_tie_facts(hf)                                  # recorded for every smoke; ENFORCED for the bound reload of our own artifact
        if bound:
            rec["tied_embedding_errors"] = check_reload_tie(rec["tied_embedding"], acc.get("source_embedding_sha256"), cfg_json["vocab_size"], cfg_json["hidden_size"])
            if rec["tied_embedding_errors"]:
                raise AssertionError(f"reloaded tied-embedding proof failed: {rec['tied_embedding_errors']}")
        rec["stage"] = "generate"
        tok = __import__("transformers").AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        enc = tok(SMOKE_PROMPT, return_tensors="pt")
        ids, mask = enc["input_ids"].to("cuda:0"), enc["attention_mask"].to("cuda:0")
        with torch.inference_mode():
            fwd = hf(input_ids=ids, attention_mask=mask, use_cache=True)
            rec["kv_cache"] = jb.cache_dtype_info(getattr(fwd, "past_key_values", None))
            check_kv(rec["kv_cache"])
            del fwd
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                gen = hf.generate(input_ids=ids, attention_mask=mask, max_new_tokens=16, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None)
                torch.cuda.synchronize()
        new = gen[0, ids.shape[1]:].tolist()
        rec["generation"] = {"new_token_ids": new, "text": tok.decode(new, skip_special_tokens=True), "note": "synthetic smoke prompt; correctness is not assessed"}
        events = aggregate_profile_events(raw_profile_events(prof))
        rec["native_execution_proof"] = analyze_profile(events)
        rec["native_execution_proof"]["profiled_event_count"] = len(events)
        rec["native_identity"] = loaded_native_identity()
        if not rec["native_execution_proof"]["passed"]:
            raise AssertionError(f"no genuine native Marlin execution observed: {rec['native_execution_proof']}")
        layer = PARAM_35_DOWN if a.parity_layer is None else f"model.layers.{a.parity_layer}.mlp.down_proj"
        rec["mathematical_parity"] = parity_check(api, model, mdir, layer, a.parity_tolerance) if (a.parity_layer is not None or bound) else {"status": "not_run"}
        rec["files_sha256_after"] = {p.name: jb.sha256_file(p) for p in sorted(mdir.iterdir()) if p.is_file()}
        rec["parity_errors"] = parity_errors(rec["mathematical_parity"], a.parity_tolerance) if bound else []   # bound V2 reload: ONLY a passed parity completes
        rec["completed"] = native_completion(rec["files_sha256_after"] == before, rec["parity_errors"], bound)
        rec["cfg_dims_checked"] = {k: cfg_json.get(k) for k in ("hidden_size", "num_hidden_layers", "tie_word_embeddings")}
    except BaseException as e:
        rec["error"] = f"{rec.get('stage')}: {e!r}"
        raise
    finally:
        rec["finished_unix"] = time.time()
        jb.write_new_json(out / ("reload_proof.json" if bound else "smoke_native.json"), rec)
        emit("native_proof_done", completed=rec["completed"], error=rec.get("error"))
    return 0 if rec["completed"] else 2


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare-calibration")
    for n in ("source-dir", "source-manifest", "base-manifest", "model-dir", "output-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--question-file", action="append", required=True, help="jsonl with a 'question' per row; repeat for every evaluation panel/bank")
    s = sub.add_parser("quantize")
    for n in ("parent", "model-dir", "base-manifest", "calibration-dir", "proposed-config", "output-dir", "scratch-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--materialization", help="required for --parent candidate2 or control")
    s.add_argument("--control-run-dir", help="required for control: completed approved freeze/fit/cap/materialization chain")
    s.add_argument("--expect-control-materialization-sha256", help="required for control: exact independently sealed materialization record hash")
    s.add_argument("--logical-parameters", type=int, default=0, help="OPTIONAL cross-check only: the count (tied weights once) is always taken from the loaded dense model and config.json")
    s.add_argument("--allow-source-difference", action="store_true")
    s = sub.add_parser("validate-log")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--log", action="append", required=True, help="captured stdout/stderr file(s) of the quantize process")
    s.add_argument("--expected-samples", type=int, default=EXPECTED_TOKENS)
    for cmd in ("smoke-native", "reload-proof"):
        s = sub.add_parser(cmd)
        for n in ("model-dir", "output-dir"):
            s.add_argument("--" + n, required=True)
        s.add_argument("--label", default="unlabelled")
        s.add_argument("--parity-layer", type=int, default=None)
        s.add_argument("--parity-tolerance", type=float, default=PARITY_TOLERANCE, help="reload-proof refuses any value other than the fixed default")
        if cmd == "reload-proof":
            s.add_argument("--accepted", required=True, help="quantize_accepted.json")
    a = p.parse_args(argv)
    if a.cmd == "quantize" and a.parent not in ("original", "candidate2", "control"):
        p.error("--parent must be original, candidate2 or control")
    if a.cmd == "quantize" and a.parent in ("candidate2", "control") and not a.materialization:
        p.error("--materialization is required for candidate2/control")
    if a.cmd == "quantize" and a.parent == "control" and (not a.control_run_dir or not a.expect_control_materialization_sha256):
        p.error("control requires --control-run-dir and --expect-control-materialization-sha256")
    return {"prepare-calibration": do_prepare_calibration, "quantize": do_quantize, "validate-log": do_validate_log,
            "smoke-native": lambda x: do_native(x, False), "reload-proof": lambda x: do_native(x, True)}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
