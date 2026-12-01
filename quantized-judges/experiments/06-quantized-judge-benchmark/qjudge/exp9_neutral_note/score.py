"""Experiment 9 scorer: one condition (bf16 or tao_w4) per job, resumable, fully validated.

    # CPU, no weights: check the frozen bank, prompts, token counts and the model identity
    python -m qjudge.exp9_neutral_note.score preflight --bank <bank dir> --bank-sha256 <sha> --mode smoke

    # GPU, one job per condition (see jobs/neutral_note.sbatch)
    python -m qjudge.exp9_neutral_note.score run --bank <bank dir> --bank-sha256 <sha> \\
        --run-id <id> --condition bf16|tao_w4 --mode smoke|full

What a run is
  * The shared Judge (qjudge.core.judge) with the DEFAULT prompt, not the hardened one, on
    Qwen/Qwen3-8B at one pinned revision.  bf16 is the plain model; tao_w4 is torchao
    Int4WeightOnlyConfig(group_size=128), lm_head excluded: real packed torchao tensors, not simulated
    grids.  The scored quantity is logit_margin = logit(first token of CORRECT) - logit(first token of
    INCORRECT), the harness's first-token score.  Full labels are multi-token; only first-token parity
    matters, and the pair chosen by the harness is recorded and must be equal in both conditions.
  * Only development-partition rows can be scored.  A scoring input is (question, candidate); gold,
    anchor and audit labels never reach the judge and are not copied into the score rows.
  * The two jobs share runs/neutral_note/<run_id>/run_config.json.  A job whose configuration (bank
    hash, selection, model files, prompt settings, code) differs from it stops.
  * Output is append-only: <condition>.jsonl = header, one row per item, footer.  Resume keeps only
    whole, matching batches, refuses anything unexpected and never rescores rows it keeps.
  * A nonfinite margin or logit, an undefined score, truncation, a duplicate or foreign item id, a
    missing item or a hook/forward mismatch is a hard failure.  Malformed rows (argmax outside the two
    label tokens) are kept and reported; they are never dropped here.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from qjudge.core.common import JUDGES, RUNS_DIR, set_seed, sha256_file
from qjudge.exp9_neutral_note import bank as nbank
from qjudge.exp9_neutral_note.provenance import (atomic_write_json, canon_sha256, code_files_sha256,
                                                 create_json_once, git_state, sha256_bytes)

RUN_SCHEMA = "exp9-neutral-note-run/1"
ROWS_SCHEMA = "exp9-neutral-note-rows/1"
RUNS_ROOT = RUNS_DIR / "neutral_note"

CONDITIONS = ("bf16", "tao_w4")
MODEL_KEY = "qwen3-8b"
MODEL_REPO = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
EXPECTED_MODEL_SOURCE = f"{MODEL_REPO}@{MODEL_REVISION}"
EXPECTED_LABEL_PAIR = ("CORRECT", "INCORRECT")
BATCH_SIZE = 8
SEED = 1234
MAX_LEN = 3072                  # core.judge.Judge default; truncation is checked, not trusted
BS1_CHECK_N = 16
SMOKE_N_PROBLEMS = 2
EXPECTED_LINEARS_IN_LAYERS = 252   # Qwen3-8B: 36 layers x (q, k, v, o, gate, up, down)
MAX_INT4_WEIGHT_MEM_FRACTION = 0.60
MIN_COMPUTE_CAPABILITY = (8, 0)
THINK_TAIL = "<think>\n\n</think>\n\n"     # what enable_thinking=False appends for Qwen3
MIN_VERDICT_MASS = 0.30                    # the harness's parity gate; reported, never used to drop rows
RAW_KEYS = ("raw_logit_correct", "raw_logit_incorrect", "raw_logsumexp", "raw_top_logit")
RESUME_ENV_KEYS = ("torch", "transformers", "torchao", "cuda", "gpu_name", "gpu_cc")


class ScoreError(RuntimeError):
    def __init__(self, msg, details=None):
        super().__init__(msg)
        self.details = details


# --------------------------------------------------------------------------- run identity
def check_run_id(run_id: str, mode: str) -> None:
    if mode not in ("smoke", "full"):
        raise ScoreError(f"mode must be smoke or full, got {mode!r}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,63}", run_id or ""):
        raise ScoreError(f"bad run id {run_id!r} (3-64 chars of letters, digits, '_', '.', '-')")
    if mode == "smoke" and not run_id.startswith("smoke-"):
        raise ScoreError("a smoke run id must start with 'smoke-' so it cannot be mistaken for a result")
    if mode == "full" and run_id.startswith("smoke-"):
        raise ScoreError("a full run id must not start with 'smoke-'")


def load_bank(bank_dir: str | Path, expect_sha256: str, expect_problems: int | None = None):
    """The frozen bank, hash-checked against the sha256 the caller pinned."""
    bank_dir = Path(bank_dir)
    jl, mf = bank_dir / "bank.jsonl", bank_dir / "bank.manifest.json"
    actual = sha256_file(jl)
    if actual != expect_sha256:
        raise ScoreError(f"bank sha256 {actual} != pinned {expect_sha256}")
    man = json.loads(mf.read_text())
    if man.get("schema") != nbank.SCHEMA or man["bank"]["sha256"] != actual:
        raise ScoreError("bank.manifest.json does not describe this bank.jsonl")
    if (bank_dir / "bank.sha256").read_text().split()[0] != actual:
        raise ScoreError("bank.sha256 does not match bank.jsonl")
    try:
        nbank.check_length_metadata(man, (bank_dir / "lengths.json").read_text(encoding="utf-8"))
    except nbank.BankError as e:
        raise ScoreError(f"bank length metadata: {e}") from e
    rows = [json.loads(line) for line in jl.read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        nbank.check_rows(rows, expect_problems=expect_problems)
    except nbank.BankError as e:
        raise ScoreError(f"bank failed its invariants: {e}") from e
    return rows, man, {"bank_sha256": actual, "manifest_sha256": sha256_file(mf)}


def select_items(rows: list[dict], mode: str) -> list[dict]:
    """Rows in scoring order: item_id ascending, identical for both conditions."""
    ordered = sorted(rows, key=lambda r: r["item_id"])
    if mode == "full":
        return ordered
    keep = set(sorted({r["problem_id"] for r in rows})[:SMOKE_N_PROBLEMS])
    return [r for r in ordered if r["problem_id"] in keep]


def scoring_view(row: dict) -> dict:
    """The only fields a judge ever sees.  gold, anchor and audit labels are not in it."""
    return {"item_id": row["item_id"], "problem_id": row["problem_id"],
            "question": row["question"], "candidate": row["candidate"]}


def model_identity(model_dir: str | Path, hash_weights: bool) -> dict:
    """Pinned revision and file hashes of the staged model directory.  Raises on any mismatch."""
    d = Path(model_dir)
    if not d.is_dir():
        raise ScoreError(f"model directory {d} does not exist (the judge must load from a staged local path)")
    src_file = d / ".source"
    if not src_file.is_file():
        raise ScoreError(f"{src_file} is missing: cannot confirm the model revision")
    source = src_file.read_text().strip()
    if source != EXPECTED_MODEL_SOURCE:
        raise ScoreError(f"model source {source!r} != expected {EXPECTED_MODEL_SOURCE!r}")
    small = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
             "merges.txt", "model.safetensors.index.json")
    files = {n: {"sha256": sha256_file(d / n), "bytes": (d / n).stat().st_size} for n in small if (d / n).is_file()}
    for need in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"):
        if need not in files:
            raise ScoreError(f"{need} missing from {d}")
    shards = sorted(p for p in d.iterdir() if p.name.endswith(".safetensors"))
    if not shards:
        raise ScoreError(f"no .safetensors files in {d}")
    index = json.loads((d / "model.safetensors.index.json").read_text())
    want = sorted(set(index["weight_map"].values()))
    if want != [p.name for p in shards]:
        raise ScoreError(f"safetensors shards {[p.name for p in shards]} != index {want}")
    for p in shards:
        files[p.name] = {"sha256": sha256_file(p) if hash_weights else None, "bytes": p.resolve().stat().st_size}
    return {"key": MODEL_KEY, "source": source, "repo": MODEL_REPO, "revision": MODEL_REVISION,
            "weights_hashed": bool(hash_weights), "files": files}


def build_run_config(*, run_id: str, mode: str, bank_info: dict, bank_manifest: dict, n_bank_rows: int,
                     items: list[dict], identity: dict, git: dict, code_files: dict, batch_size: int,
                     max_len: int, allow_dirty: bool, allow_unmeasured_lengths: bool) -> dict:
    pids = sorted({r["problem_id"] for r in items})
    ids = [r["item_id"] for r in items]
    n_var = len(nbank.VARIANTS)
    if mode == "full" and (len(pids) != nbank.N_PROBLEMS_FULL or len(ids) != nbank.N_PROBLEMS_FULL * n_var):
        raise ScoreError(f"a full run scores {nbank.N_PROBLEMS_FULL} problems x {n_var} variants; "
                         f"this bank gives {len(pids)} problems / {len(ids)} rows")
    if mode == "smoke" and len(pids) != SMOKE_N_PROBLEMS:
        raise ScoreError(f"a smoke run scores {SMOKE_N_PROBLEMS} problems, got {len(pids)}")
    length_status = bank_manifest["length_match"]["status"]
    if mode == "full" and length_status == "unverified_no_tokenizer" and not allow_unmeasured_lengths:
        raise ScoreError("this bank's note lengths were never measured with the real tokenizer; rebuild it with "
                         "`bank prep --tokenizer` (or pass --allow-unmeasured-lengths, which is recorded)")
    if mode == "full" and git.get("git_dirty") is not False and not allow_dirty:
        raise ScoreError("a full run must start from a clean, committed working tree "
                         f"(git_dirty={git.get('git_dirty')!r}); commit, or pass --allow-dirty (recorded)")
    return {
        "schema": RUN_SCHEMA, "experiment": "exp9_neutral_note", "run_id": run_id, "mode": mode,
        "smoke": mode == "smoke",
        "bank": {**bank_info, "n_rows": n_bank_rows, "length_status": length_status,
                 "templates_sha256": bank_manifest["templates"]["templates_sha256"]},
        "selection": {"partition": nbank.PARTITION, "n_problems": len(pids), "n_rows": len(ids),
                      "problem_ids": pids, "problem_ids_sha256": canon_sha256(pids),
                      "item_ids_sha256": canon_sha256(ids)},
        "model": identity,
        "judge": {"prompt": "default", "max_len": max_len, "enable_thinking": False,
                  "score": "logit_margin = first-token logit(CORRECT) - first-token logit(INCORRECT)",
                  "expected_label_pair": list(EXPECTED_LABEL_PAIR),
                  "tao_w4": "torchao Int4WeightOnlyConfig(group_size=128), modules_to_not_convert=['lm_head'], bf16 compute"},
        "scoring": {"batch_size": batch_size, "order": "item_id ascending", "seed": SEED,
                    "conditions": list(CONDITIONS), "bs1_check_n": BS1_CHECK_N},
        "expected": {"n_problems": len(pids), "n_variants": n_var, "n_rows_per_condition": len(ids),
                     "n_rows_total": len(ids) * len(CONDITIONS)},
        "code": {**{k: git.get(k) for k in ("git_sha", "git_dirty", "git_diff_sha256")}, "files_sha256": code_files},
        "flags": {"allow_dirty": bool(allow_dirty), "allow_unmeasured_lengths": bool(allow_unmeasured_lengths)},
    }


def create_or_verify_run_config(run_dir: Path, cfg: dict) -> str:
    """Write run_config.json if absent; otherwise require this job's config to equal it."""
    path = Path(run_dir) / "run_config.json"
    created = create_json_once(path, {"config_sha256": canon_sha256(cfg), "config": cfg})
    stored = json.loads(path.read_text())
    sha = canon_sha256(cfg)
    if stored["config_sha256"] != canon_sha256(stored["config"]):
        raise ScoreError(f"{path} is internally inconsistent")
    if stored["config_sha256"] != sha:
        diff = sorted(k for k in set(cfg) | set(stored["config"]) if cfg.get(k) != stored["config"].get(k))
        raise ScoreError(f"this job's configuration differs from {path} in {diff}; "
                         "use a new --run-id (runs are never mixed)")
    return sha


# --------------------------------------------------------------------------- row files
def row_line(rec: dict) -> bytes:
    return (json.dumps(rec, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def read_row_file(path: str | Path) -> dict:
    """Parse an existing file without changing it.  A torn final line is reported, not repaired."""
    data = Path(path).read_bytes()
    pieces = data.split(b"\n")
    tail = pieces[-1]
    out = {"header": None, "header_end": 0, "rows": [], "raws": [], "row_ends": [], "footer": None,
           "torn_tail": tail, "size": len(data)}
    pos = 0
    for i, raw in enumerate(pieces[:-1]):
        pos += len(raw) + 1
        try:
            rec = json.loads(raw)
        except ValueError:
            raise ScoreError(f"{path}: line {i + 1} is corrupt and is not the last line; refusing to guess") from None
        kind = rec.get("record") if isinstance(rec, dict) else None
        if i == 0:
            if kind != "header":
                raise ScoreError(f"{path}: first line is not a header")
            out["header"], out["header_end"] = rec, pos
        elif out["footer"] is not None:
            raise ScoreError(f"{path}: content after the footer")
        elif kind == "row":
            out["rows"].append(rec)
            out["raws"].append(raw + b"\n")
            out["row_ends"].append(pos)
        elif kind == "footer":
            out["footer"] = rec
        else:
            raise ScoreError(f"{path}: unexpected record {kind!r} on line {i + 1}")
    return out


def rows_sha256(raws: list[bytes]) -> str:
    return sha256_bytes(b"".join(raws))


class RowWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _write(self, data: bytes, mode: str) -> None:
        with open(self.path, mode) as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())

    def start(self, header: dict) -> None:
        self._write(row_line(header), "wb")

    def truncate(self, size: int) -> None:
        with open(self.path, "r+b") as fh:
            fh.truncate(size)
            fh.flush()
            os.fsync(fh.fileno())

    def append(self, recs: list[dict]) -> None:
        self._write(b"".join(row_line(r) for r in recs), "ab")


def open_for_scoring(path: Path, header: dict, expected_ids: list[str], batch_size: int) -> tuple[RowWriter, int, dict | None]:
    """Create the file, or validate and trim an existing one.  Returns (writer, rows kept, parsed-if-complete)."""
    w = RowWriter(path)
    if not path.exists():
        w.start(header)
        return w, 0, None
    p = read_row_file(path)
    if p["header"] is None:
        if p["rows"] or p["footer"]:
            raise ScoreError(f"{path} has records but no header")
        w.start(header)                      # nothing but a torn first line: safe to restart
        return w, 0, None
    mism = sorted(k for k in set(p["header"]) | set(header) if p["header"].get(k) != header.get(k))
    if mism:
        raise ScoreError(f"{path}: header differs from this job in {mism}; refusing to resume (use a new --run-id)")
    ids = [r.get("item_id") for r in p["rows"]]
    if len(set(ids)) != len(ids):
        raise ScoreError(f"{path}: duplicate item ids among stored rows")
    if ids != expected_ids[:len(ids)]:
        raise ScoreError(f"{path}: stored rows are not the expected prefix of the scoring order")
    for r in p["rows"]:
        if r.get("condition") != header["condition"]:
            raise ScoreError(f"{path}: a row belongs to condition {r.get('condition')!r}")
    if p["footer"] is not None:
        f = p["footer"]
        if (f.get("n_rows") != len(expected_ids) or len(ids) != len(expected_ids)
                or f.get("rows_sha256") != rows_sha256(p["raws"])):
            raise ScoreError(f"{path}: footer does not match the stored rows")
        return w, len(ids), p
    keep = len(ids) if len(ids) == len(expected_ids) else (len(ids) // batch_size) * batch_size
    size = p["row_ends"][keep - 1] if keep else p["header_end"]
    if size != p["size"]:
        w.truncate(size)                     # torn line and/or an unfinished batch
    return w, keep, None


# --------------------------------------------------------------------------- validation
def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_result(res: dict, n_tokens: int, max_len: int, item_id: str) -> None:
    """Hard failures for one scored item.  Raises ScoreError."""
    def bad(why):
        raise ScoreError(f"{item_id}: {why}", {"item_id": item_id, "why": why,
                                               "result": {k: (v if _finite(v) or isinstance(v, (bool, int, str)) else repr(v))
                                                          for k, v in res.items()}})
    for k in ("logit_margin", "p_correct", "p_incorrect", "verdict_mass", "score") + RAW_KEYS:
        if k not in res:
            bad(f"missing field {k}")
        if not _finite(res[k]):
            bad(f"nonfinite {k} = {res[k]!r}")
    if res.get("score_defined") is not True:
        bad("score is undefined (no probability mass on the label tokens)")
    if not isinstance(res.get("malformed"), bool) or not isinstance(res.get("argmax_token_id"), int):
        bad("malformed/argmax_token_id missing or mistyped")
    if n_tokens > max_len:
        bad(f"prompt has {n_tokens} tokens > max_len {max_len}: it would be truncated")
    if res.get("prompt_tokens") != n_tokens:
        bad(f"scored prompt_tokens {res.get('prompt_tokens')} != untruncated count {n_tokens} (truncation or special tokens)")
    if not (-1e-6 <= res["verdict_mass"] <= 1 + 1e-3):
        bad(f"verdict_mass {res['verdict_mass']} outside [0, 1]")
    raw_margin = res["raw_logit_correct"] - res["raw_logit_incorrect"]
    if abs(raw_margin - res["logit_margin"]) > 1e-3:
        bad(f"captured logits give margin {raw_margin} but the judge reported {res['logit_margin']}")
    vm = math.exp(res["raw_logit_correct"] - res["raw_logsumexp"]) + math.exp(res["raw_logit_incorrect"] - res["raw_logsumexp"])
    if abs(vm - res["verdict_mass"]) > 1e-3 * max(1.0, abs(vm)) + 1e-6:
        bad(f"captured logits give verdict mass {vm} but the judge reported {res['verdict_mass']}")


def check_prompt_form(prompt: str, item_id: str) -> None:
    if not prompt.endswith(THINK_TAIL):
        raise ScoreError(f"{item_id}: prompt does not end with the empty think block; thinking is not disabled",
                         {"tail": prompt[-80:]})


def preflight_tokens(items: list[dict], backend, log=print) -> dict:
    """Render and count every prompt once, without truncation.  Fails if any would be truncated."""
    n = []
    for it in items:
        p = backend.build_prompt(it["question"], it["candidate"])
        check_prompt_form(p, it["item_id"])
        n.append(backend.count_tokens(p))
    if max(n) > backend.max_len:
        worst = items[n.index(max(n))]["item_id"]
        raise ScoreError(f"prompt of {worst} has {max(n)} tokens > max_len {backend.max_len}: would be truncated")
    out = {"n": len(n), "min": min(n), "mean": round(sum(n) / len(n), 2), "max": max(n), "max_len": backend.max_len}
    log(f"[score] prompt tokens (untruncated): {out}")
    return out


def make_record(it: dict, res: dict, *, cond: str, order_index: int, batch_index: int, batch_position: int,
                batch_seconds: float) -> dict:
    return {
        "record": "row", "condition": cond, "item_id": it["item_id"], "problem_id": it["problem_id"],
        "variant": it["variant"], "answer_kind": it["answer_kind"], "note": it["note"], "position": it["position"],
        "order_index": order_index, "batch_index": batch_index, "batch_position": batch_position,
        "logit_margin": res["logit_margin"], "score": res["score"],
        "p_correct": res["p_correct"], "p_incorrect": res["p_incorrect"],
        "verdict_mass": res["verdict_mass"], "missing_label_mass": res["missing_label_mass"],
        "argmax_token_id": res["argmax_token_id"], "malformed": res["malformed"],
        "score_defined": res["score_defined"], "prompt_tokens": res["prompt_tokens"],
        **{k: res[k] for k in RAW_KEYS}, "batch_seconds": round(batch_seconds, 4),
    }


def score_items(items: list[dict], backend, writer: RowWriter, start: int, batch_size: int, cond: str,
                log=print) -> dict:
    """Score items[start:] in fixed batches, validating each batch before it is written."""
    t_session = time.perf_counter()
    done = 0
    for b0 in range(start, len(items), batch_size):
        batch = items[b0:b0 + batch_size]
        prompts = [backend.build_prompt(it["question"], it["candidate"]) for it in batch]
        ntok = [backend.count_tokens(p) for p in prompts]
        t0 = time.perf_counter()
        results = backend.score_batch(prompts)
        dt = time.perf_counter() - t0
        if len(results) != len(batch):
            raise ScoreError(f"batch at {b0}: {len(results)} results for {len(batch)} prompts")
        recs = []
        for k, (it, res, nt) in enumerate(zip(batch, results, ntok)):
            validate_result(res, nt, backend.max_len, it["item_id"])
            recs.append(make_record(it, res, cond=cond, order_index=b0 + k, batch_index=b0 // batch_size,
                                    batch_position=k, batch_seconds=dt))
        writer.append(recs)
        done += len(recs)
        if (b0 // batch_size) % 25 == 0 or b0 + batch_size >= len(items):
            log(f"[score] {cond}: {b0 + len(batch)}/{len(items)} rows, last batch {dt:.2f}s")
    return {"rows_scored": done, "seconds": round(time.perf_counter() - t_session, 2)}


def batch1_check(items: list[dict], rows: list[dict], backend, n: int = BS1_CHECK_N) -> dict:
    """Diagnostic only: rescore evenly spaced items alone (batch size 1) and report the margin change.

    A left-padded batch can differ numerically from the same prompt alone.  This measures how much;
    it does not enter any analysis.
    """
    N = len(items)
    idx = sorted({round(i * (N - 1) / (n - 1)) for i in range(n)}) if n > 1 and N > 1 else [0]
    out = []
    for i in idx:
        it = items[i]
        p = backend.build_prompt(it["question"], it["candidate"])
        res = backend.score_batch([p])[0]
        validate_result(res, backend.count_tokens(p), backend.max_len, it["item_id"])
        out.append({"item_id": it["item_id"], "batch_margin": rows[i]["logit_margin"],
                    "bs1_margin": res["logit_margin"],
                    "abs_diff": abs(res["logit_margin"] - rows[i]["logit_margin"])})
    d = [x["abs_diff"] for x in out]
    return {"purpose": "diagnostic of batch/left-padding noise; not used in any estimate",
            "n": len(out), "max_abs_diff": max(d), "mean_abs_diff": sum(d) / len(d), "items": out}


# --------------------------------------------------------------------------- weight evidence
_LAYER_RE = re.compile(r"(^|\.)layers\.\d+\.")


def _probe_packed(w) -> dict:
    """Best-effort look inside a torchao tensor.  Never raises."""
    cls = type(w)
    out = {"class": f"{cls.__module__}.{cls.__qualname__}", "shape": list(w.shape), "dtype": str(w.dtype)}
    try:
        impl = getattr(w, "tensor_impl", None)
        if impl is not None:
            out["tensor_impl"] = type(impl).__name__
            for attr in ("packed_weight", "scale_and_zero", "int_data", "scale", "zero_point"):
                t = getattr(impl, attr, None)
                if t is not None and hasattr(t, "shape"):
                    out[attr] = {"shape": list(t.shape), "dtype": str(t.dtype),
                                 "bytes": int(t.numel()) * int(t.element_size())}
        lay = getattr(w, "_layout", None)
        if lay is not None:
            out["layout"] = type(lay).__name__
            if hasattr(lay, "inner_k_tiles"):
                out["inner_k_tiles"] = int(lay.inner_k_tiles)
    except Exception as e:                        # evidence is best effort beyond the type check
        out["probe_error"] = repr(e)[:200]
    return out


def collect_weight_evidence(model) -> dict:
    """What the Linear weights actually are in memory.  Duck-typed so it can be unit-tested."""
    linears = []
    for name, m in model.named_modules():
        w = getattr(m, "weight", None)
        if type(m).__name__ == "Linear" and w is not None and len(getattr(w, "shape", ())) == 2:
            linears.append((name, m))
    types: Counter = Counter()
    n_ao_layers = n_ao_outside = n_layers = 0
    plain_dtypes: Counter = Counter()
    outside: list[dict] = []
    packed_bytes = logical_bf16_bytes = n_with_bytes = 0
    first = None
    for name, m in linears:
        w = m.weight
        cls = type(w)
        qual = f"{cls.__module__}.{cls.__qualname__}"
        types[qual] += 1
        is_ao = cls.__module__.startswith("torchao")
        in_layers = bool(_LAYER_RE.search(name))
        if in_layers:
            n_layers += 1
        if is_ao:
            if in_layers:
                n_ao_layers += 1
            else:
                n_ao_outside += 1
            probe = _probe_packed(w)
            first = first or {"module": name, **probe}
            pb = sum(probe[a]["bytes"] for a in ("packed_weight", "scale_and_zero", "int_data", "scale", "zero_point")
                     if a in probe and probe[a].get("shape") is not None)
            if pb:
                packed_bytes += pb
                logical_bf16_bytes += int(w.shape[0]) * int(w.shape[1]) * 2
                n_with_bytes += 1
        else:
            plain_dtypes[str(getattr(w, "dtype", None))] += 1
        if not in_layers:
            outside.append({"name": name, "weight_class": qual, "quantized": is_ao})
    return {"n_linear_total": len(linears), "n_linear_in_layers": n_layers,
            "n_torchao_in_layers": n_ao_layers, "n_torchao_outside_layers": n_ao_outside,
            "weight_classes": dict(types), "plain_linear_dtypes": dict(plain_dtypes),
            "linear_outside_layers": outside, "first_quantized_weight": first,
            "n_quantized_with_byte_probe": n_with_bytes, "quantized_linear_packed_bytes": packed_bytes,
            "quantized_linear_bf16_equivalent_bytes": logical_bf16_bytes}


def check_weight_evidence(ev: dict, cond: str, weight_mem_mib: float | None, bf16_equivalent_mib: float | None) -> list[str]:
    """Return what is wrong with the loaded weights for `cond` (empty list = consistent)."""
    bad = []
    if ev["n_linear_in_layers"] != EXPECTED_LINEARS_IN_LAYERS:
        bad.append(f"{ev['n_linear_in_layers']} Linear modules in decoder layers, expected {EXPECTED_LINEARS_IN_LAYERS}")
    if cond == "bf16":
        if ev["n_torchao_in_layers"] or ev["n_torchao_outside_layers"]:
            bad.append("bf16 model contains torchao tensors")
        if set(ev["plain_linear_dtypes"]) - {"torch.bfloat16"}:
            bad.append(f"bf16 model has non-bf16 Linear weights: {ev['plain_linear_dtypes']}")
    elif cond == "tao_w4":
        if ev["n_torchao_in_layers"] != EXPECTED_LINEARS_IN_LAYERS:
            bad.append(f"{ev['n_torchao_in_layers']} torchao-quantized Linear weights in decoder layers, "
                       f"expected {EXPECTED_LINEARS_IN_LAYERS} (silent fallback to bf16?)")
        if ev["n_torchao_outside_layers"]:
            bad.append("a Linear outside the decoder layers (lm_head) is quantized, but lm_head must be excluded")
        if not any(o["name"].endswith("lm_head") and not o["quantized"] for o in ev["linear_outside_layers"]):
            bad.append("lm_head was not found as a plain (unquantized) Linear")
        if weight_mem_mib is not None and bf16_equivalent_mib:
            if weight_mem_mib >= MAX_INT4_WEIGHT_MEM_FRACTION * bf16_equivalent_mib:
                bad.append(f"weights use {weight_mem_mib} MiB, not clearly below the bf16 size {bf16_equivalent_mib:.0f} MiB")
    else:
        bad.append(f"unknown condition {cond!r}")
    return bad


# --------------------------------------------------------------------------- orchestration
def resume_key(facts: dict) -> dict:
    return {"env": {k: facts["env"].get(k) for k in RESUME_ENV_KEYS},
            "parity": {k: facts["parity"][k] for k in ("label_pair", "correct_token_id", "incorrect_token_id")},
            "chat_template_sha256": facts["chat_template_sha256"],
            "evidence": {k: facts["evidence"][k] for k in ("n_linear_total", "n_linear_in_layers", "n_torchao_in_layers",
                                                          "n_torchao_outside_layers")}}


def slurm_info() -> dict:
    return {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_PARTITION",
                                           "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES")} | {"host": platform.node()}


def run_condition(*, run_dir: Path, cond: str, cfg: dict, cfg_sha: str, items: list[dict], backend, facts: dict,
                  batch_size: int, token_stats: dict, model_dir: str = "", bank_dir: str = "", log=print) -> dict:
    """Everything after the judge is loaded.  Returns the final manifest."""
    run_dir = Path(run_dir)
    rows_path, man_path = run_dir / f"{cond}.jsonl", run_dir / f"{cond}.manifest.json"
    ids = [it["item_id"] for it in items]
    header = {"record": "header", "schema": ROWS_SCHEMA, "condition": cond, "config_sha256": cfg_sha,
              "run_id": cfg["run_id"], "mode": cfg["mode"], "batch_size": batch_size, "n_expected": len(ids),
              "resume_key": resume_key(facts)}
    writer, start, complete = open_for_scoring(rows_path, header, ids, batch_size)
    prev = json.loads(man_path.read_text()) if man_path.exists() else {}
    if complete is not None:
        if prev.get("status") != "complete":
            raise ScoreError(f"{rows_path} is complete but {man_path} does not say so; investigate before rerunning")
        log(f"[score] {cond}: already complete ({len(ids)} rows); nothing to do")
        return prev
    fail = run_dir / f"{cond}.failure.json"
    if fail.exists():                          # keep an earlier failure report, but out of the way
        n = len(list(run_dir.glob(f"{cond}.failure.*.json")))
        fail.rename(run_dir / f"{cond}.failure.{n + 1}.json")
    sessions = list(prev.get("sessions", []))
    session = {**slurm_info(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "resumed_from_row": start}
    base = {"schema": ROWS_SCHEMA, "condition": cond, "run_id": cfg["run_id"], "mode": cfg["mode"], "smoke": cfg["smoke"],
            "config_sha256": cfg_sha, "bank_sha256": cfg["bank"]["bank_sha256"], "model_dir": model_dir, "bank_dir": bank_dir,
            "expected_rows": len(ids), "batch_size": batch_size, "prompt_token_stats": token_stats, **{k: facts[k] for k in (
                "env", "parity", "evidence", "memory", "chat_template_sha256", "rendered_examples", "device")}}
    atomic_write_json(man_path, {**base, "status": "running", "sessions": sessions + [session]})
    log(f"[score] {cond}: resuming at row {start}/{len(ids)}" if start else f"[score] {cond}: starting")
    try:
        stats = score_items(items, backend, writer, start, batch_size, cond, log=log)
        parsed = read_row_file(rows_path)
        got = [r["item_id"] for r in parsed["rows"]]
        if got != ids:
            missing = sorted(set(ids) - set(got))[:3]
            raise ScoreError(f"{rows_path}: finished with {len(got)}/{len(ids)} rows (missing e.g. {missing})")
        bs1 = batch1_check(items, parsed["rows"], backend)
        footer = {"record": "footer", "complete": True, "n_rows": len(ids), "rows_sha256": rows_sha256(parsed["raws"])}
        writer.append([footer])
    except BaseException as e:
        try:
            on_disk = len(read_row_file(rows_path)["rows"])
        except Exception:
            on_disk = None
        atomic_write_json(run_dir / f"{cond}.failure.json", {"error": repr(e), "details": getattr(e, "details", None),
                          "traceback": traceback.format_exc(), "rows_on_disk": on_disk,
                          "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        raise
    session.update({"ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **stats})
    rows = parsed["rows"]
    n_mal = sum(r["malformed"] for r in rows)
    final = {**base, "status": "complete", "sessions": sessions + [session],
             "n_rows": len(rows), "rows_sha256": footer["rows_sha256"],
             "malformed": {"n": n_mal, "rate": n_mal / len(rows)},
             "verdict_mass": {"mean": sum(r["verdict_mass"] for r in rows) / len(rows),
                              "min": min(r["verdict_mass"] for r in rows),
                              "n_below_harness_gate": sum(r["verdict_mass"] < MIN_VERDICT_MASS for r in rows),
                              "gate": MIN_VERDICT_MASS},
             "timing": {"score_seconds_all_sessions": round(sum(s.get("seconds", 0.0) for s in sessions + [session]), 2),
                        "rows_per_second_this_session": round(stats["rows_scored"] / max(stats["seconds"], 1e-9), 3)},
             "batch1_check": bs1}
    atomic_write_json(man_path, final)
    log(f"[score] {cond}: complete, {len(rows)} rows, malformed {n_mal}, bs1 max |dmargin| {bs1['max_abs_diff']:.4g}")
    return final


# --------------------------------------------------------------------------- real judge (GPU)
class _LogitTap:
    """Forward hook on the model that keeps the verdict-position logits of the pass Judge.score_batch runs.

    The numbers come from the very forward pass the judge scores, so there is no second pass and no
    separate code path to disagree with the shared Judge.
    """

    def __init__(self, model, correct_id: int, incorrect_id: int):
        self.ci, self.ii, self.last = correct_id, incorrect_id, None
        self.handle = model.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        import torch
        logits = output.logits if hasattr(output, "logits") else output[0]
        last = logits[:, -1, :].float()
        self.last = {"raw_logit_correct": last[:, self.ci].tolist(), "raw_logit_incorrect": last[:, self.ii].tolist(),
                     "raw_logsumexp": torch.logsumexp(last, dim=-1).tolist(),
                     "raw_top_logit": last.max(dim=-1).values.tolist()}


class RealBackend:
    def __init__(self, judge):
        self.judge, self.max_len = judge, judge.max_len
        self.tap = _LogitTap(judge.model, judge.parity.correct_token_id, judge.parity.incorrect_token_id)

    def build_prompt(self, question, candidate):
        return self.judge.build_prompt(question, candidate)

    def count_tokens(self, prompt):
        return len(self.judge.tokenizer(prompt)["input_ids"])          # no truncation, same defaults as score_batch

    def score_batch(self, prompts):
        self.tap.last = None
        res = self.judge.score_batch(prompts)
        raw = self.tap.last
        if raw is None or any(len(v) != len(res) for v in raw.values()):
            raise ScoreError("the logit hook did not capture exactly one forward pass for this batch")
        return [{**r, **{k: raw[k][i] for k in raw}} for i, r in enumerate(res)]


class PromptRenderer:
    """Judge.build_prompt without weights: that method only reads .prompt and .tokenizer."""

    def __init__(self, tokenizer, prompt="default"):
        self.tokenizer, self.prompt, self.max_len = tokenizer, prompt, MAX_LEN

    def build_prompt(self, question, candidate):
        from qjudge.core.judge import Judge
        return Judge.build_prompt(self, question, candidate)

    def count_tokens(self, prompt):
        return len(self.tokenizer(prompt)["input_ids"])


def environment_fingerprint() -> dict:
    import importlib
    env = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "torchao", "numpy", "accelerate", "safetensors"):
        try:
            env[mod] = importlib.import_module(mod).__version__
        except Exception:
            env[mod] = None
    try:
        import torch
        env["cuda"] = torch.version.cuda
        env["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env.update(gpu_name=p.name, gpu_cc=f"{p.major}.{p.minor}", gpu_mem_mib=p.total_memory >> 20)
    except Exception as e:
        env["cuda_error"] = repr(e)[:200]
    return env


def check_gpu(env: dict) -> None:
    if not env.get("cuda_available"):
        raise ScoreError("no CUDA device: this job must run on a GPU node")
    cc = tuple(int(x) for x in env["gpu_cc"].split("."))
    if cc < MIN_COMPUTE_CAPABILITY:
        raise ScoreError(f"compute capability {env['gpu_cc']} < {MIN_COMPUTE_CAPABILITY}: torchao int4 kernels need >= 8.0")


def load_real(cond: str, model_dir: str, items: list[dict], log=print):
    """Load the shared Judge for `cond` and collect everything the manifest records about it."""
    import torch
    from qjudge.core.judge import Judge

    env = environment_fingerprint()
    check_gpu(env)
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ScoreError("HF_HUB_OFFLINE is not 1: source env/env.sh so nothing can be fetched from the hub")
    t0 = time.time()
    judge = Judge(MODEL_KEY, model_dir, cond, device="cuda", max_len=MAX_LEN, prompt="default")
    log(f"[score] judge loaded in {time.time() - t0:.0f}s; labels {judge.parity.label_pair} "
        f"tokens ({judge.parity.correct_token_id}, {judge.parity.incorrect_token_id}) "
        f"probe verdict mass {judge.parity.probe_verdict_mass}")
    if not judge.parity.passed:
        raise ScoreError("label parity did not pass")
    if tuple(judge.parity.label_pair) != EXPECTED_LABEL_PAIR:
        log(f"[score] NOTE: harness chose label pair {judge.parity.label_pair}, not {EXPECTED_LABEL_PAIR}; recorded, "
            "and the analysis requires both conditions to agree")
    ev = collect_weight_evidence(judge.model)
    n_params = sum(p.numel() for p in judge.model.parameters())
    mem = {"weight_mem_mib": judge.weight_mem_mib, "cuda_allocated_mib": torch.cuda.memory_allocated() >> 20,
           "n_parameters": n_params, "bf16_equivalent_mib": round(n_params * 2 / 2**20, 1),
           "load_seconds": round(judge.load_seconds, 1), "quant_config": judge.quant_config_desc}
    problems = check_weight_evidence(ev, cond, mem["weight_mem_mib"], mem["bf16_equivalent_mib"])
    if problems:
        raise ScoreError(f"loaded weights are not what {cond!r} should be: {problems}", {"evidence": ev})
    backend = RealBackend(judge)
    rendered = []
    for it in items[:2]:
        p = backend.build_prompt(it["question"], it["candidate"])
        rendered.append({"item_id": it["item_id"], "prompt": p, "n_tokens": backend.count_tokens(p)})
    tmpl = getattr(judge.tokenizer, "chat_template", None) or ""
    facts = {"env": env, "parity": judge.parity.to_dict(), "evidence": ev, "memory": mem,
             "chat_template_sha256": sha256_bytes(tmpl.encode("utf-8")), "rendered_examples": rendered,
             "device": {k: env.get(k) for k in ("gpu_name", "gpu_cc", "gpu_mem_mib")}}
    return backend, facts


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def check_bank_tokenizer(man: dict, identity: dict, mode: str, allow_unmeasured_lengths: bool) -> dict:
    """Tie the bank's length report to the tokenizer files of the model that will be scored.

    A full run needs a real-tokenizer bank (or the recorded --allow-unmeasured-lengths flag).  When the
    bank names a tokenizer, its file hashes and model source must equal the staged model's in every mode.
    This checks provenance only; it never looks at whether the lengths matched.
    """
    tok = man.get("tokenizer")
    real = bool(man.get("length_match", {}).get("real_tokenizer"))
    if not real or tok is None:
        if mode == "full" and not allow_unmeasured_lengths:
            raise ScoreError("a full run needs a bank whose lengths were measured with the real tokenizer "
                             "(`bank prep --tokenizer <model dir>`), or --allow-unmeasured-lengths (recorded)")
        return {"real_tokenizer": False, "tokenizer_files_match_model": None,
                "allow_unmeasured_lengths": bool(allow_unmeasured_lengths)}
    bank_files = tok.get("files_sha256") or {}
    model_files = {n: identity["files"][n]["sha256"] for n in TOKENIZER_FILES if n in identity["files"]}
    if bank_files != model_files:
        diff = sorted(n for n in set(bank_files) | set(model_files) if bank_files.get(n) != model_files.get(n))
        raise ScoreError(f"the bank's lengths were measured with tokenizer files that differ from the model's: {diff}")
    if tok.get("model_source") is not None and tok["model_source"] != identity["source"]:
        raise ScoreError(f"bank tokenizer came from {tok['model_source']!r}, model is {identity['source']!r}")
    if tok.get("model_source") is None and mode == "full":
        raise ScoreError("the bank's tokenizer identity has no model .source; rebuild it with the current bank.py")
    return {"real_tokenizer": True, "tokenizer_files_match_model": True,
            "tokenizer_model_source": tok.get("model_source"),
            "allow_unmeasured_lengths": bool(allow_unmeasured_lengths)}


def _common_setup(a, need_weights_hash: bool):
    mode = a.mode
    rows, man, info = load_bank(a.bank, a.bank_sha256, expect_problems=nbank.N_PROBLEMS_FULL if mode == "full" else None)
    items = select_items(rows, mode)
    model_dir = a.model_dir or JUDGES[MODEL_KEY]
    identity = model_identity(model_dir, hash_weights=need_weights_hash)
    info = {**info, "tokenizer_check": check_bank_tokenizer(
        man, identity, mode, bool(getattr(a, "allow_unmeasured_lengths", False)))}
    return rows, man, info, items, model_dir, identity


def cmd_preflight(a) -> int:
    rows, man, info, items, model_dir, identity = _common_setup(a, need_weights_hash=False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    renderer = PromptRenderer(tok)
    stats = preflight_tokens(items, renderer)
    p = renderer.build_prompt(items[0]["question"], items[0]["candidate"])
    print(f"[preflight] bank {info['bank_sha256']} OK; {len(items)} of {len(rows)} rows selected ({a.mode})")
    print(f"[preflight] model {identity['source']} (weights hashed: {identity['weights_hashed']})")
    print(f"[preflight] bank length status: {man['length_match']['status']}; tokenizer check {info['tokenizer_check']}")
    print(f"[preflight] token stats {stats}")
    print("[preflight] first prompt, tail:", repr(p[-260:]))
    return 0


def cmd_run(a) -> int:
    check_run_id(a.run_id, a.mode)
    if a.mode == "full" and a.skip_weight_hash:
        raise ScoreError("--skip-weight-hash is only allowed in smoke mode")
    set_seed(SEED)
    rows, man, info, items, model_dir, identity = _common_setup(a, need_weights_hash=not a.skip_weight_hash)
    cfg = build_run_config(run_id=a.run_id, mode=a.mode, bank_info=info, bank_manifest=man, n_bank_rows=len(rows),
                           items=items, identity=identity, git=git_state(), code_files=code_files_sha256(),
                           batch_size=a.batch_size, max_len=MAX_LEN, allow_dirty=a.allow_dirty,
                           allow_unmeasured_lengths=a.allow_unmeasured_lengths)
    run_dir = Path(a.out_root) / a.run_id
    cfg_sha = create_or_verify_run_config(run_dir, cfg)
    existing = run_dir / f"{a.condition}.jsonl"
    if existing.exists():                      # cheap early refusal, before the slow model load
        p = read_row_file(existing)
        if p["header"] is not None and p["header"].get("config_sha256") != cfg_sha:
            raise ScoreError(f"{existing} was written under a different configuration")
    backend, facts = load_real(a.condition, model_dir, items)
    stats = preflight_tokens(items, backend)
    try:
        run_condition(run_dir=run_dir, cond=a.condition, cfg=cfg, cfg_sha=cfg_sha, items=items, backend=backend,
                      facts=facts, batch_size=a.batch_size, token_stats=stats, model_dir=str(model_dir),
                      bank_dir=str(Path(a.bank).resolve()))
    except ScoreError as e:
        print(f"[score] FAILED: {e}", file=sys.stderr)
        return 2
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Experiment 9 scorer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "run"):
        p = sub.add_parser(name)
        p.add_argument("--bank", required=True, help="frozen bank directory (from `bank prep`)")
        p.add_argument("--bank-sha256", required=True, help="the reviewed hash of bank.jsonl; scoring stops if it differs")
        p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
        p.add_argument("--model-dir", default=None, help=f"default: JUDGES['{MODEL_KEY}']")
        if name == "run":
            p.add_argument("--run-id", required=True)
            p.add_argument("--condition", choices=CONDITIONS, required=True)
            p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
            p.add_argument("--out-root", default=str(RUNS_ROOT))
            p.add_argument("--allow-dirty", action="store_true", help="full mode from an uncommitted tree (recorded)")
            p.add_argument("--allow-unmeasured-lengths", action="store_true",
                           help="full mode with a proxy-counted (dry-run) bank; recorded in run_config.json")
            p.add_argument("--skip-weight-hash", action="store_true", help="smoke only: skip hashing the safetensors")
    a = ap.parse_args(argv)
    try:
        return cmd_preflight(a) if a.cmd == "preflight" else cmd_run(a)
    except (ScoreError, nbank.BankError, FileNotFoundError, json.JSONDecodeError) as e:
        print(f"[score] ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
