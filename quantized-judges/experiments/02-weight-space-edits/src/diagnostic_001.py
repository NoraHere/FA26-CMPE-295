"""Diagnostic 001: frozen 16-example panel, teacher-forced native captures, same-input
local weight-error diagnostics, and two objective-matched one-step code rankings.

NO weight mutation, NO candidate creation, NO hooks that alter any value. Dense
multiplication below is ANALYSIS ONLY (not a native-inference measurement).

Subcommands (all paths explicit; outputs refuse to overwrite):
  plan     CPU, tokenizer only. Reads original dev records; freezes positions by rule.
  capture  GPU/vLLM native runtime for ONE role (bf16 | int4). One unchunked prefill/example.
  analyze  Loads both captures + canonical checkpoints; metrics + rankings. No vLLM needed.

Rankings (identical eligible coordinates / arithmetic budgets / one change per output row):
  objective_matched_label_aware  gain_A = 2 d sum_T a x R - d^2 (sum_T a x^2 + 4 sum_G b x^2)
  uniform_conventional           gain_C = 2 d sum_all a' x R - d^2 sum_all a' x^2
Both are reported for BOTH scale variants (raw = canonical stored scales; runtime-precision = stored scales
converted to the runtime dtype). Neither is an approved repair; no winner is selected here.

Addendum 001A: scalar closer-to-BF16 eligibility gates on the CANONICAL stored weight (and is also reported for
the runtime-equivalent weight); the step d used in each variant's gain uses that variant's own scale (runtime
variant = native-output prediction). Which arithmetic defines the eventual ranking is Astra's later decision.
Attribution: objective_matched_label_aware is the deterministic conventional controller on the identical
target/guard objective; uniform_conventional changes the objective, so it cannot by itself isolate agent
reasoning. Conclusions are about a concrete repair vs baseline/control, NOT general agent advantage.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canonical_gptq as cg  # noqa: E402
from common import (env_info, load_preserved_evaluate, read_jsonl, require_new_dir, sha256_file,  # noqa: E402
                    sha256_ids, sha256_text, to_jsonable, write_new_json, write_new_jsonl)

ID_PREFIX = "gsm8k-main-train-"
TARGETS = [3217, 3613, 5006, 556, 5183, 6211, 2987, 4289]
GUARD_PRESERVED = [3307, 1945, 926, 3628]
GUARD_GAINS = [1657, 4315]   # addendum 001A: replace 6673/5449 (BF16 prose correct, BF16 final marker wrong, INT4 correct)
SENTINELS = [488, 6995]
PANEL = ([("T", n) for n in TARGETS] + [("G", n) for n in GUARD_PRESERVED + GUARD_GAINS]
         + [("S", n) for n in SENTINELS])
EXPECTED_CATEGORY = {**{n: "regression" for n in TARGETS}, **{n: "preserved_correct" for n in GUARD_PRESERVED},
                     **{n: "int4_gain" for n in GUARD_GAINS}, **{n: "regression" for n in SENTINELS}}
# Labels copied from the spec (documentation only; NOT recomputed here).
SUBTYPE_NOTES = {3217: "conservative both-batch regression; final-answer fidelity case",
                 3613: "INT4 wrong at batch1; BF16 recheck does not establish a regression",
                 5006: "INT4 wrong at batch1; BF16 recheck does not establish a regression",
                 488: "conservative both-batch semantic regression (sentinel)",
                 6995: "conservative both-batch semantic regression (sentinel)",
                 1657: "guard: INT4 gain; BF16 prose correct but BF16 final marker wrong (same subtype, opposite direction)",
                 4315: "guard: INT4 gain; BF16 prose correct but BF16 final marker wrong (same subtype, opposite direction)"}
# Addendum 001A: the same final-number-corruption subtype appears in BF16 on 13 INT4-gain cases (documentation only).
BF16_FINAL_NUMBER_CORRUPTION_GAINS = [5449, 6708, 4079, 630, 1657, 2179, 825, 3936, 3291, 91, 4315, 551, 4418]
SCIENTIFIC_CAVEATS = [
    "Final-number corruption with a correct prose answer also occurs in BF16 on 13 INT4-gain cases "
    f"({BF16_FINAL_NUMBER_CORRUPTION_GAINS}); 8 pure-subtype losses vs 13 gains do not establish a "
    "quantization-specific subtype mechanism (pre-existing vulnerability redistributed by quantization).",
    "Goal: repair selected quantization damage without reintroducing BF16 failures, NOT globally restore BF16 behavior.",
    "Attribution: uniform_conventional matches information and budget but changes the objective; "
    "objective_matched_label_aware is a deterministic conventional controller on the identical target/guard objective "
    "(an algebraic optimizer an agent selected, not evidence of a superior agent method). "
    "Conclusions concern a concrete repair vs baseline/control, not general agent advantage.",
]
LAYERS = list(range(24, 36))
MAX_NUMERIC_POSITIONS = 8
MAX_SEQUENCE_TOKENS = 2047   # max_model_len 2048 must also hold the single generated token
MIN_HOST_GIB = 16.0          # analyze preflight (review: >=16 GiB host memory)
MIN_GPU_FREE_GIB = 12.0      # analyze preflight: free GPU memory on an otherwise empty device
TOP_LOGPROBS = 10
SEED = 295
METHOD_A = "objective_matched_label_aware"
METHOD_C = "uniform_conventional"
GUARD_LAMBDA = 4.0  # the factor 4 in gain_A (from the specification)
TOPK_EXPORT = 512
EPS_ENERGY = 1e-12


def eid(n: int) -> str:
    return f"{ID_PREFIX}{n}"


# =========================================================================== PLAN (CPU)
def locate_final_hash_span(ev, response: str) -> dict:
    """Final '#### <number>' using the preserved regex; asserts agreement with ev.extract."""
    pattern = r"####\s*\$?\s*(" + ev.NUMBER + r")"
    matches = list(re.finditer(pattern, response))
    if not matches:
        raise ValueError("no '####' numeric marker in response")
    m = matches[-1]
    pred, method = ev.extract(response)
    if method != "hash-marker" or pred != m.group(1):
        raise AssertionError(f"locator disagrees with preserved extract: {pred!r}/{method} vs {m.group(1)!r}")
    return {"marker_start": m.start(), "marker_end": m.start() + 4, "num_start": m.start(1),
            "num_end": m.end(1), "num_text": m.group(1)}


def prose_conclusion(ev, response: str, marker_start: int, num_end: int, gold: str) -> dict:
    before = response[:marker_start].rstrip()
    line_start = before.rfind("\n") + 1
    para_start = before.rfind("\n\n") + 2 if "\n\n" in before else 0
    gold_val = ev.numeric(gold)

    def has_gold(seg):
        return any(ev.numeric(x.group(0)) == gold_val for x in re.finditer(ev.NUMBER, seg))
    return {"last_line": before[line_start:], "last_paragraph_start": para_start,
            "last_line_start": line_start, "gold_in_last_line": has_gold(before[line_start:]),
            "gold_in_last_paragraph": has_gold(before[para_start:]),
            "excerpt": response[para_start:num_end]}


def tokenize_with_offsets(tok, text: str):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return [int(i) for i in enc["input_ids"]], [(int(a), int(b)) for a, b in enc["offset_mapping"]]


def overlapping(offsets, start: int, end: int):
    return [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]


def common_prefix_len(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def align_wrong_tokens(diag_ids, diag_pos, orig_ids, orig_offsets=None, orig_tokens=None, prompt_chars=0) -> list:
    """Next-token comparator from the FULL ORIGINAL INT4 completion, per corrected numeric position p.

    If orig_ids[:p] == diag_ids[:p] the original token at p is a meaningful next-token comparator whatever it is
    (digit, whitespace, punctuation, marker) -- no requirement on numeric-token counts, so e.g. corrected '33' vs
    original '3 ####' is aligned at the second digit. Otherwise 'divergent_prefix' (no comparator claimed).
    Statuses: same_token | aligned_comparator | original_ended | divergent_prefix. Provenance (common prefix length,
    comparator text and response-relative char span) is retained."""
    cpl = common_prefix_len(diag_ids, orig_ids)
    out = []
    for p in diag_pos:
        rec = {"common_prefix_tokens": cpl, "wrong_token_id": None, "original_token_text": None,
               "original_token_char_span_response": None}
        if cpl >= p and p < len(orig_ids):
            rec.update(original_token_text=(orig_tokens[p] if orig_tokens else None),
                       original_token_char_span_response=(
                           [orig_offsets[p][0] - prompt_chars, orig_offsets[p][1] - prompt_chars] if orig_offsets else None))
            if orig_ids[p] == diag_ids[p]:
                rec["status"] = "same_token"
            else:
                rec["status"], rec["wrong_token_id"] = "aligned_comparator", orig_ids[p]
        elif cpl >= p or cpl == len(orig_ids):
            rec["status"] = "original_ended"
        else:
            rec["status"] = "divergent_prefix"
        out.append(rec)
    return out


def build_example(ev, tok, group: str, n: int, int4_rec: dict, bf16_rec: dict) -> dict:
    ident = eid(n)
    if int4_rec["id"] != ident or bf16_rec["id"] != ident:
        raise AssertionError("record id mismatch")
    if int4_rec["rendered_prompt"] != bf16_rec["rendered_prompt"]:
        raise AssertionError(f"{ident}: BF16/INT4 rendered prompts differ")
    category = ("regression" if bf16_rec["correct"] and not int4_rec["correct"] else
                "preserved_correct" if bf16_rec["correct"] and int4_rec["correct"] else
                "int4_gain" if int4_rec["correct"] else "both_wrong")
    if category != EXPECTED_CATEGORY[n]:
        raise AssertionError(f"{ident}: category {category} != expected {EXPECTED_CATEGORY[n]}")
    if group == "T" and n not in TARGETS:
        raise AssertionError("target not in exact target list")
    prompt, resp, gold = int4_rec["rendered_prompt"], int4_rec["response"], int4_rec["gold"]
    span = locate_final_hash_span(ev, resp)
    s, e = span["num_start"], span["num_end"]
    prose = prose_conclusion(ev, resp, span["marker_start"], e, gold)
    if group == "T":
        if not prose["gold_in_last_paragraph"]:
            raise AssertionError(f"{ident}: prose conclusion does not give gold={gold!r}:\n{prose['excerpt']}")
        if ev.numeric(span["num_text"]) == ev.numeric(gold):
            raise AssertionError(f"{ident}: original INT4 final number already equals gold")
        completion, diag_s, diag_e = resp[:s] + gold, s, s + len(gold)  # preceding chars untouched
    else:
        completion, diag_s, diag_e = resp[:e], s, e  # final numeric span UNCHANGED
    base = len(prompt)
    text = prompt + completion
    ids, offs = tokenize_with_offsets(tok, text)
    p_ids, _ = tokenize_with_offsets(tok, prompt)
    if ids[:len(p_ids)] != p_ids:
        raise AssertionError(f"{ident}: prompt tokens are not a prefix of the teacher-forced tokens")
    num_pos = overlapping(offs, base + diag_s, base + diag_e)
    if not (1 <= len(num_pos) <= MAX_NUMERIC_POSITIONS):
        raise AssertionError(f"{ident}: {len(num_pos)} numeric token positions (max {MAX_NUMERIC_POSITIONS})")
    if num_pos != list(range(num_pos[0], num_pos[0] + len(num_pos))):
        raise AssertionError(f"{ident}: numeric token positions not contiguous: {num_pos}")
    if num_pos[0] < 1:
        raise AssertionError("numeric span at sequence start")
    mk_pos = overlapping(offs, base + span["marker_start"], base + span["marker_end"])
    if not mk_pos or mk_pos[0] < 1:
        raise AssertionError(f"{ident}: cannot locate marker tokens")
    m0 = mk_pos[0]
    tokens = tok.convert_ids_to_tokens(ids)
    wrong, orig_tok = None, None
    if group == "T":  # tokenize the FULL original INT4 completion (no truncation at the numeric span)
        o_ids, o_offs = tokenize_with_offsets(tok, prompt + resp)
        wrong = align_wrong_tokens(ids, num_pos, o_ids, o_offs, tok.convert_ids_to_tokens(o_ids), base)
        orig_tok = {"text_sha256": sha256_text(prompt + resp), "ids_sha256": sha256_ids(o_ids), "n_tokens": len(o_ids),
                    "common_prefix_tokens_with_teacher_forced": common_prefix_len(ids, o_ids)}
    if len(ids) > MAX_SEQUENCE_TOKENS:
        raise AssertionError(f"{ident}: {len(ids)} tokens exceeds {MAX_SEQUENCE_TOKENS} (max_model_len 2048 incl. 1 new token)")
    rows = [{"kind": "numeric", "predictor_position": p - 1, "target_position": p, "teacher_token_id": ids[p],
             "teacher_token": tokens[p], "wrong_token": (wrong[k] if wrong else None)}
            for k, p in enumerate(num_pos)]
    rows.append({"kind": "marker_probe", "predictor_position": m0 - 1, "target_position": m0,
                 "teacher_token_id": ids[m0], "teacher_token": tokens[m0], "wrong_token": None,
                 "marker_token_starts_exactly_at_marker": offs[m0][0] == base + span["marker_start"]})
    return {
        "id": ident, "number": n, "group": group, "category": category, "subtype_note": SUBTYPE_NOTES.get(n),
        "gold": gold, "original_int4_prediction": int4_rec["prediction"], "original_int4_correct": int4_rec["correct"],
        "original_bf16_correct": bf16_rec["correct"], "prompt_sha256": int4_rec["prompt_sha256"],
        "original_numeric_span_response_chars": [s, e], "original_numeric_text": span["num_text"],
        "marker_span_response_chars": [span["marker_start"], span["marker_end"]],
        "prose_conclusion": prose,
        "diagnostic_numeric_span_response_chars": [diag_s, diag_e],
        "diagnostic_numeric_text": completion[diag_s:diag_e],
        "completion_text": completion, "rendered_prompt": prompt, "rendered_prompt_chars": base,
        "teacher_forced_text_sha256": sha256_text(text), "token_ids": ids, "token_ids_sha256": sha256_ids(ids),
        "tokens": tokens, "char_offsets_full_text": offs, "n_tokens": len(ids),
        "numeric_token_positions": num_pos, "numeric_token_strings": [tokens[p] for p in num_pos],
        "numeric_token_offsets_full_text": [offs[p] for p in num_pos],
        "marker_token_positions": mk_pos, "rows_local": rows, "original_full_tokenization": orig_tok,
    }


def cmd_plan(a) -> int:
    from transformers import AutoTokenizer
    ev, ev_sha = load_preserved_evaluate(a.evaluate_src_dir)
    manifest = json.loads(Path(a.manifest).read_text())
    int4 = read_jsonl(a.dev_int4)
    bf16 = read_jsonl(a.dev_bf16)
    expected_ids = [eid(n) for n in manifest["dataset"]["dev_ids"]]
    if [r["id"] for r in int4] != expected_ids or [r["id"] for r in bf16] != expected_ids:
        raise AssertionError("dev records are not exactly the 300 manifest dev ids in order")
    i4, b16 = {r["id"]: r for r in int4}, {r["id"]: r for r in bf16}
    for name, expect in manifest["models"]["bf16"]["files"].items():  # canonical tokenizer pinned by hash
        if name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            if sha256_file(Path(a.bf16_dir) / name) != expect["sha256"]:
                raise AssertionError(f"tokenizer file {name} does not match manifest")
    tok = AutoTokenizer.from_pretrained(a.bf16_dir, use_fast=True, trust_remote_code=False)
    examples, rows = [], []
    for group, n in PANEL:
        ex = build_example(ev, tok, group, n, i4[eid(n)], b16[eid(n)])
        for rl in ex.pop("rows_local"):
            rows.append({"row": len(rows), "example_id": ex["id"], **rl})
        examples.append(ex)
    cats = {}
    for e in examples:
        cats.setdefault(e["category"], []).append(e["number"])
    plan = {
        "schema": "diagnostic_001_plan/v1", "run_id": a.run_id,
        "protocol": {"max_model_len": 2048, "enforce_eager": True, "prefix_caching": False, "seed": SEED,
                     "request_batch_size": 1, "note": "diagnostic requests are batch1; repair scoring stays groups-of-16"},
        "panel_counts": {"T": len(TARGETS), "G": len(GUARD_PRESERVED) + len(GUARD_GAINS), "S": len(SENTINELS)},
        "scientific_caveats": SCIENTIFIC_CAVEATS, "addendum": "001A",
        "categories_confirmed": cats, "max_numeric_positions": MAX_NUMERIC_POSITIONS,
        "positional_rule": ("numeric rows: every token overlapping the final-#### numeric char span (offset mapping); "
                            "hidden state at position p-1. marker_probe: token before first marker token; reported, "
                            "EXCLUDED from the objective."),
        "evaluate_py_sha256": ev_sha, "manifest_sha256": sha256_file(a.manifest),
        "bf16_revision": manifest["models"]["bf16"]["revision"], "examples": examples, "rows": rows,
        "tokenizer": {"class": type(tok).__name__, "is_fast": bool(tok.is_fast), "dir": str(a.bf16_dir)},
        "env": env_info(),
    }
    write_new_json(a.out, plan)
    for e in examples:
        print(f"{e['id']:<26} {e['group']} {e['category']:<17} gold={e['gold']:<7} orig={e['original_numeric_text']:<8} "
              f"tokens={e['n_tokens']:<5} numeric_pos={e['numeric_token_positions']} marker_pos={e['marker_token_positions'][:1]}")
        if e["group"] == "T":
            print("   excerpt:", json.dumps(e["prose_conclusion"]["excerpt"][-200:]))
    print(f"rows={len(rows)} plan_sha256={sha256_file(a.out)}")
    return 0


# =========================================================================== CAPTURE (vLLM)
def extract_logprob_record(entry, row, tok, k=TOP_LOGPROBS, allow_missing_rank=False) -> dict:
    """entry: vLLM prompt_logprobs[target_position] = {token_id: Logprob(logprob, rank, decoded_token)}.
    Attribute names/semantics are ASSUMED for vllm 0.8.5.post1 (README 'Uncertain APIs').

    Native vocabulary ranks are REQUIRED by default (fails if absent). With allow_missing_rank=True the vocabulary
    rank is null and only `rank_within_returned_set` (a LOCAL rank among the returned candidates) is stored; it is
    never written to a vocabulary-rank field. top1 is then the highest returned logprob (valid because the returned
    set contains the top-k)."""
    items = [(int(t), float(lp.logprob), (None if lp.rank is None else int(lp.rank)), lp.decoded_token)
             for t, lp in entry.items()]
    have_ranks = all(r is not None for _, _, r, _ in items)
    if not have_ranks and not allow_missing_rank:
        raise AssertionError("native vocabulary ranks absent from prompt_logprobs; refusing to substitute a local rank "
                             "(rerun with --allow-missing-native-rank to store null vocab rank + local rank)")
    local_rank = {}
    if have_ranks:
        order = sorted(items, key=lambda x: x[2])
    else:
        order = sorted(items, key=lambda x: (-x[1], x[0]))
        local_rank = {t: i + 1 for i, (t, _, _, _) in enumerate(order)}

    def text(t, d):
        return d if d is not None else tok.convert_ids_to_tokens(t)
    by_id = {t: (l, r, d) for t, l, r, d in items}
    top = [x for x in order if (x[2] <= k if have_ranks else local_rank[x[0]] <= k)]
    teacher = row["teacher_token_id"]
    if teacher not in by_id:
        raise AssertionError("teacher token missing from prompt_logprobs entry")
    t_lp, t_rank, t_dec = by_id[teacher]

    def cand(t, l, r, d):
        c = {"token_id": t, "token": text(t, d), "logprob": l, "rank_vocab": r}
        if not have_ranks:
            c["rank_within_returned_set"] = local_rank[t]
        return c
    rec = {"row": row["row"], "example_id": row["example_id"], "kind": row["kind"],
           "predictor_position": row["predictor_position"], "target_position": row["target_position"],
           "teacher_token_id": teacher, "teacher_token": text(teacher, t_dec), "teacher_logprob": t_lp,
           "teacher_rank_vocab": t_rank,
           "rank_source": "vllm_native_vocab_rank" if have_ranks else "native_rank_unavailable",
           "top10": [cand(*x) for x in top],
           "top1_token_id": top[0][0] if top else None,
           "top1_is_teacher": bool(top and top[0][0] == teacher), "wrong_token": None}
    if not have_ranks:
        rec["teacher_rank_within_returned_set"] = local_rank[teacher]
    w = row.get("wrong_token")
    if w and w["status"] == "aligned_comparator":
        wid = w["wrong_token_id"]
        present = wid in by_id
        rec["wrong_token"] = {"status": w["status"], "token_id": wid, "token": w.get("original_token_text"),
                              "logprob": by_id[wid][0] if present else None,
                              "rank_vocab": by_id[wid][1] if present else None,
                              "absent_from_returned_top10": not present,
                              "note": None if present else "ABSENT from returned top10+teacher: no margin claimed"}
        if present and not have_ranks:
            rec["wrong_token"]["rank_within_returned_set"] = local_rank[wid]
    elif w:
        rec["wrong_token"] = {"status": w["status"], "token_id": None, "logprob": None, "rank_vocab": None,
                              "absent_from_returned_top10": None}
    return rec


def describe_runtime_scales(mlayers, layers, llm) -> dict:
    """Report what the loaded native layers actually hold (dtype/shape of Marlin buffers). Attribute names on the
    vLLM 0.8.5 GPTQMarlin layer (scales, qweight, g_idx, g_idx_sort_indices, zp, workspace) are ASSUMED; absent ones
    are simply omitted. Loader handling (fp16 checkpoint scale -> runtime dtype cast, qzeros use for sym) is NOT
    inferred here: it must be confirmed from the installed vLLM source."""
    per_layer = {}
    for L in layers:
        dp = mlayers[L].mlp.down_proj
        attrs = {}
        for name in ("qweight", "scales", "qzeros", "g_idx", "g_idx_sort_indices", "zp", "workspace"):
            t = getattr(dp, name, None)
            if isinstance(t, torch.Tensor):
                attrs[name] = {"dtype": str(t.dtype), "shape": list(t.shape)}
        per_layer[f"layer{L:02d}"] = {"attrs": attrs, "params_dtype": str(getattr(dp, "params_dtype", None)),
                                     "quant_config_repr": repr(getattr(getattr(dp, "quant_method", None), "quant_config", None))}
    dtypes = sorted({v["attrs"]["scales"]["dtype"] for v in per_layer.values() if "scales" in v["attrs"]})
    model_dtype = getattr(getattr(getattr(llm, "llm_engine", None), "model_config", None), "dtype", None)
    return {"per_layer": per_layer, "scale_dtypes_seen": dtypes,
            "scale_dtype_if_unique": dtypes[0] if len(dtypes) == 1 else None, "engine_model_dtype": str(model_dtype),
            "note": "post-load Marlin buffers (permuted); used ONLY to read dtypes, never as canonical qweight",
            "unverified_runtime_conventions": [
                "fp16 checkpoint scales are cast to the runtime dtype by the loader (assumed, not verified)",
                "Marlin may ignore qzeros for sym=True and use a fixed zero point (assumed, not verified)",
                "Marlin dequant may round (q-z)*scale to the activation dtype before MMA (see HYPOTHESIS_* comparison)",
                "fp32 accumulation order / output rounding to bf16 differ from the dense float32 analysis"]}


def cmd_capture(a) -> int:
    import torch
    from vllm import SamplingParams
    ev, ev_sha = load_preserved_evaluate(a.evaluate_src_dir)
    plan = json.loads(Path(a.plan).read_text())
    manifest = json.loads(Path(a.manifest).read_text())
    m2 = copy.deepcopy(manifest)
    if a.model_dir:
        m2["models"][a.role]["path"] = a.model_dir  # e.g. a serialized candidate; tokenizer stays BF16
    layers = [int(v) for v in a.layers.split(",")] if a.layers else LAYERS
    for ex in plan["examples"]:  # resource bound enforced BEFORE any engine startup
        if len(ex["token_ids"]) > MAX_SEQUENCE_TOKENS:
            raise AssertionError(f"{ex['id']}: {len(ex['token_ids'])} tokens > {MAX_SEQUENCE_TOKENS}")
    verification = None
    if a.verification_report:  # root's full-manifest verification must precede capture (D5)
        verification = cg.load_verification_report(a.verification_report, a.manifest, a.role)
        if Path(verification["model_dir"]).resolve() != Path(m2["models"][a.role]["path"]).resolve():
            raise AssertionError("verification report is for a different model directory than the one being loaded")
    elif not a.model_dir:
        raise ValueError("--verification-report (from `canonical_gptq.py verify-manifest --out`) is required for a "
                         "manifest-pinned model")
    out = require_new_dir(a.out_dir)
    t_start = time.perf_counter()
    llm = ev.load_engine(a.role, m2, memory=a.memory)  # same engine options as the evidence runs
    load_seconds = time.perf_counter() - t_start
    native = ev.get_native_model(llm)  # requires the V0 engine (model_executor); see README
    methods = sorted({type(getattr(m, "quant_method", None)).__name__ for m in native.modules()
                      if getattr(m, "quant_method", None) is not None})
    kernels = sorted({type(m.quant_method.kernel).__name__ for m in native.modules()
                      if getattr(getattr(m, "quant_method", None), "kernel", None) is not None})
    if a.role == "int4":
        assert any("GPTQMarlin" in n for n in methods), methods
        assert any("Marlin" in n for n in kernels), kernels
    tok = llm.get_tokenizer()
    mlayers = native.model.layers
    runtime_scales = describe_runtime_scales(mlayers, layers, llm)  # addendum 001A item 3
    state = {"active": False, "rows": None, "data": {}, "calls": {}}

    def grab(name, tensor):
        if not state["active"]:
            return
        if isinstance(tensor, (tuple, list)):
            tensor = tensor[0]
        if not isinstance(tensor, torch.Tensor) or name in state["calls"]:
            return  # one unchunked prefill: first invocation is the aligned text
        if tensor.dtype not in (torch.bfloat16, torch.float32):
            raise AssertionError(f"{name}: unexpected dtype {tensor.dtype}")  # never FP16
        x = tensor.detach().reshape(-1, tensor.shape[-1])
        state["calls"][name] = int(x.shape[0])
        idx = torch.as_tensor(state["rows"], device=x.device, dtype=torch.long)
        state["data"][name] = x.index_select(0, idx).cpu().contiguous()

    handles = []
    for L in layers:
        dp = mlayers[L].mlp.down_proj
        handles.append(dp.register_forward_pre_hook(lambda m, inp, L=L: grab(f"layer{L:02d}.down_input", inp[0])))
        handles.append(dp.register_forward_hook(lambda m, inp, o, L=L: grab(f"layer{L:02d}.down_output", o)))
    rows_by_ex = {}
    for r in plan["rows"]:
        rows_by_ex.setdefault(r["example_id"], []).append(r)
    chunks, lp_records, per_example = {}, [None] * len(plan["rows"]), []
    forward_tokens, t_gen = 0, time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for ex in plan["examples"]:
        ids, rws = ex["token_ids"], rows_by_ex[ex["id"]]
        if sha256_ids(ids) != ex["token_ids_sha256"]:
            raise AssertionError("plan token ids corrupted")
        # Parity: the engine's tokenizer must reproduce the planned ids from the planned text.
        if [int(i) for i in tok.encode(ex["rendered_prompt"] + ex["completion_text"], add_special_tokens=False)] != ids:
            raise AssertionError(f"{ex['id']}: engine tokenizer disagrees with planned token ids")
        state.update(active=True, rows=[r["predictor_position"] for r in rws], data={}, calls={})
        sp = SamplingParams(temperature=0, max_tokens=1, seed=SEED, prompt_logprobs=TOP_LOGPROBS)
        t0 = time.perf_counter()
        res = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0]
        dt = time.perf_counter() - t0
        state["active"] = False
        assert len(state["calls"]) == 2 * len(layers), (len(state["calls"]), len(layers))
        assert all(c == len(ids) for c in state["calls"].values()), state["calls"]  # all tokens observed once
        assert list(res.prompt_token_ids) == ids, "engine altered prompt token ids"
        assert len(res.prompt_logprobs) == len(ids)
        forward_tokens += len(ids)
        for name, t in state["data"].items():
            chunks.setdefault(name, []).append(t)
        for r in rws:
            lp_records[r["row"]] = extract_logprob_record(
                res.prompt_logprobs[r["target_position"]], r, tok, allow_missing_rank=a.allow_missing_native_rank)
        per_example.append({"id": ex["id"], "tokens": len(ids), "rows": len(rws), "seconds": dt,
                            "hook_token_counts_ok": True})
        print(json.dumps({"captured": ex["id"], "tokens": len(ids)}), flush=True)
    gen_seconds = time.perf_counter() - t_gen
    for h in handles:
        h.remove()
    from safetensors.torch import save_file
    tensors = {k: torch.cat(v, 0).contiguous() for k, v in chunks.items()}
    n_rows = len(plan["rows"])
    assert all(t.shape[0] == n_rows for t in tensors.values())
    cap_path = out / "capture.safetensors"
    save_file(tensors, str(cap_path), metadata={"label": a.label, "role": a.role,
                                                "plan_sha256": sha256_file(a.plan),
                                                "storage": "raw native dtype (bf16 expected), not fp16"})
    lp_sha = write_new_json(out / "logprobs.json", {"label": a.label, "role": a.role, "records": lp_records})
    summary = {"label": a.label, "role": a.role, "model_dir": m2["models"][a.role]["path"],
               "plan_sha256": sha256_file(a.plan), "evaluate_py_sha256": ev_sha, "layers": layers,
               "quantization_methods": methods, "native_linear_kernels": kernels,
               "tensor_dtypes": sorted({str(t.dtype) for t in tensors.values()}),
               "runtime_scales": runtime_scales,
               "runtime_scale_dtype": runtime_scales["scale_dtype_if_unique"],
               "capture_sha256": sha256_file(cap_path), "logprobs_sha256": lp_sha, "rows": n_rows,
               "tensor_count": len(tensors), "total_model_forward_tokens": forward_tokens,
               "load_seconds": load_seconds, "generation_seconds": gen_seconds,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
               "per_example": per_example, "request_batch_size": 1, "prompt_logprobs_k": TOP_LOGPROBS,
               "verification_report": verification, "allow_missing_native_rank": bool(a.allow_missing_native_rank),
               "max_sequence_tokens_bound": MAX_SEQUENCE_TOKENS,
               "env": env_info(), "script_sha256": sha256_file(__file__)}
    write_new_json(out / "capture_summary.json", summary)
    print(json.dumps({"label": a.label, "rows": n_rows, "forward_tokens": forward_tokens}), flush=True)
    return 0


# =========================================================================== NUMERICS (pure)
def error_stats(approx: torch.Tensor, ref: torch.Tensor):
    """approx vs ref, float64 accumulation. rel_rmse = rmse(approx-ref)/rms(ref)."""
    if approx.numel() == 0:
        return None
    a, b = approx.double(), ref.double()
    d = a - b
    mse, e_ref, e_app = d.square().mean(), b.square().mean(), a.square().mean()
    return {"n_elements": int(d.numel()), "abs_rmse": float(mse.sqrt()),
            "rel_rmse": float(mse.sqrt() / e_ref.sqrt().clamp_min(1e-30)), "max_abs_err": float(d.abs().max()),
            "rms_ref": float(e_ref.sqrt()), "rms_approx": float(e_app.sqrt()),
            "energy_ref": float(e_ref), "energy_approx": float(e_app),
            "energy_ratio_approx_over_ref": float(e_app / e_ref.clamp_min(1e-300))}


def objective_weights(yb_same, yq, ex_index, is_num, ex_group, floor=EPS_ENERGY) -> dict:
    """a (targets, 1/8 each), b (guards, 1/6 each), uniform a' (all 16, 1/16 each); numeric rows only."""
    n_ex = len(ex_group)
    counts = {g: ex_group.count(g) for g in ("T", "G", "S")}
    if counts != {"T": 8, "G": 6, "S": 2}:
        raise AssertionError(f"unexpected panel composition {counts}")
    n_rows = yb_same.shape[0]
    w_t = torch.zeros(n_rows, dtype=torch.float64, device=yb_same.device)
    w_g, w_u = torch.zeros_like(w_t), torch.zeros_like(w_t)
    info = []
    for i, g in enumerate(ex_group):
        m = (ex_index == i) & is_num
        n_i = int(m.sum())
        e_i = max(float(yb_same[m].double().square().mean()), floor)
        f_i = max(float(yq[m].double().square().mean()), floor)
        if g == "T":
            w_t[m] = 1.0 / (counts["T"] * n_i * e_i)
        if g == "G":
            w_g[m] = 1.0 / (counts["G"] * n_i * f_i)
        w_u[m] = 1.0 / (n_ex * n_i * e_i)
        info.append({"n_numeric_rows": n_i, "e_i_mean_Yb_same_sq": e_i, "f_i_mean_Yq_dense_sq": f_i,
                     "mean_Yq_dense_sq_raw": float(yq[m].double().square().mean())})
    return {"w_target": w_t, "w_guard": w_g, "w_uniform": w_u, "per_example": info}


def eligibility(codes_oj, s_oj, z_oj, wb_oj):
    """For dq in (-1,+1): (eligible[O,J], weight_error_change[O,J]) in float32.
    Eligible: new code inside [0,15] AND strictly smaller squared distance to the BF16 weight."""
    q = codes_oj.to(torch.int16)
    w_old = s_oj * (q.to(torch.float32) - z_oj)
    e_old = (wb_oj - w_old).square()
    out = []
    for dq in (-1, 1):
        qn = q + dq
        valid = (qn >= 0) & (qn <= cg.MAXQ)
        w_new = s_oj * (qn.to(torch.float32) - z_oj)
        e_new = (wb_oj - w_new).square()
        out.append((valid & (e_new < e_old), e_new - e_old))
    return out


def compute_moments(x, r, w_t, w_g) -> dict:
    """A1[o,j] = sum_t w_t x[t,j] r[t,o]; A2[j] = sum_t w_t x^2; B2[j] = sum_t w_g x^2 (float64)."""
    xd, rd = x.double(), r.double()
    x2 = xd * xd
    return {"a1": (rd * w_t[:, None]).t() @ xd, "a2": (x2 * w_t[:, None]).sum(0), "b2": (x2 * w_g[:, None]).sum(0)}


def gain_tensor(mom, lam, s_oj, elig_pair):
    """gain[o,j,k], k=0: q-1 (d=-s), k=1: q+1 (d=+s); -inf where ineligible."""
    o, j = s_oj.shape
    out = torch.full((o, j, 2), -math.inf, dtype=torch.float64, device=s_oj.device)
    denom = mom["a2"] + lam * mom["b2"]
    for k, dq in enumerate((-1, 1)):
        d = dq * s_oj.double()
        g = 2.0 * d * mom["a1"] - d * d * denom[None, :]
        out[:, :, k] = torch.where(elig_pair[k][0], g, torch.full_like(g, -math.inf))
    return out


def best_per_row(gain, codes_oj) -> dict:
    """Best eligible coordinate per output row; ties -> lowest input, then lowest new code."""
    o, j, _ = gain.shape
    flat = gain.reshape(o, j * 2)  # flat index = 2*j + k: lower j first, then lower new code
    maxv = flat.max(dim=1).values
    idx = torch.arange(j * 2, device=gain.device).unsqueeze(0).expand(o, -1)
    sentinel = torch.full((o, j * 2), j * 2, dtype=torch.long, device=gain.device)
    first = torch.where(flat == maxv[:, None], idx, sentinel).min(dim=1).values  # first index attaining the max
    first = first.clamp_max(j * 2 - 1)  # only reachable for NaN rows; such rows are never 'valid'
    bj, bk = first // 2, first % 2
    rows = torch.arange(o, device=gain.device)
    new_code = codes_oj[rows, bj].to(torch.int64) + (2 * bk - 1)
    return {"best_gain": maxv, "best_j": bj, "best_k": bk, "best_new_code": new_code, "valid": maxv > 0}


def order_rows(best: dict) -> list:
    """Global order: gain desc, then output, input, new code asc (deterministic)."""
    import numpy as np
    valid = best["valid"].cpu().numpy()
    o = np.nonzero(valid)[0]
    if o.size == 0:
        return []
    g = best["best_gain"].cpu().numpy()[o]
    j = best["best_j"].cpu().numpy()[o]
    nc = best["best_new_code"].cpu().numpy()[o]
    order = np.lexsort((nc, j, o, -g))
    return [int(v) for v in o[order]]


def edit_objective_change(x, r, w_t, w_g, lam, edits) -> dict:
    """Brute-force check/aggregate for a set of (o, j, d) edits, one per output row (exact for distinct rows).
    objective_gain = target_loss_before - target_loss_after - lam * guard_perturbation."""
    xd, rd = x.double(), r.double()
    if edits:
        o_idx = torch.tensor([e[0] for e in edits], dtype=torch.long, device=x.device)
        j_idx = torch.tensor([e[1] for e in edits], dtype=torch.long, device=x.device)
        d = torch.tensor([e[2] for e in edits], dtype=torch.float64, device=x.device)
        delta = torch.zeros_like(rd)
        delta.index_add_(1, o_idx, xd[:, j_idx] * d[None, :])
    else:
        delta = torch.zeros_like(rd)
    r_after = rd - delta
    before = float((w_t[:, None] * rd.square()).sum())
    after = float((w_t[:, None] * r_after.square()).sum())
    pert = float((w_g[:, None] * delta.square()).sum())
    return {"target_loss_before": before, "target_loss_after": after, "target_improvement": before - after,
            "guard_perturbation": pert, "objective_gain": before - after - lam * pert}


def export_rows(*, layer, module, variant, method, best, mom_a, mom_c, lam, s_oj, z_oj, wb_oj, wq_oj, codes_oj,
                g_idx, x2_by_ex, n_by_ex, den_by_ex, ex_ids, source_hashes, topk=TOPK_EXPORT,
                elig_canonical=None, elig_runtime=None, s_canonical_oj=None, s_runtime_oj=None) -> list:
    """Optional addendum-001A arguments: eligibility() results computed against the CANONICAL stored weight and
    against the runtime-equivalent weight, and both scale tensors; when given, per-row fields report both."""
    sel = order_rows(best)[:topk]
    if not sel:
        return []
    o_t = torch.tensor(sel, dtype=torch.long, device=s_oj.device)
    j_t = best["best_j"][o_t]
    nc = best["best_new_code"][o_t]
    oc = codes_oj[o_t, j_t].to(torch.int64)
    s = s_oj[o_t, j_t].double()
    d = (nc - oc).double() * s
    a1a, a1c = mom_a["a1"][o_t, j_t], mom_c["a1"][o_t, j_t]
    tgt_a = 2 * d * a1a - d * d * mom_a["a2"][j_t]
    pen_a = lam * d * d * mom_a["b2"][j_t]
    gain_c = 2 * d * a1c - d * d * mom_c["a2"][j_t]
    energy = (d * d)[:, None] * x2_by_ex[:, j_t].t()  # [E, n_ex]
    n_out = s_oj.shape[0]
    rel = (energy / (n_by_ex[None, :] * n_out)).sqrt() / den_by_ex[None, :].sqrt()
    # Same float32 expressions as eligibility(), so the sign is guaranteed consistent with the strict test.
    s32, z32, wb32 = s_oj[o_t, j_t], z_oj[o_t, j_t], wb_oj[o_t, j_t]
    wdelta = (wb32 - s32 * (nc.to(torch.float32) - z32)).square() - (wb32 - s32 * (oc.to(torch.float32) - z32)).square()
    cols = {k: v.cpu().tolist() for k, v in {
        "o": o_t, "j": j_t, "old": oc, "new": nc, "scale": s, "zero": z_oj[o_t, j_t].double(),
        "g": g_idx.to(torch.int64).to(s_oj.device)[j_t], "wb": wb_oj[o_t, j_t].double(), "wq": wq_oj[o_t, j_t].double(),
        "d": d, "wchg": wdelta.double(), "gain": best["best_gain"][o_t], "tgt_a": tgt_a, "pen_a": pen_a,
        "gain_a": tgt_a - pen_a, "gain_c": gain_c}.items()}
    en, rl = energy.cpu().tolist(), rel.cpu().tolist()
    both = {}
    if elig_canonical is not None and elig_runtime is not None:
        k_t = (nc > oc).long().unsqueeze(1)  # 0: q-1, 1: q+1

        def pick(pair, which):
            return torch.stack([pair[0][which][o_t, j_t], pair[1][which][o_t, j_t]], 1).gather(1, k_t)[:, 0]
        both = {"eligible_canonical": pick(elig_canonical, 0).cpu().tolist(),
                "weight_sq_error_change_canonical": pick(elig_canonical, 1).double().cpu().tolist(),
                "eligible_runtime_equivalent": pick(elig_runtime, 0).cpu().tolist(),
                "weight_sq_error_change_runtime_equivalent": pick(elig_runtime, 1).double().cpu().tolist(),
                "scale_canonical_stored": s_canonical_oj[o_t, j_t].double().cpu().tolist(),
                "scale_runtime_precision": s_runtime_oj[o_t, j_t].double().cpu().tolist()}
    k_in = codes_oj.shape[1]
    rows = []
    for i in range(len(sel)):
        o, j = cols["o"][i], cols["j"][i]
        rows.append({
            "layer": layer, "module": module, "scale_variant": variant, "method": method, "rank": i + 1,
            "output": o, "input": j, "qweight_row": j // 8, "qweight_col": o,
            "packed_word_index": (j // 8) * n_out + o, "nibble_shift": 4 * (j % 8),
            "old_code": cols["old"][i], "new_code": cols["new"][i], "scale": cols["scale"][i],
            "decoded_zero": cols["zero"][i], "g_idx": cols["g"][i], "bf16_weight": cols["wb"][i],
            "wq_before": cols["wq"][i], "d": cols["d"][i], "scalar_weight_sq_error_change": cols["wchg"][i],
            "gain": cols["gain"][i], "gain_A_objective_matched": cols["gain_a"][i],
            "gain_C_uniform": cols["gain_c"][i], "target_improvement_A": cols["tgt_a"][i],
            "guard_perturbation_penalty_A": cols["pen_a"][i],
            "perturbation_energy_by_example": dict(zip(ex_ids, en[i])),
            "perturbation_rel_rms_by_example": dict(zip(ex_ids, rl[i])),
            "source_qweight_sha256": source_hashes["qweight"], "source_scales_sha256": source_hashes["scales"],
            "source_qzeros_sha256": source_hashes["qzeros"], "source_g_idx_sha256": source_hashes["g_idx"],
            "in_features": k_in,
        })
        rows[-1].update({k: v[i] for k, v in both.items()})
    return rows


class Timer:
    def __init__(self, device):
        self.cuda = device.type == "cuda"

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
            self.e0, self.e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            self.e0.record()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.gpu_ms = None
        if self.cuda:
            self.e1.record()
            torch.cuda.synchronize()
            self.gpu_ms = self.e0.elapsed_time(self.e1)
        self.wall = time.perf_counter() - self.t0

    def dump(self):
        return {"wall_seconds": self.wall, "gpu_ms": self.gpu_ms}


# =========================================================================== LOGPROB COMPARISON
def compare_logprobs(plan: dict, lp_int4: dict, lp_bf16: dict) -> dict:
    ex_group = {e["id"]: e["group"] for e in plan["examples"]}
    out = []
    for r in plan["rows"]:
        a, b = lp_int4["records"][r["row"]], lp_bf16["records"][r["row"]]
        if not (a["teacher_token_id"] == b["teacher_token_id"] == r["teacher_token_id"]):
            raise AssertionError(f"row {r['row']} teacher token mismatch")
        rec = {"row": r["row"], "example_id": r["example_id"], "group": ex_group[r["example_id"]], "kind": r["kind"],
               "teacher_token": a["teacher_token"], "int4_teacher_logprob": a["teacher_logprob"],
               "bf16_teacher_logprob": b["teacher_logprob"],
               "int4_minus_bf16_teacher_logprob": a["teacher_logprob"] - b["teacher_logprob"],
               # vocabulary ranks are native-only (null when unavailable); local ranks are never relabeled as these
               "int4_rank_vocab": a["teacher_rank_vocab"], "bf16_rank_vocab": b["teacher_rank_vocab"],
               "int4_rank_source": a["rank_source"], "bf16_rank_source": b["rank_source"],
               "int4_teacher_is_top1": a["top1_is_teacher"], "bf16_teacher_is_top1": b["top1_is_teacher"],
               "int4_top1_id": a["top10"][0]["token_id"] if a["top10"] else None,
               "bf16_top1_id": b["top10"][0]["token_id"] if b["top10"] else None,
               "int4_top10": a["top10"], "bf16_top10": b["top10"],
               "top1_agree": bool(a["top10"] and b["top10"] and a["top10"][0]["token_id"] == b["top10"][0]["token_id"]),
               "wrong_token_status": (r.get("wrong_token") or {}).get("status")}
        wa, wb = a.get("wrong_token"), b.get("wrong_token")
        if wa and wa.get("status") == "aligned_comparator":
            rec["wrong_token_id"], rec["wrong_token_text"] = wa["token_id"], wa.get("token")
            rec["wrong_token_absent_int4"] = bool(wa.get("absent_from_returned_top10"))
            rec["wrong_token_absent_bf16"] = bool(wb and wb.get("absent_from_returned_top10"))
            # margins only when the comparator was actually returned in BOTH roles; otherwise it is ABSENT, no margin
            if wb and wa.get("logprob") is not None and wb.get("logprob") is not None:
                rec["int4_teacher_minus_wrong_logprob"] = a["teacher_logprob"] - wa["logprob"]
                rec["bf16_teacher_minus_wrong_logprob"] = b["teacher_logprob"] - wb["logprob"]
        out.append(rec)

    def agg(sel):
        if not sel:
            return None
        n = len(sel)
        return {"n": n, "mean_int4_minus_bf16_teacher_logprob": sum(x["int4_minus_bf16_teacher_logprob"] for x in sel) / n,
                "int4_teacher_top1": sum(x["int4_teacher_is_top1"] for x in sel),
                "bf16_teacher_top1": sum(x["bf16_teacher_is_top1"] for x in sel),
                "top1_agree": sum(x["top1_agree"] for x in sel),
                "int4_less_preferring_teacher": sum(x["int4_minus_bf16_teacher_logprob"] < 0 for x in sel)}
    groups = {g: agg([x for x in out if x["group"] == g and x["kind"] == "numeric"]) for g in ("T", "G", "S")}
    groups["marker_probe_all"] = agg([x for x in out if x["kind"] == "marker_probe"])
    return {"definition": "int4_minus_bf16 < 0 means INT4 assigns the teacher token lower logprob; teacher-forced "
                          "on the corrected prefix for T, so this need not expose the free-generation failure.",
            "rows": out, "aggregate": groups}


# =========================================================================== ANALYZE
def load_capture(path):
    from safetensors.torch import load_file
    p = Path(path)
    return (load_file(str(p / "capture.safetensors")), json.loads((p / "capture_summary.json").read_text()),
            json.loads((p / "logprobs.json").read_text()))


def load_bf16_weight(bf16_dir, layer):
    from safetensors import safe_open
    key = f"model.layers.{layer}.mlp.down_proj.weight"
    idx = json.loads((Path(bf16_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(Path(bf16_dir) / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def verify_capture_files(cap_dir, summary: dict) -> dict:
    """Recompute capture.safetensors / logprobs.json digests and compare with the capture summary (D5)."""
    p = Path(cap_dir)
    got = {"capture_sha256": sha256_file(p / "capture.safetensors"), "logprobs_sha256": sha256_file(p / "logprobs.json")}
    for k, v in got.items():
        if v != summary.get(k):
            raise AssertionError(f"{cap_dir}: {k} on disk {v} != summary {summary.get(k)}")
    return got


def host_available_bytes():
    """MemAvailable from /proc/meminfo (Linux); None if unreadable."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def preflight_resources(device, min_host_gib=MIN_HOST_GIB, min_gpu_free_gib=MIN_GPU_FREE_GIB, host_avail=None) -> dict:
    """Fail cleanly (no retries, no batch changes) if available memory is below the conservative requirement."""
    host = host_available_bytes() if host_avail is None else host_avail
    if host is None or host < min_host_gib * 2 ** 30:
        raise RuntimeError(f"insufficient/unknown host memory: available={host}, required>={min_host_gib} GiB")
    info = {"host_available_bytes": host, "min_host_gib": min_host_gib}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        if free < min_gpu_free_gib * 2 ** 30:
            raise RuntimeError(f"insufficient free GPU memory: free={free}, required>={min_gpu_free_gib} GiB "
                               "(do not run analyze in a process/device holding vLLM or its KV cache)")
        info.update(gpu_free_bytes=free, gpu_total_bytes=total, min_gpu_free_gib=min_gpu_free_gib)
    return info


def cmd_analyze(a) -> int:
    import resource
    torch.backends.cuda.matmul.allow_tf32 = False  # explicit float32 arithmetic
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    layers = [int(v) for v in a.layers.split(",")] if a.layers else LAYERS
    preflight = preflight_resources(device, a.min_host_gib, a.min_gpu_free_gib)
    plan = json.loads(Path(a.plan).read_text())
    plan_sha = sha256_file(a.plan)
    sum_q0 = json.loads((Path(a.capture_int4) / "capture_summary.json").read_text())
    sum_b0 = json.loads((Path(a.capture_bf16) / "capture_summary.json").read_text())
    cap_hashes = {"int4": verify_capture_files(a.capture_int4, sum_q0), "bf16": verify_capture_files(a.capture_bf16, sum_b0)}
    manifest_path = a.manifest
    ver = {"int4": cg.load_verification_report(a.int4_verification_report, manifest_path, "int4"),
           "bf16": cg.load_verification_report(a.bf16_verification_report, manifest_path, "bf16")}
    for role, d in (("int4", a.int4_dir), ("bf16", a.bf16_dir)):
        if Path(ver[role]["model_dir"]).resolve() != Path(d).resolve():
            raise AssertionError(f"{role} verification report is for {ver[role]['model_dir']}, not {d}")
    for role, s in (("int4", sum_q0), ("bf16", sum_b0)):
        rep = s.get("verification_report")
        if not rep or rep["report_sha256"] != ver[role]["report_sha256"]:
            raise AssertionError(f"{role} capture was not made against the supplied verification report")
    loader_evidence, evidence_sha = None, None
    if a.loader_evidence:
        loader_evidence = Path(a.loader_evidence).read_text()
        evidence_sha = sha256_file(a.loader_evidence)
    cap_q, sum_q, lp_q = load_capture(a.capture_int4)
    cap_b, sum_b, lp_b = load_capture(a.capture_bf16)
    for s in (sum_q, sum_b):
        if s["plan_sha256"] != plan_sha:
            raise AssertionError("capture was made with a different plan")
    if sum_q["role"] != "int4" or sum_b["role"] != "bf16":
        raise AssertionError("capture roles must be int4 and bf16")
    rt_dtype = sum_q.get("runtime_scale_dtype")  # recorded by `capture` from the loaded native layers
    if rt_dtype != "torch.bfloat16":
        raise AssertionError(f"runtime scale dtype {rt_dtype!r} (from capture) is not bf16: the implemented runtime-precision "
                             "variant is fp16->bf16 only. Do not proceed; report the recorded dtype.")
    scale_info = {"on_disk_scale_dtype": "torch.float16 (asserted by GPTQModule.validate)",
                  "runtime_scale_dtype_from_native_layers": rt_dtype,
                  "conversion_applied_for_runtime_variant": "fp16->bf16 round-to-nearest-even (torch .to(bfloat16))",
                  "loader_handling": "NOT verified by code; see capture_summary.runtime_scales.unverified_runtime_conventions",
                  "original_scale_bytes_unchanged": True}
    out = require_new_dir(a.out_dir)
    qcfg = cg.read_quant_config(Path(a.int4_dir) / "config.json")
    fmt_gate = cg.assert_supported_format(qcfg, loader_evidence)  # bits==4, quant_method=='gptq', known format
    offset = fmt_gate["zero_offset"]
    group_size = int(qcfg["group_size"])
    st = Path(a.int4_dir) / "model.safetensors"
    sym_checks = []

    ex_ids = [e["id"] for e in plan["examples"]]
    ex_group = [e["group"] for e in plan["examples"]]
    ex_index = torch.tensor([ex_ids.index(r["example_id"]) for r in plan["rows"]], device=device)
    is_num = torch.tensor([r["kind"] == "numeric" for r in plan["rows"]], device=device)
    n_rows = len(plan["rows"])
    masks = {"numeric_all": is_num, "numeric_T": is_num & torch.tensor([ex_group[i] == "T" for i in ex_index.tolist()], device=device),
             "numeric_G": is_num & torch.tensor([ex_group[i] == "G" for i in ex_index.tolist()], device=device),
             "numeric_S": is_num & torch.tensor([ex_group[i] == "S" for i in ex_index.tolist()], device=device),
             "marker_probe_all": ~is_num}
    for i, name in enumerate(ex_ids):
        masks[f"{name}:numeric"] = (ex_index == i) & is_num
        masks[f"{name}:marker_probe"] = (ex_index == i) & ~is_num
    n_by_ex = torch.tensor([float(((ex_index == i) & is_num).sum()) for i in range(len(ex_ids))],
                           dtype=torch.float64, device=device)

    def stats_by_mask(approx, ref):
        return {k: error_stats(approx[m], ref[m]) for k, m in masks.items() if bool(m.any())}

    layer_metrics, tensors_out, cost_layers = [], {}, []
    rank_rows = {(v, m): [] for v in cg.SCALE_VARIANTS for m in (METHOD_A, METHOD_C)}
    module_facts, summaries = [], []
    selected_tokens = int(is_num.sum())
    t_all = time.perf_counter()
    for L in layers:
        name = f"model.layers.{L}.mlp.down_proj"
        mod = cg.load_module(st, name)
        mod.validate(group_size)
        facts = cg.module_facts(mod, qcfg)
        sym_checks.append(cg.validate_marlin_sym_canonical(facts))  # symmetric zeros all 8, trivial g_idx, desc_act off
        module_facts.append(facts)
        k_in, n_out = mod.in_features, mod.out_features
        wb = load_bf16_weight(a.bf16_dir, L).to(device).to(torch.float32)
        if tuple(wb.shape) != (n_out, k_in):
            raise AssertionError(f"{name}: BF16 weight shape {tuple(wb.shape)} vs ({n_out},{k_in})")
        xq = cap_q[f"layer{L:02d}.down_input"].to(device).to(torch.float32)
        ym = cap_q[f"layer{L:02d}.down_output"].to(device).to(torch.float32)
        xb = cap_b[f"layer{L:02d}.down_input"].to(device).to(torch.float32)
        yb_nat = cap_b[f"layer{L:02d}.down_output"].to(device).to(torch.float32)
        codes_oj = cg.unpack_qweight(mod.qweight).t().contiguous().to(device)
        zeros = cg.decode_zeros(cg.unpack_qzeros_stored(mod.qzeros), offset).to(device)
        gi = mod.g_idx.to(device)
        cl = {"layer": L}
        # Addendum 001A: scalar closer-to-BF16 eligibility on the CANONICAL stored weight (gates both variants) and
        # also on the runtime-equivalent weight (reported). Original scale bytes are never modified.
        s_can, z_can = cg.expand_group_params(cg.scales_as_float32(mod.scales, cg.SCALE_RAW).to(device), zeros, gi)
        s_rt, _ = cg.expand_group_params(cg.scales_as_float32(mod.scales, cg.SCALE_BF16).to(device), zeros, gi)
        elig_can, elig_rt = eligibility(codes_oj, s_can, z_can, wb), eligibility(codes_oj, s_rt, z_can, wb)
        yq_keep = {}
        with Timer(device) as t_shared:
            yb_same = xq @ wb.t()
            yb_own = xb @ wb.t()
        cl["shared_dense_BF16"] = t_shared.dump()
        lm = {"layer": L, "module": name, "x_int4_vs_x_bf16_upstream_drift": stats_by_mask(xq, xb),
              "yb_own_dense_vs_bf16_native (BF16-kernel rounding envelope, no upstream drift)": stats_by_mask(yb_own, yb_nat),
              "yb_same_dense_vs_bf16_native (includes upstream drift)": stats_by_mask(yb_same, yb_nat),
              "variants": {}}
        for variant in cg.SCALE_VARIANTS:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with Timer(device) as t_sh:
                sc = cg.scales_as_float32(mod.scales, variant).to(device)
                s_oj, z_oj = cg.expand_group_params(sc, zeros, gi)
                wq = s_oj * (codes_oj.to(torch.float32) - z_oj)
                yq = xq @ wq.t()
                r = yb_same - yq
                elig = elig_can  # gating = canonical stored weight (addendum 001A); step d uses this variant's scale
                yq_keep[variant] = yq
                wts = objective_weights(yb_same, yq, ex_index, is_num, ex_group)
                x2_by_ex = torch.stack([(xq.double().square() * (((ex_index == i) & is_num).double()[:, None])).sum(0)
                                        for i in range(len(ex_ids))])
                den = torch.tensor([w["mean_Yq_dense_sq_raw"] for w in wts["per_example"]], dtype=torch.float64, device=device)
            cost_shared = t_sh.dump()
            vm = {"weight_rel_frobenius_error_to_bf16": float((wq - wb).norm() / wb.norm()),
                  "weight_max_abs_error_to_bf16": float((wq - wb).abs().max()),
                  "marlin_native_vs_dense_Yq": stats_by_mask(yq, ym),
                  "local_weight_error_Yq_dense_vs_Yb_same": stats_by_mask(yq, yb_same),
                  "energy_R_over_energy_Yb_same": {
                      k: float((yb_same[m] - yq[m]).double().square().mean()
                               / yb_same[m].double().square().mean().clamp_min(1e-300))
                      for k, m in masks.items() if bool(m.any())},
                  "comparison_role": ("PRIMARY native-Marlin comparison: runtime-equivalent dequantization"
                                      if variant == cg.SCALE_BF16 else
                                      "canonical stored-scale reference; its gap to the runtime variant is scale-cast "
                                      "error, NOT a packing error"),
                  "eligible_counts_canonical_gate": {"q_minus_1": int(elig_can[0][0].sum()), "q_plus_1": int(elig_can[1][0].sum())},
                  "eligible_counts_runtime_equivalent": {"q_minus_1": int(elig_rt[0][0].sum()), "q_plus_1": int(elig_rt[1][0].sum())},
                  "eligible_canonical_and_runtime_agree_fraction": float(
                      ((elig_can[0][0] == elig_rt[0][0]).float().mean() + (elig_can[1][0] == elig_rt[1][0]).float().mean()) / 2),
                  "weights_per_example": dict(zip(ex_ids, wts["per_example"]))}
            if variant == cg.SCALE_BF16:  # labeled hypothesis only: Marlin multiplies/rounds dequant in BF16
                wq_prod = (s_oj * (codes_oj.to(torch.float32) - z_oj)).to(torch.bfloat16).to(torch.float32)
                vm["HYPOTHESIS_bf16_rounded_product_dense_vs_marlin"] = stats_by_mask(xq @ wq_prod.t(), ym)
                del wq_prod
            methods_out = {}
            for method, (w_t, w_g, lam) in {METHOD_A: (wts["w_target"], wts["w_guard"], GUARD_LAMBDA),
                                            METHOD_C: (wts["w_uniform"], torch.zeros_like(wts["w_guard"]), 0.0)}.items():
                with Timer(device) as t_m:
                    mom = compute_moments(xq, r, w_t, w_g)
                    gains = gain_tensor(mom, lam, s_oj, elig)
                    best = best_per_row(gains, codes_oj)
                    del gains
                methods_out[method] = (mom, best)
                cl[f"{variant}.{method}"] = {**t_m.dump(), "flops_estimate": 2.0 * n_out * n_rows * k_in + 6.0 * n_out * k_in}
            mom_a, best_a = methods_out[METHOD_A]
            mom_c, best_c = methods_out[METHOD_C]
            for method, best in ((METHOD_A, best_a), (METHOD_C, best_c)):
                rank_rows[(variant, method)] += export_rows(
                    layer=L, module=name, variant=variant, method=method, best=best, mom_a=mom_a, mom_c=mom_c,
                    lam=GUARD_LAMBDA, s_oj=s_oj, z_oj=z_oj, wb_oj=wb, wq_oj=wq, codes_oj=codes_oj, g_idx=mod.g_idx,
                    x2_by_ex=x2_by_ex, n_by_ex=n_by_ex, den_by_ex=den, ex_ids=ex_ids, source_hashes=facts["sha256"],
                    elig_canonical=elig_can, elig_runtime=elig_rt, s_canonical_oj=s_can, s_runtime_oj=s_rt)
                v = best["valid"]
                gpos = best["best_gain"][v]
                vm.setdefault("ranking_summary", {})[method] = {
                    "rows_with_positive_gain": int(v.sum()),
                    "best_gain": float(gpos.max()) if gpos.numel() else None,
                    "sum_of_top256_gains": float(gpos.sort(descending=True).values[:256].sum()) if gpos.numel() else 0.0}
                key = f"L{L:02d}.{variant}.{method}"
                tensors_out[f"{key}.best_gain"] = best["best_gain"].cpu().contiguous()
                tensors_out[f"{key}.best_j"] = best["best_j"].to(torch.int32).cpu().contiguous()
                tensors_out[f"{key}.best_new_code"] = best["best_new_code"].to(torch.int16).cpu().contiguous()
            tensors_out[f"L{L:02d}.{variant}.R"] = r.cpu().contiguous()
            tensors_out[f"L{L:02d}.{variant}.w_target"] = wts["w_target"].cpu()
            tensors_out[f"L{L:02d}.{variant}.w_guard"] = wts["w_guard"].cpu()
            tensors_out[f"L{L:02d}.{variant}.w_uniform"] = wts["w_uniform"].cpu()
            cl[f"{variant}.shared"] = {**cost_shared, "peak_allocated_bytes": (
                torch.cuda.max_memory_allocated() if device.type == "cuda" else None)}
            lm["variants"][variant] = vm
            del s_oj, z_oj, wq, yq, r, elig, x2_by_ex, mom_a, mom_c, methods_out, best_a, best_c
        lm["scale_cast_effect_Yq_runtime_vs_canonical"] = stats_by_mask(yq_keep[cg.SCALE_BF16], yq_keep[cg.SCALE_RAW])
        lm["marlin_primary_variant"] = cg.SCALE_BF16
        yq_keep.clear()
        del s_can, s_rt, z_can, elig_can, elig_rt
        layer_metrics.append(lm)
        cost_layers.append(cl)
        print(json.dumps({"layer_done": L}), flush=True)
        del wb, xq, xb, ym, yb_nat, yb_same, yb_own, codes_oj
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for (variant, method), rows in rank_rows.items():
        write_new_jsonl(out / f"ranking_{variant}_{method}.jsonl", rows)
    from safetensors.torch import save_file
    save_file(tensors_out, str(out / "analysis_tensors.safetensors"),
              metadata={"plan_sha256": plan_sha, "note": "R=Yb_same-Yq_dense per scale variant (float32); X is in capture_int4"})
    write_new_json(out / "layer_metrics.json", layer_metrics)
    write_new_json(out / "module_facts.json", {"quantization_config": qcfg, "modules": module_facts})
    write_new_json(out / "logprob_comparison.json", compare_logprobs(plan, lp_q, lp_b))
    cost = {"layers": cost_layers, "total_wall_seconds": time.perf_counter() - t_all,
            "selected_numeric_tokens": selected_tokens, "selected_rows_incl_marker": n_rows,
            "shared_capture_forward_tokens": {"int4": sum_q["total_model_forward_tokens"],
                                              "bf16": sum_b["total_model_forward_tokens"]},
            "extra_model_forward_tokens_per_method": {METHOD_A: 0, METHOD_C: 0},
            "tensor_counts": {"analysis_tensors": len(tensors_out), "capture_int4": len(cap_q), "capture_bf16": len(cap_b)},
            "flop_estimate_note": "per layer/variant/method: 2*O*N*J (cross-moment, float64) + O*J-scale elementwise; "
                                  "shared: 3 dense matmuls 2*N*J*O (Yb_same, Yb_own, Yq) per variant. Estimates, not measured."}
    write_new_json(out / "cost.json", cost)
    write_new_json(out / "analysis_summary.json", {
        "inputs": {"plan_sha256": plan_sha, "capture_int4_sha256": sum_q["capture_sha256"],
                   "capture_bf16_sha256": sum_b["capture_sha256"], "int4_model_safetensors": str(st)},
        "layers": layers, "scale_variants": list(cg.SCALE_VARIANTS), "methods": [METHOD_A, METHOD_C],
        "guard_lambda": GUARD_LAMBDA, "topk_export": TOPK_EXPORT,
        "scale_dtype_report": scale_info, "scientific_caveats": SCIENTIFIC_CAVEATS, "addendum": "001A",
        "format_gate": fmt_gate, "symmetric_canonical_checks": sym_checks,
        "loader_evidence": {"file_sha256": evidence_sha, "text_head": (loader_evidence or "")[:4000]},
        "verification_reports": ver, "capture_file_hashes_recomputed": cap_hashes,
        "bf16_checkpoint_identity": {"revision": ver["bf16"]["manifest_revision"], "report_sha256": ver["bf16"]["report_sha256"]},
        "int4_checkpoint_identity": {"revision": ver["int4"]["manifest_revision"], "report_sha256": ver["int4"]["report_sha256"]},
        "preflight": preflight,
        "peak_memory": {"host_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                        "gpu_max_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                        "gpu_max_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None},
        "eligibility_gate": "canonical stored weight (also reported for runtime-equivalent weight); per-variant gain "
                            "step d = +/- that variant's own scale; runtime variant = native-output prediction",
        "analysis_arithmetic_for_eventual_ranking": "NOT frozen; Astra decides after these diagnostics",
        "labels": {"dense_multiplication": "ANALYSIS ONLY, not native inference",
                   "marker_probe": "reported; excluded from the objective",
                   "no_winner_selected": True}, "env": env_info(), "script_sha256": sha256_file(__file__)})
    return 0


# =========================================================================== CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--evaluate-src-dir", required=True, help="directory holding the preserved evaluate.py")
    p.add_argument("--manifest", required=True)
    p.add_argument("--dev-int4", required=True, help="original dev/int4.jsonl")
    p.add_argument("--dev-bf16", required=True, help="original dev/bf16.jsonl")
    p.add_argument("--bf16-dir", required=True, help="BF16 dir (canonical tokenizer)")
    p.add_argument("--out", required=True, help="new plan JSON path")
    p.add_argument("--run-id", required=True)
    p.set_defaults(fn=cmd_plan)
    c = sub.add_parser("capture")
    c.add_argument("--evaluate-src-dir", required=True)
    c.add_argument("--manifest", required=True)
    c.add_argument("--plan", required=True)
    c.add_argument("--role", choices=["bf16", "int4"], required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--model-dir", help="override model path (e.g. serialized candidate); default from manifest")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--layers", help="comma list; default 24..35")
    c.add_argument("--memory", type=float, default=0.65, help="gpu_memory_utilization (activations.py used 0.65)")
    c.add_argument("--verification-report", help="report from `canonical_gptq.py verify-manifest --out` (required "
                                                  "unless --model-dir is given)")
    c.add_argument("--allow-missing-native-rank", action="store_true",
                   help="store null vocab rank + local rank_within_returned_set instead of failing")
    c.set_defaults(fn=cmd_capture)
    z = sub.add_parser("analyze")
    z.add_argument("--plan", required=True)
    z.add_argument("--capture-int4", required=True)
    z.add_argument("--capture-bf16", required=True)
    z.add_argument("--int4-dir", required=True)
    z.add_argument("--bf16-dir", required=True)
    z.add_argument("--out-dir", required=True)
    z.add_argument("--manifest", required=True)
    z.add_argument("--int4-verification-report", required=True, help="from `canonical_gptq.py verify-manifest --out`")
    z.add_argument("--bf16-verification-report", required=True)
    z.add_argument("--loader-evidence", help="text file of recorded loader/config evidence (REQUIRED if config.json "
                                             "lacks checkpoint_format)")
    z.add_argument("--min-host-gib", type=float, default=MIN_HOST_GIB)
    z.add_argument("--min-gpu-free-gib", type=float, default=MIN_GPU_FREE_GIB)
    z.add_argument("--layers")
    z.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    z.set_defaults(fn=cmd_analyze)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
