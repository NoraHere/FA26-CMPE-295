"""semantic-math-001, Section A ONLY (Astra protocol.txt): one frozen pure semantic numeric extractor with two uses.
Companion to judge_fresh_001 (and, through it, judge_baseline_001 / judge_followup_001 / judge_edit_001 / judge_audit_001), all reused read-only.
No LLM judge, no expression evaluation, no gold-conditioned extraction, no arbitrary last-number scraping, no weights/hooks/autograd.

  diagnostic   POST-HOC EXPLORATORY: apply the extractor to the 200 saved judge-fresh-001 MATH outputs (zero generation); new artifact dir only
  prepare      200 NEW question groups (excluding every earlier question/ID incl. the 400 fresh-panel groups), frozen manifest + exact prompts
  run-original / run-candidate   separate processes, 200 primary + 8 repeats each (batch 1 greedy, cap 1024), strict-legacy AND semantic scores
  summarize    fail-closed validation, paired QUESTION bootstrap, frozen new screen; reported separately from the old strict gate (preserved FAIL)

Sections B/C/D are not implemented. The old judge-fresh-001 strict MATH gate (FAILED) is never overwritten or re-scored here.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_audit_001 as ja  # noqa: E402
import judge_baseline_001 as jb  # noqa: E402
import judge_edit_001 as je  # noqa: E402
import judge_followup_001 as jf  # noqa: E402
import judge_fresh_001 as fr  # noqa: E402

RUN_ID = "semantic-math-001"
EXTRACTOR_ID = "semantic-extractor-A-v1"
RANK_PREFIX = "semantic-math-001|"
N_SEM, N_OLD_MATH = 200, 100
MATH_FILES = {"original_math.jsonl": ("original", "primary"), "original_math_repeat.jsonl": ("original", "repeat"),
              "candidate_math.jsonl": ("candidate2", "primary"), "candidate_math_repeat.jsonl": ("candidate2", "repeat")}
ORIGINAL_FILES = ("original_math.jsonl", "original_math_repeat.jsonl", "original_meta.json")
CANDIDATE_FILES = ("candidate_math.jsonl", "candidate_math_repeat.jsonl", "candidate_meta.json", "reload_check_candidate.json")
SEM_FIELDS = {"sem_route", "sem_status", "sem_reason", "sem_span", "sem_value", "sem_correct"}
CAVEATS = [
    "The extractor is frozen (Section A) before any new output exists; it is never retuned, and no manual override enters the primary numbers.",
    "Semantic accuracy compares exact final scalars (no_answer and unparseable count as errors), not reasoning validity; no unit/percent conversion.",
    "Passing covers this GSM8K prompt and final-answer endpoint only; the -5 pp margin is a prospective pilot tolerance, not a claim that a 5-point loss is harmless.",
    "The diagnostic on the 200 saved judge-fresh-001 outputs is POST-HOC EXPLORATORY (ten strict transitions were inspected before the rule was designed): "
    "it cannot pass the old gate, establish fresh preservation, or select another extractor. The old strict MATH gate result is preserved unchanged.",
    "A new-run result is a matched measurement of the recorded runtime/hardware, not a bit-identical continuation of the older local run."]
_OPENERS = ("\\(", "\\[", "$$", "$")
_DASHES = "-–—−"
_OPERATORS = set("+*/×÷^=<>≈±")
_DISJ_RANGE_WORDS = {"or", "and", "to", "through", "between", "versus", "vs"}
_PREFIX = re.compile(r"([+\-−])?\s*(?:\\\$|[$€£¥])?\s*([+\-−])?\s*")
_ARITH_WORDS = {"plus", "minus", "times", "multiplied", "divided", "squared", "cubed"}      # written arithmetic ('12 squared'); NOT units like 'square meters'
_INT = r"[+\-−]?[0-9]+"
_NUM = re.compile(r"\\frac\s*\{\s*(" + _INT + r")\s*\}\s*\{\s*(" + _INT + r")\s*\}|(" + _INT + r")/(" + _INT + r")|([0-9][0-9,]*(?:\.[0-9]+)?|\.[0-9]+)")
_GROUPED = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+")


# =========================================================================== SECTION A: the frozen extractor (pure)
def _match_brace(s: str, i: int):
    """Index of the '}' matching the '{' at s[i] (escaped \\{ \\} are not structural), or None if unclosed."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\" and j + 1 < len(s) and s[j + 1] in "{}":
            j += 2
            continue
        depth += s[j] == "{"
        depth -= s[j] == "}"
        if depth == 0:
            return j
        j += 1
    return None


def _scalar(s: str):
    """Numeric scalar at the START of s (optional sign / currency). (Fraction, rest) or (None, reason)."""
    m = _PREFIX.match(s)
    if m.group(1) and m.group(2):
        return None, "double_sign"
    neg = (m.group(1) or m.group(2) or "") in ("-", "−")
    body = s[m.end():]
    n = _NUM.match(body)
    if not n:
        return None, "no_numeric_scalar"
    rest = body[n.end():]
    if n.group(1) is not None:                                  # \frac{a}{b}: signed integers
        num, den = int(n.group(1).replace("−", "-")), int(n.group(2).replace("−", "-"))
    elif n.group(3) is not None:                                # a/b: signed integers ('1/-2' = -1/2)
        num, den = int(n.group(3).replace("−", "-")), int(n.group(4).replace("−", "-"))
    else:
        core = n.group(5).rstrip(",")                           # a trailing comma is sentence punctuation, not grouping
        if not _GROUPED.fullmatch(core):
            return None, "bad_thousands_grouping"
        rest = n.group(5)[len(core):] + rest
        core = "0" + core if core.startswith(".") else core     # '.5' = 1/2
        num, den = Fraction(core.replace(",", "")), 1
    if den == 0:
        return None, "zero_denominator"
    v = Fraction(num, den)
    return (-v if neg else v), rest


def _trailing(rest: str):
    """None if the remainder is only ordinary punctuation / unit words / closing wrappers, else the rejection reason."""
    t = re.sub(r"\\(?:text|mathrm|mbox|textbf)\s*\{([^{}]*)\}", r" \1 ", rest)
    t = re.sub(r"\\[,;:! ]|\\[%$()\[\]]", " ", t)
    if "\\" in t:
        return "unsupported_latex"
    if any(c in _OPERATORS for c in t):
        return "arithmetic_expression"
    for i, c in enumerate(t):
        if c in _DASHES and not ((t[i - 1].isalpha() if i else False) and (t[i + 1].isalpha() if i + 1 < len(t) else False)):
            return "arithmetic_expression"
    words = re.findall(r"[^\W\d_]+", t.lower())
    if any(w in _ARITH_WORDS for w in words):
        return "written_arithmetic"
    if any(w in _DISJ_RANGE_WORDS for w in words):
        return "disjunction_or_range"
    if any(ch.isdigit() for ch in t):
        return "second_numeric_value"
    return None


def _parse_segment(seg: str, allow_box: bool):
    """(Fraction, 'ok') or (None, reason) for the answer at the start of seg (text after '####', or the interior of a box)."""
    s, opened = seg.lstrip(), []
    while True:
        op = next((o for o in _OPENERS if s.startswith(o)), None)
        if op is None:
            break
        opened.append(op)
        s = s[len(op):].lstrip()
    if allow_box and s.startswith("\\boxed"):
        m = re.match(r"\\boxed\s*\{", s)
        if not m:
            return None, "malformed_box"
        k = _match_brace(s, m.end() - 1)
        if k is None:
            return None, "unclosed_box"
        v, rest = _scalar(s[m.end():k])
        if v is None:
            return None, rest
        tail, bad = s[k + 1:], _trailing(rest) or _trailing(s[k + 1:])
    else:
        v, rest = _scalar(s)
        if v is None:
            return None, rest
        tail, bad = rest, _trailing(rest)
    if bad:
        return None, bad
    if any(op == o and cl not in tail for o, cl in (("\\(", "\\)"), ("\\[", "\\]")) for op in opened):
        return None, "unclosed_wrapper"
    return v, "ok"


def extract_answer(text: str) -> dict:
    """Frozen Section-A rule. Input is the response text ONLY (no gold). Returns {route '####'|'boxed'|'none', status ok|unparseable|no_answer,
    reason, span (matched text), value (exact 'n' or 'n/d' string)}.
      1. LAST literal '####' anywhere (inline included): parse the scalar on the line that follows (after whitespace, optional wrappers/currency,
         optionally one \\boxed{scalar}). An invalid last '####' answer is unparseable: no backward search, no fallback to a box.
      2. Only if no '####' occurs: LAST \\boxed{...} (balanced braces); its content must be one scalar; malformed/unclosed last box = unparseable.
      3. Otherwise no_answer. Scalars: signed integers, correctly grouped thousands commas, finite decimals (incl. '.5'), a/b and \\frac{a}{b} with signed
         integer numerator/denominator; exact Fractions, nonzero denominator. Trailing punctuation / unit words are allowed; a second number, arithmetic
         operator or written-arithmetic word (plus, minus, times, multiplied, divided, squared, cubed), range or disjunction is not."""
    def out(route, status, reason, span=None, v=None):
        return {"route": route, "status": status, "reason": reason, "span": span, "value": None if v is None else str(v)}
    if not isinstance(text, str):
        return out("none", "no_answer", "not_text")
    i = text.rfind("####")
    if i >= 0:
        after = text[i + 4:]
        seg = after.lstrip()
        line = seg.split("\n", 1)[0].rstrip("\r")
        span = "####" + after[:len(after) - len(seg)] + line
        v, why = _parse_segment(line, True)
        return out("####", "ok", "ok", span, v) if v is not None else out("####", "unparseable", why, span)
    j = text.rfind("\\boxed")
    if j < 0:
        return out("none", "no_answer", "no_marker_no_box")
    m = re.match(r"\\boxed\s*\{", text[j:])
    if not m:
        return out("boxed", "unparseable", "malformed_box", text[j:j + 40])
    k = _match_brace(text, j + m.end() - 1)
    if k is None:
        return out("boxed", "unparseable", "unclosed_box", text[j:j + 200])
    v, why = _parse_segment(text[j + m.end():k], False)
    return out("boxed", "ok", "ok", text[j:k + 1], v) if v is not None else out("boxed", "unparseable", why, text[j:k + 1])


def sem_fields(text: str, gold: Fraction) -> dict:
    e = extract_answer(text)
    return {"sem_route": e["route"], "sem_status": e["status"], "sem_reason": e["reason"], "sem_span": e["span"], "sem_value": e["value"],
            "sem_correct": bool(e["status"] == "ok" and Fraction(e["value"]) == gold)}


# =========================================================================== reports (pure)
def model_report(by: dict, qids: list) -> dict:
    n = len(qids)
    st = Counter(by[q]["sem_status"] for q in qids)
    return {"n": n, "extraction_coverage": jb.frac(st["ok"], n), "status_counts": dict(st),
            "route_counts": dict(Counter(by[q]["sem_route"] for q in qids)),
            "failure_reasons": dict(Counter(by[q]["sem_reason"] for q in qids if by[q]["sem_status"] != "ok")),
            "no_answer_rate": ja.wilson(st["no_answer"], n), "unparseable_rate": ja.wilson(st["unparseable"], n),
            "any_failure_rate": ja.wilson(n - st["ok"], n),
            "semantic_correct": jb.frac(sum(by[q]["sem_correct"] for q in qids), n), "strict_correct": jb.frac(sum(by[q]["correct"] for q in qids), n),
            "strict_format_ok": jb.frac(sum(by[q]["parse_status"] == "ok" for q in qids), n),
            "truncated": sum(by[q]["truncated"] for q in qids), "eos_terminated": sum(by[q]["eos_terminated"] for q in qids)}


def compare(orig: dict, cand: dict, qids: list) -> dict:
    """Both scores side by side for two models (dicts problem_id -> record): reports, paired semantic bootstrap, strict and semantic transitions."""
    flags = lambda by: {"truncated": sum(by[q]["truncated"] for q in qids), "eos_terminated": sum(by[q]["eos_terminated"] for q in qids)}  # noqa: E731
    sem = fr.math_report({q: orig[q]["sem_correct"] for q in qids}, {q: cand[q]["sem_correct"] for q in qids}, qids, orig_flags=flags(orig), cand_flags=flags(cand))
    strict = fr.math_report({q: orig[q]["correct"] for q in qids}, {q: cand[q]["correct"] for q in qids}, qids)
    return {"models": {"original": model_report(orig, qids), "candidate2": model_report(cand, qids)}, "paired_semantic": sem,
            "paired_strict": {k: strict[k] for k in ("original_correct", "candidate_correct", "original_correct_candidate_wrong", "candidate_correct_original_wrong", "bootstrap")},
            "strict_vs_semantic": {name: {"semantic_right_strict_wrong": [q for q in qids if by[q]["sem_correct"] and not by[q]["correct"]],
                                          "strict_right_semantic_wrong": [q for q in qids if by[q]["correct"] and not by[q]["sem_correct"]]}
                                   for name, by in (("original", orig), ("candidate2", cand))}}


def semantic_screen(ok_orig: int, ok_cand: int, net: int, ci_lower: float, n: int, integrity_ok: bool) -> dict:
    """The frozen NEW screen (exact integer/Fraction arithmetic except the bootstrap bound). net = candidate_correct - original_correct."""
    cov = lambda k: {"extracted": k, "n": n, "pass": Fraction(k, n) >= Fraction(95, 100)}  # noqa: E731
    crit = {"coverage_original_at_least_95pct": cov(ok_orig), "coverage_candidate_at_least_95pct": cov(ok_cand),
            "net_change_at_least_minus_2pp": {"net_questions": net, "of": n, "pass": Fraction(net, n) >= Fraction(-2, 100)},
            "ci_lower_strictly_above_minus_5pp": {"value": ci_lower, "pass": bool(ci_lower > -0.05 + fr.EPS)},
            "integrity": {"pass": bool(integrity_ok)}}
    adequate = crit["coverage_original_at_least_95pct"]["pass"] and crit["coverage_candidate_at_least_95pct"]["pass"]
    if not integrity_ok:
        status = "INCOMPLETE_INTEGRITY_FAILURE"
    elif not adequate:
        status = "MEASUREMENT_INCONCLUSIVE_INSUFFICIENT_COVERAGE"
    elif crit["net_change_at_least_minus_2pp"]["pass"] and crit["ci_lower_strictly_above_minus_5pp"]["pass"]:
        status = "PRESERVATION_SCREEN_PASSED"
    else:
        status = "PRESERVATION_NOT_ESTABLISHED"
    return {"criteria": crit, "adequate_measurement": bool(adequate and integrity_ok), "status": status}


# =========================================================================== selection / prepare
@contextlib.contextmanager
def _rank_prefix(prefix: str):
    old, fr.RANK_PREFIX = fr.RANK_PREFIX, prefix
    try:
        yield
    finally:
        fr.RANK_PREFIX = old


def select_semantic(train: list, excl_hashes, excl_shingles, excl_idx, old_panel: list, n: int = N_SEM) -> dict:
    """Fresh-pipeline selection with the new rank salt, additionally excluding every old fresh-panel ID / exact question / shingle set."""
    hashes = list(excl_hashes) + [fr.question_hash(r["question"]) for r in old_panel]
    shingles = [list(s) for s in excl_shingles] + [sorted(fr.shingle_set(r["question"])) for r in old_panel]
    idx = list(excl_idx) + [r["source_index"] for r in old_panel]
    with _rank_prefix(RANK_PREFIX):
        sel = fr.select_panel(train, hashes, shingles, idx, 0, n)
    got = sel["accepted"]
    if ({r["id"] for r in got} & {r["problem_id"] for r in old_panel} or {r["source_index"] for r in got} & set(idx)
            or {fr.question_hash(r["question"]) for r in got} & set(hashes)):
        raise AssertionError("selected panel overlaps the exclusions")
    return sel


def verify_models(a, tokenizer=None) -> dict:
    bm, entry = jb.load_manifest_entry(a.base_manifest)
    model_hashes = jb.verify_model_dir(a.model, entry)
    mrec = json.loads(Path(a.materialization).read_text(encoding="utf-8"))
    je.set_candidate(je.C2)
    if mrec.get("run_id") != je.C2 or mrec["edited_param_sha256"] != je.FROZEN["expected_patched_parameter_raw_sha256"] or mrec["spec"].get("candidate") != je.C2:
        raise AssertionError("materialization record is not the frozen candidate2")
    cand_hashes = je.verify_dir_against_record(a.edited_dir, mrec["output_file_sha256"])
    for n, h in cand_hashes.items():
        if n != mrec["modified_shard"] and h != model_hashes[n]:
            raise AssertionError(f"{n}: config/tokenizer must equal the original's")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True)
    eos_id, eos_ids = int(tokenizer.eos_token_id), ja.eos_ids_of(a.model)
    if eos_id not in eos_ids:
        raise AssertionError("tokenizer eos id is not among the checkpoint EOS ids")
    return {"bm": bm, "entry": entry, "model_hashes": model_hashes, "mrec": mrec, "cand_hashes": cand_hashes, "tokenizer": tokenizer,
            "eos_id": eos_id, "eos_ids": eos_ids, "max_len": int(bm["protocol"]["max_model_len"])}


def code_hashes() -> dict:
    return {"script_sha256": jb.sha256_file(__file__), "module_sha256": {m.__name__: jb.sha256_file(Path(m.__file__)) for m in (jb, jf, je, ja, fr)}}


def do_prepare(a, tokenizer=None) -> int:
    out = Path(a.output_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; prepare writes a NEW directory only")
    manifest = json.loads(Path(a.source_manifest).read_text(encoding="utf-8"))
    provenance = json.loads(Path(a.provenance).read_text(encoding="utf-8"))
    train = jb.read_jsonl(a.train_source)
    excl_hashes = json.loads(Path(a.excluded_hashes).read_text(encoding="utf-8"))
    excl_shingles = json.loads(Path(a.excluded_shingles).read_text(encoding="utf-8"))
    excl_idx = json.loads(Path(a.excluded_indices).read_text(encoding="utf-8"))
    shas = {"train_source": jb.sha256_file(a.train_source), "excluded_hashes": jb.sha256_file(a.excluded_hashes),
            "excluded_shingles": jb.sha256_file(a.excluded_shingles), "excluded_indices": jb.sha256_file(a.excluded_indices)}
    inputs = fr.verify_inputs(manifest, provenance, train, excl_hashes, excl_shingles, excl_idx, shas)
    old = Path(a.old_run_dir)
    old_plan = json.loads((old / "prepared.json").read_text(encoding="utf-8"))
    old_panel = jb.read_jsonl(old / "panel.jsonl")
    if old_plan.get("run_id") != fr.RUN_ID or jb.sha256_file(old / "panel.jsonl") != old_plan["panel_sha256"]:
        raise AssertionError("old judge-fresh-001 panel does not match its frozen plan")
    fr.validate_panel(old_panel)
    old_sum = json.loads((old / "summary.json").read_text(encoding="utf-8"))
    sel = select_semantic(train, excl_hashes, excl_shingles, excl_idx, old_panel)
    panel = fr.make_panel(sel["accepted"], 0)
    fr.validate_panel(panel, 0, N_SEM)
    m = verify_models(a, tokenizer)
    _, math = fr.build_items(m["tokenizer"], panel, m["max_len"])
    if len(panel) != N_SEM or len(math) != N_SEM:
        raise AssertionError("unexpected panel size")
    panel_text = "".join(json.dumps(r) + "\n" for r in panel)
    by_id = {r["id"]: r for r in sel["accepted"]}
    sample = [{"rank": r["rank"], "problem_id": r["problem_id"], "source_index": r["source_index"], "gold": r["gold"],
               "terminal_answer_tail_for_parser_check": by_id[r["problem_id"]]["answer"].split("####")[-1].strip()} for r in panel[:20]]
    plan = {"run_id": RUN_ID, "created_unix": time.time(), "extractor_id": EXTRACTOR_ID, **code_hashes(),
            "protocol_sha256": jb.sha256_file(a.protocol), "source_manifest_sha256": jb.sha256_file(a.source_manifest),
            "provenance_sha256": jb.sha256_file(a.provenance), "source": {"input_sha256": shas, "verified_counts": inputs, "manifest": manifest},
            "old_panel": {"run_dir": str(old), "panel_sha256": old_plan["panel_sha256"], "prepared_sha256": jb.sha256_file(old / "prepared.json"),
                          "n_groups": len(old_panel), "ids_sha256": jb.sha256_text(json.dumps([r["problem_id"] for r in old_panel]))},
            "old_strict_reference": {"summary_sha256": jb.sha256_file(old / "summary.json"), "math_gate_passed": old_sum["math_gate"]["passed"],
                                     "original_correct": old_sum["math"]["original_correct"], "candidate_correct": old_sum["math"]["candidate_correct"],
                                     "note": "judge-fresh-001 strict MATH gate result, preserved unchanged and never re-scored"},
            "selection": {"rank_rule": "SHA256('semantic-math-001|train|' + source_row_id), ties by row id; greedy exact+Jaccard dedupe; first 200",
                          "n_rows": sel["n_rows"], "n_eligible": sel["n_eligible"], "reason_counts": sel["counts"],
                          "ids_sha256": jb.sha256_text(json.dumps([r["problem_id"] for r in panel]))},
            "panel_sha256": jb.sha256_text(panel_text),
            "prompts": {"system": fr.MATH_SYSTEM, "user_suffix": fr.MATH_SUFFIX, "note": "identical to judge-fresh-001 MATH; no strengthened formatting"},
            "original_model": {"revision": m["entry"].get("revision"), "file_sha256": m["model_hashes"], "dir": str(a.model),
                               "manifest_sha256": jb.sha256_file(a.base_manifest)},
            "candidate2": {"edited_dir": str(a.edited_dir), "edited_param_sha256": m["mrec"]["edited_param_sha256"], "output_file_sha256": m["cand_hashes"],
                           "materialization_sha256": jb.sha256_file(a.materialization), "factors_file_sha256": je.FROZEN["factors_file_sha256"]},
            "eos": {"tokenizer_eos_token_id": m["eos_id"], "checkpoint_eos_ids": m["eos_ids"]},
            "settings": {"backend": "transformers", "attn_implementation": "sdpa", "dtype": "bfloat16", "batch_size": 1, "seed": jb.SEED, "greedy": True,
                         "math_max_new_tokens": fr.MATH_MAX_NEW, "max_model_len": m["max_len"], "math_repeat": fr.MATH_REPEAT},
            "expected_runtime": {"transformers": a.expect_transformers, "torch_prefix": a.expect_torch_prefix,
                                 "note": "original and candidate2 must share the ACTUAL runtime/hardware; not bit-identical to the older local run"},
            "expected": {"primary_per_model": N_SEM, "repeat_per_model": fr.MATH_REPEAT, "primary_total": 2 * N_SEM, "repeat_total": 2 * fr.MATH_REPEAT},
            "math_items": fr.frozen(math)}
    out.mkdir(parents=True)
    (out / "panel.jsonl").write_text(panel_text, encoding="utf-8")
    jb.write_new_json(out / "sample_for_verification.json", sample)
    jb.write_new_json(out / "prepared.json", plan)
    print(json.dumps({"prepared": str(out / "prepared.json"), "n_eligible": sel["n_eligible"], "reason_counts": sel["counts"],
                      "panel_sha256": plan["panel_sha256"], "expected": plan["expected"]}), flush=True)
    return 0


# =========================================================================== runs (separate processes)
def runtime_fingerprint(rt: dict) -> dict:
    return {k: rt.get(k) for k in ("versions", "torch_cuda", "gpu", "sdpa_backend_flags", "tf32", "cudnn_version", "nvidia_smi")}


def check_runtime(rt: dict, expected: dict) -> None:
    if rt["versions"].get("transformers") != expected["transformers"]:
        raise AssertionError(f"transformers {rt['versions'].get('transformers')} != frozen {expected['transformers']}")
    if expected.get("torch_prefix") and not str(rt["versions"].get("torch")).startswith(expected["torch_prefix"]):
        raise AssertionError(f"torch {rt['versions'].get('torch')} does not start with frozen {expected['torch_prefix']}")


def load_plan(a, model_dir):
    out = Path(a.output_dir)
    plan_path = out / "prepared.json"
    plan, plan_sha = json.loads(plan_path.read_text(encoding="utf-8")), jb.sha256_file(plan_path)
    if plan.get("run_id") != RUN_ID:
        raise AssertionError("not a semantic-math-001 preparation")
    now = code_hashes()
    if now["script_sha256"] != plan["script_sha256"] or now["module_sha256"] != plan["module_sha256"]:
        raise AssertionError("code differs from the frozen prepare-time source")
    if jb.sha256_file(out / "panel.jsonl") != plan["panel_sha256"] or jb.sha256_file(a.base_manifest) != plan["original_model"]["manifest_sha256"]:
        raise AssertionError("panel / model manifest differ from the frozen plan")
    panel = jb.read_jsonl(out / "panel.jsonl")
    fr.validate_panel(panel, 0, N_SEM)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    _, math = fr.build_items(tokenizer, panel, plan["settings"]["max_model_len"])
    if fr.frozen(math) != plan["math_items"]:
        raise AssertionError("re-rendered prompts / token ids differ from the frozen plan")
    return plan, plan_sha, math, tokenizer, {r["problem_id"]: fr.parse_numeric(r["gold"])[0] for r in panel}


def _run_math(hf, plan, plan_sha, math, gold, meta, outs, model, extra, prefix):
    import torch
    _, mgen = fr.make_generators(hf, plan, plan_sha, model, extra, gold)

    def gen(it, phase):
        rec = mgen(it, phase)
        rec["run_id"] = RUN_ID
        rec.update(sem_fields(rec["response_text"], gold[it["problem_id"]]))
        return rec
    with je.phase(meta, "math", torch):
        meta["repeat_mismatches"]["MATH"] = fr.run_arm(math, gen, outs[f"{prefix}_math.jsonl"], outs[f"{prefix}_math_repeat.jsonl"], fr.MATH_REPEAT)


def _finish(meta, outs, out, name):
    for o in outs.values():
        o.close()
    meta["finished_unix"] = time.time()
    jb.write_new_json(out / name, meta)
    print(json.dumps({"model": meta["model"], "completed": meta["completed"], "repeat_mismatches": meta["repeat_mismatches"]}), flush=True)


def do_run_original(a) -> int:
    out = Path(a.output_dir)
    ja.check_new(out, ORIGINAL_FILES)
    plan, plan_sha, math, tokenizer, gold = load_plan(a, a.model)
    _, entry = jb.load_manifest_entry(a.base_manifest)
    pre = jb.verify_model_dir(a.model, entry)
    if pre != plan["original_model"]["file_sha256"]:
        raise AssertionError("original model differs from the frozen plan")
    meta = {"run_id": RUN_ID, "model": "original", "completed": False, "plan_sha256": plan_sha, "pid": os.getpid(), "script_sha256": jb.sha256_file(__file__),
            "started_unix": time.time(), "phases": {}, "repeat_mismatches": {}}
    outs = {n: fr.Stream(out / n, 10) for n in ORIGINAL_FILES if n.endswith(".jsonl")}
    try:
        fr._runtime(meta, a)
        check_runtime(meta["runtime"], plan["expected_runtime"])
        hf = jb.hf_load(a.model, tokenizer, {"max_model_len": plan["settings"]["max_model_len"]})
        meta["transformers_backend"] = hf["info"]
        if hf["eos_ids"] != plan["eos"]["checkpoint_eos_ids"]:
            raise AssertionError("effective EOS ids differ from the plan")
        je.check_loaded_path(str(hf["model"].config._name_or_path), a.model)
        je.assert_no_hooks(hf["model"])
        meta["hooks_absent"] = True
        meta["loaded_param_sha256"] = je.tensor_sha(hf["model"].get_parameter(je.PARAM).detach().cpu())
        if meta["loaded_param_sha256"] != je.CANDIDATES[je.C2]["source_parameter_raw_sha256"]:
            raise AssertionError("loaded original tensor hash differs from the frozen source hash")
        _run_math(hf, plan, plan_sha, math, gold, meta, outs, "original", {}, "original")
        post = jb.verify_model_dir(a.model, entry)
        meta["hashes_unchanged"] = bool(post == pre and jb.sha256_file(out / "prepared.json") == plan_sha and jb.sha256_file(out / "panel.jsonl") == plan["panel_sha256"])
        meta["completed"] = True
    except BaseException as e:
        meta["error"] = repr(e)
        raise
    finally:
        _finish(meta, outs, out, "original_meta.json")
    return 0


def do_run_candidate(a) -> int:
    out, edited = Path(a.output_dir), Path(a.edited_dir)
    ja.check_new(out, CANDIDATE_FILES)
    je.set_candidate(je.C2)
    plan, plan_sha, math, tokenizer, gold = load_plan(a, edited)
    mrec = json.loads(Path(a.materialization).read_text(encoding="utf-8"))
    if (jb.sha256_file(a.materialization) != plan["candidate2"]["materialization_sha256"] or mrec.get("run_id") != je.C2
            or mrec["edited_param_sha256"] != plan["candidate2"]["edited_param_sha256"]
            or mrec["edited_param_sha256"] != je.FROZEN["expected_patched_parameter_raw_sha256"]):
        raise AssertionError("candidate2 materialization record differs from the frozen plan")
    _, entry = jb.load_manifest_entry(a.base_manifest)
    pre_src = jb.verify_model_dir(a.source_dir, entry)
    pre_edit = je.verify_dir_against_record(edited, mrec["output_file_sha256"])
    if pre_edit != plan["candidate2"]["output_file_sha256"] or pre_src != plan["original_model"]["file_sha256"]:
        raise AssertionError("source / candidate2 files differ from the frozen plan")
    for n, h in pre_edit.items():
        if n != mrec["modified_shard"] and h != pre_src[n]:
            raise AssertionError(f"{n}: config/tokenizer must equal the original's")
    meta = {"run_id": RUN_ID, "model": "candidate2", "completed": False, "plan_sha256": plan_sha, "pid": os.getpid(),
            "edited_param_sha256": mrec["edited_param_sha256"], "script_sha256": jb.sha256_file(__file__), "started_unix": time.time(), "phases": {},
            "repeat_mismatches": {}}
    outs = {n: fr.Stream(out / n, 10) for n in CANDIDATE_FILES if n.endswith(".jsonl")}
    try:
        fr._runtime(meta, a)
        check_runtime(meta["runtime"], plan["expected_runtime"])
        hf = jb.hf_load(edited, tokenizer, {"max_model_len": plan["settings"]["max_model_len"]})
        meta["transformers_backend"] = hf["info"]
        rc = je.reload_check(hf, edited, mrec)
        meta["loaded_param_sha256"] = rc["loaded_param_sha256"]
        jb.write_new_json(out / "reload_check_candidate.json", {"run_id": RUN_ID, "reload_check": rc})
        je.assert_no_hooks(hf["model"])
        meta["hooks_absent"] = True
        if hf["eos_ids"] != plan["eos"]["checkpoint_eos_ids"]:
            raise AssertionError("effective EOS ids differ from the plan")
        _run_math(hf, plan, plan_sha, math, gold, meta, outs, "candidate2", {"edited_param_sha256": mrec["edited_param_sha256"]}, "candidate")
        post_src, post_edit = jb.verify_model_dir(a.source_dir, entry), je.verify_dir_against_record(edited, mrec["output_file_sha256"])
        meta["hashes_unchanged"] = bool(post_src == pre_src and post_edit == pre_edit and jb.sha256_file(out / "prepared.json") == plan_sha
                                        and jb.sha256_file(out / "panel.jsonl") == plan["panel_sha256"])
        meta["completed"] = True
    except BaseException as e:
        meta["error"] = repr(e)
        raise
    finally:
        _finish(meta, outs, out, "candidate_meta.json")
    return 0


# =========================================================================== validation (fail closed) / summarize
def validate_outputs(plan: dict, plan_sha: str, metas: dict, files: dict, gold: dict, edited_sha: str) -> dict:
    """Raises (run INCOMPLETE) on any count/key/schema/hash/meta/runtime/score failure; repeat token mismatches are returned and block a pass."""
    errs = []
    for key, model in (("original", "original"), ("candidate", "candidate2")):
        m = metas[key]
        if (m.get("run_id"), m.get("model"), m.get("plan_sha256")) != (RUN_ID, model, plan_sha) or m.get("completed") is not True \
                or m.get("hashes_unchanged") is not True or m.get("hooks_absent") is not True or m.get("error") or not m.get("phases"):
            errs.append(f"{model}: meta not complete/unchanged/hook-free/plan-bound")
        try:
            check_runtime(m["runtime"], plan["expected_runtime"])
        except (KeyError, AssertionError) as e:
            errs.append(f"{model}: runtime check failed ({e!r})")
    if None in (metas["original"].get("pid"), metas["candidate"].get("pid")) or metas["original"]["pid"] == metas["candidate"]["pid"]:
        errs.append("original and candidate2 were not run in independent processes")
    try:
        if runtime_fingerprint(metas["original"]["runtime"]) != runtime_fingerprint(metas["candidate"]["runtime"]):
            errs.append("original and candidate2 did not share the same actual runtime/hardware")
    except KeyError:
        errs.append("runtime metadata missing")
    if (metas["original"].get("loaded_param_sha256") != je.CANDIDATES[je.C2]["source_parameter_raw_sha256"]
            or metas["candidate"].get("loaded_param_sha256") != edited_sha):
        errs.append("loaded tensor hashes are not the original source / frozen candidate2 hashes")
    if set(files) != set(MATH_FILES):
        errs.append("output file set differs")
    jb._raise_if(errs, "semantic-math output validation failed")
    items, eos = plan["math_items"], plan["eos"]["checkpoint_eos_ids"]
    layout = {n: (items if ph == "primary" else [i for i in items if i["arm_index"] < fr.MATH_REPEAT]) for n, (_, ph) in MATH_FILES.items()}
    by_key = {}
    for name, (model, phase) in MATH_FILES.items():
        recs = files[name]
        want = {("MATH", i["item_id"]): i for i in layout[name]}
        got = [(r.get("arm"), r.get("item_id")) for r in recs]
        if len(got) != len(set(got)):
            errs.append(f"{name}: duplicate keys")
        if set(got) != set(want) or len(got) != len(want):
            errs.append(f"{name}: key set differs (n={len(got)} vs {len(want)})")
            continue
        fields = fr.MATH_FIELDS | SEM_FIELDS | ({"primary_token_ids_equal"} if phase == "repeat" else set()) | ({"edited_param_sha256"} if model == "candidate2" else set())
        for r in recs:
            it, tag = want[("MATH", r["item_id"])], f"{name}:{r['item_id']}"
            if set(r) != fields:
                errs.append(f"{tag}: field set differs")
                continue
            ids = r["response_token_ids"]
            if (r["run_id"], r["plan_sha256"], r["model"], r["phase"]) != (RUN_ID, plan_sha, model, phase):
                errs.append(f"{tag}: run/plan/model/phase mismatch")
            if (r["problem_id"], r["arm_index"], r["question_index"], r["variant_index"], r["rendered_input_sha256"], r["prompt_token_sha256"], r["n_prompt_tokens"]) != \
                    (it["problem_id"], it["arm_index"], it["question_index"], it["variant_index"], it["prompt_sha256"], it["token_sha256"], it["n_prompt_tokens"]) \
                    or r["variant_index"] != 0 or it["variant_index"] != 0:                 # the MATH task has variant_index 0 only
                errs.append(f"{tag}: prompt identity differs from the frozen plan")
            if (not isinstance(ids, list) or not all(type(t) is int for t in ids) or r["n_output_tokens"] != len(ids) or len(ids) > fr.MATH_MAX_NEW
                    or not isinstance(r["response_text"], str)):
                errs.append(f"{tag}: token ids / counts malformed")
                continue
            if (r["finish_reason"], r["stop_reason"]) != fr.finish_stop(ids, eos, fr.MATH_MAX_NEW):
                errs.append(f"{tag}: finish/stop reason differ from the token ids, EOS ids and the cap")
            exp = {**fr.math_flags(ids, eos), **fr.score_math(r["response_text"], gold[r["problem_id"]]), **sem_fields(r["response_text"], gold[r["problem_id"]])}
            if any(r[k] != v for k, v in exp.items()):
                errs.append(f"{tag}: stored flags/strict/semantic scores differ from recomputation")
            if model == "candidate2" and r["edited_param_sha256"] != edited_sha:
                errs.append(f"{tag}: not candidate2's tensor hash")
            by_key[(name, r["item_id"])] = r
    jb._raise_if(errs, "semantic-math output validation failed")
    mism = {}
    for name, (model, phase) in MATH_FILES.items():
        if phase == "repeat":
            bad = []
            for r in files[name]:
                same = r["response_token_ids"] == by_key[(name.replace("_repeat", ""), r["item_id"])]["response_token_ids"]
                if r["primary_token_ids_equal"] is not same:
                    errs.append(f"{name}:{r['item_id']}: stored repeat flag differs from recomputation")
                bad += [] if same else [r["item_id"]]
            mism[name] = bad
    jb._raise_if(errs, "semantic-math output validation failed")
    exact = not any(mism.values())
    return {"counts": {n: len(v) for n, v in files.items()}, "repeat_token_mismatches": mism, "repeats_exact": exact, "independent_processes": True,
            "same_runtime_and_hardware": True, "hashes_unchanged": True, "tensor_hashes_verified": True, "integrity_passed": bool(exact)}


def do_summarize(a) -> int:
    out = Path(a.output_dir)
    ja.check_new(out, ("summary.json", "per_item.jsonl"))
    plan_path = out / "prepared.json"
    plan, plan_sha = json.loads(plan_path.read_text(encoding="utf-8")), jb.sha256_file(plan_path)
    if plan.get("run_id") != RUN_ID or jb.sha256_file(out / "panel.jsonl") != plan["panel_sha256"]:
        raise AssertionError("plan / panel differ from the frozen preparation")
    panel = jb.read_jsonl(out / "panel.jsonl")
    fr.validate_panel(panel, 0, N_SEM)
    gold = {r["problem_id"]: fr.parse_numeric(r["gold"])[0] for r in panel}
    metas = {"original": json.loads((out / "original_meta.json").read_text(encoding="utf-8")),
             "candidate": json.loads((out / "candidate_meta.json").read_text(encoding="utf-8"))}
    files = {n: jb.read_jsonl(out / n) for n in MATH_FILES}
    integrity = validate_outputs(plan, plan_sha, metas, files, gold, plan["candidate2"]["edited_param_sha256"])
    qids = [r["problem_id"] for r in panel]
    orig = {r["problem_id"]: r for r in files["original_math.jsonl"]}
    cand = {r["problem_id"]: r for r in files["candidate_math.jsonl"]}
    cmp_ = compare(orig, cand, qids)
    sem, mods = cmp_["paired_semantic"], cmp_["models"]
    screen = semantic_screen(mods["original"]["status_counts"].get("ok", 0), mods["candidate2"]["status_counts"].get("ok", 0),
                             sem["candidate_correct"] - sem["original_correct"], sem["bootstrap"]["ci95"][0], len(qids), integrity["integrity_passed"])
    summary = {"run_id": RUN_ID, "kind": "PROSPECTIVE_SEMANTIC_MATH", "status": screen["status"], "plan_sha256": plan_sha, "extractor_id": EXTRACTOR_ID,
               "integrity": integrity, "screen": screen, **cmp_, "old_strict_reference": plan["old_strict_reference"],
               "runtime": {"fingerprint": runtime_fingerprint(metas["original"]["runtime"]), "note": plan["expected_runtime"]["note"]},
               "interpretation": {"MEASUREMENT_INCONCLUSIVE_INSUFFICIENT_COVERAGE": "extraction coverage < 95% for a model: no preservation conclusion; no retuning, no new panel",
                                  "PRESERVATION_NOT_ESTABLISHED": "adequate coverage but the screen failed: report the observed effect and interval; no retuning, no new panel",
                                  "PRESERVATION_SCREEN_PASSED": "covers this GSM8K prompt and final-answer endpoint only"}.get(screen["status"], "incomplete: not a scientific result"),
               "caveats": CAVEATS}
    with open(out / "per_item.jsonl", "x", encoding="utf-8") as f:
        for q in qids:
            f.write(json.dumps({"problem_id": q, "gold": str(gold[q]), **{f"{n}_{k}": by[q][k] for n, by in (("original", orig), ("candidate2", cand))
                                for k in ("correct", "parse_status") + tuple(sorted(SEM_FIELDS))}}) + "\n")
    jb.write_new_json(out / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "net": sem["candidate_correct"] - sem["original_correct"], "ci95": sem["bootstrap"]["ci95"],
                      "coverage": {k: v["extraction_coverage"] for k, v in mods.items()}}), flush=True)
    return 0 if integrity["integrity_passed"] else 2


# =========================================================================== diagnostic on the saved judge-fresh-001 outputs (zero generation)
def load_old_math(recs: list, model: str, qids: list, gold: dict, plan_sha: str, eos: list) -> dict:
    """100 unique aligned primary records; the preserved strict scores must equal their own recomputation. Returns {problem_id: record + semantic}."""
    errs = []
    ids = [r.get("problem_id") for r in recs]
    if len(recs) != len(qids) or len(set(ids)) != len(ids) or set(ids) != set(qids):
        raise ValueError(f"{model}: need exactly {len(qids)} unique aligned problem ids (got {len(recs)} records, {len(set(ids))} unique)")
    by = {}
    for r in recs:
        tag = f"{model}:{r.get('problem_id')}"
        if set(r) != fr.MATH_FIELDS | ({"edited_param_sha256"} if model == "candidate2" else set()) \
                or (r["run_id"], r["model"], r["phase"], r["arm"], r["plan_sha256"]) != (fr.RUN_ID, model, "primary", "MATH", plan_sha):
            errs.append(f"{tag}: not an old primary MATH record of this plan")
            continue
        ids_ = r["response_token_ids"]
        old = {k: r[k] for k in ("final_line", "parse_status", "parsed_value", "correct", "eos_terminated", "truncated", "finish_reason", "stop_reason")}
        new = {**fr.score_math(r["response_text"], gold[r["problem_id"]]), **fr.math_flags(ids_, eos), "finish_reason": fr.finish_stop(ids_, eos, fr.MATH_MAX_NEW)[0],
               "stop_reason": fr.finish_stop(ids_, eos, fr.MATH_MAX_NEW)[1]}
        if old != new:
            errs.append(f"{tag}: stored strict score / flags are not self-consistent")
        by[r["problem_id"]] = {**r, **sem_fields(r["response_text"], gold[r["problem_id"]])}
    jb._raise_if(errs, "old MATH output validation failed")
    return by


def do_diagnostic(a) -> int:
    out, old = Path(a.output_dir), Path(a.old_run_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; the diagnostic writes a NEW directory only")
    code = code_hashes()
    if a.expect_script_sha256 and a.expect_script_sha256 != code["script_sha256"]:
        raise AssertionError("script differs from the root-sealed hash")
    names = ("prepared.json", "panel.jsonl", "summary.json", "original_math.jsonl", "candidate_math.jsonl")
    old_plan_sha = jb.sha256_file(old / "prepared.json")                      # bind the input panel to its frozen manifest BEFORE anything is written/scored
    old_plan = json.loads((old / "prepared.json").read_text(encoding="utf-8"))
    if old_plan.get("run_id") != fr.RUN_ID or jb.sha256_file(old / "panel.jsonl") != old_plan.get("panel_sha256"):
        raise AssertionError("old panel.jsonl does not match its judge-fresh-001 prepared.json (run_id / panel_sha256)")
    full_panel = jb.read_jsonl(old / "panel.jsonl")
    fr.validate_panel(full_panel)                                              # the complete 300 JUDGE + 100 MATH panel, then the MATH rows
    panel = [r for r in full_panel if r["role"] == "MATH"]
    qids = [r["problem_id"] for r in panel]
    gold = {r["problem_id"]: fr.parse_numeric(r["gold"])[0] for r in panel}
    if len(qids) != N_OLD_MATH:
        raise ValueError("old panel: need exactly 100 MATH groups")
    out.mkdir(parents=True)
    jb.write_new_json(out / "diagnostic_freeze.json", {"run_id": RUN_ID, "kind": "POSTHOC_EXPLORATORY_DIAGNOSTIC", "extractor_id": EXTRACTOR_ID, **code,
                                                       "protocol_sha256": jb.sha256_file(a.protocol), "old_run_dir": str(old), "created_unix": time.time(),
                                                       "old_files_sha256": {n: jb.sha256_file(old / n) for n in names}})   # frozen BEFORE any scoring
    eos = old_plan["eos"]["checkpoint_eos_ids"]
    orig = load_old_math(jb.read_jsonl(old / "original_math.jsonl"), "original", qids, gold, old_plan_sha, eos)
    cand = load_old_math(jb.read_jsonl(old / "candidate_math.jsonl"), "candidate2", qids, gold, old_plan_sha, eos)
    old_sum = json.loads((old / "summary.json").read_text(encoding="utf-8"))
    cmp_ = compare(orig, cand, qids)
    sem, mods = cmp_["paired_semantic"], cmp_["models"]
    summary = {"run_id": RUN_ID, "kind": "POSTHOC_EXPLORATORY_DIAGNOSTIC", "extractor_id": EXTRACTOR_ID, "n_questions": len(qids),
               "old_strict_reference": {"summary_sha256": jb.sha256_file(old / "summary.json"), "math_gate_passed": old_sum["math_gate"]["passed"],
                                        "original_correct": old_sum["math"]["original_correct"], "candidate_correct": old_sum["math"]["candidate_correct"]},
               "old_gate": {"can_pass_old_gate": False, "note": "the old strict MATH gate result is preserved; this diagnostic is not a re-gating"},
               **cmp_, "screen_values_not_a_verdict": {"net_change_questions": sem["candidate_correct"] - sem["original_correct"], "ci95": sem["bootstrap"]["ci95"],
                                                       "coverage": {k: v["extraction_coverage"] for k, v in mods.items()}},
               "semantic_gains_losses": {"gains_orig_wrong_cand_right": sem["candidate_correct_original_wrong"],
                                         "losses_orig_right_cand_wrong": sem["original_correct_candidate_wrong"]},
               "unparseable_cases_not_manually_overridden": True, "caveats": CAVEATS}
    with open(out / "posthoc_per_item.jsonl", "x", encoding="utf-8") as f:
        for q in qids:
            f.write(json.dumps({"problem_id": q, "gold": str(gold[q]), **{f"{n}_{k}": by[q][k] for n, by in (("original", orig), ("candidate2", cand))
                                for k in ("correct", "parse_status", "final_line") + tuple(sorted(SEM_FIELDS))}}) + "\n")
    jb.write_new_json(out / "posthoc_summary.json", summary)
    print(json.dumps({"kind": summary["kind"], "coverage": summary["screen_values_not_a_verdict"]["coverage"],
                      "semantic_correct": {k: v["semantic_correct"] for k, v in mods.items()}, "strict_correct": {k: v["strict_correct"] for k, v in mods.items()}}), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("diagnostic")
    for n in ("old-run-dir", "protocol", "output-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--expect-script-sha256")
    s = sub.add_parser("prepare")
    for n in ("train-source", "excluded-hashes", "excluded-shingles", "excluded-indices", "source-manifest", "provenance", "protocol", "old-run-dir",
              "base-manifest", "model", "edited-dir", "materialization", "output-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--expect-transformers", default=jb.EXPECTED_VERSIONS["transformers"])
    s.add_argument("--expect-torch-prefix", default=None)
    for cmd, req in (("run-original", ("base-manifest", "model", "output-dir")),
                     ("run-candidate", ("base-manifest", "source-dir", "edited-dir", "materialization", "output-dir"))):
        s = sub.add_parser(cmd)
        for n in req:
            s.add_argument("--" + n, required=True)
        s.add_argument("--allow-version-mismatch", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--output-dir", required=True)
    a = p.parse_args(argv)
    return {"diagnostic": do_diagnostic, "prepare": do_prepare, "run-original": do_run_original, "run-candidate": do_run_candidate,
            "summarize": do_summarize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
