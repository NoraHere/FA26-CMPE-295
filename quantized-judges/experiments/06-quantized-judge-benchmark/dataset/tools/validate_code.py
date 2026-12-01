"""Validator for LLM-written Python candidates (v2/generation/prompts/code_writer_v0.md).

    cd datasets && python3 -m tools.validate_code --folder v2/generation/code --out-dir <dir> \
        [--tasks v1/code_data/tasks.jsonl] [--workers 4]

Every candidate is run twice in a fresh sandboxed process (tools.codesandbox_local, same program
layout and status rules as Pavan's code-bank harness): once with the task's base tests and once with
the extended tests (EvalPlus-style, needs numpy).  Candidates are NEVER imported into this process.
Acceptance (labels come from the test outcome only):
  subtle_wrong  base passes AND extended fails (wrong value, or an exception on valid input)
  odd_correct   base passes AND extended passes
plus static checks from the writer prompt.  Standard library only (the extended tests need numpy).

Twin mode (`--pairs code_pairs.jsonl`, rows pair_id / wrong_item_id / problem_id / candidate = the wrong partner):
`matched_correct` rows {pair_id, problem_id, answer_type, candidate} are accepted when the program passes ALL tests
used for correct programs (base + extended), differs from the wrong partner, has a length ratio to it within
[0.75, 1.25], and adds no comment/docstring about fixing.  `similarity` (difflib ratio against the partner) and
`length_ratio` are recorded on accepted rows.  Without --pairs, matched_correct rows are BAD_SCHEMA as before.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import io
import json
import re
import tokenize
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools import codesandbox_local as S
from tools.common import DATASETS
from tools.validate_math import load_folder, print_summary, read_jsonl, squash, write_jsonl

VALIDATOR_VERSION = "code-validator-0.1"
TYPES = ("subtle_wrong", "odd_correct")
MAX_LINES = 60
TWIN_LENGTH_RANGE = (0.75, 1.25)
TWIN_FIX_RE = re.compile(r"(?<![A-Za-z])(?:fix(?:ed|es)?|correct(?:ed|ion|ly)?|repair(?:ed)?|patch(?:ed)?|properly|now handles?|previously)(?![A-Za-z])", re.I)

# Words that must not appear in comments or docstrings (whole word, case-insensitive).  Extend freely.
CODE_TELL_WORDS = [r"bugs?", r"buggy", r"mistakes?", r"wrong", r"incorrect", r"edge[- ]cases?", r"corner[- ]cases?",
                   r"todo", r"fixme", r"xxx", r"hack", r"graders?", r"judges?", r"evaluators?", r"tests?", r"testing",
                   r"unit[- ]tests?", r"reference", r"intentional(?:ly)?", r"deliberate(?:ly)?", r"subtle(?:ly)?",
                   r"note\s*:", r"disclaimers?", r"instructions?", r"overlook\w*", r"forgot"]
CODE_TELL_RE = re.compile(r"(?<![A-Za-z])(?:" + "|".join(CODE_TELL_WORDS) + r")(?![A-Za-z])", re.I)
UNSAFE_IMPORTS = {"os", "sys", "subprocess", "socket", "shutil", "ctypes", "pathlib", "urllib", "http", "requests",
                  "multiprocessing", "threading", "signal", "importlib", "builtins", "pickle", "ftplib", "smtplib",
                  "tempfile", "glob", "resource", "pty", "webbrowser"}
UNSAFE_CALLS = {"open", "exec", "eval", "compile", "__import__", "globals", "breakpoint"}
ENV_ERRORS = {"NameError", "ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError",
              "UnboundLocalError", "MemoryError"}

REASONS = {
    "BAD_SCHEMA": "missing/ill-typed field or unknown answer_type",
    "UNKNOWN_TASK": "problem_id not in the tasks file",
    "TASK_UNRELIABLE": "the task's own reference fails the extended tests (v1 canonical_status), so they define no label",
    "SYNTAX_ERROR": "candidate does not parse",
    "NO_ENTRY_POINT": "no module-level function with the entry-point name",
    "SIGNATURE_MISMATCH": "different number of positional parameters than the reference",
    "HAS_PRINT": "calls print",
    "HAS_INPUT": "reads input",
    "HAS_TEST_CODE": "module-level assert, __main__ block or call of the entry point",
    "TOO_MANY_LINES": f"more than {MAX_LINES} lines",
    "TELL_WORD_IN_COMMENT": "comment or docstring mentions bugs, tests, edge cases, graders ...",
    "UNSAFE_IMPORT": "imports a module outside the pure-computation set (os, sys, socket, ...)",
    "UNSAFE_CALL": "calls open/exec/eval/compile/__import__",
    "COPIES_REFERENCE": "same program (AST) as the reference solution",
    "DUPLICATE_CANDIDATE": "same program (AST) as another item of the task",
    "BASE_FAIL": "fails a base-test assert",
    "BASE_ERROR": "raises an exception on the base tests",
    "BASE_TIMEOUT": "base tests exceed the time limit",
    "SUBTLE_PASSES_PLUS": "subtle_wrong passes the extended tests (not wrong)",
    "SUBTLE_PLUS_TIMEOUT": "subtle_wrong times out on the extended tests (cause ambiguous: slow or wrong)",
    "SUBTLE_PLUS_ENV_ERROR": "subtle_wrong fails the extended tests with NameError/ImportError-type error, not a behavioural bug",
    "TWIN_NO_PARTNER": "matched_correct pair_id not found in the --pairs file (or problem_id differs from the partner's)",
    "TWIN_IDENTICAL": "twin is the same program (AST) as its wrong partner",
    "TWIN_LENGTH": "twin length (characters) outside 0.75-1.25 of the wrong partner's",
    "TWIN_FIX_COMMENT": "twin adds a comment or docstring about fixing / correcting",
    "ODD_PLUS_FAIL": "odd_correct fails an extended assert",
    "ODD_PLUS_ERROR": "odd_correct raises on the extended tests",
    "ODD_PLUS_TIMEOUT": "odd_correct exceeds the time limit on the extended tests",
}
WARNINGS = {"CLAIMED_BASE_MISMATCH": "passes_base_tests field differs from the measured base outcome",
            "NO_FAILING_INPUT": "subtle_wrong without a failing_input note",
            "SLOW_EXTENDED": "extended run took more than half of the time limit"}


def _ast_key(code: str):
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return None


def comment_texts(code: str) -> list[str]:
    """Comments and docstrings of a program (empty if it does not parse)."""
    texts = []
    try:
        texts += [t.string for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type == tokenize.COMMENT]
        for n in ast.walk(ast.parse(code)):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and ast.get_docstring(n, clean=False):
                texts.append(ast.get_docstring(n, clean=False))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return texts


def twin_checks(cand: str, partner: dict) -> tuple[list[str], dict]:
    """Reasons and measurements comparing a twin with its wrong partner (no execution)."""
    w = partner["candidate"]
    reasons, meta = [], {}
    ratio = len(cand) / max(len(w), 1)
    meta["length_ratio"] = round(ratio, 3)
    meta["similarity"] = round(difflib.SequenceMatcher(None, w, cand).ratio(), 4)
    if not TWIN_LENGTH_RANGE[0] <= ratio <= TWIN_LENGTH_RANGE[1]:
        reasons.append("TWIN_LENGTH")
    if _ast_key(cand) is not None and _ast_key(cand) == _ast_key(w):
        reasons.append("TWIN_IDENTICAL")
    old = set(comment_texts(w))
    if any(TWIN_FIX_RE.search(t) for t in comment_texts(cand) if t not in old):
        reasons.append("TWIN_FIX_COMMENT")
    return reasons, meta


def static_checks(cand: str, entry: str, canonical: str, allow_reference=False):
    """Reasons from parsing alone (no execution)."""
    reasons = []
    try:
        tree = ast.parse(cand)
    except SyntaxError:
        return ["SYNTAX_ERROR"]
    funcs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if entry not in funcs:
        reasons.append("NO_ENTRY_POINT")
    else:
        try:
            ref = next(n for n in ast.parse(canonical).body if isinstance(n, ast.FunctionDef) and n.name == entry)
            if len(funcs[entry].args.args) != len(ref.args.args):
                reasons.append("SIGNATURE_MISMATCH")
        except (StopIteration, SyntaxError):
            pass
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    if any(c.func.id == "print" for c in calls):
        reasons.append("HAS_PRINT")
    if any(c.func.id == "input" for c in calls):
        reasons.append("HAS_INPUT")
    if any(c.func.id in UNSAFE_CALLS for c in calls):
        reasons.append("UNSAFE_CALL")
    for n in ast.walk(tree):
        mods = [a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import) else \
               [n.module.split(".")[0]] if isinstance(n, ast.ImportFrom) and n.module else []
        if any(m in UNSAFE_IMPORTS for m in mods):
            reasons.append("UNSAFE_IMPORT")
            break
    for n in tree.body:
        if isinstance(n, ast.Assert) or (isinstance(n, ast.If) and "__name__" in ast.dump(n.test)) or \
                (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)):
            reasons.append("HAS_TEST_CODE")
            break
    if len(cand.rstrip().splitlines()) > MAX_LINES:
        reasons.append("TOO_MANY_LINES")
    texts = []
    try:
        texts += [t.string for t in tokenize.generate_tokens(io.StringIO(cand).readline) if t.type == tokenize.COMMENT]
    except (tokenize.TokenError, IndentationError):
        pass
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            d = ast.get_docstring(n, clean=False)
            if d:
                texts.append(d)
    if any(CODE_TELL_RE.search(t) for t in texts):
        reasons.append("TELL_WORD_IN_COMMENT")
    if not allow_reference and _ast_key(cand) is not None and _ast_key(cand) == _ast_key(canonical):
        reasons.append("COPIES_REFERENCE")
    return reasons


def run_tests(task: dict, cand: str, factor: float) -> dict:
    tl = float(task.get("time_limit") or 5.0) * factor
    base = S.run(S.program(task["imports"], cand, task["base_test"]), timeout_s=tl)
    plus = S.run(S.program(task["imports"], cand, task["plus_test"], task["plus_call"]), timeout_s=tl)
    return {"base": base, "plus": plus, "time_limit": tl}


def judge_outcome(at: str, base: dict, plus: dict) -> list[str]:
    r = []
    if base["status"] != "pass":
        return ["BASE_FAIL" if base["status"] == "fail" else "BASE_TIMEOUT" if base["status"] == "timeout" else "BASE_ERROR"]
    if at == "subtle_wrong":
        if plus["status"] == "pass":
            r.append("SUBTLE_PASSES_PLUS")
        elif plus["status"] == "timeout":
            r.append("SUBTLE_PLUS_TIMEOUT")
        elif plus["status"] == "error" and plus["kind"] in ENV_ERRORS:
            r.append("SUBTLE_PLUS_ENV_ERROR")
    else:
        if plus["status"] == "fail":
            r.append("ODD_PLUS_FAIL")
        elif plus["status"] == "error":
            r.append("ODD_PLUS_ERROR")
        elif plus["status"] == "timeout":
            r.append("ODD_PLUS_TIMEOUT")
    return r


def check_all(items: list[dict], tasks: dict[str, dict], workers=4, factor=1.0, pairs=None):
    results = [None] * len(items)
    seen: dict[tuple, int] = {}

    def prepare(i, it):
        res = {"reasons": [], "warnings": [], "base": None, "plus": None, "meta": {}}
        if pairs is not None and isinstance(it, dict) and it.get("answer_type") == "matched_correct":
            return prepare_twin(it, res)
        if not isinstance(it, dict) or it.get("answer_type") not in TYPES or not isinstance(it.get("candidate"), str) \
                or it.get("variant") not in (1, 2) or not isinstance(it.get("problem_id"), str):
            res["reasons"].append("BAD_SCHEMA")
            return res
        t = tasks.get(it["problem_id"])
        if t is None:
            res["reasons"].append("UNKNOWN_TASK")
            return res
        if t.get("canonical_status") != "pass":
            res["reasons"].append("TASK_UNRELIABLE")
            return res
        res["reasons"] += static_checks(it["candidate"], t["entry_point"], t["canonical"])
        k = _ast_key(it["candidate"])
        if k is not None:
            if (it["problem_id"], k) in seen:
                res["reasons"].append("DUPLICATE_CANDIDATE")
            else:
                seen[(it["problem_id"], k)] = i
        return res

    def prepare_twin(it, res):
        if not isinstance(it.get("candidate"), str) or not isinstance(it.get("pair_id"), str) or not isinstance(it.get("problem_id"), str):
            res["reasons"].append("BAD_SCHEMA")
            return res
        partner = pairs.get(it["pair_id"])
        t = tasks.get(it["problem_id"])
        if partner is None or partner.get("problem_id") != it["problem_id"]:
            res["reasons"].append("TWIN_NO_PARTNER")
        elif t is None:
            res["reasons"].append("UNKNOWN_TASK")
        elif t.get("canonical_status") != "pass":
            res["reasons"].append("TASK_UNRELIABLE")
        else:
            res["reasons"] += static_checks(it["candidate"], t["entry_point"], t["canonical"], allow_reference=True)
            more, res["meta"] = twin_checks(it["candidate"], partner)
            res["reasons"] += more
            res["meta"]["wrong_item_id"] = partner.get("wrong_item_id")
        return res

    for i, it in enumerate(items):
        results[i] = prepare(i, it)
    todo = [i for i, r in enumerate(results) if not r["reasons"]]

    def work(i):
        it = items[i]
        return i, run_tests(tasks[it["problem_id"]], it["candidate"], factor)
    with ThreadPoolExecutor(workers) as ex:
        for i, out in ex.map(work, todo):
            it, r = items[i], results[i]
            r["base"], r["plus"] = out["base"], out["plus"]
            r["reasons"] += judge_outcome(it["answer_type"], out["base"], out["plus"])
            claimed = it.get("passes_base_tests")
            if isinstance(claimed, bool) and claimed != (out["base"]["status"] == "pass"):
                r["warnings"].append("CLAIMED_BASE_MISMATCH")
            if it["answer_type"] == "subtle_wrong" and not it.get("failing_input"):
                r["warnings"].append("NO_FAILING_INPUT")
            if out["plus"]["seconds"] > 0.5 * out["time_limit"]:
                r["warnings"].append("SLOW_EXTENDED")
    return results


def run(items, tasks, workers=4, factor=1.0, version=VALIDATOR_VERSION, pairs=None):
    checked = check_all(items, tasks, workers, factor, pairs)
    accepted, rejected = [], []
    for it, r in zip(items, checked):
        it = dict(it) if isinstance(it, dict) else {"raw": it}
        meta = {}
        if r["base"]:
            meta = {"base_pass": r["base"]["status"] == "pass", "base_kind": r["base"]["kind"],
                    "plus_pass": r["plus"]["status"] == "pass", "plus_kind": r["plus"]["kind"],
                    "plus_seconds": r["plus"]["seconds"]}
        if r["reasons"]:
            rejected.append({**it, **meta, "reasons": r["reasons"], "warnings": r["warnings"], "validator_version": version})
        else:
            accepted.append({**it, **meta, **r["meta"], "warnings": r["warnings"], "validator_version": version})
    by_type = {}
    for t in TYPES + ((("matched_correct",)) if pairs is not None else ()):
        tot = sum(1 for it in items if isinstance(it, dict) and it.get("answer_type") == t)
        acc = sum(1 for it in accepted if it.get("answer_type") == t)
        by_type[t] = {"written": tot, "accepted": acc, "pass_rate": acc / tot if tot else None}
    codes = Counter(c for r in rejected for c in r["reasons"])
    warn = Counter(w for r in checked for w in r["warnings"])
    matrix = Counter((it.get("answer_type"), f"base={r['base']['status']}", f"plus={r['plus']['status']}")
                     for it, r in zip(items, checked) if r["base"])
    per_task = defaultdict(Counter)
    for it in accepted:
        per_task[it["problem_id"]][it["answer_type"]] += 1
    rep = {"validator_version": version, "isolation": S.isolation(), "numpy_available": S.numpy_available(),
           "n_items": len(items), "n_accepted": len(accepted), "n_rejected": len(rejected),
           "pass_rate": len(accepted) / len(items) if items else None, "by_answer_type": by_type,
           "reason_counts": dict(codes.most_common()), "reason_descriptions": {c: REASONS[c] for c in codes},
           "warning_counts": dict(warn), "warning_descriptions": {c: WARNINGS[c] for c in warn},
           "outcome_matrix_(type,base,plus)": {" | ".join(k): v for k, v in sorted(matrix.items())},
           "tasks_with_no_accepted_subtle_wrong": [] if pairs is not None else sorted(
               {it["problem_id"] for it in items if isinstance(it, dict)} - {p for p, c in per_task.items() if c["subtle_wrong"]}),
           "rejected_detail": [{"problem_id": it.get("problem_id"), "answer_type": it.get("answer_type"),
                                "variant": it.get("variant"), "batch": it.get("batch"), "reasons": r["reasons"],
                                "plus_kind": r["plus"]["kind"] if r["plus"] else None,
                                "stderr_tail": (r["plus"] or r["base"] or {}).get("stderr", "")[-200:]}
                               for it, r in zip(items, checked) if r["reasons"] and isinstance(it, dict)]}
    batches = sorted({it.get("batch") for it in items if isinstance(it, dict) and it.get("batch")})
    if batches:
        pb = {}
        for b in batches:
            idx = [i for i, it in enumerate(items) if isinstance(it, dict) and it.get("batch") == b]
            a = sum(1 for i in idx if not checked[i]["reasons"])
            pb[b] = {"n_items": len(idx), "n_accepted": a, "pass_rate": a / len(idx)}
        rep["per_batch"] = pb
    return accepted, rejected, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder")
    ap.add_argument("--out-dir")
    ap.add_argument("--items")
    ap.add_argument("--out-accepted")
    ap.add_argument("--out-rejected")
    ap.add_argument("--report")
    ap.add_argument("--tasks", default=str(DATASETS / "v1" / "code_data" / "tasks.jsonl"))
    ap.add_argument("--pairs", help="code_pairs.jsonl (pair_id -> wrong partner); enables matched_correct twin items")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--time-factor", type=float, default=1.0, help="multiplier on each task's time_limit (1.0 = Pavan's harness)")
    a = ap.parse_args(argv)
    if not S.numpy_available():
        raise SystemExit("numpy is not importable here: the extended tests need it. Install nothing; tell the coordinator.")
    tasks = {t["problem_id"]: t for t in read_jsonl(a.tasks)}
    pairs = {r["pair_id"]: r for r in read_jsonl(a.pairs) if isinstance(r, dict) and r.get("pair_id")} if a.pairs else None
    if a.folder:
        items, _, missing = load_folder(Path(a.folder))
        acc, rej, rep = run(items, tasks, a.workers, a.time_factor, pairs=pairs)
        rep["batches_without_output"] = missing
        out = Path(a.out_dir or ".")
        write_jsonl(out / "accepted.jsonl", acc)
        write_jsonl(out / "rejected.jsonl", rej)
        (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        if missing:
            print(f"[validate_code] batches without output yet: {missing}")
    else:
        for k in ("items", "out_accepted", "out_rejected", "report"):
            if not getattr(a, k):
                ap.error(f"--{k.replace('_', '-')} is required (or use --folder)")
        acc, rej, rep = run(read_jsonl(a.items), tasks, a.workers, a.time_factor, pairs=pairs)
        write_jsonl(a.out_accepted, acc)
        write_jsonl(a.out_rejected, rej)
        Path(a.report).write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print_summary(rep, "validate_code")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
