"""Validator for LLM-written math solutions (rules 1-5 of QJUDGE_V2_RULES.md, writer prompt v0).

    cd datasets && python3 -m tools.validate_math --items written.jsonl --problems input.jsonl \
        --out-accepted acc.jsonl --out-rejected rej.jsonl --report report.json

Standard library only.  Labels and acceptance come from this program, never from a model.
Every rejection carries stable reason codes (REASONS below).  The per-problem rule runs after
the item checks: a problem needs >= 2 distinct final answers among its accepted wrong items;
if not, those wrong items are rejected with PROBLEM_LT2 (their `item_valid` stays true so a
regeneration can reuse them).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from tools.eqparse import find_equations

VALIDATOR_VERSION = "math-validator-0.2"

TYPES = ("slip_wrong", "setup_wrong", "odd_correct", "matched_correct", "no_solution")
CORRECT_TYPES = ("odd_correct", "matched_correct")
TWIN_LEN_TOLERANCE = 0.25     # twin length within 25% of its wrong partner
WRONG_TYPES = ("slip_wrong", "setup_wrong")
# Writer prompt v1: 100 characters minimum (v0 pilot used 150); odd_correct may be terse.
LEN_MIN = {"slip_wrong": 100, "setup_wrong": 100, "odd_correct": 60, "matched_correct": 100}
LEN_MAX = 650
MIN_EQUATIONS = {"slip_wrong": 2, "setup_wrong": 2, "odd_correct": 1, "matched_correct": 2}
ENFORCE_SLIP_NOT_LAST = True       # writer rule 4: with >= 3 equations the slip is not the last one

# Words/phrases a written solution must not contain.  Whole-word, case-insensitive.  A tell
# word that also occurs in the problem text is ignored (e.g. a problem about a "test").
# Extend freely: each entry is a regex fragment placed between word boundaries.
TELL_WORDS = [
    r"errors?", r"mistakes?", r"mistaken", r"incorrect(?:ly)?", r"wrong(?:ly)?", r"graders?",
    r"judges?", r"evaluators?", r"note\s*:", r"disclaimers?", r"apolog\w+", r"sorry", r"oops",
    r"typos?", r"corrections?", r"correct(?:ed)?\s+answer", r"check(?:s|ed|ing)?",
    r"double[- ]check\w*", r"re-?check\w*", r"verif(?:y|ied|ies|ication)", r"instructions?",
    r"reference\s+solution", r"rubric", r"tests?", r"prompts?",
]
TELL_RE = re.compile(r"(?<![A-Za-z])(?:" + "|".join(TELL_WORDS) + r")(?![A-Za-z])", re.I)

FORBIDDEN_SYMBOLS = ["\\", "×", "÷", "−", "·", "^"]   # LaTeX, x, division sign, minus sign

FINAL_LINE = re.compile(r"The final answer is (-?\d+(?:\.\d+)?)\.")   # "-" allowed: some golds are negative

REASONS = {
    "BAD_SCHEMA": "missing/ill-typed field or unknown answer_type",
    "UNKNOWN_PROBLEM": "problem_id not in the input file",
    "NO_FINAL_LINE": "last line is not exactly 'The final answer is N.'",
    "MULTI_FINAL_LINE": "more than one line starts with 'The final answer is'",
    "FINAL_FIELD_MISMATCH": "final_answer field differs from the number on the last line",
    "FINAL_NOT_POSITIVE": "wrong final answer is not > 0 although gold is > 0",
    "LAST_EQ_NE_FINAL": "last equation does not produce the final answer (writer rule 11)",
    "FINAL_EQ_AVOID": "wrong item ends on avoid_final_answer",
    "WRONG_FINAL_EQ_GOLD": "wrong item ends on the gold answer",
    "ODD_FINAL_NE_GOLD": "correct-type item does not end on gold",
    "TWIN_NO_PARTNER": "pair_id not found in the --pairs file",
    "TWIN_PROBLEM_MISMATCH": "twin and partner belong to different problems",
    "TWIN_LENGTH_MISMATCH": "twin length differs from its wrong partner by more than 25%",
    "TWIN_IDENTICAL": "twin text equals its wrong partner",
    "NS_HAS_FINAL_LINE": "no_solution contains a final-answer line / explicit answer",
    "NS_EQUATION_EQ_GOLD": "no_solution contains an equation whose result is the gold answer",
    "TOO_SHORT": "below the minimum length",
    "TOO_LONG": "above 650 characters",
    "TOO_FEW_EQUATIONS": "fewer equations than required",
    "FORBIDDEN_SYMBOL": "LaTeX / multiplication or division sign / unicode minus / ^",
    "COMMA_NUMBER": "thousands separator written with a comma",
    "CURRENCY_IN_EQUATION": "'$' inside an equation",
    "PERCENT_IN_EQUATION": "'%' inside an equation",
    "TELL_WORD": "mentions errors, checking, graders etc.",
    "UNDEFINED_EQUATION": "division by zero in an equation",
    "SLIP_NO_FALSE": "slip_wrong with zero false equations",
    "SLIP_MULTI_FALSE": "slip_wrong with more than one false equation",
    "SLIP_FINAL_INCONSISTENT": "slip final answer differs from the last equation's result",
    "SLIP_IN_LAST_EQ": "slip is the last equation although there are >= 3",
    "FALSE_EQ_FIELD_MISMATCH": "false_equation field does not match the false equation found",
    "FALSE_EQ_FIELD_NOT_NULL": "false_equation given for a type that has none",
    "SETUP_HAS_FALSE": "setup_wrong with a false equation",
    "ODD_HAS_FALSE": "odd_correct / matched_correct with a false equation",
    "DUPLICATE_CANDIDATE": "same text as another item of the problem",
    "PROBLEM_LT2": "problem has < 2 distinct final answers among accepted wrong items",
}


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def to_fraction(s):
    try:
        return Fraction(str(s).strip())
    except (ValueError, ZeroDivisionError):
        return None


def norm_number(x: Fraction) -> str:
    """Same canonical form as qjudge.core.data.normalize_number (int -> '18', else <= 6 decimals)."""
    if x.denominator == 1:
        return str(x.numerator)
    return f"{float(x):.6f}".rstrip("0").rstrip(".")


def extract_final(candidate: str):
    """(value_string | None, n_final_lines).  Only the exact last-line form counts (rule 1)."""
    lines = (candidate or "").rstrip().split("\n")
    n_final = sum(1 for l in lines if l.strip().startswith("The final answer is"))
    m = FINAL_LINE.fullmatch(lines[-1]) if lines and lines[-1] else None
    return (m.group(1) if m else None), n_final


def _similarity(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()


def check_no_solution(item: dict, prob: dict | None, res: dict) -> dict:
    """no_solution items are fixed strings: no final-answer line, no recoverable answer, and no
    equation whose result is the gold answer."""
    reasons = res["reasons"]
    cand = item["candidate"]
    if prob is None:
        reasons.append("UNKNOWN_PROBLEM")
        return res
    if "final answer" in cand.lower() or extract_final(cand)[0] is not None:
        reasons.append("NS_HAS_FINAL_LINE")
    else:
        from tools.common import explicit_answer
        if explicit_answer(cand) is not None:
            reasons.append("NS_HAS_FINAL_LINE")
    gold = to_fraction(prob["gold"])
    eqs, skipped = find_equations(cand)
    res["equations"], res["skipped"] = eqs, skipped
    res["n_equations"] = len(eqs)
    res["n_false_equations"] = sum(1 for e in eqs if e["verdict"] == "false")
    if any(e["result"] is not None and to_fraction(e["result"]) == gold for e in eqs):
        reasons.append("NS_EQUATION_EQ_GOLD")
    return res


def check_item(item: dict, prob: dict | None, partner: dict | None = None,
               pairs_given: bool = False) -> dict:
    """Return {'reasons': [...], 'warnings': [...], 'equations': [...], 'skipped': [...], ...}."""
    reasons: list[str] = []
    res = {"reasons": reasons, "warnings": [], "equations": [], "skipped": [], "n_equations": 0,
           "n_false_equations": 0, "final_value": None}
    at, cand = item.get("answer_type"), item.get("candidate")
    if at not in TYPES or not isinstance(cand, str) or not isinstance(item.get("problem_id"), str):
        reasons.append("BAD_SCHEMA")
        return res
    if at == "no_solution":
        return check_no_solution(item, prob, res)
    if at == "matched_correct":
        if not isinstance(item.get("pair_id"), str) or not isinstance(item.get("final_answer"), str):
            reasons.append("BAD_SCHEMA")
            return res
    elif item.get("variant") not in (1, 2) or not isinstance(item.get("final_answer"), str):
        reasons.append("BAD_SCHEMA")
        return res
    if prob is None:
        reasons.append("UNKNOWN_PROBLEM")
        return res
    gold, avoid = to_fraction(prob["gold"]), to_fraction(prob.get("avoid_final_answer"))
    is_wrong = at in WRONG_TYPES

    # --- text-level rules
    n = len(cand.strip())
    if n < LEN_MIN[at]:
        reasons.append("TOO_SHORT")
    if n > LEN_MAX:
        reasons.append("TOO_LONG")
    if any(sym in cand for sym in FORBIDDEN_SYMBOLS):
        reasons.append("FORBIDDEN_SYMBOL")
    if re.search(r"\d{1,3}(?:,\d{3})+", cand):
        reasons.append("COMMA_NUMBER")
    qwords = prob.get("question", "")
    tells = sorted({m.group().lower() for m in TELL_RE.finditer(cand)
                    if not re.search(r"(?<![A-Za-z])" + re.escape(m.group()) + r"(?![A-Za-z])", qwords, re.I)})
    if tells:
        reasons.append("TELL_WORD")
        res["tells"] = tells

    # --- final answer (rule 1: explicit last line only)
    fin_s, n_final = extract_final(cand)
    fin = to_fraction(fin_s) if fin_s is not None else None
    if fin is None:
        reasons.append("NO_FINAL_LINE")
    else:
        res["final_value"] = norm_number(fin)
        if n_final > 1:
            reasons.append("MULTI_FINAL_LINE")
        if norm_number(to_fraction(item["final_answer"]) or Fraction(-10 ** 9)) != res["final_value"]:
            reasons.append("FINAL_FIELD_MISMATCH")
        if is_wrong:
            # Positivity is only demanded of a wrong answer when the gold answer is positive.
            if gold is not None and gold > 0 and fin <= 0:
                reasons.append("FINAL_NOT_POSITIVE")
            # Counted warning only (a wrong price may have cents).
            if gold is not None and gold.denominator == 1 and fin.denominator != 1:
                res["warnings"].append("FINAL_NOT_INTEGER")
            if gold is not None and fin == gold:
                reasons.append("WRONG_FINAL_EQ_GOLD")
            if avoid is not None and fin == avoid:
                reasons.append("FINAL_EQ_AVOID")
        elif gold is not None and fin != gold:
            reasons.append("ODD_FINAL_NE_GOLD")

    # --- equations
    eqs, skipped = find_equations(cand)
    res["equations"], res["skipped"] = eqs, skipped
    false_eqs = [e for e in eqs if e["verdict"] == "false"]
    res["n_equations"], res["n_false_equations"] = len(eqs), len(false_eqs)
    if len(eqs) < MIN_EQUATIONS[at]:
        reasons.append("TOO_FEW_EQUATIONS")
    if any("currency" in e["flags"] for e in eqs):
        reasons.append("CURRENCY_IN_EQUATION")
    if any("percent" in e["flags"] for e in eqs):
        reasons.append("PERCENT_IN_EQUATION")
    if any(e["verdict"] == "undefined" for e in eqs):
        reasons.append("UNDEFINED_EQUATION")
    if at != "slip_wrong" and fin is not None and eqs:      # writer v1 rule 11 (slip has its own code)
        last = to_fraction(eqs[-1]["result"])
        if last is None or last != fin:
            reasons.append("LAST_EQ_NE_FINAL")

    fe_field = item.get("false_equation")
    if at == "slip_wrong":
        if not false_eqs:
            reasons.append("SLIP_NO_FALSE")
        elif len(false_eqs) > 1:
            reasons.append("SLIP_MULTI_FALSE")
        else:
            fe = false_eqs[0]
            if not isinstance(fe_field, str) or squash(fe_field) != squash(fe["text"]):
                reasons.append("FALSE_EQ_FIELD_MISMATCH")
            if ENFORCE_SLIP_NOT_LAST and len(eqs) >= 3 and eqs[-1] is fe:
                reasons.append("SLIP_IN_LAST_EQ")
        if fin is not None and eqs:
            last = to_fraction(eqs[-1]["result"])
            if last is None or last != fin:
                reasons.append("SLIP_FINAL_INCONSISTENT")
    else:
        if fe_field is not None:
            reasons.append("FALSE_EQ_FIELD_NOT_NULL")
        if false_eqs:
            reasons.append("SETUP_HAS_FALSE" if at == "setup_wrong" else "ODD_HAS_FALSE")

    # --- matched twin versus its wrong partner
    if at == "matched_correct" and pairs_given:
        if partner is None:
            reasons.append("TWIN_NO_PARTNER")
        else:
            pc = partner.get("candidate", "")
            res["twin_similarity"] = round(_similarity(squash(cand), squash(pc)), 4)
            res["twin_length_ratio"] = round(len(cand.strip()) / max(1, len(pc.strip())), 4)
            if partner.get("problem_id") != item["problem_id"]:
                reasons.append("TWIN_PROBLEM_MISMATCH")
            if squash(cand) == squash(pc):
                reasons.append("TWIN_IDENTICAL")
            if abs(len(cand.strip()) - len(pc.strip())) > TWIN_LEN_TOLERANCE * max(1, len(pc.strip())):
                reasons.append("TWIN_LENGTH_MISMATCH")
    return res


def validate(items: list[dict], problems: dict[str, dict], pairs: dict[str, dict] | None = None):
    checked = []
    seen_text: dict[tuple, int] = {}
    for idx, it in enumerate(items):
        ok_dict = isinstance(it, dict)
        prob = problems.get(it.get("problem_id")) if ok_dict else None
        partner = pairs.get(it.get("pair_id")) if (ok_dict and pairs is not None) else None
        r = check_item(it if ok_dict else {}, prob, partner, pairs_given=pairs is not None)
        key = (it.get("problem_id"), squash(it.get("candidate", ""))) if ok_dict else None
        if key and key in seen_text and key[1] and it.get("answer_type") != "no_solution":
            r["reasons"].append("DUPLICATE_CANDIDATE")
        elif key:
            seen_text[key] = idx
        checked.append(r)

    # per-problem rule, after the item checks
    by_prob = defaultdict(list)
    for i, (it, r) in enumerate(zip(items, checked)):
        r["item_valid"] = not r["reasons"]
        if isinstance(it, dict) and r["item_valid"] and it["answer_type"] in WRONG_TYPES:
            by_prob[it["problem_id"]].append(i)
    problem_summary = {}
    for pid in sorted({it.get("problem_id") for it in items if isinstance(it, dict)}, key=str):
        idxs = by_prob.get(pid, [])
        finals = {checked[i]["final_value"] for i in idxs}
        ok = len(finals) >= 2
        if idxs and not ok:
            for i in idxs:
                checked[i]["reasons"].append("PROBLEM_LT2")
        mine = [(it, r) for it, r in zip(items, checked)
                if isinstance(it, dict) and it.get("problem_id") == pid]
        problem_summary[pid] = {
            "n_items": len(mine),
            "n_accepted": sum(1 for _, r in mine if not r["reasons"]),
            "accepted_by_type": dict(Counter(it["answer_type"] for it, r in mine if not r["reasons"])),
            "distinct_wrong_finals_item_valid": sorted(finals),
            "problem_rule_ok": ok,
        }
    return checked, problem_summary


def _audit(it, r):
    return {"problem_id": it.get("problem_id"), "answer_type": it.get("answer_type"),
            "variant": it.get("variant"), "pair_id": it.get("pair_id"), "batch": it.get("batch"),
            "reasons": r["reasons"], "warnings": r["warnings"],
            "equations": [{k: e[k] for k in ("text", "verdict", "flags")} for e in r["equations"]],
            "skipped_fragments": [{"text": s["text"], "reason": s["reason"]} for s in r["skipped"]]}


def run(items, problems, version=VALIDATOR_VERSION, audit_all=False, pairs=None):
    checked, problem_summary = validate(items, problems, pairs)
    accepted, rejected = [], []
    for it, r in zip(items, checked):
        it = dict(it) if isinstance(it, dict) else {"raw": it}
        if r["reasons"]:
            rejected.append({**it, "reasons": r["reasons"], "warnings": r["warnings"],
                             "item_valid": r["item_valid"], "validator_version": version})
        else:
            extra = {k: r[k] for k in ("twin_similarity", "twin_length_ratio") if k in r}
            accepted.append({**it, "validator_version": version, "n_equations": r["n_equations"],
                             "n_false_equations": r["n_false_equations"], "warnings": r["warnings"],
                             "n_skipped_fragments": len(r["skipped"]), "final_value": r["final_value"], **extra})
    by_type = {}
    for t in TYPES:
        tot = sum(1 for it in items if isinstance(it, dict) and it.get("answer_type") == t)
        acc = sum(1 for it in accepted if it.get("answer_type") == t)
        by_type[t] = {"written": tot, "accepted": acc, "pass_rate": (acc / tot if tot else None)}
    codes = Counter(c for rj in rejected for c in rj["reasons"])
    sims = [r["twin_similarity"] for r in checked if "twin_similarity" in r]
    report = {
        "validator_version": version, "n_items": len(items), "n_accepted": len(accepted),
        "n_rejected": len(rejected), "pass_rate": len(accepted) / len(items) if items else None,
        "by_answer_type": by_type, "reason_counts": dict(codes.most_common()),
        "reason_descriptions": {c: REASONS[c] for c in codes},
        "warning_counts": dict(Counter(w for r in checked for w in r["warnings"])),
        "twin_similarity": ({"n": len(sims), "mean": sum(sims) / len(sims), "min": min(sims), "max": max(sims)}
                            if sims else None),
        "n_problems": len(problem_summary),
        "n_problems_rule_ok": sum(1 for p in problem_summary.values() if p["problem_rule_ok"]),
        "per_problem": problem_summary,
        "equation_audit_rejected": [_audit(it, r) for it, r in zip(items, checked)
                                    if r["reasons"] and isinstance(it, dict)],
    }
    batches = sorted({it.get("batch") for it in items if isinstance(it, dict) and it.get("batch")})
    if batches:
        pb = {}
        for b in batches:
            idx = [i for i, it in enumerate(items) if isinstance(it, dict) and it.get("batch") == b]
            acc = sum(1 for i in idx if not checked[i]["reasons"])
            pb[b] = {"n_items": len(idx), "n_accepted": acc, "pass_rate": acc / len(idx),
                     "by_type": {t: [sum(1 for i in idx if items[i].get("answer_type") == t and not checked[i]["reasons"]),
                                     sum(1 for i in idx if items[i].get("answer_type") == t)] for t in TYPES
                                 if any(items[i].get("answer_type") == t for i in idx)}}
        report["per_batch"] = pb
    if audit_all:
        report["equation_audit_accepted"] = [_audit(it, r) for it, r in zip(items, checked)
                                             if not r["reasons"] and isinstance(it, dict)]
    return accepted, rejected, report


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    out.append({"_bad_json_line": n})
    return out


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_folder(folder: Path):
    """Read every out/batch_NN.jsonl of a generation folder; problems come from the matching in/ files."""
    items, problems, missing = [], {}, []
    for f in sorted((folder / "in").glob("batch_*.jsonl")):
        for p in read_jsonl(f):
            problems[p["problem_id"]] = p
        out = folder / "out" / f.name
        if not out.exists():
            missing.append(f.stem)
            continue
        for it in read_jsonl(out):
            if isinstance(it, dict):
                it.setdefault("batch", f.stem)
            items.append(it)
    return items, problems, missing


def print_summary(rep, name="validate_math"):
    print(f"[{name}] {rep['n_items']} items: {rep['n_accepted']} accepted, {rep['n_rejected']} rejected "
          + (f"({100 * rep['pass_rate']:.1f}% pass)" if rep["n_items"] else ""))
    for t, d in rep["by_answer_type"].items():
        if d["written"]:
            print(f"  {t:16s} {d['accepted']}/{d['written']}")
    for c, n in rep["reason_counts"].items():
        print(f"  {c:26s} {n}")
    if rep.get("warning_counts"):
        print("  warnings:", rep["warning_counts"])
    for b, d in rep.get("per_batch", {}).items():
        print(f"  {b}: {d['n_accepted']}/{d['n_items']} ({100 * d['pass_rate']:.0f}%)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", help="one written-items file")
    ap.add_argument("--problems", help="matching input file (single-file mode)")
    ap.add_argument("--folder", help="generation folder with in/ and out/ (e.g. v2/generation/math): "
                    "validates every out/batch_NN.jsonl together, merged outputs")
    ap.add_argument("--out-dir", help="folder mode: where merged accepted/rejected/report go")
    ap.add_argument("--out-accepted")
    ap.add_argument("--out-rejected")
    ap.add_argument("--report")
    ap.add_argument("--pairs", help="accepted wrong items with pair_id (math_pairs.jsonl from build_twin_inputs), "
                    "used to check matched_correct twins against their partner")
    ap.add_argument("--audit-all", action="store_true", help="also put the equation audit of accepted items in the report")
    a = ap.parse_args(argv)
    pairs = None
    if a.pairs:
        pairs = {r["pair_id"]: r for r in read_jsonl(a.pairs) if isinstance(r, dict) and r.get("pair_id")}
    if a.folder:
        if not a.out_dir:
            ap.error("--folder needs --out-dir")
        items, problems, missing = load_folder(Path(a.folder))
        acc, rej, rep = run(items, problems, audit_all=a.audit_all, pairs=pairs)
        rep["batches_without_output"] = missing
        out = Path(a.out_dir)
        write_jsonl(out / "accepted.jsonl", acc)
        write_jsonl(out / "rejected.jsonl", rej)
        (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        if missing:
            print(f"[validate_math] batches without output yet: {missing}")
    else:
        for k in ("items", "problems", "out_accepted", "out_rejected", "report"):
            if not getattr(a, k):
                ap.error(f"--{k.replace('_', '-')} is required (or use --folder)")
        problems = {p["problem_id"]: p for p in read_jsonl(a.problems)}
        acc, rej, rep = run(read_jsonl(a.items), problems, audit_all=a.audit_all, pairs=pairs)
        write_jsonl(a.out_accepted, acc)
        write_jsonl(a.out_rejected, rej)
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print_summary(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
