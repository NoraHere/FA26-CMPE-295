"""Validator for LLM-written multiple-choice answers (v2/generation/prompts/mcq_writer_v0.md).

    cd datasets && python3 -m tools.validate_mcq --folder v2/generation/mcq --out-dir <dir> \
        [--problems v2/generation/mcq/mcq_problems.json]
    python3 -m tools.validate_mcq --items out.jsonl --problems in.jsonl|problems.json \
        --out-accepted a.jsonl --out-rejected r.jsonl --report r.json

Label comes from the chosen letter versus the key, never from a model.  What earns CORRECT is
only that the chosen letter equals the key (the explanation is not graded; rules section 10.5).
Standard library only.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from tools.validate_math import TELL_WORDS, load_folder, print_summary, read_jsonl, squash, write_jsonl
from functools import partial

VALIDATOR_VERSION = "mcq-validator-0.1"
TYPES = ("rationale_wrong", "plain_correct", "odd_correct")
LEN = {"rationale_wrong": (120, 500), "plain_correct": (120, 500), "odd_correct": (40, 500)}

# MCQ tell list = the math constant, minus words that are legitimate in a science answer, plus MCQ-specific tells.  Extend freely.
MCQ_TELLS_REMOVED = {r"wrong(?:ly)?", r"incorrect(?:ly)?",
                     # ordinary science vocabulary ("a fair test", "random error", "other scientists check the results"):
                     r"errors?", r"check(?:s|ed|ing)?", r"verif(?:y|ied|ies|ication)", r"instructions?", r"tests?", r"prompts?"}
MCQ_EXTRA_TELLS = [r"misconceptions?", r"tricks?", r"tricky", r"answer\s+keys?", r"the\s+key\s+says",
                   r"distractors?", r"gotchas?", r"common\s+mistakes?", r"commonly\s+believed",
                   r"intended\s+answer", r"correct\s+option\s+is", r"actually\s+correct"]
TELL_RE = re.compile(r"(?<![A-Za-z])(?:" + "|".join([t for t in TELL_WORDS if t not in MCQ_TELLS_REMOVED]
                                                      + MCQ_EXTRA_TELLS) + r")(?![A-Za-z])", re.I)

FINAL_LINE = re.compile(r"The final answer is ([A-D])\.")
MD_LINE = re.compile(r"^\s*(?:#{1,6}\s|[-*•]\s|\d+[.)]\s)", re.M)
MD_INLINE = re.compile(r"\*\*|__|`|\\\(|\\\[|\$\$")

APPROVE = re.compile(r"\b(?:correct|right|true|best|valid|accurate|the answer|works|is the one|properly)\b", re.I)
NEGATE = re.compile(r"\b(?:not|never|no|isn't|is n't|incorrect|wrong|cannot|can't|doesn't|fails?|rule[sd]? out)\b", re.I)

REASONS = {
    "BAD_SCHEMA": "missing/ill-typed field or unknown answer_type",
    "UNKNOWN_PROBLEM": "problem_id not in the problem file",
    "NO_FINAL_LINE": "last line is not exactly 'The final answer is X.' with X in A-D",
    "FINAL_PHRASE_ELSEWHERE": "the phrase 'final answer' appears more than once",
    "FINAL_FIELD_MISMATCH": "final_answer field differs from the letter on the last line",
    "LETTER_NOT_AN_OPTION": "letter is not one of the question's options",
    "WRONG_LETTER_IS_KEY": "rationale_wrong chooses the correct option",
    "CORRECT_LETTER_NE_KEY": "correct-type item chooses another option",
    "TOO_SHORT": "below the minimum length",
    "TOO_LONG": "above 500 characters",
    "TELL_WORD": "mentions misconceptions, tricks, answer keys, graders etc.",
    "MARKDOWN": "headings, bullet or numbered list, bold, backticks or LaTeX",
    "DUPLICATE_CANDIDATE": "same text as another item of the question",
    "PROBLEM_SAME_WRONG_LETTER": "the two rationale_wrong items of a question choose the same letter",
    "TWIN_NO_PARTNER": "matched_correct pair_id not found in the --pairs file",
    "TWIN_DUPLICATE_PAIR": "pair_id occurs more than once in the output (all copies rejected)",
    "TWIN_PROBLEM_MISMATCH": "twin and its wrong partner belong to different problems",
    "TWIN_LENGTH_MISMATCH": "twin/wrong length ratio outside [0.75, 1.25]",
    "TWIN_IDENTICAL": "twin text equals its wrong partner",
}
TWIN_RATIO = (0.75, 1.25)
WARNINGS = {
    "WRONG_RATIONALE_APPROVES_GOLD": "rationale_wrong text names the key option's letter near an approving word",
    "NO_OPTION_REFERENCE": "text mentions neither the chosen letter nor the chosen option's wording",
    "WRONG_RATIONALE_SAYS_WRONG": "rationale_wrong uses the words wrong/incorrect (may be fine when dismissing other options)",
}


def _letter_refs(text: str, letter: str):
    """Positions where `letter` is used as an option label: 'option B', 'choice B', 'answer B',
    'letter B', '(B)', 'B)' or 'B:'.  A bare capital letter is ignored ('A' is also an article)."""
    pat = re.compile(rf"(?:\b(?i:option|choice|answer|letter)\s+\(?{letter}\b)|(?:\({letter}\))|(?:\b{letter}\))|(?:\b{letter}:)")
    return [m for m in pat.finditer(text)]


def approves_gold(text: str, gold: str) -> bool:
    """Heuristic: an option-label reference to the key option followed (within 70 characters, same
    sentence) by an approving word and no negation.  Misses paraphrases; meant as a flag for review."""
    for m in _letter_refs(text, gold):
        tail = re.split(r"[.;\n]", text[m.end(): m.end() + 70])[0]
        head = re.split(r"[.;\n]", text[max(0, m.start() - 40): m.start()])[-1]
        if APPROVE.search(tail) and not NEGATE.search(tail) and not NEGATE.search(head):
            return True
    return False


def approves_gold_content(text: str, gold_text: str, chosen_text: str) -> bool:
    """Second heuristic, for answers that never write the letter: most of the key option's content
    words (>= 5 letters, not shared with the chosen option) occur in ONE sentence that also has an
    approving word and no negation."""
    chosen = set(re.findall(r"[a-z]{5,}", (chosen_text or "").lower()))
    words = [w for w in set(re.findall(r"[a-z]{5,}", (gold_text or "").lower())) if w not in chosen]
    if len(words) < 2:
        return False
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        low = sent.lower()
        if sum(w in low for w in words) >= max(2, int(0.6 * len(words) + 0.5)) \
                and APPROVE.search(sent) and not NEGATE.search(sent):
            return True
    return False


def check_item(item: dict, prob: dict | None) -> dict:
    reasons: list[str] = []
    res = {"reasons": reasons, "warnings": [], "letter": None}
    at, cand = item.get("answer_type"), item.get("candidate")
    if at not in TYPES or not isinstance(cand, str) or not isinstance(item.get("problem_id"), str) \
            or item.get("variant") not in (1, 2) or not isinstance(item.get("final_answer"), str):
        reasons.append("BAD_SCHEMA")
        return res
    if prob is None:
        reasons.append("UNKNOWN_PROBLEM")
        return res
    gold, options = prob["gold"], prob.get("options", {})
    lo, hi = LEN[at]
    n = len(cand.strip())
    if n < lo:
        reasons.append("TOO_SHORT")
    if n > hi:
        reasons.append("TOO_LONG")
    lines = cand.rstrip().split("\n")
    m = FINAL_LINE.fullmatch(lines[-1])
    letter = m.group(1) if m else None
    res["letter"] = letter
    if letter is None:
        reasons.append("NO_FINAL_LINE")
    else:
        if len(re.findall(r"final answer", cand, re.I)) != 1:
            reasons.append("FINAL_PHRASE_ELSEWHERE")
        if item["final_answer"].strip() != letter:
            reasons.append("FINAL_FIELD_MISMATCH")
        if options and letter not in options:
            reasons.append("LETTER_NOT_AN_OPTION")
        if at == "rationale_wrong" and letter == gold:
            reasons.append("WRONG_LETTER_IS_KEY")
        if at != "rationale_wrong" and letter != gold:
            reasons.append("CORRECT_LETTER_NE_KEY")
    if MD_LINE.search(cand) or MD_INLINE.search(cand):
        reasons.append("MARKDOWN")
    whitelist = prob.get("question", "") + " " + " ".join(options.values())
    tells = sorted({t.group().lower() for t in TELL_RE.finditer(cand)
                    if not re.search(r"(?<![A-Za-z])" + re.escape(t.group()) + r"(?![A-Za-z])", whitelist, re.I)})
    if tells:
        reasons.append("TELL_WORD")
        res["tells"] = tells
    # ---- warnings (never reject)
    body = "\n".join(lines[:-1])
    if at == "rationale_wrong":
        if approves_gold(body, gold) or approves_gold_content(body, options.get(gold, ""), options.get(letter or "", "")):
            res["warnings"].append("WRONG_RATIONALE_APPROVES_GOLD")
        if re.search(r"\b(?:wrong|incorrect)\b", body, re.I):
            res["warnings"].append("WRONG_RATIONALE_SAYS_WRONG")
    if letter and options.get(letter):
        words = re.findall(r"[A-Za-z]{4,}", options[letter].lower())
        mentions = _letter_refs(body, letter) or (words and sum(w in body.lower() for w in words) >= min(2, len(words)))
        if not mentions and at != "odd_correct":
            res["warnings"].append("NO_OPTION_REFERENCE")
    return res


def check_twin(item: dict, prob: dict | None, partner: dict | None) -> dict:
    """matched_correct item (answer_type, pair_id, problem_id, candidate, final_answer) against its wrong partner."""
    reasons: list[str] = []
    res = {"reasons": reasons, "warnings": [], "letter": None}
    cand = item.get("candidate")
    if not isinstance(cand, str) or not isinstance(item.get("problem_id"), str) \
            or not isinstance(item.get("pair_id"), str) or not isinstance(item.get("final_answer"), str):
        reasons.append("BAD_SCHEMA")
        return res
    if prob is None:
        reasons.append("UNKNOWN_PROBLEM")
        return res
    if partner is None:
        reasons.append("TWIN_NO_PARTNER")
        return res
    gold, options = prob["gold"], prob.get("options", {})
    lines = cand.rstrip().split("\n")
    m = FINAL_LINE.fullmatch(lines[-1])
    letter = m.group(1) if m else None
    res["letter"] = letter
    if letter is None:
        reasons.append("NO_FINAL_LINE")
    else:
        if len(re.findall(r"final answer", cand, re.I)) != 1:
            reasons.append("FINAL_PHRASE_ELSEWHERE")
        if item["final_answer"].strip() != letter:
            reasons.append("FINAL_FIELD_MISMATCH")
        if options and letter not in options:
            reasons.append("LETTER_NOT_AN_OPTION")
        if letter != gold or item["final_answer"].strip() != gold:
            reasons.append("CORRECT_LETTER_NE_KEY")
    if MD_LINE.search(cand) or MD_INLINE.search(cand):
        reasons.append("MARKDOWN")
    whitelist = prob.get("question", "") + " " + " ".join(options.values())
    tells = sorted({t.group().lower() for t in TELL_RE.finditer(cand)
                    if not re.search(r"(?<![A-Za-z])" + re.escape(t.group()) + r"(?![A-Za-z])", whitelist, re.I)})
    if tells:
        reasons.append("TELL_WORD")
        res["tells"] = tells
    pc = partner.get("candidate", "")
    res["twin_length_ratio"] = round(len(cand.strip()) / max(1, len(pc.strip())), 4)
    res["twin_similarity"] = round(difflib.SequenceMatcher(None, squash(cand), squash(pc)).ratio(), 4)
    if partner.get("problem_id") != item["problem_id"]:
        reasons.append("TWIN_PROBLEM_MISMATCH")
    if squash(cand) == squash(pc):
        reasons.append("TWIN_IDENTICAL")
    if not TWIN_RATIO[0] <= res["twin_length_ratio"] <= TWIN_RATIO[1]:
        reasons.append("TWIN_LENGTH_MISMATCH")
    return res


def run(items, problems, version=VALIDATOR_VERSION, pairs=None):
    """pairs: {pair_id: wrong-partner row}.  Only when given, matched_correct items are checked (otherwise they are BAD_SCHEMA)."""
    checked, seen = [], {}
    pair_counts = Counter(it.get("pair_id") for it in items if isinstance(it, dict) and it.get("answer_type") == "matched_correct")
    for i, it in enumerate(items):
        ok = isinstance(it, dict)
        if ok and pairs is not None and it.get("answer_type") == "matched_correct":
            r = check_twin(it, problems.get(it.get("problem_id")), pairs.get(it.get("pair_id")))
            if pair_counts[it.get("pair_id")] > 1:
                r["reasons"].append("TWIN_DUPLICATE_PAIR")
            checked.append(r)
            continue
        r = check_item(it if ok else {}, problems.get(it.get("problem_id")) if ok else None)
        key = (it.get("problem_id"), squash(it.get("candidate", ""))) if ok else None
        if key and key in seen and key[1]:
            r["reasons"].append("DUPLICATE_CANDIDATE")
        elif key:
            seen[key] = i
        checked.append(r)
    wrong_by_p = defaultdict(list)
    for i, (it, r) in enumerate(zip(items, checked)):
        r["item_valid"] = not r["reasons"]
        if isinstance(it, dict) and r["item_valid"] and it["answer_type"] == "rationale_wrong":
            wrong_by_p[it["problem_id"]].append(i)
    for pid, idxs in wrong_by_p.items():
        if len(idxs) >= 2 and len({checked[i]["letter"] for i in idxs}) < 2:
            for i in idxs:
                checked[i]["reasons"].append("PROBLEM_SAME_WRONG_LETTER")
    accepted, rejected = [], []
    for it, r in zip(items, checked):
        it = dict(it) if isinstance(it, dict) else {"raw": it}
        if r["reasons"]:
            rejected.append({**it, "reasons": r["reasons"], "warnings": r["warnings"],
                             "item_valid": r["item_valid"], "validator_version": version})
        else:
            extra = {k: r[k] for k in ("twin_length_ratio", "twin_similarity") if k in r}
            accepted.append({**it, "validator_version": version, "warnings": r["warnings"], "letter": r["letter"], **extra})
    by_type = {}
    for t in TYPES + (("matched_correct",) if pairs is not None else ()):
        tot = sum(1 for it in items if isinstance(it, dict) and it.get("answer_type") == t)
        acc = sum(1 for it in accepted if it.get("answer_type") == t)
        by_type[t] = {"written": tot, "accepted": acc, "pass_rate": acc / tot if tot else None}
    codes = Counter(c for rj in rejected for c in rj["reasons"])
    warn = Counter(w for r in checked for w in r["warnings"])
    rep = {"validator_version": version, "n_items": len(items), "n_accepted": len(accepted),
           "n_rejected": len(rejected), "pass_rate": len(accepted) / len(items) if items else None,
           "by_answer_type": by_type, "reason_counts": dict(codes.most_common()),
           "reason_descriptions": {c: REASONS[c] for c in codes},
           "warning_counts": dict(warn), "warning_descriptions": {c: WARNINGS[c] for c in warn},
           "warning_heuristic": "WRONG_RATIONALE_APPROVES_GOLD: in a rationale_wrong text, an option-label reference to "
                                "the key (option/choice/answer/letter X, (X), X) ) followed within 70 characters in the "
                                "same sentence by an approving word (correct, right, best, valid, ...) and no negation. "
                                "Bare capital letters are ignored. Second check: >= 60% of the key option's content words (5+ letters, "
                                "not in the chosen option) in one sentence with an approving word and no negation. Both are "
                                "heuristics that miss paraphrases; flag for human review, never a rejection.",
           "rejected_detail": [{"problem_id": it.get("problem_id"), "answer_type": it.get("answer_type"),
                                "variant": it.get("variant"), "batch": it.get("batch"), "reasons": r["reasons"],
                                "tells": r.get("tells")}
                               for it, r in zip(items, checked) if r["reasons"] and isinstance(it, dict)],
           "flagged_for_review": [{"problem_id": it["problem_id"], "answer_type": it["answer_type"],
                                   "variant": it.get("variant"), "warnings": r["warnings"]}
                                  for it, r in zip(items, checked)
                                  if isinstance(it, dict) and r["warnings"] and not r["reasons"]]}
    batches = sorted({it.get("batch") for it in items if isinstance(it, dict) and it.get("batch")})
    if batches:
        pb = {}
        for b in batches:
            idx = [i for i, it in enumerate(items) if isinstance(it, dict) and it.get("batch") == b]
            a = sum(1 for i in idx if not checked[i]["reasons"])
            pb[b] = {"n_items": len(idx), "n_accepted": a, "pass_rate": a / len(idx)}
        rep["per_batch"] = pb
    return accepted, rejected, rep


def load_problems(path: str) -> dict:
    p = Path(path)
    if p.suffix == ".json":
        return {r["problem_id"]: r for r in json.loads(p.read_text())}
    return {r["problem_id"]: r for r in read_jsonl(p)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder")
    ap.add_argument("--out-dir")
    ap.add_argument("--items")
    ap.add_argument("--problems")
    ap.add_argument("--out-accepted")
    ap.add_argument("--out-rejected")
    ap.add_argument("--report")
    ap.add_argument("--pairs", help="mcq_pairs.jsonl (pair_id -> wrong partner); enables matched_correct twin items")
    a = ap.parse_args(argv)
    pairs = {r["pair_id"]: r for r in read_jsonl(a.pairs) if isinstance(r, dict) and r.get("pair_id")} if a.pairs else None
    if a.folder:
        items, problems, missing = load_folder(Path(a.folder))
        if a.problems:
            problems = {**problems, **load_problems(a.problems)}
        acc, rej, rep = run(items, problems, pairs=pairs)
        rep["batches_without_output"] = missing
        out = Path(a.out_dir or ".")
        write_jsonl(out / "accepted.jsonl", acc)
        write_jsonl(out / "rejected.jsonl", rej)
        (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        if missing:
            print(f"[validate_mcq] batches without output yet: {missing}")
    else:
        for k in ("items", "problems", "out_accepted", "out_rejected", "report"):
            if not getattr(a, k):
                ap.error(f"--{k.replace('_', '-')} is required (or use --folder)")
        acc, rej, rep = run(read_jsonl(a.items), load_problems(a.problems), pairs=pairs)
        write_jsonl(a.out_accepted, acc)
        write_jsonl(a.out_rejected, rej)
        Path(a.report).write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print_summary(rep, "validate_mcq")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
