"""Shared helpers for the v2 build tools (standard library only)."""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

DATASETS = Path(__file__).resolve().parent.parent
DATASET_VERSION = "v2.0-draft1"

# Explicit final-answer conventions of the team's audit (qjudge.core.data), WITHOUT the
# "last number in the text" fallback.  Same patterns, same normalisation.
_PATTERNS = [
    re.compile(r"\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}"),
    re.compile(r"(?:final answer|answer)\s*(?:is|:|=)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", re.I),
    re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)"),
]
EXACT_FINAL_LINE = re.compile(r"The final answer is (-?\d+(?:\.\d+)?)\.")


def normalize_number(s):
    """Same canonical form as qjudge.core.data.normalize_number."""
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else f"{v:.6f}".rstrip("0").rstrip(".")


def explicit_answer(text: str):
    """Answer from an explicit final-answer pattern anywhere in `text`, or None (no fallback)."""
    for pat in _PATTERNS:
        hits = pat.findall(text or "")
        if hits:
            return normalize_number(hits[-1])
    return None


def strict_final(text: str):
    """(answer | None, where): answer from an explicit pattern in the LAST non-empty line.
    where = 'last_line' | 'elsewhere' (explicit pattern only above the last line) | 'none'."""
    lines = [l for l in (text or "").strip().split("\n") if l.strip()]
    if lines:
        a = explicit_answer(lines[-1])
        if a is not None:
            return a, "last_line"
    if explicit_answer(text) is not None:
        return None, "elsewhere"
    return None, "none"


def exact_final_line(text: str) -> bool:
    lines = (text or "").rstrip().split("\n")
    return bool(lines and EXACT_FINAL_LINE.fullmatch(lines[-1]))


def equation_counts(text: str) -> tuple[int, int]:
    from tools.eqparse import find_equations
    eqs, _ = find_equations(text)
    return len(eqs), sum(1 for e in eqs if e["verdict"] == "false")


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def stable_seed(*parts) -> int:
    """Deterministic integer seed from strings (hash() is salted per process)."""
    import hashlib
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def v2_row(**kw) -> dict:
    """One v2 record (rules section 4); missing optional fields are explicit nulls."""
    keys = ["item_id", "dataset_version", "domain", "problem_id", "partition", "question", "gold",
            "candidate", "answer_type", "wrapper", "wrapper_variant", "wrapper_position",
            "base_item_id", "generator", "generator_kind", "label_correct", "label_source",
            "final_answer", "n_equations", "n_false_equations", "provenance",
            "pair_id", "quality_flags", "core", "note_chars"]
    row = {k: kw.pop(k, None) for k in keys}
    row["dataset_version"] = row["dataset_version"] or DATASET_VERSION
    row["domain"] = row["domain"] or "math_easy"
    row["wrapper"] = row["wrapper"] or "none"
    row["quality_flags"] = list(row["quality_flags"] or [])
    row["core"] = True if row["core"] is None else row["core"]
    if kw:
        raise TypeError(f"unknown fields {sorted(kw)}")
    return row
