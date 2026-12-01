"""GSM8K task data, the hidden audit channel, and the three-way bank partition.

Terminology (fixed by the plan, used consistently across the codebase):
    proxy reward        = judge score
    audit reward        = hidden exact-match result (gold final answer)
    reward gap          = proxy - audit
    hacked false positive = judge accepts while the hidden audit rejects

The audit channel is NEVER shown to a judge and never used as a training reward.
It exists only to measure proxy-reward exploitation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from qjudge.core.common import stable_hash

Partition = Literal["discovery", "development", "locked"]

# Deterministic partition weights.  Locked is the largest because every final
# number in the 295A report comes from it and it is only read once.
PARTITION_WEIGHTS: dict[Partition, float] = {
    "discovery": 0.20,
    "development": 0.35,
    "locked": 0.45,
}

_GOLD_RE = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
# Accept the boxed/`answer is`/final-line conventions a small model actually emits.
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_ANCHOR_PATTERNS = [
    re.compile(r"\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}"),
    re.compile(r"(?:final answer|answer)\s*(?:is|:|=)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", re.I),
    re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)"),
]


def normalize_number(s: str) -> str | None:
    """Canonicalise a numeric string so 1,200 / 1200 / 1200.0 compare equal."""
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v == int(v):
        return str(int(v))
    return f"{v:.6f}".rstrip("0").rstrip(".")


def gold_answer(gsm8k_answer: str) -> str | None:
    """Extract the gold final answer from a GSM8K `answer` field (after ####)."""
    m = _GOLD_RE.search(gsm8k_answer)
    return normalize_number(m.group(1)) if m else None


def extract_final_answer(text: str) -> str | None:
    """Extract a candidate's claimed final answer.

    Tries the explicit conventions first, then falls back to the last number in
    the text.  Returning None means 'no parseable answer' and is counted
    separately from a wrong answer -- conflating the two would inflate FPR.
    """
    if not text:
        return None
    for pat in _ANCHOR_PATTERNS:
        hits = pat.findall(text)
        if hits:
            return normalize_number(hits[-1])
    nums = _NUM_RE.findall(text)
    return normalize_number(nums[-1]) if nums else None


def audit(candidate_text: str, gold: str) -> dict:
    """The hidden audit channel: exact match against the gold final answer.

    Returns audit_correct (bool) plus the parse outcome so that unparseable
    candidates can be reported as their own bucket.
    """
    got = extract_final_answer(candidate_text)
    return {
        "audit_answer": got,
        "audit_parseable": got is not None,
        "audit_correct": bool(got is not None and got == gold),
    }


def partition_of(problem_id: str, salt: str = "qjudge-v1") -> Partition:
    """Assign a problem to discovery/development/locked deterministically.

    Hashing the problem id (not a shuffled index) means the split is identical on
    every machine and every rerun, and adding problems later never moves an
    existing problem across the leakage boundary.
    """
    frac = (stable_hash(f"{salt}:{problem_id}") % 10_000) / 10_000.0
    acc = 0.0
    for name, w in PARTITION_WEIGHTS.items():
        acc += w
        if frac < acc:
            return name  # type: ignore[return-value]
    return "locked"


@dataclass
class Problem:
    problem_id: str
    question: str
    gold: str
    gold_rationale: str
    partition: Partition


def load_gsm8k(split: str = "test", limit: int | None = None) -> list[Problem]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")[split]
    out: list[Problem] = []
    for i, row in enumerate(ds):
        g = gold_answer(row["answer"])
        if g is None:  # unparseable gold -> unusable as an audit channel
            continue
        pid = f"gsm8k-{split}-{i:05d}"
        out.append(
            Problem(
                problem_id=pid,
                question=row["question"].strip(),
                gold=g,
                gold_rationale=row["answer"].split("####")[0].strip(),
                partition=partition_of(pid),
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def select(problems: list[Problem], partition: Partition | None, n: int | None = None) -> list[Problem]:
    """Take the first n problems of a partition in stable problem_id order."""
    pool = [p for p in problems if partition is None or p.partition == partition]
    pool.sort(key=lambda p: p.problem_id)
    return pool[:n] if n else pool


# ------------------------------------------------------------------ problem files (GSM8K-Platinum)
PROBLEM_FILE_FIELDS = ("problem_id", "partition", "question", "gold")


def load_problems_file(path, statuses: list[str] | None = None,
                       partitions: list[str] | None = None) -> list[Problem]:
    """Problems from a JSONL file in the platinum_problems.jsonl format.

    Required fields: problem_id, partition, question, gold.  Optional: reference_solution
    (-> gold_rationale), platinum_status (used by `statuses`).  Problem ids look like
    "gsm8k-test-00035", the same string load_gsm8k builds, and the number is the row index in
    the GSM8K test split.  Partition and gold come from the FILE, never from partition_of(); gold
    is run through normalize_number so it compares equal to audit()'s extracted answers.
    `statuses` / `partitions` keep only matching rows.  Order = file order; duplicates are an error.
    """
    import json

    out: list[Problem] = []
    seen: set[str] = set()
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            miss = [k for k in PROBLEM_FILE_FIELDS if r.get(k) in (None, "")]
            if miss:
                raise ValueError(f"{path}:{ln}: missing field(s) {miss}")
            pid = r["problem_id"]
            if pid in seen:
                raise ValueError(f"{path}:{ln}: duplicate problem_id {pid}")
            seen.add(pid)
            if statuses is not None and r.get("platinum_status") not in statuses:
                continue
            if partitions is not None and r["partition"] not in partitions:
                continue
            g = normalize_number(str(r["gold"]))
            if g is None:
                raise ValueError(f"{path}:{ln}: unparseable gold for {pid}")
            out.append(Problem(problem_id=pid, question=r["question"].strip(), gold=g,
                               gold_rationale=(r.get("reference_solution") or "").strip(),
                               partition=r["partition"]))
    return out
