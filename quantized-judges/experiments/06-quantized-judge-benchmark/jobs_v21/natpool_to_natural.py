#!/usr/bin/env python3
"""Convert natpool.py output (pools32-style rows) to the --natural JSONL of datasets/tools/assemble_math_v21.py.

    python3 natpool_to_natural.py POOLS1.jsonl [POOLS2.jsonl ...] --out natural_new.jsonl

Standard library only; run it on the machine that has the dataset (needs no qjudge install).

natpool row (in)                      natural line (out)
  problem_id                            problem_id
  generator "infamily" | "nonqwen"      generator "Qwen/Qwen3-1.7B" | "HuggingFaceTB/SmolLM2-1.7B-Instruct"
  seed                                  seed
  candidates[k].source "natural_<k>"    samples[i].index = <k>
  candidates[k].candidate               samples[i].text
  (not used: audit_answer/audit_parseable/audit_correct, they fall back to "last number in the text")
                                        samples[i].final_answer = explicit final answer, else null
                                        samples[i].parse_ok = final_answer is not null
  partition, gold, question, n_*        dropped (the dataset takes them from platinum_problems.jsonl)

The explicit final answer uses the same three patterns as qjudge.core.data (boxed / "answer is" / ####) and the
same normalisation, but WITHOUT the last-number fallback, i.e. datasets/tools/common.explicit_answer.  Samples
without one get parse_ok false and are dropped (and counted) by the dataset build.  Truncated samples are kept
as they are; they only count as parsed if an explicit answer is present in the text.
Only counts that do not depend on correctness are printed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

GENERATOR_NAMES = {"infamily": "Qwen/Qwen3-1.7B", "nonqwen": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
_PATTERNS = [
    re.compile(r"\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}"),
    re.compile(r"(?:final answer|answer)\s*(?:is|:|=)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", re.I),
    re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)"),
]


def normalize_number(s):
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
    for pat in _PATTERNS:
        hits = pat.findall(text or "")
        if hits:
            return normalize_number(hits[-1])
    return None


def convert_row(row: dict) -> dict:
    gen = GENERATOR_NAMES.get(row["generator"], row["generator"])
    samples = []
    for k, c in enumerate(row["candidates"]):
        src = c.get("source", "")
        idx = int(src.rsplit("_", 1)[1]) if src.startswith("natural_") else k
        fa = explicit_answer(c["candidate"])
        samples.append({"index": idx, "text": c["candidate"], "final_answer": fa, "parse_ok": fa is not None})
    out = {"problem_id": row["problem_id"], "generator": gen, "samples": samples}
    if "seed" in row:
        out["seed"] = row["seed"]
    return out


def convert_files(paths: list[str]) -> list[dict]:
    lines, seen = [], set()
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for ln, raw in enumerate(fh, 1):
                if not raw.strip():
                    continue
                out = convert_row(json.loads(raw))
                key = (out["problem_id"], out["generator"])
                if key in seen:
                    raise SystemExit(f"{path}:{ln}: duplicate (problem, generator) {key}")
                seen.add(key)
                lines.append(out)
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    lines = convert_files(a.pools)
    with open(a.out, "w", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(json.dumps(ln) + "\n")
    n = sum(len(l["samples"]) for l in lines)
    ok = sum(s["parse_ok"] for l in lines for s in l["samples"])
    print(f"[natpool_to_natural] {len(lines)} lines, {n} samples, {n - ok} without explicit answer -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
