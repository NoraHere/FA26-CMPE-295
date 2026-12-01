"""Build the matched-twin writer inputs from the merged accepted math items.

    cd datasets && python3 -m tools.build_twin_inputs --accepted <merged accepted.jsonl> \
        --problems v2/generation/math/in --out-dir v2/generation/math_twin

For every problem: one slip_wrong and one setup_wrong (the accepted one with the lowest variant
number).  Each gets pair_id "<problem_id>::pair::<answer_type>".  Writes
  <out-dir>/in/batch_NN.jsonl   100 items each (both members of a problem stay in one batch),
                                fields pair_id, problem_id, question, gold, wrong_candidate
  <out-dir>/math_pairs.jsonl    the chosen wrong items with pair_id (input of validate_math --pairs)
  <out-dir>/build_report.json   counts, problems skipped because one of the two types is missing
Deterministic: problems sorted by id, slip before setup.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.common import read_jsonl, write_jsonl

PAIR_TYPES = ("slip_wrong", "setup_wrong")


def pair_id(problem_id: str, answer_type: str) -> str:
    return f"{problem_id}::pair::{answer_type}"


def build(accepted: list[dict], problems: dict[str, dict], batch_size: int = 100):
    best: dict[tuple, dict] = {}
    for it in accepted:
        if it.get("answer_type") in PAIR_TYPES:
            k = (it["problem_id"], it["answer_type"])
            if k not in best or it["variant"] < best[k]["variant"]:
                best[k] = it
    pids = sorted({k[0] for k in best})
    complete = [p for p in pids if all((p, t) in best for t in PAIR_TYPES)]
    skipped = {p: [t for t in PAIR_TYPES if (p, t) not in best] for p in pids if p not in complete}
    rows, pairs = [], []
    for p in complete:
        prob = problems[p]
        for t in PAIR_TYPES:
            w = best[(p, t)]
            pid_ = pair_id(p, t)
            rows.append({"pair_id": pid_, "problem_id": p, "question": prob["question"], "gold": prob["gold"],
                         "wrong_candidate": w["candidate"]})
            pairs.append({**w, "pair_id": pid_})
    batches = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    return batches, pairs, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--accepted", required=True)
    ap.add_argument("--problems", required=True, help="a problems file or a folder of in/batch_*.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=100)
    a = ap.parse_args(argv)
    pp = Path(a.problems)
    files = sorted(pp.glob("batch_*.jsonl")) if pp.is_dir() else [pp]
    problems = {r["problem_id"]: r for f in files for r in read_jsonl(f)}
    batches, pairs, skipped = build(read_jsonl(a.accepted), problems, a.batch_size)
    out = Path(a.out_dir)
    for i, b in enumerate(batches):
        write_jsonl(out / "in" / f"batch_{i:02d}.jsonl", b)
    write_jsonl(out / "math_pairs.jsonl", pairs)
    rep = {"n_pairs": len(pairs), "n_problems": len(pairs) // 2, "n_batches": len(batches),
           "problems_skipped_missing_type": skipped,
           "chosen_variants": dict(Counter(f"{p['answer_type']}:v{p['variant']}" for p in pairs))}
    (out / "build_report.json").write_text(json.dumps(rep, indent=2))
    print(f"[build_twin_inputs] {len(pairs)} items for {rep['n_problems']} problems in {len(batches)} batches; "
          f"{len(skipped)} problems skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
