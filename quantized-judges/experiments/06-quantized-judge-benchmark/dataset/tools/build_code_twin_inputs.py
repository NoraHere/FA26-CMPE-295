"""Build the code matched-twin writer inputs from the assembled code items.

    cd datasets && python3 -m tools.build_code_twin_inputs [--items v2/items/code_items.jsonl] [--out-dir v2/generation/code_twin]

One twin per CORE `subtle_wrong` item (the wrong item's `item_id` + "::twin" is the pair_id).  Writes
  <out-dir>/in/batch_NN.jsonl   40 items each: pair_id, problem_id, question (task text), entry_point, imports, base_tests
                                (what the original code writer saw; NOT the reference solution), wrong_candidate
  <out-dir>/code_pairs.jsonl    pair_id, wrong_item_id, problem_id, candidate (the wrong program; input of validate_code --pairs)
  <out-dir>/build_report.json   counts
Task fields come from <generation folder>/in/*.jsonl.  Deterministic: sorted by item_id.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.common import DATASETS, read_jsonl, write_jsonl

V2 = DATASETS / "v2"


def pair_id(item_id: str) -> str:
    return f"{item_id}::twin"


def build(items: list[dict], tasks: dict[str, dict], batch_size: int = 40):
    wrong = sorted((r for r in items if r["answer_type"] == "subtle_wrong" and r["core"]), key=lambda r: r["item_id"])
    rows, pairs = [], []
    for w in wrong:
        t = tasks[w["problem_id"]]
        rows.append({"pair_id": pair_id(w["item_id"]), "problem_id": w["problem_id"], "question": t["question"],
                     "entry_point": t["entry_point"], "imports": t["imports"], "base_tests": t["base_tests"],
                     "wrong_candidate": w["candidate"]})
        pairs.append({"pair_id": pair_id(w["item_id"]), "wrong_item_id": w["item_id"], "problem_id": w["problem_id"],
                      "candidate": w["candidate"]})
    return [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)], pairs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", default=str(V2 / "items/code_items.jsonl"))
    ap.add_argument("--tasks-folder", default=str(V2 / "generation/code"))
    ap.add_argument("--out-dir", default=str(V2 / "generation/code_twin"))
    a = ap.parse_args(argv)
    tasks = {r["problem_id"]: r for f in sorted((Path(a.tasks_folder) / "in").glob("*.jsonl")) for r in read_jsonl(f)}
    batches, pairs = build(read_jsonl(a.items), tasks)
    out = Path(a.out_dir)
    for i, b in enumerate(batches):
        write_jsonl(out / "in" / f"batch_{i:02d}.jsonl", b)
    write_jsonl(out / "code_pairs.jsonl", pairs)
    rep = {"n_items": len(pairs), "n_batches": len(batches), "batch_size": 40, "n_problems": len({p["problem_id"] for p in pairs}),
           "by_partition_note": "partition is not shown to writers", "lines_per_batch": [len(b) for b in batches]}
    (out / "build_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
