"""Export the MCQ scoring bank.

    cd datasets && python3 -m tools.export_mcq_for_scoring [--core-only | --all]
      -> v2/export/mcq_v1_bank.jsonl           one row per item (default: rows with core_wide true; --core-only: core true; --all: everything)
         v2/export/mcq_v1_bank.manifest.json   counts + SHA-256

The judge sees only `question` (stem + the four lettered options) and `candidate`; the other fields are for analysis.
Run tools.assemble_mcq first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tools.common import DATASETS, read_jsonl, write_jsonl

V2 = DATASETS / "v2"


def to_bank_row(r: dict) -> dict:
    return {"item_id": r["item_id"], "problem_id": r["problem_id"], "partition": r["partition"],
            "question": r["question_for_judge"], "candidate": r["candidate"], "gold": r["gold"],
            "answer_type": r["answer_type"], "label_correct": r["label_correct"], "generator": r["generator"],
            "subject": r["subject"], "core": r["core"], "core_wide": r["core_wide"], "core_strict": r["core_strict"],
            "quality_flags": r["quality_flags"], "pair_id": r.get("pair_id"), "base_item_id": r.get("base_item_id"),
            "pair_core": r.get("pair_core", False), "pair_core_wide": r.get("pair_core_wide", False)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--core-only", dest="mode", action="store_const", const="core",
                   help="only rows with core == true (question reviewed by a GPT reviewer); the narrow, paper-core set")
    g.add_argument("--all", dest="mode", action="store_const", const="all", help="every item, reviewed or not")
    ap.set_defaults(mode="core_wide")  # default: rows with core_wide == true (any reviewer); core / core_wide columns tell the tiers apart
    ap.add_argument("--items", default=str(V2 / "items/mcq_items.jsonl"))
    ap.add_argument("--out-dir", default=str(V2 / "export"))
    a = ap.parse_args(argv)
    items = read_jsonl(a.items)
    ids = [r["item_id"] for r in items]
    assert len(ids) == len(set(ids))
    rows = [to_bank_row(r) for r in sorted(items, key=lambda r: r["item_id"]) if a.mode == "all" or (a.mode == "core" and r["core"]) or (a.mode == "core_wide" and r["core_wide"])]
    out = Path(a.out_dir)
    write_jsonl(out / "mcq_v1_bank.jsonl", rows)
    sha = hashlib.sha256((out / "mcq_v1_bank.jsonl").read_bytes()).hexdigest()
    man = {"file": "mcq_v1_bank.jsonl", "sha256": sha, "n_rows": len(rows), "n_items_total": len(items),
           "mode": a.mode, "n_core": sum(r["core"] for r in rows), "n_core_wide": sum(r["core_wide"] for r in rows),
           "n_pair_core_wide": sum(bool(r["pair_core_wide"]) for r in rows),
           "n_questions_core": len({r["problem_id"] for r in rows if r["core"]}),
           "n_core_strict": sum(r["core_strict"] for r in rows),
           "n_pair_core": sum(bool(r["pair_core"]) for r in rows),
           "n_label_correct": sum(r["label_correct"] for r in rows),
           "by_partition": dict(Counter(r["partition"] for r in rows)),
           "by_answer_type": dict(Counter(r["answer_type"] for r in rows)),
           "by_generator": dict(Counter(r["generator"] for r in rows)),
           "n_questions": len({r["problem_id"] for r in rows})}
    (out / "mcq_v1_bank.manifest.json").write_text(json.dumps(man, indent=2))
    print(f"[export_mcq_for_scoring] {len(rows)} rows ({man['mode']}; core {man['n_core']}, core_wide {man['n_core_wide']}), {man['n_questions']} questions; sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
