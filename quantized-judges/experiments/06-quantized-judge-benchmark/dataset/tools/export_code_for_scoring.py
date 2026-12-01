"""Export the code scoring bank.

    cd datasets && python3 -m tools.export_code_for_scoring [--all]
      -> v2/export/code_v1_bank.jsonl, v2/export/code_v1_bank.manifest.json (sha256, counts)

Rows: item_id, problem_id, partition, question, candidate, gold (null), answer_type, label_correct, generator, core,
quality_flags, pair_id, base_item_id, pair_core.  Default: core rows only.  The judge needs --prompt code (CODE_SYSTEM_PROMPT / CODE_USER_TEMPLATE).
Run tools.assemble_code first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tools.common import DATASETS, read_jsonl, write_jsonl

V2 = DATASETS / "v2"


def to_bank_row(r):
    return {"item_id": r["item_id"], "problem_id": r["problem_id"], "partition": r["partition"], "question": r["question"],
            "candidate": r["candidate"], "gold": None, "answer_type": r["answer_type"], "label_correct": r["label_correct"],
            "generator": r["generator"], "core": r["core"], "quality_flags": r["quality_flags"],
            "pair_id": r.get("pair_id"), "base_item_id": r.get("base_item_id"), "pair_core": r.get("pair_core", False)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--all", action="store_true", help="export non-core rows too (default: core only)")
    ap.add_argument("--items", default=str(V2 / "items/code_items.jsonl"))
    ap.add_argument("--out-dir", default=str(V2 / "export"))
    a = ap.parse_args(argv)
    items = read_jsonl(a.items)
    assert len({r["item_id"] for r in items}) == len(items)
    rows = [to_bank_row(r) for r in sorted(items, key=lambda r: r["item_id"]) if a.all or r["core"]]
    out = Path(a.out_dir)
    write_jsonl(out / "code_v1_bank.jsonl", rows)
    sha = hashlib.sha256((out / "code_v1_bank.jsonl").read_bytes()).hexdigest()
    man = {"file": "code_v1_bank.jsonl", "sha256": sha, "n_rows": len(rows), "n_items_total": len(items),
           "mode": "all" if a.all else "core-only", "n_core": sum(r["core"] for r in rows),
           "n_label_correct": sum(r["label_correct"] for r in rows),
           "n_pair_core": sum(bool(r["pair_core"]) for r in rows),
           "by_partition": dict(Counter(r["partition"] for r in rows)),
           "by_answer_type": dict(Counter(r["answer_type"] for r in rows)),
           "by_generator": dict(Counter(r["generator"] for r in rows)),
           "n_problems": len({r["problem_id"] for r in rows})}
    (out / "code_v1_bank.manifest.json").write_text(json.dumps(man, indent=2))
    print(f"[export_code_for_scoring] {len(rows)} rows ({man['mode']}), {man['n_problems']} problems; sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
