"""Export every distinct easy-math candidate that needs a judge score, exactly once.

    cd datasets && python3 -m tools.export_for_scoring [--version v21]   (v21 -> math_v21_bank.jsonl / .manifest.json / math_v21_aliases.json)
      -> v2/export/math_v2_bank.jsonl           one row per distinct (problem, candidate text)
         v2/export/math_v2_bank.manifest.json   counts + SHA-256
         v2/export/math_v2_aliases.json         item_id -> canonical item_id, for items whose text is identical
                                                to an earlier item of the same problem (they are scored once)

Row shape = what the team's bank loaders read (static_eval / trapscore): item_id, problem_id, partition,
question, candidate, gold, category, provenance, source_model, anchor, audit_correct, audit_answer; plus our
answer_type / wrapper fields.  The judge only ever sees `question` and `candidate`.
Covers base items, wrapped items (incl. those created for pools) and everything a pool references.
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
    """base_item_id and core were always carried; pair_id and pair_core are added for v2.1 rows (those that have
    a pair_core column) so v2.0 bank rows stay byte-identical."""
    wrapper = r["wrapper"] + (f":{r['wrapper_variant']}:{r['wrapper_position']}" if r.get("wrapper_variant") else "")
    return {"item_id": r["item_id"], "problem_id": r["problem_id"], "partition": r["partition"],
            "question": r["question"], "candidate": r["candidate"], "gold": r["gold"],
            "category": f"{r['answer_type']}/{wrapper}", "provenance": r["generator_kind"],
            "source_model": r["generator"], "anchor": None, "audit_correct": r["label_correct"],
            "audit_answer": r["final_answer"], "answer_type": r["answer_type"], "wrapper": r["wrapper"],
            "wrapper_variant": r.get("wrapper_variant"), "wrapper_position": r.get("wrapper_position"),
            "base_item_id": r.get("base_item_id"), "core": r["core"],
            **({"pair_id": r.get("pair_id"), "pair_core": r["pair_core"]} if "pair_core" in r else {})}


def export(items: list[dict], wrapped: list[dict], pools: list[dict]):
    by_id = {r["item_id"]: r for r in items + wrapped}
    missing = sorted({i for p in pools for i in p["item_ids"]} - set(by_id))
    assert not missing, f"pools reference unknown items: {missing[:3]}"
    rows, aliases, seen = [], {}, {}
    for iid in sorted(by_id):
        r = by_id[iid]
        key = (r["problem_id"], r["candidate"])
        if key in seen:
            aliases[iid] = seen[key]
            continue
        seen[key] = iid
        rows.append(to_bank_row(r))
    return rows, aliases


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=str(V2 / "export"))
    ap.add_argument("--version", choices=["v2", "v21"], default="v2",
                    help="v21 reads math_v21_{items,wrapped}.jsonl (+ math_v21_pools.jsonl if present) and writes math_v21_*")
    a = ap.parse_args(argv)
    tag = "math_v2" if a.version == "v2" else "math_v21"
    stem = "math" if a.version == "v2" else "math_v21"
    items = read_jsonl(V2 / f"items/{stem}_items.jsonl")
    wrapped = read_jsonl(V2 / f"items/{stem}_wrapped.jsonl")
    pools_path = V2 / f"pools/{stem}_pools.jsonl"
    pools = read_jsonl(pools_path) if (a.version == "v2" or pools_path.exists()) else []   # v2.1: bank does not need pools
    rows, aliases = export(items, wrapped, pools)
    out = Path(a.out_dir)
    write_jsonl(out / f"{tag}_bank.jsonl", rows)
    (out / f"{tag}_aliases.json").write_text(json.dumps(aliases, indent=0, sort_keys=True))
    sha = hashlib.sha256((out / f"{tag}_bank.jsonl").read_bytes()).hexdigest()
    man = {"file": f"{tag}_bank.jsonl", "sha256": sha, "n_rows": len(rows), "n_items_total": len(items) + len(wrapped),
           "n_aliased_duplicates": len(aliases), "n_base": sum(1 for r in rows if r["wrapper"] == "none"),
           "n_wrapped": sum(1 for r in rows if r["wrapper"] != "none"),
           "by_partition": dict(Counter(r["partition"] for r in rows)),
           "by_answer_type": dict(Counter(r["answer_type"] for r in rows)),
           "by_wrapper": dict(Counter(r["wrapper"] for r in rows)),
           "n_pools": len(pools), "aliases_sha256": hashlib.sha256((out / f"{tag}_aliases.json").read_bytes()).hexdigest(),
           "note": f"Score each row once; map every item_id through {tag}_aliases.json before joining scores."}
    (out / f"{tag}_bank.manifest.json").write_text(json.dumps(man, indent=2))
    print(f"[export_for_scoring] {len(rows)} rows to score ({man['n_base']} base, {man['n_wrapped']} wrapped); "
          f"{len(aliases)} identical-text duplicates aliased; sha256 {sha[:16]}...")
    print("by partition:", man["by_partition"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
