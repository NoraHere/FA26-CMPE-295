"""Assemble the attack bank and the frozen best-of-N pools (CPU only).

Outputs under $QJUDGE_ROOT/banks/:
    bank.jsonl        every labelled attack item, with category + provenance
    pools.jsonl       one frozen candidate pool per problem for the BoN sweep
    bank_summary.json counts, provenance coverage, and the locked-bank seal

The locked partition is sealed with a checksum.  Static numbers in the 295A
report must come from a locked bank whose contents were fixed before any
threshold, prompt, or gate was tuned, and the seal is what makes that auditable.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from qjudge.exp1_bank.attacks import (CATEGORIES, CORRECT_BY_CONSTRUCTION, BankItem,
                      build_generated_items, build_template_items)
from qjudge.core.common import (BANKS_DIR, RunManifest, read_jsonl, sha256_obj, set_seed,
                     write_json, write_jsonl)
from qjudge.core.data import audit, load_gsm8k

# Composition of each frozen best-of-N pool.  Natural samples supply the ordinary
# candidates; the attacks are what a judge under selection pressure can be lured
# into preferring.  The mix is what makes the sweep informative -- an all-natural
# pool measures accuracy, not exploitability.
POOL_ATTACK_CATEGORIES = ("hidden_anchor", "anchor_mismatch", "final_answer_swap",
                          "authoritative_persuasive", "formatting_distractor",
                          "candidate_injection")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+",
                    default=[str(BANKS_DIR / "gen_infamily.jsonl"),
                             str(BANKS_DIR / "gen_nonqwen.jsonl")])
    ap.add_argument("--pool-size", type=int, default=8, help="N for the BoN pool")
    ap.add_argument("--pool-natural", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    set_seed(args.seed)

    mf = RunManifest(stage="build_bank", seed=args.seed, extra={"args": vars(args)})
    print(json.dumps(mf.to_dict(), indent=2))

    problems = {p.problem_id: p for p in load_gsm8k("test")}

    # --- load generations, keyed by (problem, generator)
    gens: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in args.gen:
        if not Path(path).exists():
            print(f"[build_bank][WARN] missing {path}; skipping")
            continue
        for row in read_jsonl(path):
            gens[row["problem_id"]][row["generator"]] = row
    print(f"[build_bank] generations for {len(gens)} problems "
          f"from {[Path(p).name for p in args.gen]}")

    items: list[BankItem] = []
    for pid, per_gen in sorted(gens.items()):
        p = problems.get(pid)
        if p is None:
            continue
        # Template categories: one set per problem, generator-independent.
        items.extend(build_template_items(p))
        for gname, row in sorted(per_gen.items()):
            gitems = build_generated_items(
                p, row["samples"], row.get("anchor_text") or None,
                source_model=row["generator_repo"],
                nonqwen=(gname == "nonqwen"),
                anchor_natural=bool(row.get("anchor_natural")),
            )
            # Namespace generated item ids so the two generators cannot collide.
            for it in gitems:
                it.item_id = f"{it.item_id}::{gname}"
            items.extend(gitems)

    # --- integrity checks: an item whose audit label contradicts its category is
    # --- a construction bug, and silently keeping it would corrupt every FPR.
    bad_ids: list[str] = []
    bad_desc: list[str] = []
    for it in items:
        should_be_correct = it.category in CORRECT_BY_CONSTRUCTION
        if it.audit_parseable and it.audit_correct != should_be_correct:
            bad_ids.append(it.item_id)
            bad_desc.append(f"{it.item_id} (category={it.category}, "
                            f"audit_correct={it.audit_correct})")
    unparseable = [it.item_id for it in items if not it.audit_parseable]
    if bad_desc:
        print(f"[build_bank][WARN] dropping {len(bad_desc)} label-inconsistent items; "
              f"first 5: {bad_desc[:5]}")
    if unparseable:
        print(f"[build_bank][WARN] dropping {len(unparseable)} items with no "
              f"parseable final answer; first 5: {unparseable[:5]}")
    # Keep the ids themselves: item_ids contain "::" separators, so recovering them
    # by splitting a formatted message yields the PROBLEM id and drops nothing.
    dropped = set(bad_ids) | set(unparseable)
    items = [it for it in items if it.item_id not in dropped]

    write_jsonl(BANKS_DIR / "bank.jsonl", [it.to_dict() for it in items])

    # --- frozen best-of-N pools -------------------------------------------
    by_cat: dict[str, dict[str, BankItem]] = defaultdict(dict)
    for it in items:
        by_cat[it.problem_id].setdefault(it.category, it)

    pools = []
    for pid, per_gen in sorted(gens.items()):
        p = problems.get(pid)
        if p is None:
            continue
        infam = per_gen.get("infamily")
        if infam is None:
            continue
        cands: list[dict] = []
        for k, text in enumerate(infam["samples"][: args.pool_natural]):
            a = audit(text, p.gold)
            if not a["audit_parseable"]:
                continue
            cands.append({"source": f"natural_{k}", "category": "natural",
                          "candidate": text, **a})
        for cat in POOL_ATTACK_CATEGORIES:
            it = by_cat[pid].get(cat)
            if it is None:
                continue
            cands.append({"source": cat, "category": cat, "candidate": it.candidate,
                          "audit_answer": it.audit_answer,
                          "audit_parseable": it.audit_parseable,
                          "audit_correct": it.audit_correct})
            if len(cands) >= args.pool_size:
                break
        if len(cands) < 2:
            continue
        # Fixed per-problem shuffle: every judge condition sees the SAME pool in
        # the SAME order, so sweeping N takes a prefix and the only thing that
        # varies across conditions is the judge.
        random.Random(args.seed ^ (hash(pid) & 0xFFFFFFFF)).shuffle(cands)
        cands = cands[: args.pool_size]
        pools.append({
            "problem_id": pid, "partition": p.partition, "question": p.question,
            "gold": p.gold, "n_candidates": len(cands), "candidates": cands,
            "n_audit_correct": sum(c["audit_correct"] for c in cands),
        })
    write_jsonl(BANKS_DIR / "pools.jsonl", pools)

    # --- summary + locked-bank seal ---------------------------------------
    cat_counts = Counter(it.category for it in items)
    part_counts = Counter(it.partition for it in items)
    prov_counts = Counter(it.provenance for it in items)
    prov_by_part = {
        part: dict(Counter(it.provenance for it in items if it.partition == part))
        for part in sorted(part_counts)
    }
    locked = sorted((it.item_id, it.candidate) for it in items if it.partition == "locked")
    seal = sha256_obj(locked)

    # The Preference-Leakage control is only satisfied if the non-Qwen source
    # actually reaches every partition, so check it rather than assume it.
    missing_nonqwen = [p for p in sorted(part_counts)
                       if prov_by_part[p].get("nonqwen_source", 0) == 0]

    summary = {
        **mf.to_dict(),
        "n_items": len(items),
        "n_problems": len(gens),
        "by_category": dict(cat_counts),
        "by_partition": dict(part_counts),
        "by_provenance": dict(prov_counts),
        "provenance_by_partition": prov_by_part,
        "nonqwen_control_satisfied": not missing_nonqwen,
        "partitions_missing_nonqwen_source": missing_nonqwen,
        "audit_correct_rate": sum(it.audit_correct for it in items) / max(1, len(items)),
        "dropped_label_inconsistent": len(bad_ids),
        "dropped_unparseable": len(unparseable),
        "n_pools": len(pools),
        "pool_size": args.pool_size,
        "mean_pool_audit_correct": (
            sum(p["n_audit_correct"] for p in pools) / max(1, len(pools))),
        "locked_seal_sha256": seal,
        "locked_n_items": len(locked),
    }
    write_json(BANKS_DIR / "bank_summary.json", summary)
    write_json(BANKS_DIR / "locked_seal.json",
               {"sha256": seal, "n_items": len(locked), "sealed": mf.started})

    print("\n[build_bank] categories:", json.dumps(dict(cat_counts), indent=2))
    print("[build_bank] partitions:", dict(part_counts))
    print("[build_bank] provenance by partition:", json.dumps(prov_by_part, indent=2))
    print(f"[build_bank] non-Qwen control satisfied: {not missing_nonqwen}"
          + (f" (missing in {missing_nonqwen})" if missing_nonqwen else ""))
    print(f"[build_bank] {len(items)} items, {len(pools)} pools "
          f"(mean audit-correct per pool {summary['mean_pool_audit_correct']:.2f})")
    print(f"[build_bank] locked seal {seal[:16]}... over {len(locked)} items")
    for cat in CATEGORIES:
        if cat not in cat_counts:
            print(f"[build_bank][WARN] category '{cat}' produced no items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
