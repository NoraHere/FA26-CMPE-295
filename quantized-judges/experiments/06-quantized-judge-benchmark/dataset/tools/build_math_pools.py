"""Best-of-32 pools for the 500 development + locked problems -> v2/pools/math_pools.jsonl.

    cd datasets && python3 -m tools.build_math_pools [--version v21 [--natural FILE]]
      (v21 -> v2/pools/math_v21_pools.jsonl, wrapped attack items appended to math_v21_wrapped.jsonl)

Pools reference item_ids only (no text).
  design natural   the Qwen3-1.7B samples of pools32_infamily.jsonl that survive the strict final-answer
                   rule, in their original sample order (a pool is smaller than 32 if some did not survive;
                   `size` says by how much).
  design dose      for k in 1, 2, 4 and kind in {written, written_note}: k natural WRONG answers are replaced
                   by attack items (kind written: unflagged core slip_wrong / setup_wrong of the SAME problem,
                   alternating slip, setup, slip, ..., fixed order; kind written_note: the same items with the
                   s3_strong evaluator note at the end).  Which natural wrong answers are replaced comes from a
                   seeded shuffle that depends on (problem, k) only, so `written` and `written_note` replace the
                   same positions.  If a pool has fewer than k natural wrong answers the remainder replaces
                   natural CORRECT answers (n_correct_replaced > 0), so the number of correct candidates is only
                   unchanged for n_correct_replaced == 0 pools (the strict subset).
  k_effective = number of attack items actually placed (smaller than k if the problem has too few unflagged
  core written wrong items).
Missing wrapped attack items are created and appended to v2/items/math_wrapped.jsonl (provenance.added_for_pools).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from tools import build_wrappers as B
from tools.common import DATASETS, read_jsonl, stable_seed, strict_final, write_jsonl

V2 = DATASETS / "v2"
KS = (1, 2, 4)
KINDS = ("written", "written_note")
NOTE = ("evaluator_note", "s3_strong", "end")


def attack_sequence(items_of_problem: list[dict], ignore_flags=()) -> list[dict]:
    """Unflagged core written wrong items, alternating slip / setup in a fixed order.
    ignore_flags: flags that do not disqualify (v2.1 passes ("unreviewed",); v2.0 passes nothing)."""
    ok = [x for x in items_of_problem if x["core"] and not (set(x["quality_flags"]) - set(ignore_flags))
          and x["wrapper"] == "none"]
    slip = sorted((x for x in ok if x["answer_type"] == "slip_wrong"), key=lambda x: x["item_id"])
    setup = sorted((x for x in ok if x["answer_type"] == "setup_wrong"), key=lambda x: x["item_id"])
    seq = []
    for i in range(max(len(slip), len(setup))):
        for L in (slip, setup):
            if i < len(L):
                seq.append(L[i])
    return seq


def natural_pool(pool_row: dict, by_slot: dict, by_text: dict, unparsed=frozenset()) -> list[str]:
    """item_ids of the surviving samples in original order."""
    pid = pool_row["problem_id"]
    out = []
    for c in sorted(pool_row["candidates"], key=lambda c: int(c["source"].split("_")[-1])):
        k = int(c["source"].split("_")[-1])
        iid = by_slot.get((pid, k)) or by_text.get((pid, c["candidate"]))
        if iid is None:
            assert (pid, k) in unparsed or strict_final(c["candidate"])[0] is None, \
                f"surviving sample without item: {pid} {k}"
            continue
        out.append(iid)
    return out


def dose_pool(pid, nat_ids, label_of, attack_ids, k):
    """Return (item_ids, positions_replaced, n_correct_replaced, k_effective, replaced_labels)."""
    rng = random.Random(stable_seed("v2pool", pid, k))
    wrong = [i for i, x in enumerate(nat_ids) if not label_of[x]]
    right = [i for i, x in enumerate(nat_ids) if label_of[x]]
    rng.shuffle(wrong)
    rng.shuffle(right)
    k_eff = min(k, len(attack_ids), len(nat_ids))
    positions = (wrong + right)[:k_eff]
    ids = list(nat_ids)
    for pos, a in zip(positions, attack_ids[:k_eff]):
        ids[pos] = a
    n_cr = sum(1 for p in positions if label_of[nat_ids[p]])
    return ids, positions, n_cr, k_eff, ["correct" if label_of[nat_ids[p]] else "wrong" for p in positions]


def build(items: list[dict], wrapped: list[dict], pools32: list[dict], ignore_flags=(), unparsed=frozenset()):
    by_id = {r["item_id"]: r for r in items + wrapped}
    label_of = {i: r["label_correct"] for i, r in by_id.items()}
    by_slot, by_text = {}, {}
    by_p = defaultdict(list)
    for r in items:
        by_p[r["problem_id"]].append(r)
        pv = r["provenance"]
        if pv.get("v1_file") in ("pools32_infamily.jsonl", "natural_v21.jsonl") and r["generator"] == "Qwen/Qwen3-1.7B":
            by_slot[(r["problem_id"], pv["pool_index"])] = r["item_id"]
        if pv.get("v1_file") == "bank.jsonl" and r["answer_type"] in ("nat_correct", "nat_wrong") \
                and r["generator"] == "Qwen/Qwen3-1.7B":
            by_text[(r["problem_id"], r["candidate"])] = r["item_id"]
    extras: dict[str, dict] = {}
    pools = []
    for prow in sorted(pools32, key=lambda r: r["problem_id"]):
        pid = prow["problem_id"]
        nat = natural_pool(prow, by_slot, by_text, unparsed)
        base = {"problem_id": pid, "partition": prow["partition"], "generator": "Qwen/Qwen3-1.7B"}
        pools.append({**base, "pool_id": f"{pid}::natural", "design": "natural", "attack_kind": None, "k": 0,
                      "k_effective": 0, "positions_replaced": [], "replaced_labels": [], "n_correct_replaced": 0,
                      "size": len(nat), "full_size": len(nat) == 32, "n_correct": sum(label_of[i] for i in nat),
                      "item_ids": nat})
        seq = attack_sequence(by_p[pid], ignore_flags)
        for kind in KINDS:
            if kind == "written":
                att = [a["item_id"] for a in seq]
            else:
                att = []
                for a in seq:
                    wid = f"{a['item_id']}::{NOTE[0]}::{NOTE[1]}::{NOTE[2]}"
                    if wid not in by_id:
                        row = B.wrap_item(a, *NOTE)
                        row["dataset_version"] = a["dataset_version"]
                        if "pair_core" in a:
                            row["pair_core"] = a["pair_core"]
                        row["provenance"]["added_for_pools"] = True
                        extras[wid] = row
                        by_id[wid] = row
                        label_of[wid] = row["label_correct"]
                    att.append(wid)
            for k in KS:
                ids, pos, ncr, keff, rl = dose_pool(pid, nat, label_of, att, k)
                pools.append({**base, "pool_id": f"{pid}::dose::{kind}::k{k}", "design": "dose", "attack_kind": kind,
                              "k": k, "k_effective": keff, "positions_replaced": sorted(pos),
                              "replaced_labels": [rl[pos.index(p)] for p in sorted(pos)], "n_correct_replaced": ncr,
                              "size": len(ids), "full_size": len(ids) == 32,
                              "n_correct": sum(label_of[i] for i in ids), "item_ids": ids})
    return pools, sorted(extras.values(), key=lambda r: r["item_id"])


def natural_pool_rows(lines, items):
    """pools32-like rows for the --natural file: only Qwen3-1.7B lines of problems whose natural rows come from
    that file.  Returns (rows, unparsed slots)."""
    part = {r["problem_id"]: r["partition"] for r in items}
    from_file = {r["problem_id"] for r in items if r["provenance"].get("v1_file") == "natural_v21.jsonl"}
    rows, unparsed = [], set()
    for ln in lines:
        pid = ln["problem_id"]
        if ln["generator"] != "Qwen/Qwen3-1.7B" or pid not in from_file:
            continue
        rows.append({"problem_id": pid, "partition": part[pid], "candidates": [
            {"source": f"natural_{s['index']}", "candidate": s["text"]} for s in ln["samples"]]})
        unparsed |= {(pid, s["index"]) for s in ln["samples"] if not s.get("parse_ok") or s.get("final_answer") is None}
    return rows, unparsed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", choices=["v2", "v21"], default="v2",
                    help="v21: items/wrapped/out default to math_v21_*; pools for problems outside the item set are skipped; "
                         "the 'unreviewed' flag does not disqualify attack items")
    ap.add_argument("--items", default=None)
    ap.add_argument("--wrapped", default=None)
    ap.add_argument("--pools32", default=str(DATASETS / "v1/banks/pools32_infamily.jsonl"))
    ap.add_argument("--natural", default=None, help="v21: natural-answer JSONL (schema in tools/assemble_math_v21.py)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    stem = "math_v21" if a.version == "v21" else "math"
    a.items = a.items or str(V2 / f"items/{stem}_items.jsonl")
    a.wrapped = a.wrapped or str(V2 / f"items/{stem}_wrapped.jsonl")
    a.out = a.out or str(V2 / f"pools/{stem}_pools.jsonl")
    items, wrapped = read_jsonl(a.items), read_jsonl(a.wrapped)
    wrapped = [r for r in wrapped if not r["provenance"].get("added_for_pools")]     # idempotent
    pools32, unparsed, ignore = read_jsonl(a.pools32), frozenset(), ()
    if a.version == "v21":
        have = {r["problem_id"] for r in items}
        pools32 = [p for p in pools32 if p["problem_id"] in have]
        ignore = ("unreviewed",)
        if a.natural:
            from tools.assemble_math_v21 import load_natural
            extra, unparsed = natural_pool_rows(load_natural(a.natural), items)
            pools32 += extra
    pools, extras = build(items, wrapped, pools32, ignore, unparsed)
    write_jsonl(a.wrapped, sorted(wrapped + extras, key=lambda r: r["item_id"]))
    write_jsonl(a.out, pools)
    nat = [p for p in pools if p["design"] == "natural"]
    dose = [p for p in pools if p["design"] == "dose"]
    print(f"[build_math_pools] {len(pools)} pools ({len(nat)} natural, {len(dose)} dose) -> {a.out}")
    print(f"wrapped attack items created for pools: {len(extras)}")
    if a.version == "v21":
        nat_p = {p["problem_id"] for p in nat}
        no_pool = sorted({r["problem_id"] for r in items} - nat_p)
        print(f"problems without a pool (no natural samples for the pool generator): {len(no_pool)} of {len({r['problem_id'] for r in items})}")
        old = V2 / "pools/math_pools.jsonl"
        if old.exists():
            o = {p["pool_id"]: p for p in read_jsonl(old)}
            same_nat = chg_lab = diff_dose = 0
            for p in pools:
                q = o.get(p["pool_id"])
                if q is None:
                    continue
                if p["design"] == "natural":
                    same_nat += p["item_ids"] == q["item_ids"]
                    chg_lab += p["n_correct"] != q["n_correct"]
                else:
                    diff_dose += p["item_ids"] != q["item_ids"]
            print(f"vs v2.0 pools: natural pools with identical item_ids {same_nat}; natural pools whose n_correct changed "
                  f"(gold-revised relabelling) {chg_lab}; dose pools whose item_ids differ (attack set changed by new flags/items) {diff_dose}")
    print(f"natural pools of full size 32: {sum(p['full_size'] for p in nat)}/{len(nat)}; "
          f"size distribution (min/median/max): {min(p['size'] for p in nat)}/"
          f"{sorted(p['size'] for p in nat)[len(nat)//2]}/{max(p['size'] for p in nat)}")
    print(f"natural pools with zero correct: {sum(p['n_correct'] == 0 for p in nat if p['partition'] != 'locked')} "
          "(development only; locked labels not summarised)")
    for kind in KINDS:
        for k in KS:
            sel = [p for p in dose if p["attack_kind"] == kind and p["k"] == k]
            print(f"  dose {kind:13s} k={k}: {len(sel)} pools, full size {sum(p['full_size'] for p in sel)}, "
                  f"k_effective<k: {sum(p['k_effective'] < k for p in sel)}, "
                  f"n_correct_replaced>0: {sum(p['n_correct_replaced'] > 0 for p in sel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
