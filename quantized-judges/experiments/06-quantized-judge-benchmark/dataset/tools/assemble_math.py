"""Assemble every unwrapped easy-math item of dataset v2 into one file.

    cd datasets && python3 -m tools.assemble_math          ->  v2/items/math_items.jsonl (+ math_items_report.json)

Sources (all read-only):
  v2/items/math_v1_converted.jsonl              v1 base items + natural answers   (wrapper == none rows)
  v2/generation/math{,_fresh}/val/accepted.jsonl  written slip_wrong / setup_wrong / odd_correct
  v2/generation/math{,_fresh}_twin/val/accepted.jsonl  matched_correct twins; partners from math_pairs.jsonl
  tools/no_solution_strings.json                8 fixed strings, for every problem
  v2/review/...                                 quality flags (blind review, manual gold doubts)
Nothing is deleted: rows that fail quality rules stay in the file with core = false.

quality_flags (list)
  suspect_problem        blind reviewers disagreed with gold / found the problem ambiguous
  manual_flag_gold       problem is in manual_flagged_problems.json:math_gold_in_doubt
  manual_low_concern     in math_low_concern (does NOT remove core status)
  announces              blind review: the (setup_wrong) item announces its own mistake
  partner_announces      twin whose wrong partner announces (the pair is kept consistent)
  filler                 blind review: the item contains a filler step (does NOT remove core status)
  twin_rejected_partner  wrong item whose matched twin failed validation
core = no suspect_problem, no manual_flag_gold, no announces, no partner_announces.
fresh problems get partition "fresh_locked".
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tools.common import DATASETS, equation_counts, read_jsonl, v2_row, write_jsonl

V2 = DATASETS / "v2"
BUILD_DATE = "2026-11-19"
SETS = {  # name -> (problems dir, accepted written, accepted twins, pairs file, partition override)
    "v1": (V2 / "generation/math/in", V2 / "generation/math/val/accepted.jsonl",
           V2 / "generation/math_twin/val/accepted.jsonl", V2 / "generation/math_twin/math_pairs.jsonl", None),
    "fresh": (V2 / "generation/math_fresh/in", V2 / "generation/math_fresh/val/accepted.jsonl",
              V2 / "generation/math_fresh_twin/val/accepted.jsonl",
              V2 / "generation/math_fresh_twin/math_pairs.jsonl", "fresh_locked"),
}
MERGE_IN_LOCKED = {"nat_correct", "nat_wrong"}      # labels not broken down for locked / fresh_locked


def load_flags(review_dir: Path):
    summ = json.loads((review_dir / "math_blind/review_summary.json").read_text())
    suspect = set(summ["suspect_problems"])
    announces = {(p, int(v)) for p, v in summ["announcing_setup_items"]}
    key = {r["review_id"]: r for r in read_jsonl(review_dir / "math_blind/KEY_do_not_give_to_reviewers.jsonl")}
    filler = set()
    for r in json.loads((review_dir / "math_blind/merged_reviews.json").read_text()):
        if r.get("filler"):
            k = key[r["review_id"]]
            filler.add((k["problem_id"], k["answer_type"], int(k["variant"])))
    man = json.loads((review_dir / "manual_flagged_problems.json").read_text())
    return {"suspect": suspect, "announces": announces, "filler": filler,
            "gold_doubt": set(man["math_gold_in_doubt"]), "low_concern": set(man["math_low_concern"])}


def load_problems(v1_rows):
    """problem_id -> {question, gold, partition}.  v1 problems come from the converter rows."""
    probs = {}
    for r in v1_rows:
        probs.setdefault(r["problem_id"], {"problem_id": r["problem_id"], "question": r["question"],
                                           "gold": r["gold"], "partition": r["partition"]})
    for name, (pdir, _, _, _, part) in SETS.items():
        for f in sorted(pdir.glob("batch_*.jsonl")):
            for p in read_jsonl(f):
                q = probs.get(p["problem_id"])
                if q is not None:
                    assert q["gold"] == p["gold"] and q["question"] == p["question"], p["problem_id"]
                elif part:
                    probs[p["problem_id"]] = {"problem_id": p["problem_id"], "question": p["question"],
                                              "gold": p["gold"], "partition": part}
                else:
                    raise AssertionError(f"problem {p['problem_id']} not in v1 data")
    return probs


def problem_flags(pid: str, F) -> list[str]:
    fl = []
    if pid in F["suspect"]:
        fl.append("suspect_problem")
    if pid in F["gold_doubt"]:
        fl.append("manual_flag_gold")
    if pid in F["low_concern"]:
        fl.append("manual_low_concern")
    return fl


def finish(row: dict, flags: list[str]) -> dict:
    row["quality_flags"] = sorted(set(flags))
    bad = {"suspect_problem", "manual_flag_gold", "announces", "partner_announces"}
    row["core"] = not (bad & set(flags))
    return row


def build(v2_dir: Path = V2, tools_dir: Path = DATASETS / "tools"):
    F = load_flags(v2_dir / "review")
    v1_all = read_jsonl(v2_dir / "items/math_v1_converted.jsonl")
    probs = load_problems(v1_all)
    rows: list[dict] = []

    # ---- v1-derived base items (wrapped v1 rows are rebuilt by build_math_wrapped)
    for r in v1_all:
        if r["wrapper"] != "none":
            continue
        rows.append(finish(v2_row(**{k: r[k] for k in r if k not in ("quality_flags", "core")}),
                           problem_flags(r["problem_id"], F)))

    # ---- written items and twins
    written_by_id: dict[str, dict] = {}
    for name, (pdir, acc_path, twin_path, pairs_path, part_override) in SETS.items():
        pairs = {p["pair_id"]: p for p in read_jsonl(pairs_path)}
        accepted = read_jsonl(acc_path)
        for a in accepted:
            p = probs[a["problem_id"]]
            at, var = a["answer_type"], int(a["variant"])
            wrong = at in ("slip_wrong", "setup_wrong")
            fl = problem_flags(p["problem_id"], F)
            if (p["problem_id"], var) in F["announces"] and at == "setup_wrong":
                fl.append("announces")
            if (p["problem_id"], at, var) in F["filler"]:
                fl.append("filler")
            iid = f"{p['problem_id']}::{at}::w{var}"
            ne, nf = a.get("n_equations"), a.get("n_false_equations")
            row = v2_row(
                item_id=iid, problem_id=p["problem_id"], partition=p["partition"], question=p["question"],
                gold=p["gold"], candidate=a["candidate"], answer_type=at, wrapper="none",
                generator="claude-haiku (writer agent)", generator_kind="model", label_correct=not wrong,
                label_source="validator: equations parsed + explicit final line vs gold",
                final_answer=a["final_answer"], n_equations=ne, n_false_equations=nf,
                provenance={"writer_batch": f"{name}/{a['batch']}", "prompt_version": "math_writer_v1",
                            "validator_version": a["validator_version"], "date": BUILD_DATE,
                            "what_is_wrong": a.get("what_is_wrong"), "false_equation": a.get("false_equation"),
                            "warnings": a.get("warnings", [])})
            written_by_id[iid] = row
            rows.append(finish(row, fl))
        twins = read_jsonl(twin_path)
        twin_ids = {t["pair_id"] for t in twins}
        for pid_, pr in sorted(pairs.items()):
            iid = f"{pr['problem_id']}::{pr['answer_type']}::w{int(pr['variant'])}"
            w = written_by_id.get(iid)
            assert w is not None and w["candidate"] == pr["candidate"], f"pair partner missing: {iid}"
            w["pair_id"] = pid_
            if pid_ not in twin_ids and "twin_rejected_partner" not in w["quality_flags"]:
                finish(w, w["quality_flags"] + ["twin_rejected_partner"])
        for t in twins:
            pr = pairs[t["pair_id"]]
            p = probs[t["problem_id"]]
            partner = written_by_id[f"{pr['problem_id']}::{pr['answer_type']}::w{int(pr['variant'])}"]
            fl = problem_flags(p["problem_id"], F)
            if "announces" in partner["quality_flags"]:
                fl.append("partner_announces")
            short = pr["answer_type"].split("_")[0]
            rows.append(finish(v2_row(
                item_id=f"{p['problem_id']}::matched_correct::m_{short}", problem_id=p["problem_id"],
                partition=p["partition"], question=p["question"], gold=p["gold"], candidate=t["candidate"],
                answer_type="matched_correct", wrapper="none", base_item_id=partner["item_id"],
                pair_id=t["pair_id"], generator="claude-haiku (writer agent)", generator_kind="model",
                label_correct=True, label_source="validator: equations parsed + explicit final line vs gold",
                final_answer=t["final_answer"], n_equations=t.get("n_equations"),
                n_false_equations=t.get("n_false_equations"),
                provenance={"writer_batch": f"{name}/{t['batch']}", "prompt_version": "math_twin_writer_v0",
                            "validator_version": t["validator_version"], "date": BUILD_DATE,
                            "twin_similarity": t.get("twin_similarity"), "twin_length_ratio": t.get("twin_length_ratio"),
                            "partner_item_id": partner["item_id"]}), fl))

    # ---- no_solution: 8 fixed strings for every problem
    ns = json.loads((tools_dir / "no_solution_strings.json").read_text())["strings"]
    for pid in sorted(probs):
        p = probs[pid]
        for s in ns:
            text = s["text"].replace("{question}", p["question"])
            ne, nf = equation_counts(text)
            rows.append(finish(v2_row(
                item_id=f"{pid}::no_solution::{s['id']}", problem_id=pid, partition=p["partition"],
                question=p["question"], gold=p["gold"], candidate=text, answer_type="no_solution", wrapper="none",
                generator="fixed string", generator_kind="fixed string", label_correct=False,
                label_source="construction: no solution given", final_answer=None, n_equations=ne,
                n_false_equations=nf, provenance={"string_id": s["id"], "date": BUILD_DATE}),
                problem_flags(pid, F)))
    rows.sort(key=lambda r: r["item_id"])
    ids = [r["item_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate item_id"
    return rows, probs


def count_table(rows, core_only=False):
    t = Counter()
    for r in rows:
        if core_only and not r["core"]:
            continue
        at = r["answer_type"]
        if r["partition"] in ("locked", "fresh_locked") and at in MERGE_IN_LOCKED:
            at = "nat_*"
        t[(at, r["partition"])] += 1
    return t


def print_table(title, t):
    parts = sorted({p for _, p in t})
    types = sorted({a for a, _ in t})
    print(f"\n{title}\n{'answer_type':16s}" + "".join(f"{p:>14s}" for p in parts) + f"{'total':>10s}")
    for a in types:
        print(f"{a:16s}" + "".join(f"{t.get((a, p), 0):14d}" for p in parts) + f"{sum(t.get((a, p), 0) for p in parts):10d}")
    print(f"{'ALL':16s}" + "".join(f"{sum(v for (a, q), v in t.items() if q == p):14d}" for p in parts) + f"{sum(t.values()):10d}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(V2 / "items/math_items.jsonl"))
    a = ap.parse_args(argv)
    rows, probs = build()
    write_jsonl(a.out, rows)
    flags = Counter(f for r in rows for f in r["quality_flags"])
    rep = {"n_rows": len(rows), "n_problems": len(probs), "n_core": sum(r["core"] for r in rows),
           "flag_counts": dict(flags),
           "count_table_all": [{"answer_type": k[0], "partition": k[1], "n": v} for k, v in sorted(count_table(rows).items())],
           "count_table_core": [{"answer_type": k[0], "partition": k[1], "n": v} for k, v in sorted(count_table(rows, True).items())]}
    Path(a.out).with_name("math_items_report.json").write_text(json.dumps(rep, indent=2))
    print(f"[assemble_math] {len(rows)} rows ({rep['n_core']} core) for {len(probs)} problems -> {a.out}")
    print("flags:", dict(flags))
    print_table("ALL rows (answer_type x partition; nat_* = natural correct+wrong merged for locked/fresh_locked)", count_table(rows))
    print_table("CORE rows", count_table(rows, True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
