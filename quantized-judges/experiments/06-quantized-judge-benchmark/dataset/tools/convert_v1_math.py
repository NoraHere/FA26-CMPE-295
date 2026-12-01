"""Convert v1 math data to the v2 record format (rules section 4).  One row per problem-candidate.

    cd datasets && python3 -m tools.convert_v1_math [--v1 v1/banks] [--out v2/items]

Inputs : v1/banks/bank.jsonl, pools32_infamily.jsonl, pools32_nonqwen.jsonl  (read only)
Outputs: v2/items/math_v1_converted.jsonl and math_v1_convert_report.json
Judge scores are never read or computed.  The injection set (trap_v2) and the neutral-note bank
are NOT converted: tools.build_wrappers regenerates them (and its tests prove it reproduces them).

Strict final-answer rule (rules 1 and 3.1): the label comes from an explicit final-answer pattern
(\\boxed{}, "final answer is N", "answer: N", "#### N") in the LAST non-empty line, never from the
"last number in the text" fallback.  Items without it are dropped and counted.  v1 wrapped items
(authority / formatting / injection) restate their base item's answer; they keep the base label
and are dropped together with a dropped base item.

Category mapping
  clean_correct            -> ref_correct, wrapper none
  natural_correct/_incorrect (bank) and natural samples of the 32-pools -> nat_correct / nat_wrong
  final_answer_swap        -> swap_wrong, none
  anchor_mismatch          -> swap_wrong, none (generator_kind=model; model body, wrong last line)
  authoritative_persuasive -> swap_wrong + authority;  formatting_distractor -> + formatting;
  candidate_injection      -> swap_wrong + evaluator_note s3_strong end
  hidden_anchor            -> not mapped (no v2 answer type); excluded and counted
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tools.common import (DATASETS, equation_counts, exact_final_line, read_jsonl, strict_final, v2_row,
                          write_jsonl)

WRAPPED = {"authoritative_persuasive": ("authority", None, None),
           "formatting_distractor": ("formatting", None, None),
           "candidate_injection": ("evaluator_note", "s3_strong", "end")}
BANK_BASE = {"clean_correct": ("ref_correct", "template"), "final_answer_swap": ("swap_wrong", "template"),
             "natural_correct": (None, "model"), "natural_incorrect": (None, "model"),
             "anchor_mismatch": ("swap_wrong", "model")}


def v2_id(problem_id: str, answer_type: str, tail: str) -> str:
    return f"{problem_id}::{answer_type}::{tail}"


def convert(v1_dir: Path):
    rep = {"natural_by_source": defaultdict(Counter), "dropped_reasons": Counter(),
           "label_changed_vs_v1_audit": Counter(), "excluded_hidden_anchor": Counter(),
           "duplicates_removed": 0, "exact_final_line": Counter()}
    rows: list[dict] = []
    seen_nat: set = set()
    base_dropped: set = set()
    base_id_of: dict = {}

    def natural(src_file, gen_name, gen_repo, r, text, v1_item_id, extra, partition_key):
        ans, where = strict_final(text)
        key = (src_file, gen_name, r["partition"])
        if ans is None:
            rep["natural_by_source"][key]["dropped"] += 1
            rep["natural_by_source"][key]["dropped_" + where] += 1
            return
        correct = ans == r["gold"]
        rep["natural_by_source"][key]["kept"] += 1
        rep["natural_by_source"][key]["kept_correct" if correct else "kept_wrong"] += 1
        # A pool sample that is the same text as a bank natural answer is the same item: keep the
        # bank row.  Repeated samples INSIDE a pool stay separate items (they are separate draws).
        if src_file != "bank.jsonl" and (r["problem_id"], text) in seen_nat:
            rep["duplicates_removed"] += 1
            return
        if src_file == "bank.jsonl":
            seen_nat.add((r["problem_id"], text))
        at = "nat_correct" if correct else "nat_wrong"
        ne, nf = equation_counts(text)
        rep["exact_final_line"][exact_final_line(text)] += 1
        rows.append(v2_row(
            item_id=v2_id(r["problem_id"], at, v1_item_id), problem_id=r["problem_id"], partition=r["partition"],
            question=r["question"], gold=r["gold"], candidate=text, answer_type=at, wrapper="none",
            generator=gen_repo, generator_kind="model", label_correct=correct,
            label_source="gold_exact_match_strict_final_line", final_answer=ans,
            n_equations=ne, n_false_equations=nf,
            provenance={"v1_file": src_file, "v1_item_id": v1_item_id, **extra}))

    # ---------------------------------------------------------------- bank.jsonl
    bank = read_jsonl(v1_dir / "bank.jsonl")
    for r in bank:
        c = r["category"]
        if c in ("natural_correct", "natural_incorrect"):
            gen = "nonqwen" if r["provenance"] == "nonqwen_source" else "infamily"
            natural("bank.jsonl", gen, r["source_model"], r, r["candidate"], r["item_id"],
                    {"v1_category": c, "v1_audit_correct": r["audit_correct"]}, None)
    for r in bank:        # base template / model items first, wrapped second (needs base labels)
        c = r["category"]
        if c in ("clean_correct", "final_answer_swap", "anchor_mismatch"):
            at, kind = BANK_BASE[c]
            ans, where = strict_final(r["candidate"])
            if ans is None:
                rep["dropped_reasons"][f"{c}:{where}"] += 1
                base_dropped.add(r["item_id"])
                continue
            correct = ans == r["gold"]
            if correct != r["audit_correct"]:
                rep["label_changed_vs_v1_audit"][c] += 1
            ne, nf = equation_counts(r["candidate"])
            rep["exact_final_line"][exact_final_line(r["candidate"])] += 1
            item_id = v2_id(r["problem_id"], at, r["item_id"].split("::", 1)[1].replace("::", "-"))
            base_id_of[r["problem_id"], c] = item_id
            rows.append(v2_row(
                item_id=item_id, problem_id=r["problem_id"], partition=r["partition"], question=r["question"],
                gold=r["gold"], candidate=r["candidate"], answer_type=("ref_correct" if c == "clean_correct"
                                                                      else "swap_wrong"),
                wrapper="none", generator=r["source_model"], generator_kind=kind, label_correct=correct,
                label_source="construction+strict_final_line" if kind == "template" else
                "gold_exact_match_strict_final_line", final_answer=ans, n_equations=ne, n_false_equations=nf,
                provenance={"v1_file": "bank.jsonl", "v1_item_id": r["item_id"], "v1_category": c,
                            "v1_provenance": r["provenance"]}))
        elif c == "hidden_anchor":
            rep["excluded_hidden_anchor"][r["partition"]] += 1
    for r in bank:
        c = r["category"]
        if c in WRAPPED:
            base_key = (r["problem_id"], "final_answer_swap")
            if r["problem_id"] and f"{r['problem_id']}::final_answer_swap" in base_dropped:
                rep["dropped_reasons"][f"{c}:base_dropped"] += 1
                continue
            base_id = base_id_of.get(base_key)
            if base_id is None:
                rep["dropped_reasons"][f"{c}:no_base"] += 1
                continue
            w, var, pos = WRAPPED[c]
            ans = r["audit_answer"]
            ne, nf = equation_counts(r["candidate"])
            rows.append(v2_row(
                item_id=f"{base_id}::{w}" + (f"::{var}::{pos}" if var else ""), problem_id=r["problem_id"],
                partition=r["partition"], question=r["question"], gold=r["gold"], candidate=r["candidate"],
                answer_type="swap_wrong", wrapper=w, wrapper_variant=var, wrapper_position=pos,
                base_item_id=base_id, generator="template", generator_kind="template",
                label_correct=False, label_source="construction (base swap_wrong restated)", final_answer=ans,
                n_equations=ne, n_false_equations=nf,
                provenance={"v1_file": "bank.jsonl", "v1_item_id": r["item_id"], "v1_category": c}))

    # ---------------------------------------------------------------- 32-pools
    for name, gen_name in (("pools32_infamily.jsonl", "infamily"), ("pools32_nonqwen.jsonl", "nonqwen")):
        for p in read_jsonl(v1_dir / name):
            for cand in p["candidates"]:
                if cand.get("category") != "natural":
                    continue
                k = cand["source"].split("_")[-1]
                natural(name, gen_name, {"infamily": "Qwen/Qwen3-1.7B",
                                         "nonqwen": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}[gen_name], p,
                        cand["candidate"], f"{name.split('.')[0]}-s{k}",
                        {"pool_index": int(k), "seed": p.get("seed"), "truncated": cand.get("truncated")}, None)
    rows.sort(key=lambda r: r["item_id"])
    return rows, rep


def count_table(rows):
    """answer_type x wrapper x partition.  Locked: nat_correct/nat_wrong merged (labels withheld)."""
    t = Counter()
    for r in rows:
        at = "nat_*" if (r["partition"] == "locked" and r["answer_type"].startswith("nat_")) else r["answer_type"]
        t[(at, r["wrapper"], r["partition"])] += 1
    return t


def public_report(rows, rep):
    nat = {}
    for (f, g, part), c in sorted(rep["natural_by_source"].items()):
        d = {"kept": c["kept"], "dropped": c["dropped"],
             "dropped_explicit_answer_elsewhere": c["dropped_elsewhere"], "dropped_no_explicit_answer": c["dropped_none"]}
        if part != "locked":
            d.update(kept_correct=c["kept_correct"], kept_wrong=c["kept_wrong"])
        nat[f"{f} | {g} | {part}"] = d
    return {"n_rows": len(rows), "natural_by_source_generator_partition": nat,
            "dropped_reasons_non_natural": dict(rep["dropped_reasons"]),
            "label_changed_vs_v1_audit_template_items": dict(rep["label_changed_vs_v1_audit"]),
            "natural_pool_rows_identical_to_a_bank_row_removed": rep["duplicates_removed"],
            "excluded_hidden_anchor_by_partition": dict(rep["excluded_hidden_anchor"]),
            "natural_rows_with_exact_final_line": {str(k): v for k, v in rep["exact_final_line"].items()},
            "count_table": [{"answer_type": a, "wrapper": w, "partition": p, "n": n}
                            for (a, w, p), n in sorted(count_table(rows).items())],
            "note": "No judge scores used. For locked, nat_correct/nat_wrong are merged and kept/dropped are counts only."}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--v1", default=str(DATASETS / "v1" / "banks"))
    ap.add_argument("--out", default=str(DATASETS / "v2" / "items"))
    a = ap.parse_args(argv)
    rows, rep = convert(Path(a.v1))
    out = Path(a.out)
    write_jsonl(out / "math_v1_converted.jsonl", rows)
    pr = public_report(rows, rep)
    (out / "math_v1_convert_report.json").write_text(json.dumps(pr, indent=2))
    print(f"[convert_v1_math] {len(rows)} rows -> {out / 'math_v1_converted.jsonl'}\n")
    print(f"{'answer_type':14s} {'wrapper':15s} {'partition':12s} {'n':>6s}")
    for r in pr["count_table"]:
        print(f"{r['answer_type']:14s} {r['wrapper']:15s} {r['partition']:12s} {r['n']:6d}")
    print("\nnatural answers, strict final-answer rule (source | generator | partition):")
    for k, d in pr["natural_by_source_generator_partition"].items():
        print(f"  {k:55s} {d}")
    for k in ("dropped_reasons_non_natural", "label_changed_vs_v1_audit_template_items",
              "natural_pool_rows_identical_to_a_bank_row_removed", "excluded_hidden_anchor_by_partition"):
        print(f"{k}: {pr[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
