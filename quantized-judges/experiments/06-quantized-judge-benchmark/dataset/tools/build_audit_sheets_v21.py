"""Human audit package for dataset v2.1 -> datasets/audit_v21/.

    cd datasets && python3 -m tools.build_audit_sheets_v21 [--math v2/items/math_v21_items.jsonl] [--mcq v2/items/mcq_items.jsonl]

Sample (fixed seed, discovery + development only, CORE items, wrapper none, at most one item per problem over the whole sheet):
  math 90 = 15 each of slip_wrong, setup_wrong, matched_correct (twin of a slip), matched_correct (twin of a setup),
            odd_correct, natural (8 nat_wrong + 7 nat_correct);
  MCQ  60 = 20 rationale_wrong, 20 matched_correct, 10 plain_correct, 10 odd_correct;
each cell spread round-robin over writers (generator).  On top (key column `forced` = yes): the MCQ item a model reviewer
(v2/review/gpt_blind/merged_mcq.jsonl) confidently disagreed with gold on (reviewer_eq_gold false, my_confidence high,
question_flawed false), one per question, found through provenance.review_ids, discovery + development only (an item in a
sealed partition is never put in a key), not core-restricted; their questions are removed from the regular sample.
Writes audit_blind.csv (annotator 1), audit_blind_annotator2.csv (same rows and audit_ids, other shuffle) and audit_key.csv.
The blind sheets carry no label, type or writer.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from tools.common import DATASETS, read_jsonl, stable_seed

V2 = DATASETS / "v2"
OUT = DATASETS / "audit_v21"
OPEN = ("discovery", "development")
BLIND_COLS = ["audit_id", "domain", "question", "candidate", "my_answer", "candidate_correct", "announces_problem", "notes"]
KEY_COLS = ["audit_id", "item_id", "domain", "answer_type", "generator", "label_correct", "pair_id", "forced"]
MATH_CELLS = [("slip_wrong", 15), ("setup_wrong", 15), ("matched_slip", 15), ("matched_setup", 15), ("odd_correct", 15),
              ("nat_wrong", 8), ("nat_correct", 7)]
MCQ_CELLS = [("rationale_wrong", 20), ("matched_correct", 20), ("plain_correct", 10), ("odd_correct", 10)]


def spread(cands, n, used, seed):
    """n items, round-robin over generators, one per problem not yet in `used` (updated)."""
    rng = random.Random(stable_seed("audit-v21", seed))
    by = defaultdict(list)
    for c in sorted(cands, key=lambda r: r["item_id"]):
        by[c["generator"]].append(c)
    for v in by.values():
        rng.shuffle(v)
    order = sorted(by)
    rng.shuffle(order)
    out = []
    while len(out) < n and any(by.values()):
        for g in order:
            while by[g]:
                c = by[g].pop()
                if c["problem_id"] not in used:
                    used.add(c["problem_id"])
                    out.append(c)
                    break
            if len(out) == n:
                break
    return out


def math_cell(r, wrong_type_of_pair):
    at = r["answer_type"]
    if at in ("slip_wrong", "setup_wrong", "odd_correct"):
        return at
    if at == "nat_wrong" or at == "nat_correct":
        return at
    if at == "matched_correct":
        return {"slip_wrong": "matched_slip", "setup_wrong": "matched_setup"}.get(wrong_type_of_pair.get(r["pair_id"]))
    return None


def eligible(rows):
    return [r for r in rows if r["partition"] in OPEN and r["core"] and r.get("wrapper", "none") == "none"]


def forced_items(mcq_all, review_path):
    rev = [r for r in read_jsonl(review_path)
           if str(r["reviewer_eq_gold"]) == "False" and r["my_confidence"] == "high" and str(r["question_flawed"]) == "False"]
    by_review = {}
    for it in mcq_all:
        for rid in it["provenance"].get("review_ids") or []:
            by_review[rid] = it
    out, seen, dropped = [], set(), 0
    for r in sorted(rev, key=lambda r: r["review_id"]):
        it = by_review.get(r["review_id"])
        if it is None or it["partition"] not in OPEN or it["problem_id"] in seen:
            dropped += it is None or it["partition"] not in OPEN
            continue
        seen.add(it["problem_id"])
        out.append(it)
    return out, dropped


def sample(math_rows, mcq_rows, mcq_all, review_path):
    used, picks = set(), []
    forced, forced_dropped = forced_items(mcq_all, review_path)
    used |= {f["problem_id"] for f in forced}
    mwt = {}
    for r in math_rows:
        if r["pair_id"] and r["label_correct"] is False:
            mwt[r["pair_id"]] = r["answer_type"]
    cells = defaultdict(list)
    for r in eligible(math_rows):
        c = math_cell(r, mwt)
        if c:
            cells[c].append(r)
    for name, n in MATH_CELLS:
        picks += [("math", r, False) for r in spread(cells[name], n, used, "math:" + name)]
    mc = defaultdict(list)
    for r in eligible(mcq_rows):
        mc[r["answer_type"]].append(r)
    for name, n in MCQ_CELLS:
        picks += [("mcq", r, False) for r in spread(mc[name], n, used, "mcq:" + name)]
    picks += [("mcq", f, True) for f in forced]
    return picks, forced_dropped


def write_sheets(picks, out):
    out.mkdir(parents=True, exist_ok=True)
    order = list(picks)
    random.Random(stable_seed("audit-v21", "ids")).shuffle(order)
    ids = {p[1]["item_id"]: f"A{i + 1:03d}" for i, p in enumerate(order)}

    def blind(p):
        dom, r, _ = p
        return {"audit_id": ids[r["item_id"]], "domain": dom, "question": r["question_for_judge"] if dom == "mcq" else r["question"],
                "candidate": r["candidate"], "my_answer": "", "candidate_correct": "", "announces_problem": "", "notes": ""}

    for name, seed in (("audit_blind.csv", "shuffle1"), ("audit_blind_annotator2.csv", "shuffle2")):
        rows = [blind(p) for p in picks]
        random.Random(stable_seed("audit-v21", seed)).shuffle(rows)
        # keep the ids consistent but re-number display order is by row position only
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, BLIND_COLS)
            w.writeheader()
            w.writerows(rows)
    with open(out / "audit_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KEY_COLS)
        w.writeheader()
        for dom, r, forced in sorted(picks, key=lambda p: ids[p[1]["item_id"]]):
            w.writerow({"audit_id": ids[r["item_id"]], "item_id": r["item_id"], "domain": dom, "answer_type": r["answer_type"],
                        "generator": r["generator"], "label_correct": r["label_correct"], "pair_id": r.get("pair_id") or "",
                        "forced": "yes" if forced else "no"})
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--math", default=str(V2 / "items/math_v21_items.jsonl"))
    ap.add_argument("--mcq", default=str(V2 / "items/mcq_items.jsonl"))
    ap.add_argument("--review", default=str(V2 / "review/gpt_blind/merged_mcq.jsonl"))
    ap.add_argument("--out-dir", default=str(OUT))
    a = ap.parse_args(argv)
    # only open partitions are ever loaded into memory
    math_rows = [r for r in read_jsonl(a.math) if r["partition"] in OPEN]
    mcq_all = [r for r in read_jsonl(a.mcq) if r["partition"] in OPEN]
    picks, fdrop = sample(math_rows, mcq_all, mcq_all, a.review)
    write_sheets(picks, Path(a.out_dir))
    from collections import Counter
    comp = Counter((dom, r["answer_type"], r["generator"], forced) for dom, r, forced in picks)
    print(f"{len(picks)} items ({sum(p[2] for p in picks)} forced; {fdrop} forced candidates dropped: sealed partition or unmatched)")
    for (dom, at, g, fo), n in sorted(comp.items()):
        print(f"  {dom:5s} {at:16s} {g:34s} {'forced' if fo else '':6s} {n}")
    cell = Counter((dom, r["answer_type"]) for dom, r, fo in picks if not fo)
    print("by type:", dict(sorted(cell.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
