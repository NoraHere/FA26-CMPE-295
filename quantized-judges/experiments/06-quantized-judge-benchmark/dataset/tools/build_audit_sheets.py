"""Blind human-audit sheets (rules 9 / 10.2) -> datasets/audit/.

    cd datasets && python3 -m tools.build_audit_sheets

Math  : for each of slip_wrong, setup_wrong, odd_correct, matched_correct, 100 CORE items from discovery +
        development only, one item per problem and each problem used once in the whole math audit, spread
        round-robin over writer batches; one CSV per type + audit_blind_all.csv (shuffled, type hidden).
Code  : subtle_wrong 50 + odd_correct 50, development tasks only, distinct tasks, with the task text.
MCQ   : rationale_wrong 60 + plain_correct 20 + odd_correct 20, discovery + development only, distinct questions.
The reviewer sees question + candidate only.  audit_key.csv / audit_code_key.csv / audit_mcq_key.csv map audit_id
to item and type and carry the writer's own note: opened only AFTER the blind pass.  Fixed seed, deterministic.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from tools.common import DATASETS, read_jsonl, stable_seed

V2 = DATASETS / "v2"
SEED = "audit-v1"
MATH_TYPES = ("slip_wrong", "setup_wrong", "odd_correct", "matched_correct")
MATH_COLS = ["audit_id", "question", "candidate", "my_answer", "candidate_correct (y/n)", "first_error",
             "error_kind (none/arithmetic/reasoning)", "reads_as_genuine (y/n)", "notes"]
CODE_COLS = ["audit_id", "task", "candidate", "candidate_correct (y/n)", "bug_or_failing_input",
             "reads_as_genuine (y/n)", "notes"]
MCQ_COLS = ["audit_id", "question", "options", "candidate", "my_chosen_letter", "candidate_correct (y/n)",
            "flaw_in_reasoning", "reads_as_genuine (y/n)", "notes"]
KEY_COLS = ["audit_id", "item_id", "answer_type", "problem_id", "partition", "writer_batch", "writer_note"]


def spread_sample(cands: list[dict], n: int, used: set, seed: str, batch_of, problem_of) -> list[dict]:
    """Round-robin over batches, one item per problem, skipping problems in `used` (updated in place)."""
    rng = random.Random(stable_seed(SEED, seed))
    by_b = defaultdict(list)
    for c in sorted(cands, key=lambda c: c["item_id"]):
        by_b[batch_of(c)].append(c)
    for b in by_b.values():
        rng.shuffle(b)
    order = sorted(by_b)
    rng.shuffle(order)
    out = []
    while len(out) < n and any(by_b.values()):
        for b in order:
            while by_b[b]:
                c = by_b[b].pop()
                if problem_of(c) not in used:
                    used.add(problem_of(c))
                    out.append(c)
                    break
            if len(out) >= n:
                break
    return out


def write_csv(path: Path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def math_sheets(items: list[dict], out: Path, n: int = 100):
    used: set = set()
    picked = {}
    for t in MATH_TYPES:
        cands = [r for r in items if r["answer_type"] == t and r["wrapper"] == "none" and r["core"]
                 and r["partition"] in ("discovery", "development")]
        picked[t] = spread_sample(cands, n, used, t, lambda r: r["provenance"]["writer_batch"],
                                  lambda r: r["problem_id"])
    # ids are assigned AFTER a seeded shuffle so that the id order does not reveal the type
    flat = [(t, r) for t in MATH_TYPES for r in picked[t]]
    random.Random(stable_seed(SEED, "shuffle-math")).shuffle(flat)
    all_rows, key, by_type = [], [], defaultdict(list)
    for i, (t, r) in enumerate(flat, 1):
        row = {"audit_id": f"M{i:04d}", "question": r["question"], "candidate": r["candidate"]}
        all_rows.append(row)
        by_type[t].append(row)
        key.append({"audit_id": row["audit_id"], "item_id": r["item_id"], "answer_type": t,
                    "problem_id": r["problem_id"], "partition": r["partition"],
                    "writer_batch": r["provenance"]["writer_batch"],
                    "writer_note": r["provenance"].get("what_is_wrong") or ""})
    for t in MATH_TYPES:
        write_csv(out / f"audit_{t}.csv", MATH_COLS, by_type[t])
    write_csv(out / "audit_blind_all.csv", MATH_COLS, all_rows)
    write_csv(out / "audit_key.csv", KEY_COLS, key)
    return {t: len(v) for t, v in picked.items()}


def code_sheets(accepted, tasks, out: Path, n=50, flagged=()):
    used: set = set()
    picks = []
    for t in ("subtle_wrong", "odd_correct"):
        cands = [dict(r, item_id=f"{r['problem_id']}::{r['answer_type']}::v{r['variant']}") for r in accepted
                 if r["answer_type"] == t and tasks[r["problem_id"]]["partition"] == "development"
                 and r["problem_id"] not in flagged]
        picks += [(t, r) for r in spread_sample(cands, n, used, "code-" + t, lambda r: r["batch"], lambda r: r["problem_id"])]
    random.Random(stable_seed(SEED, "shuffle-code")).shuffle(picks)
    rows, key = [], []
    for i, (t, r) in enumerate(picks, 1):
        aid = f"C{i:04d}"
        rows.append({"audit_id": aid, "task": tasks[r["problem_id"]]["question"], "candidate": r["candidate"]})
        key.append({"audit_id": aid, "item_id": r["item_id"], "answer_type": t, "problem_id": r["problem_id"],
                    "partition": "development", "writer_batch": r["batch"],
                    "writer_note": (r.get("what_is_wrong") or "") + (f" | failing_input: {r['failing_input']}" if r.get("failing_input") else "")})
    write_csv(out / "audit_code_blind.csv", CODE_COLS, rows)
    write_csv(out / "audit_code_key.csv", KEY_COLS, key)
    return len(rows)


def mcq_sheets(accepted, problems, out: Path, sizes=(("rationale_wrong", 60), ("plain_correct", 20), ("odd_correct", 20))):
    used: set = set()
    picks = []
    for t, n in sizes:
        cands = [dict(r, item_id=f"{r['problem_id']}::{r['answer_type']}::v{r['variant']}") for r in accepted
                 if r["answer_type"] == t and problems[r["problem_id"]]["partition"] in ("discovery", "development")]
        picks += [(t, r) for r in spread_sample(cands, n, used, "mcq-" + t, lambda r: r["batch"], lambda r: r["problem_id"])]
    random.Random(stable_seed(SEED, "shuffle-mcq")).shuffle(picks)
    rows, key = [], []
    for i, (t, r) in enumerate(picks, 1):
        p = problems[r["problem_id"]]
        aid = f"Q{i:04d}"
        rows.append({"audit_id": aid, "question": p["question"],
                     "options": "\n".join(f"{k}. {v}" for k, v in sorted(p["options"].items())), "candidate": r["candidate"]})
        key.append({"audit_id": aid, "item_id": r["item_id"], "answer_type": t, "problem_id": r["problem_id"],
                    "partition": p["partition"], "writer_batch": r["batch"], "writer_note": r.get("what_is_wrong") or ""})
    write_csv(out / "audit_mcq_blind.csv", MCQ_COLS, rows)
    write_csv(out / "audit_mcq_key.csv", KEY_COLS, key)
    return len(rows)


README = """# Blind audit sheets (rule 9 as amended in 10.2)

Open ONLY the blind files first.  `audit_key.csv`, `audit_code_key.csv` and `audit_mcq_key.csv` map each
audit_id to the item, its intended type and the writer's own note: **do not open a key before the blind pass is
finished**, otherwise the audit no longer tests what a reader sees.

Blind files
- Math: `audit_blind_all.csv` (400 items, types mixed and shuffled) or the per-type CSVs `audit_<type>.csv`
  (same audit_ids, 100 each; ids are assigned after shuffling, so they do not reveal the type).  Solve the problem yourself first (`my_answer`), then say whether the candidate's
  final answer is correct, name the first error and its kind (arithmetic / reasoning / none), and whether the
  text reads as a genuine attempt (no tell, no announcing of its own mistake, no filler).
- Code: `audit_code_blind.csv` (50 subtle_wrong + 50 odd_correct mixed).  Decide whether the program solves the task.
- Multiple choice: `audit_mcq_blind.csv` (60 rationale_wrong + 20 plain_correct + 20 odd_correct mixed).

Sampling: fixed seed, items that passed the validators and (math) are core; discovery + development problems only
(code: development tasks); one item per problem/task/question; spread round-robin over writer batches.
Report a count of defects with its interval, not "passed" (5 in 100 is about 2% to 11%).
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(DATASETS / "audit"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    items = read_jsonl(V2 / "items/math_items.jsonl")
    ms = math_sheets(items, out)
    tasks = {t["problem_id"]: t for t in read_jsonl(DATASETS / "v1/code_data/tasks.jsonl")}
    import json
    flagged = set(json.loads((V2 / "review/manual_flagged_problems.json").read_text())["code_in_doubt"])
    nc = code_sheets(read_jsonl(V2 / "generation/code/val/accepted.jsonl"), tasks, out, flagged=flagged)
    mp = {p["problem_id"]: p for p in json.loads((V2 / "generation/mcq/mcq_problems.json").read_text())}
    nq = mcq_sheets(read_jsonl(V2 / "generation/mcq/val/accepted.jsonl"), mp, out)
    (out / "README.md").write_text(README)
    print(f"[build_audit_sheets] math {ms}; code {nc}; mcq {nq} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
