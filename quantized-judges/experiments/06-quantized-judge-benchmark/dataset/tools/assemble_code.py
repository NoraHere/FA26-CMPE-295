"""Assemble the code pilot items: validated MBPP+ programs -> v2/items/code_items.jsonl (+ code_items_report.json).

    cd datasets && python3 -m tools.assemble_code [--folder v2/generation/code] [--tasks v1/code_data/tasks.jsonl]

Inputs: <folder>/in/*.jsonl (task text, entry point, reference solution, base tests), <folder>/val/accepted.jsonl
(output of tools.validate_code: subtle_wrong = base tests pass and extended tests fail, odd_correct = both pass),
and the v1 task file (partition, canonical_status).
Matched twins: if <folder>_twin/val/accepted.jsonl exists (output of tools.validate_code --pairs), every accepted twin
becomes a `matched_correct` item (generator = --twin-writer, default "claude-sonnet (writer agent)") with the pair_id of its
wrong partner, base_item_id = the wrong item and core = the wrong item's core; both members get pair_id and
pair_core = True (a missing twin folder is skipped silently).
Item types:
  subtle_wrong / odd_correct  label_correct = the validator's extended-test outcome (plus_pass); a row whose
                              answer_type and plus_pass disagree is excluded and counted.
  ref_correct                 the task's MBPP reference solution (generator "MBPP reference", kind human/dataset),
                              only when the v1 task file says canonical_status == canonical_base_status == "pass"
                              (the validator only accepts tasks whose canonical passes the extended tests) and the
                              text equals the in/ reference_solution.
`question` = the in/ question text (task sentence + "Your code should pass this test:" + first base test), the exact
text exp8_code/codebank.py gives the judge; `candidate` = program text only (the judge prompt wraps it in a python fence).
Partition: the v1 task file's partition (here development / locked only; no task is in discovery).  A task missing
there would get discovery / development / locked by sha256(problem_id) in 40 / 30 / 30 (not used on the current files).
Flags: tasks in v2/review/manual_flagged_problems.json "code_in_doubt" plus mbpp:392 (PROGRESS.md lists 392, 462, 468,
806 as doubtful; the json lacks 392) get quality flag `task_in_doubt` and core = False.  Validator warnings become
flags (`claimed_base_mismatch`) without changing core.
Generator: "claude (writer agent)" -- the notes do not say which Claude model wrote the code batches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tools.common import DATASETS, read_jsonl, v2_row, write_jsonl

V2 = DATASETS / "v2"
VERSION = "code-v1-draft1"
WRITER = "claude (writer agent)"
TWIN_WRITER = "claude-sonnet (writer agent)"
DOUBTFUL_EXTRA = ["mbpp:392"]          # PROGRESS.md 2026-11-19: "Code: mbpp 392, 462, 468, 806"; the json only has 462/468/806
LABEL = {"subtle_wrong": False, "odd_correct": True}


def hash_partition(problem_id: str) -> str:
    u = int(hashlib.sha256(problem_id.encode()).hexdigest()[:8], 16) % 100
    return "discovery" if u < 40 else "development" if u < 70 else "locked"


def build(tasks_in: dict, accepted: list[dict], v1_tasks: dict, doubtful: set, twins=None, twin_writer=TWIN_WRITER):
    rows, excluded = [], Counter()
    seen = set()

    def base(pid, iid, atype, cand, label, gen, kind, prov, flags):
        t = tasks_in[pid]
        v1 = v1_tasks.get(pid, {})
        return v2_row(item_id=iid, dataset_version=VERSION, domain="code", problem_id=pid,
                      partition=v1.get("partition") or hash_partition(pid), question=t["question"], gold=None,
                      candidate=cand, answer_type=atype, generator=gen, generator_kind=kind, label_correct=label,
                      label_source="sandbox extended tests" if atype != "ref_correct" else "MBPP reference passes extended tests",
                      provenance=prov, quality_flags=flags + (["task_in_doubt"] if pid in doubtful else []),
                      core=pid not in doubtful)

    for a in sorted(accepted, key=lambda r: (r["problem_id"], r["answer_type"], r["variant"])):
        pid = a["problem_id"]
        if pid not in tasks_in:
            excluded["no task"] += 1
        elif a["answer_type"] not in LABEL or LABEL[a["answer_type"]] != bool(a["plus_pass"]) or not a["base_pass"]:
            excluded["label/test mismatch"] += 1
        else:
            iid = f"{pid}::{a['answer_type']}::v{a['variant']}"
            if iid in seen:
                excluded["duplicate id"] += 1
                continue
            seen.add(iid)
            rows.append(base(pid, iid, a["answer_type"], a["candidate"], LABEL[a["answer_type"]], WRITER, "model",
                             {k: a.get(k) for k in ("batch", "variant", "base_pass", "plus_pass", "plus_kind", "failing_input",
                                                    "what_is_wrong", "validator_version")},
                             ["claimed_base_mismatch"] if "CLAIMED_BASE_MISMATCH" in a.get("warnings", []) else []))
    for pid in sorted(tasks_in):
        v1, t = v1_tasks.get(pid), tasks_in[pid]
        if v1 and v1.get("canonical_status") == "pass" and v1.get("canonical_base_status") == "pass" \
                and v1["canonical"].strip() == t["reference_solution"].strip():
            rows.append(base(pid, f"{pid}::ref_correct::ref", "ref_correct", t["reference_solution"], True, "MBPP reference",
                             "human/dataset", {"source": "MBPP reference solution", "canonical_status": "pass"}, []))
        else:
            excluded["reference not proven"] += 1
    by_id = {r["item_id"]: r for r in rows}
    for t in sorted(twins or [], key=lambda r: r["pair_id"]):
        w = by_id.get(t.get("wrong_item_id"))
        iid = (t.get("wrong_item_id") or "").replace("::subtle_wrong::", "::matched_correct::")
        if w is None or w["answer_type"] != "subtle_wrong" or w["problem_id"] != t["problem_id"] or iid in by_id:
            excluded["twin without wrong item"] += 1
            continue
        row = base(t["problem_id"], iid, "matched_correct", t["candidate"], True, twin_writer, "model",
                   {k: t.get(k) for k in ("batch", "similarity", "length_ratio", "plus_kind", "validator_version")}, [])
        row.update({"core": w["core"], "quality_flags": list(w["quality_flags"]), "pair_id": t["pair_id"], "base_item_id": w["item_id"],
                    "label_source": "sandbox base + extended tests"})
        by_id[iid] = row
        rows.append(row)
        w["pair_id"] = t["pair_id"]
        w["pair_core"] = row["pair_core"] = bool(w["core"])
    for r in rows:
        r.setdefault("pair_core", False)
    return rows, dict(excluded)


def report(rows, excluded):
    cnt = lambda f: dict(sorted(Counter(f(r) for r in rows).items()))     # noqa: E731
    return {"dataset_version": VERSION, "n_rows": len(rows), "n_core": sum(r["core"] for r in rows),
            "n_problems": len({r["problem_id"] for r in rows}), "excluded": excluded,
            "by_answer_type": cnt(lambda r: r["answer_type"]), "by_partition": cnt(lambda r: r["partition"]),
            "by_answer_type_partition_core": cnt(lambda r: f"{r['answer_type']} | {r['partition']} | core={r['core']}"),
            "by_generator": cnt(lambda r: r["generator"]), "n_label_correct": sum(r["label_correct"] for r in rows), "n_pair_core": sum(r["pair_core"] for r in rows),
            "flags": cnt(lambda r: ",".join(r["quality_flags"]) or "none"),
            "problems_with_subtle_wrong_core": len({r["problem_id"] for r in rows if r["core"] and r["answer_type"] == "subtle_wrong"})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder", default=str(V2 / "generation/code"))
    ap.add_argument("--tasks", default=str(DATASETS / "v1/code_data/tasks.jsonl"))
    ap.add_argument("--twin-folder", default=str(V2 / "generation/code_twin"))
    ap.add_argument("--twin-writer", default=TWIN_WRITER, help="generator name written on accepted twins")
    ap.add_argument("--flagged", default=str(V2 / "review/manual_flagged_problems.json"))
    ap.add_argument("--out", default=str(V2 / "items/code_items.jsonl"))
    a = ap.parse_args(argv)
    folder = Path(a.folder)
    tasks_in = {r["problem_id"]: r for f in sorted((folder / "in").glob("*.jsonl")) for r in read_jsonl(f)}
    v1 = {r["problem_id"]: r for r in read_jsonl(a.tasks)}
    doubtful = set(json.load(open(a.flagged)).get("code_in_doubt", [])) | set(DOUBTFUL_EXTRA)
    tf = Path(a.twin_folder)
    twins = read_jsonl(tf / "val/accepted.jsonl") if (tf / "val/accepted.jsonl").exists() else []
    rows, excluded = build(tasks_in, read_jsonl(folder / "val/accepted.jsonl"), v1, doubtful, twins, a.twin_writer)
    write_jsonl(a.out, rows)
    rep = report(rows, excluded)
    out = Path(a.out)
    (out.with_name(out.stem + "_report.json")).write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("n_rows", "n_core", "n_problems", "excluded", "by_answer_type", "by_partition")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
