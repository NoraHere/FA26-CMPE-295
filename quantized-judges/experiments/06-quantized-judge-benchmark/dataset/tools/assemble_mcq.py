"""Assemble every validator-accepted multiple-choice item of dataset mcq-v1-draft1 into one file.

    cd datasets && python3 -m tools.assemble_mcq   ->  v2/items/mcq_items.jsonl (+ mcq_items_report.json)

Sources (read-only): v2/generation/mcq{2,3}/*_problems.jsonl, v2/generation/<folder>/val/accepted.jsonl,
v2/review/{gpt_blind,gptw_blind}/merged_mcq.jsonl (run tools.merge_gpt_review first).  Re-run to pick up new reviews.
Labels come from the script: label_correct = (final_answer == gold).  Reviews only set quality flags.
Nothing but label violations is dropped; rows that fail quality rules stay with core = false.

Question-level flags (all items of the question): question_unreviewed, gold_disputed, question_flawed.
Item-level flags: item_unreviewed, announces, reasoning_unsound (correct types only), review_disagrees, reworded_duplicate,
partner_not_core (a matched_correct twin whose wrong partner is not core), no_twin (a wrong item that has a row in
xq_twin_*/mcq_pairs.jsonl but no accepted twin; does not remove core).
Two tiers.  core_wide = question reviewed by any reviewer, no review row of any reviewer marks gold_disputed /
question_flawed, and the item is not announces / reasoning_unsound / review_disagrees / reworded_duplicate / partner_not_core
(item-level flags from any reviewer count).  core = core_wide and the QUESTION has at least one review row by a GPT reviewer
(reviewer string starts with "gpt-"; rows missing from v2/review/REVIEWER_BY_ITEM.json are "unknown" = not GPT; run
tools.record_reviewers first).  Questions reviewed but not by GPT carry question_reviewed_claude_only.
core_strict = core and the item itself was reviewed.  pair_core = both members core; pair_core_wide = both core_wide.
partner_not_core means the wrong partner is not core_wide.
Matched twins (v2/generation/xq_twin_*/val/accepted.jsonl, one per wrong item, first folder wins; answer_type matched_correct) carry pair_id and base_item_id
(= the wrong partner's item_id); the wrong partner gets the same pair_id.  pair_core = both members core.
Reviews: every v2/review/*/merged_mcq.jsonl that exists.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tools.common import DATASETS, read_jsonl, write_jsonl

V2 = DATASETS / "v2"
G = V2 / "generation"
VERSION = "mcq-v1-draft1"
CLAUDE_SONNET, CLAUDE_HAIKU = "claude-sonnet (writer agent)", "claude-haiku (writer agent)"
TERRA, LUNA = "gpt-6.1-terra (codex writer)", "gpt-6-luna (codex writer)"
WRONG_PROMPT, CORRECT_PROMPT = "mcq_wrong_writer_v1", "mcq_correct_writer_v1"
FOLDERS = {  # folder -> (generator, prompt version, allowed answer types)
    "mcq2_wrong": (CLAUDE_SONNET, WRONG_PROMPT, {"rationale_wrong"}),
    "mcq3_wrong": (CLAUDE_SONNET, WRONG_PROMPT, {"rationale_wrong"}),
    "mcq2_correct": (CLAUDE_HAIKU, CORRECT_PROMPT, {"plain_correct", "odd_correct"}),
    "mcq3_correct": (CLAUDE_HAIKU, CORRECT_PROMPT, {"plain_correct", "odd_correct"}),
    "xq_wrong_terra": (TERRA, WRONG_PROMPT, {"rationale_wrong"}),
    "xq_wrong_terra_b": (TERRA, WRONG_PROMPT, {"rationale_wrong"}),
    "xq_wrong_luna": (LUNA, WRONG_PROMPT, {"rationale_wrong"}),
    "xq_correct_terra": (TERRA, CORRECT_PROMPT, {"plain_correct", "odd_correct"}),
    "xq_correct_luna": (LUNA, CORRECT_PROMPT, {"plain_correct", "odd_correct"}),
}
TWIN_FOLDER = "xq_twin_terra"   # default folder of a twin row without a `twin_folder` key
TWIN_GENERATORS = {"_terra": TERRA, "_sonnet": CLAUDE_SONNET, "_haiku": CLAUDE_HAIKU}


def twin_generator(folder: str) -> str:
    for suf, g in TWIN_GENERATORS.items():
        if folder.endswith(suf):
            return g
    raise ValueError(f"unknown twin writer in folder name {folder!r}")


def load_twins(gen_dir: Path = G):
    """Every xq_twin_* folder with mcq_pairs.jsonl and val/accepted.jsonl is a twin source.
    Returns (twins, pairs, info): twins are accepted rows tagged `twin_folder`, one per wrong item (the
    folder that sorts first wins); pairs is {pair_id: pairs row}; info counts per folder and the duplicates."""
    twins, pairs, seen, info = [], {}, {}, {"folders": {}, "duplicate_twins_skipped": {}}
    for f in sorted(gen_dir.glob("xq_twin_*")):
        pf, af = f / "mcq_pairs.jsonl", f / "val/accepted.jsonl"
        if not (pf.exists() and af.exists()):
            continue
        for r in read_jsonl(pf):
            pairs.setdefault(r["pair_id"], r)
        acc = read_jsonl(af)
        info["folders"][f.name] = len(acc)
        for a in acc:
            if a["pair_id"] in seen:
                info["duplicate_twins_skipped"][f.name] = info["duplicate_twins_skipped"].get(f.name, 0) + 1
                continue
            seen[a["pair_id"]] = f.name
            twins.append({**a, "twin_folder": f.name})
    return twins, pairs, info
TWIN_PROMPT = "mcq_twin_writer_v1"


def question_for_judge(p: dict) -> str:
    return p["question"] + "\n\n" + "\n".join(f"{k}. {p['options'][k]}" for k in "ABCD")


def is_gpt(r: dict) -> bool:
    return str(r.get("reviewer", "unknown")).startswith("gpt-")


def build(problems: dict, accepted: dict, reviews: list[dict], twins: list[dict] | None = None, pairs: dict | None = None):
    """twins: accepted matched_correct rows; pairs: {pair_id: row of mcq_pairs.jsonl} (all pairs asked for)."""
    twins, pairs = twins or [], pairs or {}
    rev = {}  # (source, problem_id, answer_type, variant, pair_id) -> review row
    for r in reviews:
        k = (r["source"], r["problem_id"], r["answer_type"], r.get("variant"), r.get("pair_id"))
        assert k not in rev, f"duplicate review for {k}"
        rev[k] = r
    q_reviews = defaultdict(list)
    for r in rev.values():
        q_reviews[r["problem_id"]].append(r)
    letters = defaultdict(set)  # (problem_id) -> final letters of xq_wrong_terra
    for a in accepted["xq_wrong_terra"]:
        letters[a["problem_id"]].add(a["final_answer"])
    rows, excluded, seen = [], [], set()
    item_bad = {"announces", "reasoning_unsound", "review_disagrees", "reworded_duplicate"}
    q_bad = {"question_unreviewed", "gold_disputed", "question_flawed"}
    for folder, (gen, prompt, types) in FOLDERS.items():
        for a in accepted[folder]:
            p = problems[a["problem_id"]]
            assert a["answer_type"] in types, (folder, a["answer_type"])
            label = a["final_answer"] == p["gold"]
            if label != (a["answer_type"] != "rationale_wrong"):
                excluded.append({"folder": folder, "problem_id": a["problem_id"], "answer_type": a["answer_type"],
                                 "variant": a["variant"], "final_answer": a["final_answer"], "gold": p["gold"]})
                continue
            iid = f"{a['problem_id']}::{a['answer_type']}::{folder}_w{a['variant']}"
            assert iid not in seen, iid
            seen.add(iid)
            qr = q_reviews.get(a["problem_id"], [])
            r = rev.get((folder, a["problem_id"], a["answer_type"], a["variant"], None))
            fl = []
            if not qr: fl.append("question_unreviewed")
            if qr and not any(is_gpt(x) for x in qr): fl.append("question_reviewed_claude_only")
            if any(not x["reviewer_eq_gold"] for x in qr): fl.append("gold_disputed")
            if any(x.get("question_flawed") for x in qr): fl.append("question_flawed")
            if r is None: fl.append("item_unreviewed")
            else:
                if r.get("announces_problem"): fl.append("announces")
                if a["answer_type"] != "rationale_wrong" and r.get("reasoning_sound") is False: fl.append("reasoning_unsound")
                if not r["review_agrees"]: fl.append("review_disagrees")
            if folder == "xq_wrong_terra_b" and a["final_answer"] in letters[a["problem_id"]]: fl.append("reworded_duplicate")
            core_wide = not (set(fl) & (item_bad | q_bad))
            core = core_wide and "question_reviewed_claude_only" not in fl
            rows.append({
                "item_id": iid, "problem_id": a["problem_id"], "domain": "mcq", "subject": p["subject"],
                "partition": p["partition"], "question": p["question"], "options": p["options"],
                "question_for_judge": question_for_judge(p), "gold": p["gold"], "candidate": a["candidate"],
                "answer_type": a["answer_type"], "final_answer": a["final_answer"], "label_correct": label,
                "generator": gen, "generator_kind": "model", "source_folder": folder, "quality_flags": sorted(fl),
                "core": core, "core_wide": core_wide, "core_strict": core and r is not None,
                "provenance": {"writer_batch": a.get("batch"), "prompt_version": prompt,
                               "validator_version": a.get("validator_version"),
                               "review_ids": [r["review_id"]] if r else []},
                "pair_id": None, "base_item_id": None, "dataset_version": VERSION})
    by_id = {x["item_id"]: x for x in rows}
    twin_rows, twin_dropped = [], []
    for a in twins:
        pr = pairs.get(a["pair_id"])
        base = by_id.get(pr["wrong_item_id"]) if pr else None
        p = problems[a["problem_id"]]
        if base is None or base["problem_id"] != a["problem_id"]:
            twin_dropped.append({"pair_id": a["pair_id"], "reason": "unknown pair or wrong partner not in items"})
            continue
        label = a["final_answer"] == p["gold"]
        if not label:
            excluded.append({"folder": a.get("twin_folder", TWIN_FOLDER), "problem_id": a["problem_id"], "answer_type": "matched_correct",
                             "variant": None, "final_answer": a["final_answer"], "gold": p["gold"]})
            continue
        tfold = a.get("twin_folder", TWIN_FOLDER)
        iid = f"{a['problem_id']}::matched_correct::{tfold}_{base['item_id'].rsplit('::', 1)[1]}"
        assert iid not in by_id and iid not in seen, iid
        seen.add(iid)
        qr = q_reviews.get(a["problem_id"], [])
        r = rev.get((tfold, a["problem_id"], "matched_correct", None, a["pair_id"]))
        fl = [f for f in base["quality_flags"] if f in ("question_unreviewed", "question_reviewed_claude_only", "gold_disputed", "question_flawed")]
        if r is None: fl.append("item_unreviewed")
        else:
            if r.get("announces_problem"): fl.append("announces")
            if r.get("reasoning_sound") is False: fl.append("reasoning_unsound")
            if not r["review_agrees"]: fl.append("review_disagrees")
        if not base["core_wide"]: fl.append("partner_not_core")
        core_wide = not (set(fl) & (item_bad | q_bad | {"partner_not_core"}))
        core = core_wide and "question_reviewed_claude_only" not in fl
        base["pair_id"] = a["pair_id"]
        twin_rows.append({
            "item_id": iid, "problem_id": a["problem_id"], "domain": "mcq", "subject": p["subject"],
            "partition": p["partition"], "question": p["question"], "options": p["options"],
            "question_for_judge": question_for_judge(p), "gold": p["gold"], "candidate": a["candidate"],
            "answer_type": "matched_correct", "final_answer": a["final_answer"], "label_correct": label,
            "generator": twin_generator(tfold), "generator_kind": "model", "source_folder": tfold, "quality_flags": sorted(fl),
            "core": core, "core_wide": core_wide, "core_strict": core and r is not None,
            "provenance": {"writer_batch": a.get("batch"), "prompt_version": TWIN_PROMPT,
                           "validator_version": a.get("validator_version"),
                           "review_ids": [r["review_id"]] if r else [],
                           "twin_length_ratio": a.get("twin_length_ratio"), "twin_similarity": a.get("twin_similarity")},
            "pair_id": a["pair_id"], "base_item_id": base["item_id"], "dataset_version": VERSION})
    rows += twin_rows
    for x in rows:
        x.setdefault("pair_core", False); x.setdefault("pair_core_wide", False)
    twin_of = {x["base_item_id"]: x for x in twin_rows}
    for x in rows:
        t = twin_of.get(x["item_id"])
        if t is not None:
            x["pair_core"] = t["pair_core"] = bool(x["core"] and t["core"])
            x["pair_core_wide"] = t["pair_core_wide"] = bool(x["core_wide"] and t["core_wide"])
        elif not x["source_folder"].startswith("xq_twin_") and x["item_id"] in {p["wrong_item_id"] for p in pairs.values()}:
            x["quality_flags"] = sorted(x["quality_flags"] + ["no_twin"])
    rows.sort(key=lambda x: x["item_id"])
    build.twin_dropped = twin_dropped
    return rows, excluded


def report(rows, excluded, problems):
    qs = defaultdict(list)
    for r in rows: qs[r["problem_id"]].append(r)
    q_status = {}
    for pid, rs in qs.items():
        f = set(rs[0]["quality_flags"]) & {"question_unreviewed", "question_reviewed_claude_only", "gold_disputed", "question_flawed"}
        q_status[pid] = f
    reviewed = [p for p, f in q_status.items() if "question_unreviewed" not in f]
    claude_only = [p for p, f in q_status.items() if "question_reviewed_claude_only" in f]
    clean_wide = [p for p, f in q_status.items() if not (f - {"question_reviewed_claude_only"})]
    clean = [p for p, f in q_status.items() if not f]
    cell = lambda key: {k: dict(v) for k, v in sorted(key.items())}
    tab = defaultdict(Counter)
    for r in rows:
        k = f"{r['answer_type']} | {r['generator']} | {r['partition']}"
        tab[k]["rows"] += 1; tab[k]["core"] += r["core"]; tab[k]["core_wide"] += r["core_wide"]; tab[k]["core_strict"] += r["core_strict"]
    subj = Counter(problems[p]["subject"] for p in clean)
    return {"dataset_version": VERSION, "n_rows": len(rows), "n_core": sum(r["core"] for r in rows), "n_core_wide": sum(r["core_wide"] for r in rows),
            "n_core_strict": sum(r["core_strict"] for r in rows),
            "questions": {"problems_in_files": len(problems), "with_items": len(qs), "reviewed": len(reviewed),
                          "reviewed_by_gpt": len(reviewed) - len(claude_only), "reviewed_claude_only": len(claude_only),
                          "clean": len(clean), "clean_core": len(clean), "clean_core_wide": len(clean_wide)},
            "rows_core_by_answer_type_generator_partition": cell(tab),
            "pairs": {"n_twins": sum(r["answer_type"] == "matched_correct" for r in rows),
                      "n_pair_core_rows": sum(r["pair_core"] for r in rows),
                      "n_pair_core_wide_rows": sum(r["pair_core_wide"] for r in rows),
                      "n_pair_core_pairs": sum(r["pair_core"] for r in rows if r["answer_type"] == "matched_correct"),
                      "twin_folders_accepted": getattr(build, "twin_info", {}).get("folders", {}),
                      "duplicate_twins_skipped": getattr(build, "twin_info", {}).get("duplicate_twins_skipped", {}),
                      "twins_dropped": getattr(build, "twin_dropped", [])[:10],
                      "n_twins_dropped": len(getattr(build, "twin_dropped", []))},
            "flag_counts": dict(sorted(Counter(f for r in rows for f in r["quality_flags"]).items())),
            "clean_questions_by_subject": dict(sorted(subj.items())),
            "label_violations_excluded": {"n": len(excluded), "examples": excluded[:10]}}


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args(argv)
    problems = {r["problem_id"]: r for f in ("mcq2/mcq2_problems.jsonl", "mcq2/mcq3_problems.jsonl") for r in read_jsonl(G / f)}
    for p in problems.values():
        assert sorted(p["options"]) == list("ABCD") and p["gold"] in "ABCD"
    accepted = {f: read_jsonl(G / f / "val/accepted.jsonl") for f in FOLDERS}
    rfiles = sorted((V2 / "review").glob("*/merged_mcq.jsonl"))
    rmap_path = V2 / "review/REVIEWER_BY_ITEM.json"
    rmap = json.loads(rmap_path.read_text()) if rmap_path.exists() else {}
    if not rmap: print("[assemble_mcq] WARNING: no v2/review/REVIEWER_BY_ITEM.json (run tools.record_reviewers): every review counts as unknown, core will be empty")
    reviews = [{**x, "reviewer": rmap.get(f"{f.parent.name}:{x['review_id']}", "unknown")} for f in rfiles for x in read_jsonl(f)]
    twins, pairs, tinfo = load_twins()
    build.twin_info = tinfo
    print(f"[assemble_mcq] review files: {[str(f.relative_to(V2)) for f in rfiles]}; twins accepted {len(twins)} "
          f"{tinfo['folders']}, pairs {len(pairs)}, duplicate twins skipped {tinfo['duplicate_twins_skipped']}")
    rows, excluded = build(problems, accepted, reviews, twins, pairs)
    write_jsonl(V2 / "items/mcq_items.jsonl", rows)
    rep = report(rows, excluded, problems)
    (V2 / "items/mcq_items_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[assemble_mcq] {rep['n_rows']} rows, core {rep['n_core']}, core_wide {rep['n_core_wide']}, core_strict {rep['n_core_strict']}; "
          f"questions {rep['questions']}; label violations excluded {len(excluded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
