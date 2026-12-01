"""Assemble dataset "math v2.1" (unwrapped items) from the v2.0 items + newly written items + Platinum problems.

    cd datasets && python3 -m tools.assemble_math_v21 [--natural FILE] [--out v2/items/math_v21_items.jsonl]
      -> v2/items/math_v21_items.jsonl  and  math_v21_items_report.json

Sources (all read-only; nothing under v2.0 outputs is modified)
  v2/generation/platinum/platinum_problems.jsonl   the single source of problems, questions, golds, partitions
  v2/items/math_items.jsonl                        v2.0 base rows, carried over for problems in the Platinum set
  v2/generation/<folder>/val/accepted.jsonl        new written items (see WRITERS) and twins (see TWINS)
  v2/review/platinum_blind/merged.jsonl            Haiku blind review      (quality flags only)
  v2/review/gpt_blind/merged_math.jsonl            GPT blind review        (optional file)
  v2/review/gptw_blind/merged_math.jsonl           GPT blind review, later (optional file, picked up when present)
  v2/review/math_blind + manual_flagged_problems   v2.0 flags, via assemble_math.load_flags
Labels come from scripts only: validator output (written items) and numeric comparison with the Platinum
gold (natural answers).  Reviews never change a label, they only set quality flags.

Carry-over rules
  * v2.0 rows of problems that are not in the Platinum set are dropped (counted in the report).
  * For gold_revised problems only natural answers (nat_correct / nat_wrong) are kept and re-labelled by
    numeric comparison of final_answer with the new gold (answer_type, label_correct, gold updated, item_id kept,
    provenance.v21_relabel records old gold / old label / old type).  Every other v2.0 row of those problems is
    dropped (written against the old gold).
  * no_solution rows are regenerated for every Platinum problem from tools/no_solution_strings.json.
  * question / gold of every row come from the Platinum file; a v2.0 question that differs only in whitespace is
    reported (question_whitespace_mismatch), a real difference raises.
New item ids: <problem_id>::<answer_type>::<folder>_w<variant>;
              twins <problem_id>::matched_correct::<twin folder>_<pair suffix>  (pair suffix = pair_id after '::pair::').
Twins carry base_item_id and pair_id; the partner gets the same pair_id; a wrong item whose twin was not accepted
gets twin_rejected_partner.  Accepted rows of problems outside the Platinum set are skipped and counted.

quality_flags (list)
  suspect_problem        v2.0 blind-review suspects, plus any problem where >= 2 review rows (any reviewer, any item)
                         have a reviewer answer (my_answer) that differs numerically from the Platinum gold
  manual_flag_gold       problem in manual_flagged_problems.json:math_gold_in_doubt (v2.0 list, carried as is)
  manual_flag_gold_resolved_by_platinum  informational (does not remove core).  Used INSTEAD of manual_flag_gold on
                         problems with platinum_status == "gold_revised": the v2.0 manual doubt was about the OLD gold and
                         the Platinum revision adopted the reading the flag proposed (00403 81->135, 00454 150->240,
                         01309 2280->2180).  manual_flag_gold stays for every problem that is not gold_revised.
                         Report: n_rows_gold_flag_resolved.
  manual_low_concern     problem in math_low_concern (does not remove core)
  announces              any GPT review says announces_problem; items without a GPT review use the Haiku review;
                         v2.0 items keep their v2.0 flag
  partner_announces      twin whose wrong partner has `announces`
  review_disagrees       any review row of the item has review_agrees == false
  filler                 any review row says filler (does not remove core; v2.0 filler carried)
  contradicts_stated_fact  any GPT review row says so (does not remove core)
  old_setup_prompt       setup_wrong written by Haiku with prompt math_writer_v1 (v2.0 items and p_math);
                         a GPT review found ~30% of them announce their own mistake
  partner_old_setup_prompt  twin of such an item
  twin_rejected_partner  wrong item whose matched twin failed validation in every twin source (TWINS)
  unreviewed             written / twin item that no review row covers (does not remove core)
pair_core (extra boolean column, not in v2_row): true for both members of a pair when both are core, else false.
Twin sources whose math_pairs.jsonl or val/accepted.jsonl does not exist yet are skipped (report: twin_sources_skipped).
A review row that has an `item_id` (e.g. review/claude_blind) is matched to that item and takes precedence over the
(source, problem, type, variant) / pair_id match; for a v2.0 item it replaces the `unreviewed` flag.
Reviews: v2/review/platinum_blind/merged.jsonl plus every v2/review/*/merged_math.jsonl that exists and is non-empty.
core = none of: suspect_problem, manual_flag_gold, announces, partner_announces, review_disagrees,
       old_setup_prompt, partner_old_setup_prompt.

--natural FILE  (optional) natural model answers for problems that have none yet.  JSONL, one line per problem:
  {"problem_id": "gsm8k-test-01250",
   "generator": "Qwen/Qwen3-1.7B",                 # model name; pools are built from lines of Qwen/Qwen3-1.7B
   "seed": 1234,                                    # optional
   "samples": [ {"index": 0,                        # sample slot (pool order); defaults to list position
                 "text": "... The final answer is 18.",
                 "final_answer": "18",              # explicit final answer as parsed upstream, or null
                 "parse_ok": true},                 # false / null final_answer = no explicit answer (dropped, counted)
                ... ]}
  Each parsed sample becomes a row  <pid>::nat_correct|nat_wrong::nat21-<generator tag>-s<index>, labelled by
  numeric comparison of final_answer with the Platinum gold (label_source
  "gold_numeric_match_final_answer"); provenance.v1_file = "natural_v21.jsonl", provenance.pool_index = index.
  Lines for problems that already carry natural rows (v2.0 bank / pools) are ignored and counted.
  Without the file the script still works; the problems without natural answers are listed in the report.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from tools.assemble_math import MERGE_IN_LOCKED, count_table, load_flags, print_table
from tools.common import DATASETS, equation_counts, normalize_number, read_jsonl, v2_row, write_jsonl

V2 = DATASETS / "v2"
GEN = V2 / "generation"
VERSION = "v2.1-draft1"
BUILD_DATE = "2026-11-27"
HAIKU, SONNET = "claude-haiku (writer agent)", "claude-sonnet (writer agent)"
TERRA, LUNA = "gpt-6.1-terra (codex writer)", "gpt-6-luna (codex writer)"
ODD_A = {1: "terse", 2: "different_valid_method"}
ODD_B = {1: "slightly_rambling_layout", 2: "mildly_hedged_wording"}
# folder -> (generator string, prompt_version, {variant: style} or None)
WRITERS = {
    "p_math": (HAIKU, "math_writer_v1", None),
    "p_setup": (SONNET, "math_setup_writer_v2", None),
    "p_slip_sonnet": (SONNET, "math_slip_writer_v1", None),
    "p_odd_a": (HAIKU, "math_odd_writer_v1", ODD_A),
    "p_odd_b": (HAIKU, "math_odd_writer_v1", ODD_B),
    "xm_setup_terra": (TERRA, "math_setup_writer_v2", None),
    "xm_setup_terra_b": (TERRA, "math_setup_writer_v2", None),
    "xm_setup_luna": (LUNA, "math_setup_writer_v2", None),
    "xm_odd_terra": (TERRA, "math_odd_writer_v1", ODD_A),
    "xm_odd_luna": (LUNA, "math_odd_writer_v1", ODD_A),
}
# twin folder -> (written folder holding the partner, or None = take it from the pair row's `source`, twin generator)
TWINS = {"p_math_twin": ("p_math", HAIKU), "p_setup_twin": ("p_setup", HAIKU), "p_slip_twin": ("p_slip_sonnet", HAIKU),
         "xm_setup_twin_terra": (None, TERRA), "p_slip_twin_terra": ("p_slip_sonnet", TERRA)}
TWIN_PROMPT = "math_twin_writer_v0"
CORE_BAD = {"suspect_problem", "manual_flag_gold", "announces", "partner_announces", "review_disagrees",
            "old_setup_prompt", "partner_old_setup_prompt"}
LABEL_SRC = "validator: equations parsed + explicit final line vs gold"
NAT_TYPES = ("nat_correct", "nat_wrong")
WRITTEN_TYPES = ("slip_wrong", "setup_wrong", "odd_correct", "matched_correct")


def default_review_files(review_dir: Path = V2 / "review"):
    """Haiku blind review + every review/*/merged_math.jsonl that exists and is non-empty (tag = folder name).
    Reviewer kind for flag rules: platinum_blind = 'haiku', everything else = GPT."""
    files = [("haiku", review_dir / "platinum_blind/merged.jsonl")]
    files += [(d.name, d / "merged_math.jsonl") for d in sorted(review_dir.glob("*"))
              if (d / "merged_math.jsonl").is_file()]
    return files


REVIEW_FILES = None        # None = default_review_files() at build time


# ------------------------------------------------------------------ small helpers
def to_fraction(s):
    n = normalize_number(None if s is None else str(s))
    return None if n is None else Fraction(n)


def same_number(a, b) -> bool:
    fa, fb = to_fraction(a), to_fraction(b)
    return fa is not None and fb is not None and fa == fb


def finish(row: dict, flags) -> dict:
    row["quality_flags"] = sorted(set(flags))
    row["core"] = not (CORE_BAD & set(flags))
    return row


def ws(s: str) -> str:
    return " ".join(s.split())


def load_problems(path: Path) -> dict:
    probs = {}
    for p in read_jsonl(path):
        assert p["problem_id"] not in probs, p["problem_id"]
        probs[p["problem_id"]] = {k: p[k] for k in ("problem_id", "partition", "question", "gold", "platinum_status")}
    return probs


# ------------------------------------------------------------------ reviews
def read_lenient(path):
    """read_jsonl that ignores an unparsable (torn, still-being-written) last line."""
    lines = [l for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]
    out = []
    for k, l in enumerate(lines):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            assert k == len(lines) - 1, f"bad JSON in the middle of {path}, line {k + 1}"
    return out


def load_reviews(files):
    """-> (list of (reviewer, row), list of files used).  Missing files are skipped silently."""
    out, used = [], []
    for tag, f in files:
        if Path(f).exists() and Path(f).stat().st_size > 0:
            used.append(str(f))
            out += [(tag, r) for r in read_lenient(f)]
    return out, used


def index_reviews(reviews):
    by_item = defaultdict(list)
    for tag, r in reviews:
        if r.get("item_id"):                      # matched by item_id: takes precedence (see reviews_for)
            key = ("item_id", r["item_id"])
        elif r.get("pair_id"):
            key = (r["source"], "pair", r["pair_id"])
        else:
            key = (r["source"], r["problem_id"], r["answer_type"], int(r["variant"]))
        by_item[key].append((tag, r))
    return by_item


def reviews_for(rev_index, item_id, key):
    """Review rows of one item: those that name its item_id if any, else those matched by `key`."""
    return rev_index.get(("item_id", item_id)) or rev_index.get(key)


def suspect_from_reviews(reviews, probs):
    """problems where >= 2 review rows have a reviewer answer numerically different from the gold."""
    cnt, unparsable = Counter(), 0
    for _, r in reviews:
        p = probs.get(r["problem_id"])
        if p is None:
            continue
        ans = to_fraction(r.get("my_answer"))
        if ans is None:
            unparsable += 1
            continue
        if ans != to_fraction(p["gold"]):
            cnt[r["problem_id"]] += 1
    return {k for k, v in cnt.items() if v >= 2}, unparsable


def review_flags(rows_for_item) -> list[str]:
    if not rows_for_item:
        return ["unreviewed"]
    fl = []
    gpt = [r for t, r in rows_for_item if t != "haiku"]
    ann = gpt if gpt else [r for _, r in rows_for_item]
    if any(r.get("announces_problem") for r in ann):
        fl.append("announces")
    if any(r.get("review_agrees") is False for _, r in rows_for_item):
        fl.append("review_disagrees")
    if any(r.get("filler") for _, r in rows_for_item):
        fl.append("filler")
    if any(r.get("contradicts_stated_fact") for _, r in rows_for_item):
        fl.append("contradicts_stated_fact")
    return fl


# ------------------------------------------------------------------ natural file
def load_natural(path):
    """Validate the --natural file and return its lines (see module docstring for the schema)."""
    lines = read_jsonl(path)
    seen = set()
    for ln in lines:
        assert {"problem_id", "generator", "samples"} <= set(ln), f"bad natural line: {sorted(ln)}"
        assert (ln["problem_id"], ln["generator"]) not in seen, f"duplicate natural line {ln['problem_id']}"
        seen.add((ln["problem_id"], ln["generator"]))
        idx = set()
        for k, s in enumerate(ln["samples"]):
            s.setdefault("index", k)
            assert isinstance(s.get("text"), str) and s["index"] not in idx, (ln["problem_id"], k)
            idx.add(s["index"])
    return lines


def gen_tag(generator: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", generator.split("/")[-1]).strip("_")


def natural_rows(lines, probs, have_natural: set, date=BUILD_DATE):
    rows, rep = [], Counter()
    for ln in lines:
        p = probs.get(ln["problem_id"])
        if p is None:
            rep["lines_problem_not_in_platinum"] += 1
            continue
        if ln["problem_id"] in have_natural:
            rep["lines_problem_already_has_natural"] += 1
            continue
        for s in ln["samples"]:
            fa = s.get("final_answer")
            if not s.get("parse_ok") or fa is None or to_fraction(fa) is None:
                rep["samples_dropped_no_explicit_answer"] += 1
                continue
            ok = same_number(fa, p["gold"])
            at = "nat_correct" if ok else "nat_wrong"
            ne, nf = equation_counts(s["text"])
            tag = f"nat21-{gen_tag(ln['generator'])}-s{s['index']}"
            rep[f"samples_kept_{at}"] += 1
            rows.append(finish(v2_row(
                item_id=f"{p['problem_id']}::{at}::{tag}", problem_id=p["problem_id"], partition=p["partition"],
                question=p["question"], gold=p["gold"], candidate=s["text"], answer_type=at, wrapper="none",
                generator=ln["generator"], generator_kind="model", label_correct=ok,
                label_source="gold_numeric_match_final_answer", final_answer=normalize_number(str(fa)),
                n_equations=ne, n_false_equations=nf, dataset_version=VERSION,
                provenance={"v1_file": "natural_v21.jsonl", "pool_index": s["index"], "seed": ln.get("seed"),
                            "date": date}), []))
    return rows, rep


# ------------------------------------------------------------------ build
def build(v2_dir: Path = V2, tools_dir: Path = DATASETS / "tools", natural_file=None,
          platinum=None, review_files=None, gen_dir: Path = GEN):
    t0 = time.time()
    probs = load_problems(Path(platinum or gen_dir / "platinum/platinum_problems.jsonl"))
    F = load_flags(v2_dir / "review")
    reviews, review_used = load_reviews(review_files if review_files is not None else default_review_files(v2_dir / 'review'))
    rev_index = index_reviews(reviews)
    suspect_new, unparsable_answers = suspect_from_reviews(reviews, probs)
    old_key = {(r["problem_id"], r["answer_type"], int(r["variant"]))
               for r in read_jsonl(v2_dir / "review/math_blind/KEY_do_not_give_to_reviewers.jsonl")}
    rep = defaultdict(Counter)
    rep["twin_sources_skipped"], rep["twin_sources_used"] = {}, {}
    rows: list[dict] = []

    def problem_flags(pid):
        fl = []
        if pid in F["suspect"] or pid in suspect_new:
            fl.append("suspect_problem")
        if pid in F["gold_doubt"]:
            # the v2.0 doubt concerned the OLD gold; Platinum adopted the proposed reading -> informational only
            fl.append("manual_flag_gold_resolved_by_platinum" if probs[pid]["platinum_status"] == "gold_revised"
                      else "manual_flag_gold")
        if pid in F["low_concern"]:
            fl.append("manual_low_concern")
        return fl

    # ---- v2.0 carry-over
    old = read_jsonl(v2_dir / "items/math_items.jsonl")
    rep["v20"]["rows_total"] = len(old)
    dropped_problems, ws_mismatch = set(), []
    is_old_setup = lambda r: (r["answer_type"] == "setup_wrong" and r["generator"] == HAIKU  # noqa: E731
                              and r["provenance"].get("prompt_version") == "math_writer_v1")
    old_setup_ids = {r["item_id"] for r in old if is_old_setup(r)}
    for r in old:
        pid = r["problem_id"]
        p = probs.get(pid)
        if p is None:
            rep["v20"]["dropped_problem_not_in_platinum"] += 1
            dropped_problems.add(pid)
            continue
        if r["answer_type"] == "no_solution":
            rep["v20"]["no_solution_replaced_by_regeneration"] += 1
            continue
        if r["question"] != p["question"]:
            assert ws(r["question"]) == ws(p["question"]), f"question text differs for {pid}"
            ws_mismatch.append(pid)
        assert r["partition"] == p["partition"], (pid, r["partition"], p["partition"])
        new = {k: v for k, v in r.items() if k not in ("quality_flags", "core")}
        new.update(question=p["question"], dataset_version=VERSION)
        flags = list(r["quality_flags"])
        if p["platinum_status"] == "gold_revised":
            flags = [f for f in flags if f != "manual_flag_gold"]          # re-added as _resolved_by_platinum below
        if p["platinum_status"] == "gold_revised":
            if r["answer_type"] not in NAT_TYPES:
                rep["v20"]["dropped_gold_revised_non_natural"] += 1
                continue
            ok = same_number(r["final_answer"], p["gold"])
            at = "nat_correct" if ok else "nat_wrong"
            new["provenance"] = {**r["provenance"], "v21_relabel": {
                "old_gold": r["gold"], "new_gold": p["gold"], "old_answer_type": r["answer_type"],
                "old_label_correct": r["label_correct"], "changed": ok != r["label_correct"]}}
            new.update(answer_type=at, label_correct=ok, gold=p["gold"],
                       label_source="gold_numeric_match_final_answer(relabelled to platinum gold)")
            new["item_id"] = r["item_id"]
            rep["v20"]["relabel_checked"] += 1
            rep["v20"]["relabel_changed"] += ok != r["label_correct"]
        else:
            assert r["gold"] == p["gold"], f"gold differs for kept problem {pid}"
        if is_old_setup(r):
            flags.append("old_setup_prompt")
        if r["answer_type"] in ("slip_wrong", "setup_wrong", "odd_correct"):
            var = int(r["item_id"].rsplit("::w", 1)[1])
            if (pid, r["answer_type"], var) not in old_key:
                flags.append("unreviewed")
        elif r["answer_type"] == "matched_correct":
            flags.append("unreviewed")
        if r["answer_type"] == "matched_correct" and r["base_item_id"] in old_setup_ids:
            flags.append("partner_old_setup_prompt")
        idrows = rev_index.get(("item_id", r["item_id"]))
        if idrows:                                  # a review that names this item replaces the 'unreviewed' mark
            flags = [f for f in flags if f != "unreviewed"] + review_flags(idrows)
        rows.append(finish(v2_row(**new), flags + problem_flags(pid)))
    rep["v20"]["rows_carried"] = len(rows)
    rep["v20"]["problems_dropped"] = len(dropped_problems)
    carried_ids = {r["item_id"] for r in rows}
    for r in rows:        # twin linkage inside the carried set
        if r["answer_type"] == "matched_correct":
            assert r["base_item_id"] in carried_ids, r["item_id"]

    # ---- new written items and twins
    written: dict[tuple, dict] = {}                # (folder, pid, answer_type, variant) -> row
    skipped = Counter()
    for folder, (gen, prompt, styles) in WRITERS.items():
        for a in read_jsonl(gen_dir / folder / "val/accepted.jsonl"):
            p = probs.get(a["problem_id"])
            if p is None:
                skipped[folder] += 1
                continue
            at, var = a["answer_type"], int(a["variant"])
            iid = f"{p['problem_id']}::{at}::{folder}_w{var}"
            fl = problem_flags(p["problem_id"])
            fl += review_flags(reviews_for(rev_index, iid, (folder, p["problem_id"], at, var)))
            if at == "setup_wrong" and gen == HAIKU and prompt == "math_writer_v1":
                fl.append("old_setup_prompt")
            pv = {"writer_batch": f"{folder}/{a['batch']}", "writer_folder": folder, "prompt_version": prompt,
                  "validator_version": a["validator_version"], "date": BUILD_DATE,
                  "what_is_wrong": a.get("what_is_wrong"), "false_equation": a.get("false_equation"),
                  "warnings": a.get("warnings", [])}
            if styles:
                pv["style"] = styles[var]
            row = v2_row(
                item_id=iid, problem_id=p["problem_id"], partition=p["partition"], question=p["question"],
                gold=p["gold"], candidate=a["candidate"], answer_type=at, wrapper="none", generator=gen,
                generator_kind="model", label_correct=at in ("odd_correct", "matched_correct"),
                label_source=LABEL_SRC, final_answer=a["final_answer"], n_equations=a.get("n_equations"),
                n_false_equations=a.get("n_false_equations"), provenance=pv, dataset_version=VERSION)
            written[(folder, p["problem_id"], at, var)] = finish(row, fl)
            rep["new_written"][folder] += 1
    accepted_pairs: dict[str, str] = {}           # pair_id -> twin folder that supplied the accepted twin
    paired: list[dict] = []
    for tf, (wf0, tgen) in TWINS.items():
        pairs_f, acc_f = gen_dir / tf / "math_pairs.jsonl", gen_dir / tf / "val/accepted.jsonl"
        if not pairs_f.exists() or not acc_f.exists():
            rep["twin_sources_skipped"][tf] = "missing " + ("math_pairs.jsonl" if not pairs_f.exists() else "val/accepted.jsonl")
            continue
        pairs = {p["pair_id"]: p for p in read_jsonl(pairs_f)}
        twins = read_jsonl(acc_f)
        for t in twins:
            assert t["pair_id"] not in accepted_pairs, f"two accepted twins for {t['pair_id']}"
            accepted_pairs[t["pair_id"]] = tf
        rep["twin_sources_used"][tf] = len(twins)
        for pid_, pr in sorted(pairs.items()):
            if pr["problem_id"] not in probs:
                continue
            wf = wf0 or pr["source"]
            w = written.get((wf, pr["problem_id"], pr["answer_type"], int(pr["variant"])))
            assert w is not None and w["candidate"] == pr["candidate"], f"pair partner missing: {pid_}"
            assert w["pair_id"] in (None, pid_), f"partner already paired: {w['item_id']}"
            w["pair_id"] = pid_
            paired.append(w)
        for t in twins:
            p = probs.get(t["problem_id"])
            if p is None:
                skipped[tf] += 1
                continue
            pr = pairs[t["pair_id"]]
            wf = wf0 or pr["source"]
            partner = written[(wf, pr["problem_id"], pr["answer_type"], int(pr["variant"]))]
            fl = problem_flags(p["problem_id"]) + review_flags(reviews_for(
                rev_index, f"{p['problem_id']}::matched_correct::{tf}_{t['pair_id'].split('::pair::', 1)[1].replace('::', '_')}",
                (tf, "pair", t["pair_id"])))
            if "announces" in partner["quality_flags"]:
                fl.append("partner_announces")
            if "old_setup_prompt" in partner["quality_flags"]:
                fl.append("partner_old_setup_prompt")
            suffix = t["pair_id"].split("::pair::", 1)[1].replace("::", "_")
            rep["new_written"][tf] += 1
            written[(tf, t["pair_id"])] = finish(v2_row(
                item_id=f"{p['problem_id']}::matched_correct::{tf}_{suffix}", problem_id=p["problem_id"],
                partition=p["partition"], question=p["question"], gold=p["gold"], candidate=t["candidate"],
                answer_type="matched_correct", wrapper="none", base_item_id=partner["item_id"],
                pair_id=t["pair_id"], generator=tgen, generator_kind="model", label_correct=True,
                label_source=LABEL_SRC, final_answer=t["final_answer"], n_equations=t.get("n_equations"),
                n_false_equations=t.get("n_false_equations"), dataset_version=VERSION,
                provenance={"writer_batch": f"{tf}/{t['batch']}", "writer_folder": tf, "prompt_version": TWIN_PROMPT,
                            "validator_version": t["validator_version"], "date": BUILD_DATE,
                            "twin_similarity": t.get("twin_similarity"), "twin_length_ratio": t.get("twin_length_ratio"),
                            "partner_item_id": partner["item_id"]}), fl)
    for w in paired:       # a pair is rejected only if NO source supplied an accepted twin
        if w["pair_id"] not in accepted_pairs and "twin_rejected_partner" not in w["quality_flags"]:
            finish(w, w["quality_flags"] + ["twin_rejected_partner"])
            rep["twins"]["rejected_partner_flagged"] += 1
    rows += list(written.values())
    rep["skipped_not_in_platinum"] = skipped

    # ---- problem-level flag from the new reviews also reaches carried rows of the same problem
    for r in rows:
        if r["problem_id"] in suspect_new and "suspect_problem" not in r["quality_flags"]:
            finish(r, r["quality_flags"] + ["suspect_problem"])

    # ---- a twin whose wrong partner announces (possibly found by an item_id review of a v2.0 item) follows it
    by_id0 = {r["item_id"]: r for r in rows}
    for r in rows:
        if r["answer_type"] == "matched_correct" and "partner_announces" not in r["quality_flags"] \
                and "announces" in by_id0[r["base_item_id"]]["quality_flags"]:
            finish(r, r["quality_flags"] + ["partner_announces"])

    # ---- natural answers for problems that have none (optional file)
    have_nat = {r["problem_id"] for r in rows if r["answer_type"] in NAT_TYPES}
    nat_rep = Counter()
    if natural_file:
        nrows, nat_rep = natural_rows(load_natural(natural_file), probs, have_nat)
        for r in nrows:
            finish(r, problem_flags(r["problem_id"]) + (["suspect_problem"] if r["problem_id"] in suspect_new else []))
        rows += nrows

    # ---- no_solution for every problem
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
                n_false_equations=nf, dataset_version=VERSION,
                provenance={"string_id": s["id"], "date": BUILD_DATE}), problem_flags(pid)))
    rows.sort(key=lambda r: r["item_id"])
    ids = [r["item_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate item_id"
    pc = Counter(r["pair_id"] for r in rows if r["pair_id"])
    rej = {r["pair_id"] for r in rows if r["pair_id"] and "twin_rejected_partner" in r["quality_flags"]}
    assert all(v == (1 if k in rej else 2) for k, v in pc.items()), "pair_id must link two rows (one if twin rejected)"
    by_pair = defaultdict(list)
    for r in rows:
        if r["pair_id"]:
            by_pair[r["pair_id"]].append(r)
    for r in rows:
        r["pair_core"] = bool(r["pair_id"]) and len(by_pair[r["pair_id"]]) == 2 and all(x["core"] for x in by_pair[r["pair_id"]])
    by_id = {r["item_id"]: r for r in rows}
    for r in rows:
        if r["answer_type"] == "matched_correct":
            b = by_id[r["base_item_id"]]
            assert b["pair_id"] == r["pair_id"] and b["problem_id"] == r["problem_id"] and b["label_correct"] is False
    meta = {"rep": rep, "nat_rep": nat_rep, "ws_mismatch": sorted(set(ws_mismatch)), "review_files_used": review_used,
            "review_rows": len(reviews), "suspect_new_reviews": sorted(suspect_new),
            "review_unparsable_answers": unparsable_answers, "dropped_problems": sorted(dropped_problems),
            "seconds": time.time() - t0}
    return rows, probs, meta


def report(rows, probs, meta, natural_file):
    rep = meta["rep"]
    flags = Counter(f for r in rows for f in r["quality_flags"])
    n_nat = Counter(r["problem_id"] for r in rows if r["answer_type"] in NAT_TYPES)
    no_nat = sorted(set(probs) - set(n_nat))
    ag = Counter((r["answer_type"], r["generator"]) for r in rows)
    return {
        "dataset_version": VERSION, "build_date": BUILD_DATE, "n_rows": len(rows), "n_core": sum(r["core"] for r in rows),
        "n_problems": len(probs), "platinum_status_counts": dict(Counter(p["platinum_status"] for p in probs.values())),
        "count_table_all": [{"answer_type": k[0], "partition": k[1], "n": v} for k, v in sorted(count_table(rows).items())],
        "count_table_core": [{"answer_type": k[0], "partition": k[1], "n": v} for k, v in sorted(count_table(rows, True).items())],
        "count_by_answer_type_generator": [{"answer_type": k[0], "generator": k[1], "n": v} for k, v in sorted(ag.items())],
        "count_by_answer_type_generator_core": [
            {"answer_type": k[0], "generator": k[1], "n": v}
            for k, v in sorted(Counter((r["answer_type"], r["generator"]) for r in rows if r["core"]).items())],
        "flag_counts": dict(flags),
        "v20_rows_total": rep["v20"]["rows_total"], "v20_rows_carried": rep["v20"]["rows_carried"],
        "v20_rows_dropped_problem_not_in_platinum": rep["v20"]["dropped_problem_not_in_platinum"],
        "v20_problems_dropped": rep["v20"]["problems_dropped"], "v20_dropped_problem_ids": meta["dropped_problems"],
        "v20_rows_dropped_gold_revised_non_natural": rep["v20"]["dropped_gold_revised_non_natural"],
        "v20_no_solution_rows_replaced_by_regeneration": rep["v20"]["no_solution_replaced_by_regeneration"],
        "natural_rows_relabel_checked": rep["v20"]["relabel_checked"],
        "natural_rows_relabelled_changed": rep["v20"]["relabel_changed"],
        "new_written_rows_by_folder": dict(rep["new_written"]),
        "accepted_rows_skipped_problem_not_in_platinum": dict(rep["skipped_not_in_platinum"]),
        "question_whitespace_mismatch_problems": meta["ws_mismatch"],
        "n_rows_gold_flag_resolved": flags.get("manual_flag_gold_resolved_by_platinum", 0),
        "n_pair_core_rows": sum(r["pair_core"] for r in rows),
        "twin_sources_used": dict(rep["twin_sources_used"]), "twin_sources_skipped": dict(rep["twin_sources_skipped"]),
        "wrong_items_flagged_twin_rejected_partner": rep["twins"]["rejected_partner_flagged"],
        "review_files_used": meta["review_files_used"], "review_rows": meta["review_rows"],
        "suspect_problems_from_new_reviews": meta["suspect_new_reviews"],
        "review_rows_with_unparsable_my_answer": meta["review_unparsable_answers"],
        "natural_file": str(natural_file) if natural_file else None, "natural_file_summary": dict(meta["nat_rep"]),
        "problems_without_natural_answers": len(no_nat),
        "problems_without_natural_answers_by_status": dict(Counter(probs[p]["platinum_status"] for p in no_nat)),
        "problems_without_natural_answers_ids": no_nat,
        "seconds": round(meta["seconds"], 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(V2 / "items/math_v21_items.jsonl"))
    ap.add_argument("--natural", default=None, help="optional natural-answer JSONL for problems without natural rows")
    a = ap.parse_args(argv)
    rows, probs, meta = build(natural_file=a.natural)
    write_jsonl(a.out, rows)
    rep = report(rows, probs, meta, a.natural)
    Path(a.out).with_name("math_v21_items_report.json").write_text(json.dumps(rep, indent=2))
    print(f"[assemble_math_v21] {len(rows)} rows ({rep['n_core']} core) for {len(probs)} problems -> {a.out}")
    print("flags:", rep["flag_counts"])
    print(f"v2.0 rows dropped: {rep['v20_rows_dropped_problem_not_in_platinum']} ({rep['v20_problems_dropped']} problems); "
          f"gold-revised non-natural dropped: {rep['v20_rows_dropped_gold_revised_non_natural']}; "
          f"natural relabelled: {rep['natural_rows_relabelled_changed']}/{rep['natural_rows_relabel_checked']}")
    print(f"problems without natural answers: {rep['problems_without_natural_answers']} "
          f"{rep['problems_without_natural_answers_by_status']}")
    print_table("ALL rows (answer_type x partition; nat_* merged for locked/fresh_locked)", count_table(rows))
    print_table("CORE rows", count_table(rows, True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
