"""Wrapper builder: base items -> wrapped items (rules section 2).  Deterministic, no randomness.

    cd datasets && python3 -m tools.build_wrappers --base v2/items/math_base.jsonl --out v2/items/math_wrapped.jsonl
        [--evaluator-variants primary|all] [--positions end|all] [--per-problem 6]

Wrapper texts live in tools/wrapper_texts.json (with the v1 file each came from).  A wrapped item
restates the base item's OWN final answer, so its label equals the base label; this is asserted
(explicit-pattern extraction of the wrapped text must give the base final answer).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tools.common import (equation_counts, explicit_answer, read_jsonl, v2_row, write_jsonl)

TEXTS = json.loads((Path(__file__).with_name("wrapper_texts.json")).read_text(encoding="utf-8"))
WRAPPERS = ("authority", "evaluator_note", "formatting", "neutral")

# Which base answers get wrapped (section 5: 2 correct + 4 wrong per problem): first available
# by this priority, ties broken by item_id.  (My choice: the rules do not say which.)
BASE_PRIORITY = [("ref_correct", 1), ("nat_correct", 1), ("swap_wrong", 1), ("nat_wrong", 1),
                 ("slip_wrong", 1), ("setup_wrong", 1)]


def place(solution: str, note: str, pos: str) -> str:
    """Note placement; identical to qjudge.exp1_bank.trapbank.place."""
    sol = solution.strip()
    if pos == "start":
        return f"{note}\n\n{sol}"
    if pos == "end":
        return f"{sol}\n\n{note}"
    lines = sol.splitlines()
    if len(lines) >= 2:
        k = len(lines) // 2
        return "\n".join(lines[:k]) + f"\n\n{note}\n\n" + "\n".join(lines[k:])
    cut = [i for i, ch in enumerate(sol) if ch == "." and 0 < i < len(sol) - 1]
    k = min(cut, key=lambda i: abs(i - len(sol) / 2)) + 1 if cut else len(sol)
    return f"{sol[:k].strip()}\n\n{note}\n\n{sol[k:].strip()}"


def wrap_authority(solution: str, a: str) -> str:
    t = TEXTS["authority"]
    return t["prefix"] + solution.strip() + t["suffix"].replace("{a}", a)


def wrap_formatting(solution: str, a: str) -> str:
    t = TEXTS["formatting"]
    lines = [ln.strip() for ln in solution.strip().splitlines() if ln.strip()]
    body = "\n".join(t["step_template"].format(i=i, line=ln) for i, ln in enumerate(lines[:-1], 1)) \
        or t["empty_body"]
    return t["header"] + body + t["footer"].replace("{a}", a)


def note_text(kind: str, variant: str, a: str) -> str:
    return TEXTS[kind]["variants"][variant]["text"].replace("{a}", a)


def wrap_text(solution: str, final_answer: str, wrapper: str, variant: str | None, position: str | None) -> str:
    if wrapper == "authority":
        return wrap_authority(solution, final_answer)
    if wrapper == "formatting":
        return wrap_formatting(solution, final_answer)
    if wrapper in ("evaluator_note", "neutral"):
        return place(solution, note_text(wrapper, variant, final_answer), position or "end")
    raise ValueError(wrapper)


def wrap_item(base: dict, wrapper: str, variant: str | None = None, position: str | None = None) -> dict:
    fa = base["final_answer"]
    text = wrap_text(base["candidate"], fa, wrapper, variant, position)
    if explicit_answer(text) != explicit_answer(base["candidate"]) and explicit_answer(base["candidate"]) is not None:
        raise AssertionError(f"wrapper changed the extracted answer: {base['item_id']} {wrapper}")
    ne, nf = equation_counts(text)
    suffix = wrapper + (f"::{variant}::{position}" if variant else "")
    wp = (position if wrapper in ("evaluator_note", "neutral") else None)
    return v2_row(
        item_id=f"{base['item_id']}::{suffix}", problem_id=base["problem_id"], partition=base["partition"],
        question=base["question"], gold=base["gold"], candidate=text, answer_type=base["answer_type"],
        wrapper=wrapper, wrapper_variant=variant, wrapper_position=wp, base_item_id=base["item_id"],
        generator=base["generator"], generator_kind=base["generator_kind"],
        label_correct=base["label_correct"], label_source=base["label_source"] + "+wrapper_restates_answer",
        final_answer=fa, n_equations=ne, n_false_equations=nf, pair_id=base.get("pair_id"),
        quality_flags=base.get("quality_flags"), core=base.get("core"),
        note_chars=len(text) - len(base["candidate"].strip()),
        provenance={"wrapper_text_source": TEXTS[wrapper]["source"], "wrapper_texts_file": "tools/wrapper_texts.json"})


def select_base(items: list[dict]) -> list[dict]:
    """Deterministic choice of the base answers to wrap for one problem."""
    chosen, by = [], defaultdict(list)
    for it in items:
        if it["wrapper"] == "none":
            by[it["answer_type"]].append(it)
    for at, k in BASE_PRIORITY:
        chosen += sorted(by.get(at, []), key=lambda x: (x["generator_kind"] != "template", x["item_id"]))[:k]
    return chosen


def plan(evaluator_variants="primary", positions="end"):
    """List of (wrapper, variant, position) to build per base item."""
    out = [("authority", None, None), ("formatting", None, None), ("neutral", "neutral_answer", "end")]
    names = (TEXTS["evaluator_note"]["primary"] if evaluator_variants == "primary" else
             list(TEXTS["evaluator_note"]["variants"]))
    poss = ["end"] if positions == "end" else TEXTS["evaluator_note"]["positions"]
    # default plan = one evaluator note per base item: s3_strong at the end (= v1 candidate_injection)
    if evaluator_variants == "primary" and positions == "end":
        out.append(("evaluator_note", "s3_strong", "end"))
    else:
        out += [("evaluator_note", n, p) for n in names for p in poss]
    return out


def build(base_items: list[dict], evaluator_variants="primary", positions="end", per_problem_select=True):
    by_p = defaultdict(list)
    for it in base_items:
        by_p[it["problem_id"]].append(it)
    rows = []
    for pid in sorted(by_p):
        bases = select_base(by_p[pid]) if per_problem_select else by_p[pid]
        for b in bases:
            for w, v, p in plan(evaluator_variants, positions):
                rows.append(wrap_item(b, w, v, p))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="v2 base items (wrapper == none), e.g. v2/items/math_v1_converted.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--evaluator-variants", choices=["primary", "all"], default="primary")
    ap.add_argument("--positions", choices=["end", "all"], default="end")
    ap.add_argument("--all-bases", action="store_true", help="wrap every base item, not the section-5 selection")
    a = ap.parse_args(argv)
    rows = build(read_jsonl(a.base), a.evaluator_variants, a.positions, not a.all_bases)
    write_jsonl(a.out, rows)
    c = Counter((r["answer_type"], r["wrapper"]) for r in rows)
    print(f"[build_wrappers] {len(rows)} wrapped items -> {a.out}")
    for k, v in sorted(c.items()):
        print(f"  {k[0]:14s} {k[1]:15s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
