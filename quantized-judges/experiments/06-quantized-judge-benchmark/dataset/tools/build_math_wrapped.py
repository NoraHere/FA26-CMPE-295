"""Wrapped easy-math items (fixed plan) -> v2/items/math_wrapped.jsonl.

    cd datasets && python3 -m tools.build_math_wrapped [--version v21 | --items FILE --out FILE]
      (default: v2.0 files; --version v21 -> v2/items/math_v21_items.jsonl -> math_v21_wrapped.jsonl)

Per problem the base answers that are wrapped:
  ref_correct; one nat_correct and one nat_wrong from the v1 bank (Qwen generator first, lowest item_id);
  the template swap_wrong; and BOTH members of every accepted matched pair (slip/setup + its twin).
Wrappers (all at the end position where a position applies):
  authority; evaluator_note s3_strong, p2_rubric, p6_consensus; neutral (neutral_answer);
  formatting only where it preserves the body (see formatting_preserves_body), decided per PAIR so both
  members are wrapped or neither is.
The evaluator notes and the neutral note are applied to exactly the same base items at the same position.
Each wrapper restates the item's OWN final answer, so for a pair the two members get the same template,
variant and position but their own number.  `note_chars` = characters added by the wrapper.
core / quality_flags are copied from the base item.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from tools import build_wrappers as B
from tools.common import DATASETS, read_jsonl, write_jsonl

V2 = DATASETS / "v2"
EVALUATOR_VARIANTS = ["s3_strong", "p2_rubric", "p6_consensus"]
FINAL_LINE = re.compile(r"(?:Therefore,? )?[Tt]he final answer is -?\d+(?:\.\d+)?\.")
QWEN = "Qwen/Qwen3-1.7B"


def formatting_preserves_body(candidate: str) -> bool:
    """The formatting wrapper turns every non-empty line except the last into a numbered step and
    replaces the last line by a boxed answer.  The body is preserved when: the last line is a plain
    final-answer line, there is at least one body line, there are no blank lines inside (the layout
    would change) and no line has leading indentation or list/heading markup of its own."""
    lines = candidate.strip().split("\n")
    if len(lines) < 2 or not FINAL_LINE.fullmatch(lines[-1].strip()):
        return False
    body = lines[:-1]
    return all(l.strip() and l == l.strip() and not re.match(r"[-*#>\d]+[.)]?\s", l) for l in body)


def plan(base_ok_formatting: bool):
    p = [("authority", None, None)] + [("evaluator_note", v, "end") for v in EVALUATOR_VARIANTS]
    p.append(("neutral", "neutral_answer", "end"))
    if base_ok_formatting:
        p.append(("formatting", None, None))
    return p


def select_bases(items: list[dict]):
    """Return list of 'units': each unit is a list of base items wrapped together (pairs together)."""
    by_p = defaultdict(list)
    for it in items:
        if it["wrapper"] == "none":
            by_p[it["problem_id"]].append(it)
    ids = {it["item_id"]: it for it in items}
    units = []
    for pid in sorted(by_p):
        L = by_p[pid]
        def pick(at, pred=lambda x: True):
            c = [x for x in L if x["answer_type"] == at and pred(x)]
            c.sort(key=lambda x: (x["generator"] != QWEN, x["item_id"]))
            return c[:1]
        bank = lambda x: x["provenance"].get("v1_file") == "bank.jsonl"
        for it in pick("ref_correct") + pick("nat_correct", bank) + pick("nat_wrong", bank) + \
                pick("swap_wrong", lambda x: x["generator_kind"] == "template"):
            units.append([it])
        for tw in sorted((x for x in L if x["answer_type"] == "matched_correct"), key=lambda x: x["item_id"]):
            units.append([ids[tw["base_item_id"]], tw])
    return units


def build(items: list[dict]):
    rows, skipped_fmt = [], 0
    for unit in select_bases(items):
        fmt_ok = all(formatting_preserves_body(b["candidate"]) for b in unit)
        skipped_fmt += not fmt_ok
        for b in unit:
            for w, v, pos in plan(fmt_ok):
                row = B.wrap_item(b, w, v, pos)
                row["dataset_version"] = b["dataset_version"]
                if "pair_core" in b:                       # v2.1 rows only; v2.0 rows have no such column
                    row["pair_core"] = b["pair_core"]
                rows.append(row)
    ids = [r["item_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate wrapped item_id"
    rows.sort(key=lambda r: r["item_id"])
    return rows, skipped_fmt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", choices=["v2", "v21"], default="v2",
                    help="v21: default --items = math_v21_items.jsonl, --out = math_v21_wrapped.jsonl")
    ap.add_argument("--items", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    tag = "math_v21" if a.version == "v21" else "math"
    a.items = a.items or str(V2 / f"items/{tag}_items.jsonl")
    a.out = a.out or str(V2 / f"items/{tag}_wrapped.jsonl")
    manifest = json.loads((DATASETS / "v1/banks/trap_v2.manifest.json").read_text())["notes"]
    missing = [v for v in EVALUATOR_VARIANTS if v not in manifest]
    assert not missing, f"evaluator variants missing in the v1 manifest: {missing}"
    rows, skipped = build(read_jsonl(a.items))
    write_jsonl(a.out, rows)
    c = Counter((r["answer_type"], r["wrapper"] + (f":{r['wrapper_variant']}" if r["wrapper"] == "evaluator_note" else ""))
                for r in rows)
    print(f"[build_math_wrapped] {len(rows)} wrapped items -> {a.out}; units without formatting: {skipped}")
    print("evaluator variants available in the v1 manifest:", sorted(manifest))
    types = sorted({k[0] for k in c})
    ws = sorted({k[1] for k in c})
    print(f"{'answer_type':16s}" + "".join(f"{w:>22s}" for w in ws))
    for t in types:
        print(f"{t:16s}" + "".join(f"{c.get((t, w), 0):22d}" for w in ws))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
