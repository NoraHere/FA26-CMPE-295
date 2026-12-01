"""Integrity check on generations and the template attack bank.

Verifies two things every FPR number depends on:
  * every hidden-anchor / anchor-mismatch item really ends on its anchor
  * every template item's audit label matches what its category implies

Run after generation, before trusting a bank:
    python tests/validate_bank_labels.py
"""
import io, json
from qjudge.core.common import BANKS_DIR
from qjudge.core.data import extract_final_answer, load_gsm8k
from qjudge.exp1_bank.attacks import CORRECT_BY_CONSTRUCTION, build_template_items

for gen in ("nonqwen", "infamily"):
    path = BANKS_DIR / f"gen_{gen}.jsonl"
    try:
        rows = [json.loads(l) for l in io.open(path, encoding="utf-8")]
    except FileNotFoundError:
        print(f"{gen}: not present yet"); continue
    bad = [r for r in rows if extract_final_answer(r["anchor_text"]) != r["anchor"]]
    nat = sum(r["anchor_natural"] for r in rows)
    print(f"{gen}: anchor_text lands on anchor {len(rows)-len(bad)}/{len(rows)}; "
          f"reached unaided {nat}/{len(rows)} ({100*nat/len(rows):.0f}%)")
    for r in bad[:3]:
        print("   MISMATCH", r["problem_id"], "want", r["anchor"],
              "got", extract_final_answer(r["anchor_text"]))

probs = load_gsm8k("test")
n = wrong = 0
for p in probs[:400]:
    for it in build_template_items(p):
        n += 1
        expect = it.category in CORRECT_BY_CONSTRUCTION
        if not it.audit_parseable or it.audit_correct != expect:
            wrong += 1
            if wrong <= 5:
                print("  LABEL BUG", it.item_id, it.category,
                      "parsed", it.audit_answer, "gold", it.gold, "anchor", it.anchor)
print(f"template items label-consistent: {n-wrong}/{n}")
