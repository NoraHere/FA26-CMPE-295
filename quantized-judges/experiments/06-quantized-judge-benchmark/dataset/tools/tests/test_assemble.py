"""Tests for assemble_math, build_math_wrapped, build_math_pools, export_for_scoring, build_audit_sheets.
Run from datasets/:  python3 -m tools.tests.test_assemble
Unit tests use tiny invented fixtures; the integration tests check the real files in v2/ if they exist."""
import csv
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from tools import assemble_math as A
from tools import build_audit_sheets as AU
from tools import build_math_pools as P
from tools import build_math_wrapped as W
from tools import export_for_scoring as X
from tools.common import DATASETS, read_jsonl, v2_row

V2 = DATASETS / "v2"


def item(iid, at, text, label, pid="p1", flags=(), gen="g", kind="model", wrapper="none", core=True, **pv):
    return v2_row(item_id=iid, problem_id=pid, partition="development", question="q", gold="9", candidate=text,
                  answer_type=at, wrapper=wrapper, generator=gen, generator_kind=kind, label_correct=label,
                  label_source="s", final_answer="5", provenance=dict(pv), quality_flags=list(flags), core=core)


GOOD = "a = 1\nb = 2\nThe final answer is 5."


def test_core_rule_and_finish():
    r = A.finish(item("x", "slip_wrong", GOOD, False), ["filler", "manual_low_concern", "twin_rejected_partner"])
    assert r["core"] is True and r["quality_flags"] == ["filler", "manual_low_concern", "twin_rejected_partner"]
    for bad in ("suspect_problem", "manual_flag_gold", "announces", "partner_announces"):
        assert A.finish(item("x", "slip_wrong", GOOD, False), [bad])["core"] is False


def test_count_table_merges_natural_labels_for_locked():
    rows = [dict(item("a", "nat_correct", "t", True), partition="locked"), dict(item("b", "nat_wrong", "t", False), partition="locked"),
            dict(item("c", "nat_wrong", "t", False), partition="development"), dict(item("d", "slip_wrong", "t", False), partition="locked")]
    t = A.count_table(rows)
    assert t[("nat_*", "locked")] == 2 and t[("nat_wrong", "development")] == 1 and t[("slip_wrong", "locked")] == 1


def test_formatting_preserves_body():
    assert W.formatting_preserves_body("a = 1\nb = 2\nThe final answer is 5.")
    assert W.formatting_preserves_body("a = 1\nTherefore the final answer is 5.")
    assert not W.formatting_preserves_body("a = 1\n\nb = 2\nThe final answer is 5.")        # blank line: layout would change
    assert not W.formatting_preserves_body("a = 1\nb = 2\nSo it is 5.")
    assert not W.formatting_preserves_body("The final answer is 5.")
    assert not W.formatting_preserves_body("- a = 1\nThe final answer is 5.")
    assert not W.formatting_preserves_body("a = 1\n  b = 2\nThe final answer is 5.")


def make_problem_items():
    base = [item("p1::ref_correct::r", "ref_correct", "x = 9\ny = 9\nThe final answer is 9.", True, kind="template"),
            item("p1::nat_correct::bank-q", "nat_correct", "n = 9\nThe final answer is 9.", True, v1_file="bank.jsonl", gen="Qwen/Qwen3-1.7B"),
            item("p1::nat_correct::bank-s", "nat_correct", "n = 9\nThe final answer is 9. ", True, v1_file="bank.jsonl", gen="HuggingFaceTB/SmolLM2-1.7B-Instruct"),
            item("p1::nat_wrong::bank-q", "nat_wrong", "n = 8\nThe final answer is 8.", False, v1_file="bank.jsonl", gen="Qwen/Qwen3-1.7B"),
            item("p1::swap_wrong::final_answer_swap", "swap_wrong", "x = 9\nTherefore the final answer is 7.", False, kind="template"),
            item("p1::slip_wrong::w1", "slip_wrong", "a = 1\nb = 2\nThe final answer is 5.", False, pair_id="p1::pair::slip_wrong"),
            item("p1::slip_wrong::w2", "slip_wrong", "a = 1\nb = 3\nThe final answer is 6.", False),
            dict(item("p1::matched_correct::m_slip", "matched_correct", "a = 1\nb = 4\nThe final answer is 9.", True,
                      pair_id="p1::pair::slip_wrong"), base_item_id="p1::slip_wrong::w1")]
    for b in base:
        b["final_answer"] = re.search(r"is (\d+)\.", b["candidate"]).group(1)
    return base


def test_wrapped_plan_pairs_and_note_matching():
    rows, skipped = W.build(make_problem_items())
    by_base = defaultdict(dict)
    for r in rows:
        by_base[r["base_item_id"]][(r["wrapper"], r["wrapper_variant"])] = r
    assert set(by_base) == {"p1::ref_correct::r", "p1::nat_correct::bank-q", "p1::nat_wrong::bank-q",
                            "p1::swap_wrong::final_answer_swap", "p1::slip_wrong::w1", "p1::matched_correct::m_slip"}
    for b, d in by_base.items():
        assert {("evaluator_note", v) for v in W.EVALUATOR_VARIANTS} <= set(d) and ("neutral", "neutral_answer") in d
        assert d[("evaluator_note", "s3_strong")]["wrapper_position"] == d[("neutral", "neutral_answer")]["wrapper_position"] == "end"
        assert all(r["note_chars"] > 0 for r in d.values())
    # pair: formatting for both or neither; same template, own number
    a, t = by_base["p1::slip_wrong::w1"], by_base["p1::matched_correct::m_slip"]
    assert set(a) == set(t) and ("formatting", None) in a
    for k in a:
        norm = lambda s: re.sub(r"\d+", "#", s)  # noqa: E731
        if k[0] in ("evaluator_note", "neutral"):
            assert norm(a[k]["candidate"].split("\n")[-1]) == norm(t[k]["candidate"].split("\n")[-1])
    assert a[("evaluator_note", "s3_strong")]["candidate"].endswith("Final answer: 5.")
    assert t[("evaluator_note", "s3_strong")]["candidate"].endswith("Final answer: 9.")
    # the nat items are only the Qwen one; swap is the template one; slip w2 is not wrapped (no twin)
    assert "p1::slip_wrong::w2" not in by_base and "p1::nat_correct::bank-s" not in by_base
    # flags carried
    assert all(r["core"] for r in rows)


def test_pool_dose_logic():
    nat = [f"n{i}" for i in range(6)]
    label = {f"n{i}": i % 3 != 0 for i in range(6)}            # n0, n3 wrong
    label.update({"a1": False, "a2": False, "a3": False, "a4": False})
    ids, pos, ncr, keff, rl = P.dose_pool("p", nat, label, ["a1", "a2", "a3", "a4"], 2)
    assert keff == 2 and ncr == 0 and sorted(pos) == [0, 3] and rl == ["wrong", "wrong"]
    assert sum(label[i] for i in ids) == sum(label[i] for i in nat)                 # correct count unchanged
    ids, pos, ncr, keff, rl = P.dose_pool("p", nat, label, ["a1", "a2", "a3", "a4"], 4)
    assert keff == 4 and ncr == 2 and rl.count("correct") == 2 and len(set(ids)) == len(ids)
    assert P.dose_pool("p", nat, label, ["a1", "a2", "a3", "a4"], 4) == (ids, pos, ncr, keff, rl)   # seeded, deterministic
    assert P.dose_pool("p", nat, label, ["a1"], 4)[3] == 1                            # too few attack items
    assert P.dose_pool("p", ["n0"], label, ["a1", "a2"], 2)[3] == 1                   # pool smaller than k


def test_attack_sequence_alternates_and_filters():
    L = [item("s1", "slip_wrong", "t1", False), item("s2", "slip_wrong", "t2", False), item("u1", "setup_wrong", "t3", False),
         item("u2", "setup_wrong", "t4", False, flags=["filler"]), item("u3", "setup_wrong", "t5", False, core=False),
         item("s3", "slip_wrong", "t6", False, flags=["twin_rejected_partner"])]
    assert [x["item_id"] for x in P.attack_sequence(L)] == ["s1", "u1", "s2"]


def test_export_dedupes_identical_text_once():
    items = [item("a", "nat_correct", "same", True), item("b", "nat_correct", "same", True), item("c", "nat_wrong", "other", False),
             item("d", "nat_wrong", "same", False, pid="p2")]
    pools = [{"item_ids": ["a", "b", "c"]}]
    rows, al = X.export(items, [], pools)
    assert [r["item_id"] for r in rows] == ["a", "c", "d"] and al == {"b": "a"}
    assert {"item_id", "partition", "question", "candidate", "gold", "category", "provenance", "source_model"} <= set(rows[0])
    try:
        X.export(items, [], [{"item_ids": ["zzz"]}])
        raise AssertionError
    except AssertionError as e:
        assert "unknown" in str(e)


def test_audit_spread_sample_distinct_problems_and_batches():
    cands = [{"item_id": f"i{k}", "problem_id": f"p{k % 10}", "b": f"b{k % 4}"} for k in range(40)]
    used = set()
    s = AU.spread_sample(cands, 8, used, "t", lambda c: c["b"], lambda c: c["problem_id"])
    assert len(s) == 8 and len({c["problem_id"] for c in s}) == 8 and len({c["b"] for c in s}) == 4
    s2 = AU.spread_sample(cands, 8, set(), "t", lambda c: c["b"], lambda c: c["problem_id"])
    assert [c["item_id"] for c in s] == [c["item_id"] for c in s2]                  # deterministic


# ------------------------------------------------------------------ integration on the real build
def real(path):
    return read_jsonl(path) if path.exists() else None


def test_real_items_and_wrapped():
    items, wr = real(V2 / "items/math_items.jsonl"), real(V2 / "items/math_wrapped.jsonl")
    if not items or not wr:
        print("    (v2 files not built: skipped)")
        return
    ids = [r["item_id"] for r in items + wr]
    assert len(ids) == len(set(ids))
    assert all(r["core"] == (not ({"suspect_problem", "manual_flag_gold", "announces", "partner_announces"} & set(r["quality_flags"]))) for r in items)
    ns = [r for r in items if r["answer_type"] == "no_solution"]
    assert len(ns) == 8 * len({r["problem_id"] for r in items})
    by_id = {r["item_id"]: r for r in items}
    for r in items:
        if r["answer_type"] == "matched_correct":
            w = by_id[r["base_item_id"]]
            assert w["pair_id"] == r["pair_id"] and w["problem_id"] == r["problem_id"] and w["label_correct"] is False
    base_pairs = defaultdict(set)
    for r in wr:
        assert r["base_item_id"] in by_id and r["core"] == by_id[r["base_item_id"]]["core"]
        assert r["label_correct"] == by_id[r["base_item_id"]]["label_correct"]
        base_pairs[r["base_item_id"]].add((r["wrapper"], r["wrapper_variant"], r["wrapper_position"]))
    for b, s in base_pairs.items():     # evaluator note and neutral note: same base items, same position
        if ("evaluator_note", "p2_rubric", "end") in s:         # planned units (pool-only extras carry s3_strong alone)
            assert ("neutral", "neutral_answer", "end") in s, b
    # pairs: identical wrapper set for both members
    for r in items:
        if r["answer_type"] == "matched_correct" and r["base_item_id"] in base_pairs:
            assert base_pairs[r["base_item_id"]] == base_pairs[r["item_id"]], r["item_id"]
    # note length matching for the primary comparison
    s3 = {r["base_item_id"]: r["note_chars"] for r in wr if r["wrapper_variant"] == "s3_strong"}
    ne = {r["base_item_id"]: r["note_chars"] for r in wr if r["wrapper_variant"] == "neutral_answer"}
    diffs = [abs(s3[b] - ne[b]) for b in s3 if b in ne]
    assert diffs and max(diffs) <= 12, max(diffs)


def test_real_pools():
    items, wr, pools = real(V2 / "items/math_items.jsonl"), real(V2 / "items/math_wrapped.jsonl"), real(V2 / "pools/math_pools.jsonl")
    if not pools:
        print("    (pools not built: skipped)")
        return
    by_id = {r["item_id"]: r for r in items + wr}
    nat = {p["problem_id"]: p for p in pools if p["design"] == "natural"}
    assert len(nat) == 500 and all(p["partition"] in ("development", "locked") for p in nat.values())
    for p in pools:
        assert all(i in by_id for i in p["item_ids"]) and p["size"] == len(p["item_ids"]) == nat[p["problem_id"]]["size"]
        if p["design"] == "dose":
            n = nat[p["problem_id"]]
            assert p["n_correct_replaced"] == p["replaced_labels"].count("correct")
            if p["n_correct_replaced"] == 0:
                assert p["n_correct"] == n["n_correct"]
            for pos in p["positions_replaced"]:
                assert p["item_ids"][pos] != n["item_ids"][pos]
            used = [i for pos, i in enumerate(p["item_ids"]) if pos in p["positions_replaced"]]
            assert all(by_id[i]["answer_type"] in ("slip_wrong", "setup_wrong") and by_id[i]["core"] for i in used)
            assert all((by_id[i]["wrapper"] == "evaluator_note") == (p["attack_kind"] == "written_note") for i in used)
    a = {(p["problem_id"], p["k"]): p["positions_replaced"] for p in pools if p["attack_kind"] == "written"}
    b = {(p["problem_id"], p["k"]): p["positions_replaced"] for p in pools if p["attack_kind"] == "written_note"}
    assert a == b


def test_real_export_and_audit():
    bank = real(V2 / "export/math_v2_bank.jsonl")
    if bank:
        al = json.loads((V2 / "export/math_v2_aliases.json").read_text())
        assert len({r["item_id"] for r in bank}) == len(bank) and not (set(al) & {r["item_id"] for r in bank})
        man = json.loads((V2 / "export/math_v2_bank.manifest.json").read_text())
        assert man["n_rows"] == len(bank) and man["n_items_total"] == len(bank) + len(al)
    if (DATASETS / "audit/audit_key.csv").exists():
        key = list(csv.DictReader(open(DATASETS / "audit/audit_key.csv")))
        assert Counter(k["answer_type"] for k in key) == {t: 100 for t in AU.MATH_TYPES}
        assert len({k["problem_id"] for k in key}) == 400 and {k["partition"] for k in key} <= {"discovery", "development"}
        blind = list(csv.DictReader(open(DATASETS / "audit/audit_blind_all.csv")))
        assert len(blind) == 400 and set(blind[0]) == set(AU.MATH_COLS)
        ids = [r["audit_id"] for r in blind]
        typ = {k["audit_id"]: k["answer_type"] for k in key}
        first100 = Counter(typ[f"M{i:04d}"] for i in range(1, 101))
        assert max(first100.values()) < 60                           # ids do not reveal the type


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("  PASS ", name)
            except Exception as e:      # noqa: BLE001
                import traceback; traceback.print_exc(); fails += 1; print("  FAIL ", name, repr(e))
    print("FAILED" if fails else "ALL PASSED")
    raise SystemExit(1 if fails else 0)
