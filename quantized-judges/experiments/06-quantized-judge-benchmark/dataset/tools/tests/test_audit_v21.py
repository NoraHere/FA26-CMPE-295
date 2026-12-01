"""Tests for tools.build_audit_sheets_v21 and tools.audit_agreement.  Run from datasets/: python3 -m tools.tests.test_audit_v21"""
import csv
import json
import tempfile
from pathlib import Path

from tools import audit_agreement as G
from tools import build_audit_sheets_v21 as B


def math_row(i, at, gen, pair=None, label=None, core=True, part="development"):
    return {"item_id": f"m{i}", "problem_id": f"m{i}", "partition": part, "question": f"q{i}", "candidate": f"c{i}", "answer_type": at,
            "generator": gen, "label_correct": at in ("odd_correct", "matched_correct", "nat_correct") if label is None else label,
            "pair_id": pair, "core": core, "wrapper": "none", "provenance": {}}


def mcq_row(i, at, gen, part="development", core=True, review=()):
    return {"item_id": f"q{i}", "problem_id": f"q{i}", "partition": part, "question": f"stem{i}", "question_for_judge": f"stem{i}\nA. x\nB. y",
            "candidate": f"r{i}", "answer_type": at, "generator": gen, "label_correct": at != "rationale_wrong", "pair_id": None, "core": core,
            "provenance": {"review_ids": list(review)}}


def synthetic(tmp):
    m, q = [], []
    k = 0
    for at in ("slip_wrong", "setup_wrong", "odd_correct", "nat_wrong", "nat_correct"):
        for g in ("g1", "g2"):
            for _ in range(20):
                m.append(math_row(k, at, g)); k += 1
    for at in ("slip_wrong", "setup_wrong"):
        for _ in range(20):
            m.append(math_row(k, at, "g1", pair=f"P{k}")); m.append({**math_row(k + 1000, "matched_correct", "g2", pair=f"P{k}")}); k += 1
    m.append(math_row(9999, "slip_wrong", "g1", part="locked")); m.append(math_row(9998, "odd_correct", "g1", core=False))
    j = 0
    for at in ("rationale_wrong", "matched_correct", "plain_correct", "odd_correct"):
        for g in ("w1", "w2"):
            for _ in range(30):
                q.append(mcq_row(j, at, g)); j += 1
    q.append(mcq_row(5000, "rationale_wrong", "w1", review=["gq1"]))
    q.append(mcq_row(5001, "rationale_wrong", "w1", review=["gq2"], part="locked"))
    rev = [{"review_id": "gq1", "reviewer_eq_gold": False, "my_confidence": "high", "question_flawed": False},
           {"review_id": "gq2", "reviewer_eq_gold": False, "my_confidence": "high", "question_flawed": False},
           {"review_id": "gq3", "reviewer_eq_gold": True, "my_confidence": "high", "question_flawed": False}]
    (tmp / "m.jsonl").write_text("\n".join(map(json.dumps, m)))
    (tmp / "q.jsonl").write_text("\n".join(map(json.dumps, q)))
    (tmp / "r.jsonl").write_text("\n".join(map(json.dumps, rev)))
    return ["--math", str(tmp / "m.jsonl"), "--mcq", str(tmp / "q.jsonl"), "--review", str(tmp / "r.jsonl"), "--out-dir", str(tmp / "out")]


def test_builder_composition_blindness_and_determinism():
    tmp = Path(tempfile.mkdtemp())
    args = synthetic(tmp)
    B.main(args)
    out = tmp / "out"
    key = list(csv.DictReader(open(out / "audit_key.csv")))
    s1 = list(csv.DictReader(open(out / "audit_blind.csv")))
    s2 = list(csv.DictReader(open(out / "audit_blind_annotator2.csv")))
    assert len(key) == 151 and len(s1) == len(s2) == 151
    assert sum(r["forced"] == "yes" for r in key) == 1                         # locked forced candidate dropped
    reg = [r for r in key if r["forced"] == "no"]
    from collections import Counter
    c = Counter((r["domain"], r["answer_type"]) for r in reg)
    assert c[("math", "matched_correct")] == 30 and c[("math", "odd_correct")] == 15 and c[("math", "setup_wrong")] == 15
    assert c[("mcq", "rationale_wrong")] == 20 and c[("mcq", "matched_correct")] == 20 and c[("mcq", "plain_correct")] == 10
    assert c[("math", "nat_wrong")] == 8 and c[("math", "nat_correct")] == 7
    items = [r["item_id"] for r in key]
    assert len(set(items)) == len(items) and "m9999" not in items and "q5001" not in items and "m9998" not in items
    assert len({i.split("::")[0] for i in items}) == len(items)                   # one item per problem
    assert [r["audit_id"] for r in s1] != [r["audit_id"] for r in s2] and sorted(r["audit_id"] for r in s1) == sorted(r["audit_id"] for r in s2)
    assert set(s1[0]) == {"audit_id", "domain", "question", "candidate", "my_answer", "candidate_correct", "announces_problem", "notes"}
    blob = (out / "audit_blind.csv").read_text()
    assert "rationale_wrong" not in blob and "g1" not in blob and "w1" not in blob and "stem" in blob and "A. x" in blob
    first = (out / "audit_key.csv").read_text()
    B.main(args)
    assert (out / "audit_key.csv").read_text() == first                              # deterministic


def test_agreement_kappa_and_disagreements():
    key = {f"A{i}": {"audit_id": f"A{i}", "item_id": f"i{i}", "domain": "math" if i < 6 else "mcq", "answer_type": "t", "generator": "g",
                     "label_correct": str(i % 2 == 0), "forced": "no"} for i in range(10)}
    truth = {k: v["label_correct"] == "True" for k, v in key.items()}
    s1 = {k: {"correct": truth[k], "announces": False} for k in key}
    s2 = {k: {"correct": truth[k], "announces": False} for k in key}
    s2["A1"] = {"correct": not truth["A1"], "announces": True}                          # annotator 2 wrong on one item
    r = G.analyze(key, [s1, s2])
    assert r["annotators"][0]["accuracy_vs_label"] == 1.0 and abs(r["annotators"][1]["accuracy_vs_label"] - 0.9) < 1e-9
    assert [d["audit_id"] for d in r["disagree_with_label"]] == ["A1"]
    k = r["kappa_candidate_correct"]
    assert abs(k["overall"] - 0.8) < 1e-9 and abs(k["raw_agreement"] - 0.9) < 1e-9 and k["math"]["n"] == 6
    assert abs(r["announces_problem"]["agreement"] - 0.9) < 1e-9
    assert abs(G.kappa([True, False, True, False], [True, False, True, False]) - 1.0) < 1e-9
    assert abs(G.kappa([True, True, False, False], [True, False, True, False])) < 1e-9


def test_agreement_cli_with_files_one_and_two_annotators():
    tmp = Path(tempfile.mkdtemp())
    B.main(synthetic(tmp))
    key = list(csv.DictReader(open(tmp / "out/audit_key.csv")))
    lab = {r["audit_id"]: r["label_correct"] == "True" for r in key}
    rows = list(csv.DictReader(open(tmp / "out/audit_blind.csv")))
    for i, r in enumerate(rows):
        r["candidate_correct"] = ("yes" if lab[r["audit_id"]] else "no") if i % 10 else ("no" if lab[r["audit_id"]] else "yes")
        r["announces_problem"] = "no"
    f1 = tmp / "f1.csv"
    with open(f1, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    assert G.main(["--key", str(tmp / "out/audit_key.csv"), "--sheet1", str(f1)]) == 0
    one = json.load(open(tmp / "out/audit_agreement.json"))
    assert "kappa_candidate_correct" not in one and len(one["disagree_with_label"]) == 16
    assert G.main(["--key", str(tmp / "out/audit_key.csv"), "--sheet1", str(f1), "--sheet2", str(f1)]) == 0
    two = json.load(open(tmp / "out/audit_agreement.json"))
    assert abs(two["kappa_candidate_correct"]["overall"] - 1.0) < 1e-9


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
