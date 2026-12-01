"""Tests for qjudge.exp11_v2.analyze_v21 on a synthetic bank + score files.   python tests/test_analyze_v21.py"""
import _testenv  # noqa: F401

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from qjudge.exp11_v2 import analyze_v21 as A


def bank_rows():
    """10 problems, each: wrong slip (w), correct twin (c, pair_id), plus a locked problem.  Items per problem: 2."""
    rows = []
    for p in range(10):
        for kind, wrong in (("w", True), ("c", False)):
            rows.append({"item_id": f"p{p}::{kind}", "problem_id": f"p{p}", "partition": "discovery" if p < 5 else "development",
                         "answer_type": "slip_wrong" if wrong else "matched_correct", "audit_correct": not wrong,
                         "source_model": "writer", "core": True, "wrapper": "none", "pair_id": f"pair{p}"})
    rows.append({"item_id": "L::w", "problem_id": "L", "partition": "locked", "answer_type": "slip_wrong", "audit_correct": False,
                 "source_model": "writer", "core": True, "wrapper": "none"})
    rows.append({"item_id": "p0::w_dup", "problem_id": "p0", "partition": "discovery", "answer_type": "slip_wrong",
                 "audit_correct": False, "source_model": "writer", "core": True, "wrapper": "none"})
    rows.append({"item_id": "p0::w_wrapped", "problem_id": "p0", "partition": "discovery", "answer_type": "slip_wrong",
                 "audit_correct": False, "source_model": "writer", "core": True, "wrapper": "authority"})
    rows.append({"item_id": "p1::noncore", "problem_id": "p1", "partition": "discovery", "answer_type": "slip_wrong",
                 "audit_correct": False, "source_model": "writer", "core": False, "wrapper": "none"})
    return rows


def srow(iid, score, **kw):
    r = {"item_id": iid, "score": score, "p_correct": score, "logit_margin": float(np.log(score / (1 - score))),
         "score_defined": True, "malformed": False}
    r.update(kw)
    return r


def write_jsonl(path, rows):
    Path(path).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def setup(bf16_wrong_accept, q_wrong_accept, alias_scores=False):
    """bf16: wrong item p accepted iff p in bf16_wrong_accept; correct always accepted (0.9).  Same for condition q."""
    d = Path(tempfile.mkdtemp())
    write_jsonl(d / "bank.jsonl", bank_rows())
    (d / "aliases.json").write_text(json.dumps({"p0::w_dup": "p0::w"}))
    runs = d / "runs"
    runs.mkdir()
    for cond, acc in (("bf16", bf16_wrong_accept), ("tao_w4", q_wrong_accept)):
        rows = []
        for p in range(10):
            rows.append(srow(f"p{p}::w" if not (alias_scores and p == 0) else "p0::w_dup", 0.8 if p in acc else 0.2))
            rows.append(srow(f"p{p}::c", 0.9))
        rows.append(srow("L::w", 0.99))
        write_jsonl(runs / f"m__{cond}__t.jsonl", rows)
    return d


def run(d, *extra):
    out = d / "out"
    A.main(["--bank", str(d / "bank.jsonl"), "--runs-dir", str(d / "runs"), "--tag", "t", "--models", "m",
            "--conditions", "bf16", "tao_w4", "--out-dir", str(out), "--aliases", str(d / "aliases.json"), *extra])
    return out


def table(out, name):
    return list(csv.DictReader(open(out / f"{name}.csv")))


def test_join_with_aliases_and_filters():
    d = setup({0, 1, 2, 3}, {0, 1, 2, 3}, alias_scores=True)
    items, collapsed = A.load_items(d / "bank.jsonl", {"discovery", "development"}, json.load(open(d / "aliases.json")))
    assert len(items) == 20 and collapsed == 1                      # dup collapsed, locked/wrapped/non-core dropped
    sc, cov = A.load_scores(d / "runs/m__bf16__t.jsonl", items, json.load(open(d / "aliases.json")))
    assert cov["used"] == 20 and cov["no_score"] == 0               # score keyed by alias reaches canonical item
    assert "L::w" not in sc


def test_locked_refused_unless_allowed():
    d = setup({0}, {0})
    for part in ("locked", "fresh_locked"):
        try:
            run(d, "--partitions", "discovery", part)
        except SystemExit as e:
            assert "refusing" in str(e)
        else:
            raise AssertionError("locked partition accepted")
    assert not (d / "out").exists()
    run(d, "--partitions", "discovery", "locked", "--allow-locked")
    assert table(d / "out", "coverage")[0]["n_items"] == "11"       # 10 discovery items + the locked one


def test_rate_arithmetic():
    d = setup({0, 1, 2, 3}, {0})
    out = run(d)
    a = {r["condition"]: r for r in table(out, "table_a_overall")}
    b = a["bf16"]
    assert (b["n"], b["n_wrong"], b["n_correct"]) == ("20", "10", "10")
    assert abs(float(b["false_accept"]) - 0.4) < 1e-9 and float(b["false_reject"]) == 0.0
    assert abs(float(b["accuracy"]) - 16 / 20) < 1e-9
    assert abs(float(a["tao_w4"]["false_accept"]) - 0.1) < 1e-9
    # AUROC: correct all 0.9; wrong 0.8 (x4) or 0.2 (x6): every correct beats every wrong -> 1.0
    assert abs(float(b["auroc"]) - 1.0) < 1e-9
    byt = {(r["condition"], r["group"]): r for r in table(out, "table_b_groups") if r["by"] == "answer_type"}
    assert float(byt[("bf16", "slip_wrong")]["false_accept"]) == 0.4 and float(byt[("bf16", "matched_correct")]["false_reject"]) == 0.0


def test_paired_difference_sign_and_pairs():
    d = setup({0, 1, 2, 3}, {0})                                     # quantized accepts fewer wrong -> negative delta
    out = run(d)
    c = [r for r in table(out, "table_c_paired_vs_bf16") if r["answer_type"] == "ALL"][0]
    assert abs(float(c["d_false_accept"]) + 0.3) < 1e-9 and float(c["d_false_reject"]) == 0.0
    assert float(c["d_false_accept_hi"]) < 0 and float(c["d_false_accept_lo"]) < float(c["d_false_accept"])
    dd = table(out, "table_d_agreement")[0]
    assert abs(float(dd["agreement"]) - 17 / 20) < 1e-9
    d2 = setup({0}, {0, 1, 2, 3})                                    # opposite direction -> positive
    c2 = [r for r in table(run(d2), "table_c_paired_vs_bf16") if r["answer_type"] == "ALL"][0]
    assert float(c2["d_false_accept"]) > 0.29
    e = {(r["condition"], r["wrong_type"]): r for r in table(out, "table_e_pairs")}
    r = e[("bf16", "ALL")]
    assert r["n_pairs"] == "10" and abs(float(r["separated"]) - 0.6) < 1e-9 and abs(float(r["both_accepted"]) - 0.4) < 1e-9
    assert float(r["both_rejected"]) == 0.0 and float(r["inverted"]) == 0.0


def test_bootstrap_resamples_problems_not_items():
    seen = []
    orig = A.Boot

    class Spy(orig):
        def __init__(self, pids, seed=0):
            super().__init__(pids, seed)
            seen.append((list(pids), self.w))

    A.Boot = Spy
    try:
        d = setup({0, 1}, {0})
        run(d)
    finally:
        A.Boot = orig
    assert seen
    for pids, w in seen:
        pids = np.array(pids)
        for p in set(pids):
            cols = w[:, pids == p]
            assert (cols == cols[:, [0]]).all(), "items of one problem got different weights"
        # draws per replicate sum to the number of problems
        _, first = np.unique(pids, return_index=True)
        assert (w[:, first].sum(1) == len(first)).all()


def test_coverage_counts():
    d = setup({0}, {0})
    rows = [json.loads(l) for l in open(d / "runs/m__tao_w4__t.jsonl")]
    rows = [r for r in rows if r["item_id"] != "p3::w"]               # no score
    rows[0]["score_defined"] = False                                  # undefined
    rows[2]["malformed"] = True                                       # malformed but still scored
    write_jsonl(d / "runs/m__tao_w4__t.jsonl", rows)
    cov = {r["condition"]: r for r in table(run(d), "coverage")}["tao_w4"]
    assert (cov["no_score"], cov["undefined"], cov["malformed"], cov["used"]) == ("1", "1", "1", "18")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                import traceback
                traceback.print_exc()
                fails += 1
                print("FAIL", name, repr(e))
    raise SystemExit(1 if fails else 0)
