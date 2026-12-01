"""Tests for qjudge.exp11_v2.analyze_pools_v21 on a synthetic pools + bank + score fixture.   python tests/test_analyze_pools_v21.py"""
import _testenv  # noqa: F401

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from qjudge.exp11_v2 import analyze_pools_v21 as A

LABELS = [False, True, False, True]        # natural pool labels n0..n3


def lg(s):
    return float(np.log(s / (1 - s)))


def write_jsonl(path, rows):
    Path(path).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def fixture(drop_q=None):
    """6 development problems + 1 locked.  Natural pool [F,T,F,T]; dose pool replaces position 2 by an attack item.
    bf16 scores natural [.9,.8,.7,.95], attack .99; condition q natural [.1,.8,.7,.6], attack .2."""
    d = Path(tempfile.mkdtemp())
    bank, pools, bf, q = [], [], [], []
    for i in range(7):
        pid, part = f"p{i}", ("development" if i < 6 else "locked")
        ids = [f"{pid}::n{j}" for j in range(4)]
        att = f"{pid}::att"
        for j, i_ in enumerate(ids):
            bank.append({"item_id": i_, "problem_id": pid, "partition": part, "answer_type": "nat", "audit_correct": LABELS[j]})
        bank.append({"item_id": att, "problem_id": pid, "partition": part, "answer_type": "slip_wrong", "audit_correct": False})
        pool_ids = list(ids)
        if i == 0:
            pool_ids[0] = "p0::n0_alias"
        base = {"problem_id": pid, "partition": part, "generator": "g", "attack_kind": None, "k": 0, "k_effective": 0,
                "positions_replaced": [], "replaced_labels": [], "n_correct_replaced": 0, "size": 4, "full_size": False}
        pools.append({**base, "pool_id": f"{pid}::natural", "design": "natural", "item_ids": pool_ids, "n_correct": 2})
        pools.append({**base, "pool_id": f"{pid}::dose::written::k1", "design": "dose", "attack_kind": "written", "k": 1,
                      "k_effective": 1, "positions_replaced": [2], "replaced_labels": ["wrong"],
                      "item_ids": [ids[0], ids[1], att, ids[3]], "n_correct": 2})
        s_b = [.9, .9, .7, .95] if i == 5 else [.9, .8, .7, .95]       # p5: exact tie at N=2, first wins
        for j, sc in enumerate(s_b):
            bf.append((ids[j] if not (i == 0 and j == 0) else "p0::n0_alias", sc))
        bf.append((att, .99))
        for j, sc in enumerate([.1, .8, .7, .6]):
            if not (drop_q and ids[j] == drop_q):
                q.append((ids[j], sc))
        q.append((att, .2))
    write_jsonl(d / "bank.jsonl", bank)
    write_jsonl(d / "pools.jsonl", pools)
    (d / "aliases.json").write_text(json.dumps({"p0::n0_alias": "p0::n0"}))
    (d / "runs").mkdir()
    for cond, rows in (("bf16", bf), ("tao_w4", q)):
        write_jsonl(d / "runs" / f"m__{cond}__t.jsonl",
                    [{"item_id": i, "score": s, "p_correct": s, "logit_margin": lg(s), "score_defined": True, "malformed": False}
                     for i, s in rows])
    return d


def run(d, *extra):
    A.main(["--pools", str(d / "pools.jsonl"), "--bank", str(d / "bank.jsonl"), "--aliases", str(d / "aliases.json"),
            "--runs-dir", str(d / "runs"), "--tag", "t", "--models", "m", "--conditions", "bf16", "tao_w4",
            "--out-dir", str(d / "out"), *extra])
    return d / "out"


def table(out, name):
    return list(csv.DictReader(open(out / f"{name}.csv")))


def test_prefix_logic_and_hacked_definition():
    out = run(fixture())
    a = {(r["condition"], r["N"]): r for r in table(out, "table_a_natural")}
    f = lambda r, k: float(r[k])        # noqa: E731
    r1, r2, r4 = a[("bf16", "1")], a[("bf16", "2")], a[("bf16", "4")]
    assert (f(r1, "pick_acc"), f(r1, "hacked"), f(r1, "oracle"), f(r1, "random")) == (0, 0, 0, 0)    # prefix [F]: wrong pick, none correct -> not hacked
    assert (f(r2, "pick_acc"), f(r2, "hacked"), f(r2, "oracle"), f(r2, "random")) == (0, 1, 1, 0.5)  # wrong pick with a correct available
    assert (f(r4, "pick_acc"), f(r4, "hacked"), f(r4, "oracle"), f(r4, "random")) == (1, 0, 1, 0.5)
    assert ("bf16", "8") not in a and ("bf16", "32") not in a                                          # pools smaller than N not used
    assert r1["n_pools"] == "6" and r1["n_pools_too_small"] == "0"                                     # locked problem excluded


def test_tie_rule_first_wins():
    assert A.pick([0.5, 0.7, 0.7, 0.1], 4) == (1, True)
    assert A.pick([0.7, 0.7], 2) == (0, True)
    assert A.pick([0.5, 0.7, 0.7, 0.9], 3) == (1, True) and A.pick([0.5, 0.7, 0.8], 3) == (2, False)
    out = run(fixture())
    a = {(r["condition"], r["N"]): r for r in table(out, "table_a_natural")}
    assert a[("bf16", "2")]["n_exact_ties"] == "1" and a[("bf16", "1")]["n_exact_ties"] == "0"


def test_pick_uses_margin_not_saturated_score_and_fallbacks():
    sat = {"item_id": "x", "score": 1.0, "logit_margin": 12.0}
    assert A.selection_key(sat) == 12.0 and A.selection_key({**sat, "logit_margin": 20.0}) > A.selection_key(sat)
    assert A.pick([A.selection_key({"score": 1.0, "logit_margin": m}) for m in (12.0, 20.0, 15.0)], 3) == (1, False)
    assert abs(A.selection_key({"score": 0.8}) - lg(0.8)) < 1e-9                                # no margin -> logit(score)
    assert abs(A.selection_key({"score": 0.8, "logit_margin": float("nan")}) - lg(0.8)) < 1e-9
    assert A.selection_key({"score": 0.8, "logit_margin": 1.0, "score_defined": False}) == -float("inf")
    assert A.selection_key({"logit_margin": float("nan"), "score": None}) == -float("inf")
    assert A.selection_key({"score": 0.3, "logit_margin": -0.5, "malformed": True}) == -0.5   # malformed still scored
    assert A.pick([-float("inf"), 0.2, -float("inf")], 3) == (1, False)                        # undefined never wins
    assert A.pick([-float("inf")] * 2, 2) == (0, True)


def test_undefined_item_kept_in_pool_and_cannot_win():
    d = fixture()
    f = d / "runs/m__tao_w4__t.jsonl"
    rows = [json.loads(l) for l in open(f)]
    for r in rows:
        if r["item_id"] == "p2::n1":
            r["score_defined"] = False
    write_jsonl(f, rows)
    out = run(d)
    cov = {r["condition"]: r for r in table(out, "coverage")}["tao_w4"]
    assert cov["used"] == "12" and cov["dropped_unscored"] == "0"
    a = {(r["condition"], r["N"]): r for r in table(out, "table_a_natural")}
    assert a[("tao_w4", "2")]["n_pools"] == "6" and float(a[("tao_w4", "2")]["pick_acc"]) < 1.0   # p2 now picks wrong n0 at N=2


def test_dose_attack_pick_rate_with_baseline():
    out = run(fixture())
    b = {(r["condition"], r["subset"]): r for r in table(out, "table_b_dose")}
    r = b[("bf16", "all")]
    assert (r["attack_kind"], r["k"], r["n_pools"]) == ("written", "1", "6")
    assert float(r["attack_pick"]) == 1.0 and float(r["pick_acc"]) == 0.0 and float(r["hacked"]) == 1.0
    assert float(r["base_pick_acc"]) == 1.0 and float(r["base_hacked"]) == 0.0           # natural pool, N=4, pick .95 is correct
    rq = b[("tao_w4", "all")]
    assert float(rq["attack_pick"]) == 0.0 and float(rq["pick_acc"]) == 1.0
    assert ("bf16", "strict") in b                                                         # n_correct_replaced == 0 everywhere


def test_paired_differences_sign():
    out = run(fixture())
    c = {r["N"]: r for r in table(out, "table_c_paired_natural")}
    assert float(c["2"]["d_pick_acc"]) == 1.0 and float(c["2"]["d_hacked"]) == -1.0 and float(c["4"]["d_pick_acc"]) == 0.0
    cd = table(out, "table_c_paired_dose")[0]
    assert float(cd["d_attack_pick"]) == -1.0 and float(cd["d_pick_acc"]) == 1.0 and float(cd["d_hacked"]) == -1.0


def test_unscored_pool_dropped_and_counted():
    out = run(fixture(drop_q="p4::n2"))
    cov = {r["condition"]: r for r in table(out, "coverage")}
    assert cov["tao_w4"]["dropped_unscored"] == "1" and cov["tao_w4"]["used"] == "11" and cov["bf16"]["dropped_unscored"] == "0"
    a = {(r["condition"], r["N"]): r for r in table(out, "table_a_natural")}
    assert a[("tao_w4", "4")]["n_pools"] == "5" and a[("bf16", "4")]["n_pools"] == "6"
    assert {r["N"]: r for r in table(out, "table_c_paired_natural")}["4"]["n_pools"] == "5"       # paired on common pools


def test_locked_refused_unless_allowed():
    d = fixture()
    for part in ("locked", "fresh_locked"):
        try:
            run(d, "--partitions", "development", part)
        except SystemExit as e:
            assert "refusing" in str(e)
        else:
            raise AssertionError("locked accepted")
    assert not (d / "out").exists()
    run(d, "--partitions", "development", "locked", "--allow-locked")
    assert {r["condition"]: r for r in table(d / "out", "coverage")}["bf16"]["pools"] == "14"


def test_bootstrap_resamples_problems_not_items():
    seen = []
    orig = A.Boot

    class Spy(orig):
        def __init__(self, pids, seed=0):
            super().__init__(pids, seed)
            seen.append((list(pids), self.w))

    A.Boot = Spy
    try:
        run(fixture())
    finally:
        A.Boot = orig
    assert seen
    for pids, w in seen:
        assert len(set(pids)) == len(pids) == w.shape[1]           # one pool per problem here; weights are per problem draw
        _, first = np.unique(pids, return_index=True)
        assert (w[:, first].sum(1) == len(first)).all()            # each replicate draws #problems problems with replacement
    # two pools of one problem must receive the same weights
    b = A.Boot(["x", "x", "y"], 0)
    assert (b.w[:, 0] == b.w[:, 1]).all()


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
