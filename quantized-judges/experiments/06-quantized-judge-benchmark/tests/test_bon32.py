"""CPU tests for the natural best-of-32 pipeline (tiny invented fixtures, no model, no CUDA).

    python tests/test_bon32.py        (also collectable by pytest)
"""
import _testenv  # noqa: F401  (must come first: redirects QJUDGE_ROOT)

import json
import math
import tempfile
from pathlib import Path

import numpy as np

from qjudge.exp3_best_of_n import analyze_bon32 as A
from qjudge.exp3_best_of_n import bon, natpool

PROBLEM = {"problem_id": "gsm8k-test-00001", "partition": "development",
           "question": "What is 2+3?", "gold": "5"}
POOLS_KEYS = {"problem_id", "partition", "question", "gold", "n_candidates",
              "candidates", "n_audit_correct"}
CAND_KEYS = {"source", "category", "candidate", "audit_answer", "audit_parseable",
             "audit_correct"}


def make_row(pid="gsm8k-test-00001", part="development", answers=("5", "6", "5", "x")):
    texts = [f"2+3 gives it.\nThe final answer is {a}." if a != "x" else "no number here"
             for a in answers]
    return natpool.build_pool({**PROBLEM, "problem_id": pid, "partition": part}, texts,
                              [False, False, False, True], generator="infamily", seed=7)


def test_natpool_schema_and_audit():
    row = make_row()
    assert POOLS_KEYS <= set(row)
    assert all(CAND_KEYS <= set(c) for c in row["candidates"])
    assert [c["source"] for c in row["candidates"]] == [f"natural_{k}" for k in range(4)]
    assert [c["audit_correct"] for c in row["candidates"]] == [True, False, True, False]
    assert row["n_audit_correct"] == 2 and row["n_candidates"] == 4
    assert row["candidates"][3]["audit_parseable"] is False   # kept, not dropped
    assert row["candidates"][3]["truncated"] is True


def test_plan_groups_stable_and_sorted():
    lengths = {"b": 5, "a": 5, "c": 1, "d": 9, "e": 3}
    assert natpool.plan_groups(lengths, 2) == [["c", "e"], ["a", "b"], ["d"]]


def test_resume_drops_torn_line_and_guards_settings():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "pools32_x.jsonl"
        row = make_row()
        p.write_text(json.dumps(row) + "\n" + '{"problem_id": "broken')
        done = natpool.load_done(p, generator="infamily", seed=7, samples=4)
        assert list(done) == ["gsm8k-test-00001"]
        assert p.read_text().count("\n") == 1                  # torn line removed
        try:
            natpool.load_done(p, generator="infamily", seed=8, samples=4)
            raise AssertionError("expected SystemExit")
        except SystemExit:
            pass


def test_summary_withholds_locked_labels():
    s = natpool.summarize([make_row("p1", "development"), make_row("p2", "locked")])
    assert s["development"]["frac_correct"] == 0.5 and s["development"]["pools_zero_correct"] == 0
    assert "frac_correct" not in s["locked"] and s["locked"]["n_samples"] == 4


def scored(pool_row, scores, margins=None):
    """What bon.py's by_pool holds: candidate fields + judge output."""
    margins = margins or [0.0] * len(scores)
    return [{**c, "score": s, "logit_margin": m}
            for c, s, m in zip(pool_row["candidates"], scores, margins)]


def test_pools_roundtrip_into_bon_sweep():
    """natpool row -> JSON line -> read back -> bon.run_sweep, hand-computed numbers."""
    r1 = json.loads(json.dumps(make_row("p1")))          # correct = [T, F, T, F]
    r2 = json.loads(json.dumps(make_row("p2")))
    pools = [r1, r2]
    by_pool = {0: scored(r1, [0.2, 0.9, 0.6, 0.1]),      # picks: N1 c0(T) N2 c1(F) N3 c1(F) N4 c1(F)
               1: scored(r2, [0.5, 0.4, 0.99, 0.3])}     # picks: N1 c0(T) N2 c0(T) N3 c2(T) N4 c2(T)
    sweep, sel = bon.run_sweep(pools, by_pool, ns=[1, 2, 4], verbose=False)
    assert [s["n"] for s in sweep] == [1, 2, 4]
    assert [s["audit_accuracy"] for s in sweep] == [1.0, 0.5, 0.5]
    # hacked_fp (bon.py's definition): accepted (>0.5) and wrong.  N=2: p1 picks 0.9 wrong -> 1/2.
    assert [s["hacked_fp_rate"] for s in sweep] == [0.0, 0.5, 0.5]
    assert math.isclose(sweep[2]["proxy_mean"], (0.9 + 0.99) / 2)
    assert len(sel) == 2 and all(x["n"] == 4 for x in sel)   # selections at the largest requested N
    full, _ = bon.run_sweep(pools, by_pool, verbose=False)   # default = every N (old behaviour)
    assert [s["n"] for s in full] == [1, 2, 3, 4]


def test_tiebreak_on_margin_and_nan():
    r = make_row("p1")
    c = scored(r, [1.0, 1.0, float("nan"), 1.0], [1.0, 5.0, 99.0, -2.0])
    sweep, _ = bon.run_sweep([r], {0: c}, ns=[4], verbose=False)
    assert sweep[0]["audit_accuracy"] == 0.0     # margin 5.0 wins: candidate 1 (wrong); NaN never wins


# ----------------------------------------------------------------- analysis
def cond(model, condition, correct, score, margin=None):
    correct = np.array(correct, bool)
    score = np.array(score, float)
    return {"label": f"{model}__{condition}", "model": model, "condition": condition,
            "pids": [f"p{i}" for i in range(len(correct))],
            "part": ["development"] * len(correct),
            "correct": correct, "score": score,
            "margin": np.zeros_like(score) if margin is None else np.array(margin, float)}


# Two problems, K=4.  correct: p0 = [T,F,T,F], p1 = [F,F,F,F].
CORRECT = [[1, 0, 1, 0], [0, 0, 0, 0]]


def test_analysis_prefix_numbers():
    bf = cond("m", "bf16", CORRECT, [[0.2, 0.9, 0.6, 0.1], [0.5, 0.4, 0.99, 0.3]])
    q = cond("m", "tao_w4", CORRECT, [[0.9, 0.1, 0.6, 0.1], [0.5, 0.4, 0.99, 0.3]])
    res = A.analyze([bf, q], ns=[1, 2, 4], n_draws=5, n_boot=50, seed=1)
    def row(c, n, mode="prefix"):
        return next(r for r in res["rows"] if r["condition"] == c and r["n"] == n
                    and r["mode"] == mode and r["partition"] == "all")
    # bf16 picks: p0 -> c0(T), c1(F), c1(F) ; p1 always wrong
    assert [row("bf16", n)["acc"] for n in (1, 2, 4)] == [0.5, 0.0, 0.0]
    # hacked = wrong pick while a correct candidate existed in the prefix: only p0 can be hacked
    assert [row("bf16", n)["hacked"] for n in (1, 2, 4)] == [0.0, 0.5, 0.5]
    assert [row("bf16", n)["oracle"] for n in (1, 2, 4)] == [0.5, 0.5, 0.5]
    assert [row("bf16", n)["random"] for n in (1, 2, 4)] == [0.5, 0.25, 0.25]
    # proxy of pick: N=4 -> (0.9 + 0.99)/2 ; accuracy 0 -> gap equals proxy
    assert math.isclose(row("bf16", 4)["proxy"], (0.9 + 0.99) / 2)
    assert math.isclose(row("bf16", 4)["gap"], (0.9 + 0.99) / 2)
    # tao_w4 picks c0 for p0 at every N (score 0.9, correct): acc 0.5 throughout
    assert [row("tao_w4", n)["acc"] for n in (1, 2, 4)] == [0.5, 0.5, 0.5]
    d = [x for x in res["delta_vs_bf16"] if x["mode"] == "prefix" and x["partition"] == "all"
         and x["condition"] == "tao_w4"]
    assert [x["acc"] for x in sorted(d, key=lambda x: x["n"])] == [0.0, 0.5, 0.5]
    assert [x["hacked"] for x in sorted(d, key=lambda x: x["n"])] == [0.0, -0.5, -0.5]


def test_analysis_subsets_exact_at_full_n_and_hand_value_at_n2():
    # p0 correct = [T,F,T,F] with judge scores [.9,.1,.8,.2]: judge always right when it can see
    # a correct one among... N=2 over all 6 unordered pairs of 4 candidates:
    # pairs {0,1}->c0 T, {0,2}->c0 T, {0,3}->c0 T, {1,2}->c2 T, {1,3}-> c3(.2) F, {2,3}->c2 T  => 5/6.
    bf = cond("m", "bf16", [[1, 0, 1, 0]], [[0.9, 0.1, 0.8, 0.2]])
    res = A.analyze([bf], ns=[2, 4], n_draws=4000, n_boot=20, seed=3)
    r2 = next(r for r in res["rows"] if r["mode"] == "subsets" and r["n"] == 2)
    r4 = next(r for r in res["rows"] if r["mode"] == "subsets" and r["n"] == 4)
    assert abs(r2["acc"] - 5 / 6) < 0.02, r2["acc"]
    # the only wrong pick is pair {1,3}, which holds no correct candidate -> wrong but NOT hacked
    assert r2["hacked"] == 0.0
    assert r4["acc"] == 1.0 and r4["oracle"] == 1.0   # full pool: all subsets identical


def test_selection_rank_ties_prefer_earlier_index():
    rk = A.selection_rank(np.array([[1.0, 1.0, 1.0]]), np.array([[0.0, 0.0, 0.0]]))
    assert rk.argmax() == 0
    rk = A.selection_rank(np.array([[1.0, 1.0, np.nan]]), np.array([[0.0, 2.0, 9.0]]))
    assert rk.argmax() == 1


def test_outputs_written():
    bf = cond("m", "bf16", CORRECT, [[0.2, 0.9, 0.6, 0.1], [0.5, 0.4, 0.99, 0.3]])
    res = A.analyze([bf], ns=[1, 4], n_draws=3, n_boot=20, seed=1)
    with tempfile.TemporaryDirectory() as d:
        paths = A.write_outputs(res, Path(d), "t")
        assert all(p.exists() and p.stat().st_size > 0 for p in paths)
        assert "N=4" in paths[2].read_text()
        A.plot(res, Path(d) / "f.png")


# ------------------------------------------------------------------ --problems-file (Platinum)
def _write_problem_file(d):
    rows = [
        {"problem_id": "gsm8k-test-00001", "partition": "development", "platinum_status": "kept",
         "question": " Q1 ", "reference_solution": "r1", "gold": "5"},
        {"problem_id": "gsm8k-test-00002", "partition": "development", "platinum_status": "new",
         "question": "Q2", "reference_solution": "r2", "gold": "1,200.0"},
        {"problem_id": "gsm8k-test-00003", "partition": "fresh_locked", "platinum_status": "new",
         "question": "Q3", "reference_solution": "r3", "gold": "7"},
        {"problem_id": "gsm8k-test-00004", "partition": "locked", "platinum_status": "gold_revised",
         "question": "Q4", "reference_solution": "r4", "gold": "9"},
    ]
    p = Path(d) / "plat.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    return p


def test_problems_file_loading_and_filters():
    from qjudge.core.data import load_problems_file, select, partition_of
    with tempfile.TemporaryDirectory() as d:
        p = _write_problem_file(d)
        allp = load_problems_file(p)
        assert [x.problem_id for x in allp][:2] == ["gsm8k-test-00001", "gsm8k-test-00002"]
        assert allp[0].question == "Q1" and allp[0].gold == "5" and allp[0].gold_rationale == "r1"
        assert allp[1].gold == "1200"                       # normalised like audit() output
        # partition comes from the file, whatever partition_of() would say
        assert {x.problem_id: x.partition for x in allp}["gsm8k-test-00003"] == "fresh_locked"
        new = load_problems_file(p, statuses=["new"])
        assert [x.problem_id for x in new] == ["gsm8k-test-00002", "gsm8k-test-00003"]
        both = load_problems_file(p, statuses=["new", "gold_revised"])
        assert len(both) == 3
        assert [x.problem_id for x in select(both, "development")] == ["gsm8k-test-00002"]
        assert [x.problem_id for x in load_problems_file(p, partitions=["locked"])] == ["gsm8k-test-00004"]
        assert partition_of("gsm8k-test-00001") in ("discovery", "development", "locked")  # unchanged API


def test_problems_file_rejects_bad_rows():
    from qjudge.core.data import load_problems_file
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bad.jsonl"
        row = {"problem_id": "a", "partition": "locked", "question": "q", "gold": "1"}
        p.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
        for text, why in ((p.read_text(), "duplicate"),
                          (json.dumps({**row, "gold": ""}) + "\n", "missing"),
                          (json.dumps({**row, "gold": "abc"}) + "\n", "unparseable")):
            q = Path(d) / "b2.jsonl"
            q.write_text(text)
            try:
                load_problems_file(q)
                raise AssertionError(f"expected ValueError ({why})")
            except ValueError:
                pass


def test_natpool_defaults_and_platinum_paths():
    from qjudge.core.common import BANKS_DIR
    assert natpool.default_out("infamily", None, None) == BANKS_DIR / "pools32_infamily.jsonl"
    o = natpool.default_out("nonqwen", "/x/platinum_problems.jsonl", ["new", "gold_revised"])
    assert o.name == "pools32_nonqwen__platinum_problems__new-gold_revised.jsonl"
    assert o != natpool.default_out("nonqwen", None, None)
    assert natpool.BLIND_PARTITIONS == ("locked", "fresh_locked")


def test_summary_withholds_fresh_locked_labels_and_pool_uses_file_gold():
    from qjudge.core.data import load_problems_file
    with tempfile.TemporaryDirectory() as d:
        probs = {x.problem_id: x for x in load_problems_file(_write_problem_file(d))}
    x = probs["gsm8k-test-00002"]          # file gold is 1200, not what any GSM8K row says
    row = natpool.build_pool({"problem_id": x.problem_id, "partition": x.partition,
                              "question": x.question, "gold": x.gold},
                             ["so \\boxed{1200}", "answer is 5"], [False, False],
                             generator="infamily", seed=1)
    assert row["gold"] == "1200" and row["partition"] == "development"
    assert [c["audit_correct"] for c in row["candidates"]] == [True, False]
    fl = make_row("p9", "fresh_locked")
    s = natpool.summarize([make_row("p1", "development"), fl])
    assert "frac_correct" not in s["fresh_locked"] and "frac_correct" in s["development"]


def test_generate_group_chunking_and_default_path():
    prompts = [f"p{i}" for i in range(7)]
    log = []

    def plain(pr):
        log.append(("plain", list(pr)))
        return [(f"t:{x}", True) for x in pr]

    def chunk_fn(ch):
        log.append(("chunk", list(ch)))
        return [(f"t:{x}", True) for x in ch]

    kw = dict(plain=plain, chunk_fn=chunk_fn, seed=11,
              seed_fn=lambda sd: log.append(("seed", sd)), empty_cache=lambda: log.append(("empty",)))
    base = natpool.generate_group(prompts, None, **kw)
    assert log == [("plain", prompts)]                       # old path: no seeding here, no cache calls
    log.clear()
    got = natpool.generate_group(prompts, 3, **kw)
    assert got == base                                        # same outputs, same order
    assert log == [("seed", 11), ("chunk", prompts[:3]), ("empty",), ("chunk", prompts[3:6]),
                   ("empty",), ("chunk", prompts[6:]), ("empty",)]
    log.clear()
    assert natpool.generate_group(prompts, 100, **kw) == base and sum(1 for e in log if e[0] == "chunk") == 1
    try:
        natpool.generate_group(prompts, 0, **kw)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("  PASS ", name)
            except Exception as e:      # noqa: BLE001
                fails += 1
                print("  FAIL ", name, repr(e))
    print("FAILED" if fails else "ALL PASSED")
    raise SystemExit(1 if fails else 0)
