"""Tests for tools.style_probe on small synthetic data.  Run from datasets/:
    .venv_probe/bin/python -m tools.tests.test_style_probe
(needs scikit-learn; see tools/STYLE_PROBE_REQUIREMENTS.txt)"""
import json
import random
import tempfile
from pathlib import Path

import numpy as np

from tools import style_probe as S


def make_rows(n_problems, signal, seed=1, gens=("g1", "g2")):
    """Per problem and generator: one wrong + one correct candidate.  `signal` plants a style marker in wrong ones."""
    rnd = random.Random(seed)
    words = "so then we get next the value is about after step total sum".split()
    rows = []
    for p in range(n_problems):
        for g in gens:
            for label in (False, True):
                body = " ".join(rnd.choice(words) for _ in range(rnd.randint(8, 14)))
                body += f" {rnd.randint(1, 99)}"
                if signal and not label:
                    body += " hence obviously clearly"
                rows.append({"item_id": f"p{p}-{g}-{label}", "problem_id": f"p{p}", "partition": "discovery",
                             "answer_type": "slip_wrong" if not label else "matched_correct", "label_correct": label,
                             "generator": g, "wrapper": "none", "core": True, "candidate": body,
                             "pair_id": f"p{p}-{g}"})
    return rows


def write(rows):
    d = Path(tempfile.mkdtemp())
    f = d / "items.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows))
    return f


def test_masking():
    assert S.mask_text("She has 16.5 and 3,000 eggs, 7/8", "math").count("NUM") == 4
    assert "16" not in S.mask_text("x = 16", "math")
    m = S.mask_text("The answer is B because (A) is wrong and C. fits", "mcq")
    assert "B" not in m.replace("OPT", "") and "(A)" not in m and m.count("OPT") == 3
    assert "A" in S.mask_text("Answer A", "math")          # letters only masked for mcq


def test_grouped_folds_never_split_a_problem():
    groups = [f"p{i // 4}" for i in range(400)]
    folds = S.grouped_folds(groups, 5, 0)
    for g in set(groups):
        assert len({folds[i] for i, x in enumerate(groups) if x == g}) == 1
    assert sorted(set(folds)) == [0, 1, 2, 3, 4] and np.bincount(folds).min() >= 60
    assert (S.grouped_folds(groups, 5, 0) == folds).all()   # deterministic


def test_planted_signal_detected_and_null_is_chance():
    rows = S.load_items(write(make_rows(80, True)), ["discovery"])
    rep = S.Probe(rows, "math").pooled()
    assert rep["text"]["auroc"] > 0.97 and rep["text"]["auroc_ci"][0] > 0.95, rep["text"]
    rows0 = S.load_items(write(make_rows(80, False)), ["discovery"])
    p0 = S.Probe(rows0, "math")
    r0 = p0.pooled()
    assert 0.40 < r0["text"]["auroc"] < 0.60 and r0["text"]["auroc_ci"][0] < 0.5 < r0["text"]["auroc_ci"][1] + 0.05, r0["text"]
    assert 0.40 < r0["length"]["auroc"] < 0.60, r0["length"]


def test_other_settings_run():
    rows = S.load_items(write(make_rows(60, True)), ["discovery"])
    rep = S.run_all(rows, "math")
    cg = rep["cross_generator"]
    assert len(cg) == 2 and all(r["text"]["auroc"] > 0.95 for r in cg)       # signal transfers across writers
    assert rep["matched_pairs"]["n_pairs"] == 120 and rep["matched_pairs"]["pair_level"]["text"]["pair_acc"] > 0.95
    assert len(rep["pairings"]) == 1 and len(rep["within_generator"]) == 2
    assert rep["top_features_pooled"] and "hence" in " ".join(t["feature"] for t in rep["top_features_pooled"][:5])
    text = S.format_report({**rep, "meta": {"items": "x", "domain": "math", "mask": True, "partitions": ["discovery"],
                                            "n_items": len(rows), "n_problems": 60, "answer_types": {}, "generators": {}}})
    assert "writer identification" in text


def test_writer_identification_detects_planted_writer_style():
    rows = make_rows(60, False)
    for r in rows:
        if r["generator"] == "g2":
            r["candidate"] += " certainly indeed"
    rep = S.Probe(S.load_items(write(rows), ["discovery"]), "math").writer_id()
    assert rep["text"]["auroc"] > 0.97 and rep["classes"] == ["g1", "g2"]


def test_cross_generator_excludes_heldout_problems_from_training():
    rows = S.load_items(write(make_rows(40, True)), ["discovery"])
    p = S.Probe(rows, "math")
    seen = {}
    orig = S.fit_predict

    def spy(kind, texts, num, y, tr, te):
        seen["overlap"] = seen.get("overlap", set()) | (set(p.pid[tr]) & set(p.pid[te]))
        seen["calls"] = seen.get("calls", 0) + 1
        return orig(kind, texts, num, y, tr, te)

    S.fit_predict = spy
    try:
        p.cross_generator()
    finally:
        S.fit_predict = orig
    assert seen["overlap"] == set() and seen["calls"] >= 10


def test_locked_refused_and_defaults():
    f = write(make_rows(5, True))
    for part in (["locked"], ["discovery", "fresh_locked"]):
        try:
            S.load_items(f, part)
        except SystemExit:
            continue
        raise AssertionError("locked partition accepted")
    rows = make_rows(5, True)
    rows[0]["wrapper"] = "authority"
    rows[1]["core"] = False
    rows[2]["partition"] = "locked"
    assert len(S.load_items(write(rows), ["discovery", "development"])) == len(rows) - 3
    assert len(S.load_items(write(rows), ["discovery", "development"], answer_types=["slip_wrong"])) == 8


def test_audit_correct_label_key():
    rows = make_rows(3, True)
    for r in rows:
        r["audit_correct"] = r.pop("label_correct")
    assert sum(r["label"] for r in S.load_items(write(rows), ["discovery"])) == 6


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    raise SystemExit(1 if fails else 0)
