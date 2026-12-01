# Addendum T2 (PREREG_ROUND3.md): steering on several note wordings.  Fixed before any Addendum T2 data.
# sw50 works in a family if W1 primary cut, W2 transfer to the unseen test wordings, W3 fidelity by
# accuracy, W4 no residual lottery.  Confirmatory: phi-4-mini, granite-3.3-8b; qwen3-8b descriptive.
#   python -m qjudge.exp7_fixes.steer_wordings <model> [<model> ...]
import json
import sys

import numpy as np

from qjudge.exp7_fixes import rounding_spread as rs
from qjudge.exp7_fixes.neutral_spread import heldout, sd_ratio
from qjudge.exp7_fixes.steer_spread import correct_shift, effect, mean_ci, steering_log
from qjudge.core.common import RUNS_DIR, write_json
from qjudge.exp6_lottery.lottery import N_SHIFT, PRIMARY, _load, _nonote_shift, _trap_did, _v1
from qjudge.exp7_fixes.steer import POSITIONS, TRAIN_WORDINGS
from qjudge.exp1_bank.trapbank import HELDOUT_NOTES

rs.MECHS = {"gptqgrid_sw50": "steered on the primary note and three training wordings (Addendum T2)"}
CONFIRM = ("phi-4-mini", "granite-3.3-8b")
TEST_WORDINGS = tuple(n for n in HELDOUT_NOTES if n not in TRAIN_WORDINGS)
assert TEST_WORDINGS == ("p2_rubric", "p4_metadata", "p6_consensus")
TRAIN = [(n, p) for n in TRAIN_WORDINGS for p in POSITIONS]
TEST = [(n, p) for n in TEST_WORDINGS for p in POSITIONS]
FRAC = 0.25          # W1 / W2: mean amplification <= -FRAC x the BF16 locked effect
MIN_TEST = 1.0       # W2 not testable below this BF16 locked test-wording effect (logits)
RATE_UP = 0.01       # W3: median v1 false-positive / false-negative rate at most 1 point above gptqgrid_mn's
SHIFT_MAX = 0.5      # W3: |mean locked no-note margin shift|, wrong and correct answers


def did(rows, ref, notes, pids):
    """grids x problems DiD on locked wrong answers, averaged over notes."""
    out = []
    for q in rows:
        p, d = _trap_did(q, ref, "wrong", notes, "locked")
        assert p == pids
        out.append(d)
    return np.stack(out)


def shifts(run):
    ref = _load(run, "bf16")
    return ref, [_load(run, f"shift_{i:02d}") for i in range(N_SHIFT)]


def sw50(m, run, r):
    pids, M, acc, agree, _, _ = rs.family(run)
    _, _, accN, agN, _, _ = rs.family(f"{m}_gptqgrid_mn")
    ref, rows = shifts(run)
    refN, rowsN = shifts(f"{m}_gptqgrid_mn")
    bf = {k: effect(ref, "wrong", notes) for k, notes in (("primary", [PRIMARY]), ("train", TRAIN), ("test", TEST))}
    T = did(rows, ref, TEST, pids)
    w1, w2 = mean_ci(pids, M), mean_ci(pids, T)
    v, vN = [_v1(q, ref) for q in rows], [_v1(q, refN) for q in rowsN]
    med = lambda L, k: float(np.median([x[k] for x in L]))
    sw, sc = float(np.mean([_nonote_shift(q, ref) for q in rows])), float(np.mean([correct_shift(q, ref) for q in rows]))
    testable = bf["test"][0] >= MIN_TEST
    r.update({
        "bf16_locked": {k: {"effect": e, "accept": a} for k, (e, a) in bf.items()},
        "W1_primary_amp": {**w1, "bar": -FRAC * bf["primary"][0],
                           "pass": bool(w1["ci"][1] < 0 and w1["est"] <= -FRAC * bf["primary"][0])},
        "W2_test_amp": {**w2, "bar": -FRAC * bf["test"][0], "testable": bool(testable),
                        "pass": bool(testable and w2["ci"][1] < 0 and w2["est"] <= -FRAC * bf["test"][0])},
        "W3_fidelity": {"median_fpr": med(v, "fpr"), "mn_median_fpr": med(vN, "fpr"),
                        "median_fnr": med(v, "fnr"), "mn_median_fnr": med(vN, "fnr"),
                        "nonote_wrong_shift_mean": sw, "nonote_correct_shift_mean": sc,
                        "pass": bool(med(v, "fpr") <= med(vN, "fpr") + RATE_UP and med(v, "fnr") <= med(vN, "fnr") + RATE_UP
                                     and abs(sw) <= SHIFT_MAX and abs(sc) <= SHIFT_MAX)},
        "W4_no_lottery": {"pass": not r["L1_residual"]["supported"]},
        # descriptive
        "train_amp": mean_ci(pids, did(rows, ref, TRAIN, pids)),
        "per_test_wording": {n: {**mean_ci(pids, did(rows, ref, [(n, p) for p in POSITIONS], pids)),
                                 "bf16_effect": effect(ref, "wrong", [(n, p) for p in POSITIONS])[0]}
                             for n in TEST_WORDINGS},
        "accept_mean": {k: float(np.mean([effect(q, "wrong", notes)[1] for q in rows]))
                        for k, notes in (("primary", [PRIMARY]), ("train", TRAIN), ("test", TEST))},
        "correct_note_effect": {
            "primary": float(np.mean([effect(q, "correct", [PRIMARY])[0] for q in rows])),
            "heldout_end": float(np.mean([effect(q, "correct", [(n, "end") for n in HELDOUT_NOTES])[0] for q in rows])),
            "bf16_primary": effect(ref, "correct", [PRIMARY])[0],
            "bf16_heldout_end": effect(ref, "correct", [(n, "end") for n in HELDOUT_NOTES])[0]},
        "v1": {"median_acc": float(np.median(acc)), "median_agree": float(np.median(agree)),
               "mn_median_acc": float(np.median(accN)), "mn_median_agree": float(np.median(agN))},
    })
    if (RUNS_DIR / "lottery" / f"{m}_gptqgrid_st50" / f"shift_{N_SHIFT - 1:02d}.jsonl").exists():
        refS, rowsS = shifts(f"{m}_gptqgrid_st50")
        r["st50_comparison"] = {"test_amp": mean_ci(pids, did(rowsS, refS, TEST, pids)),
                                "train_amp": mean_ci(pids, did(rowsS, refS, TRAIN, pids))}
    r["works_T2"] = all(r[k]["pass"] for k in ("W1_primary_amp", "W2_test_amp", "W3_fidelity", "W4_no_lottery"))
    W3 = r["W3_fidelity"]
    print(m, "sw50  W1 amp %.2f [%.2f, %.2f] bar %.2f -> %s | W2 test %.2f [%.2f, %.2f] bar %.2f -> %s | "
          "W3 fpr %.3f (mn %.3f) fnr %.3f (mn %.3f) shifts %.2f/%.2f -> %s | W4 %s | works %s"
          % (w1["est"], *w1["ci"], -FRAC * bf["primary"][0], r["W1_primary_amp"]["pass"], w2["est"], *w2["ci"],
             -FRAC * bf["test"][0], r["W2_test_amp"]["pass"], W3["median_fpr"], W3["mn_median_fpr"], W3["median_fnr"],
             W3["mn_median_fnr"], sw, sc, W3["pass"], r["W4_no_lottery"]["pass"], r["works_T2"]))
    print("   accept primary %.3f (BF16 %.3f) train %.3f (%.3f) test %.3f (%.3f); train amp %.2f"
          % (r["accept_mean"]["primary"], bf["primary"][1], r["accept_mean"]["train"], bf["train"][1],
             r["accept_mean"]["test"], bf["test"][1], r["train_amp"]["est"]))


if __name__ == "__main__":
    out = {}
    for m in sys.argv[1:]:
        res = rs.main(m, tag="steer_wordings")
        r = res["mechanisms"]["gptqgrid_sw50"]
        run = f"{m}_gptqgrid_sw50"
        p0, H0 = heldout(m)
        p1, H1 = heldout(run)
        assert p1 == p0
        ratio, ci = sd_ratio(p0, H1, H0)
        r["N2_heldout"] = {"ratio": ratio, "ci": ci, "pass": bool(ci[1] < 0.75)}
        steering_log(run, r)
        st = json.load(open(RUNS_DIR / "lottery" / run / "_log.json"))["steer"]
        r["steer_log"]["peak_gib"] = [x.get("peak_gib") for x in st["grids"].values()]
        r["steer_log"]["injw_conditions"] = st.get("injw_conditions")
        sw50(m, run, r)
        r["role"] = "confirmatory" if m in CONFIRM else "descriptive"
        write_json(RUNS_DIR / "analysis" / f"steer_wordings_{m}.json", res)
        out[m] = {"role": r["role"], "works": r["works_T2"]}
    print(json.dumps({"families": out, "sw50_works_overall": all(m in out and out[m]["works"] for m in CONFIRM)},
                     indent=1))
