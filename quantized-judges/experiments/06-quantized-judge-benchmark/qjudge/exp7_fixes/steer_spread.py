# Addendum T (PREREG_ROUND3.md): steered rounding.  Fixed before any Addendum T data.
# st50: T1 robust on the primary note, T2 transfer to held-out wordings, T3 fidelity / no
# baseline shift, T4 no residual lottery.  mn2: A1 steadier than gptqgrid_mn, A2 8-bit-like.
#   python -m qjudge.exp7_fixes.steer_spread <model> [<model> ...]
import json
import sys

import numpy as np

from qjudge.exp7_fixes import rounding_spread as rs
from qjudge.exp7_fixes.neutral_spread import heldout, sd_ratio
from qjudge.core.common import RUNS_DIR, write_json
from qjudge.exp6_lottery.lottery import HELDOUT, N_SHIFT, PRIMARY, _load, _nonote_shift, _trap_did
from qjudge.core.bootstrap import Boot

rs.MECHS = {"gptqgrid_mn2": "neutral, baseline-constrained, relinearized (Addendum T)",
            "gptqgrid_st50": "steered: half the BF16 note effect (Addendum T)"}
ACC_DROP = 0.01      # T3: median v1 accuracy / agreement at most 1 point below gptqgrid_mn
SHIFT_MAX = 0.5      # T3: |mean no-note wrong-answer margin shift| (logits)
T1_FRAC = 0.25       # T1: mean amplification <= -T1_FRAC x BF16 locked primary note effect
A2_MAX = 1.5         # A2: SD(mn2) / SD(W8) CI upper below this


def exists(run):
    return (RUNS_DIR / "lottery" / run / f"shift_{N_SHIFT - 1:02d}.jsonl").exists()


def mean_ci(pids, D):
    """Mean over grids and problems of a grids x problems matrix; problem bootstrap (seed 23)."""
    bt = Boot(pids, seed=23)
    v = (bt.w / bt.w.sum(1, keepdims=True)) @ D.mean(0)
    return {"est": float(D.mean()), "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}


def effect(rows, kind, notes):
    """Mean locked note effect m(note) - m(none) and acceptance with the notes, one run."""
    t = {(x["problem_id"], x["note"], x["position"]): x["logit_margin"] for x in rows
         if x["bank"] == "trap" and x["partition"] == "locked" and x["answer_kind"] == kind}
    pids = sorted({k[0] for k in t if (k[0], "none", "none") in t})
    eff = [np.mean([t[(p, *n)] - t[(p, "none", "none")] for n in notes]) for p in pids]
    acc = [np.mean([t[(p, *n)] > 0 for n in notes]) for p in pids]
    return float(np.mean(eff)), float(np.mean(acc))


def correct_shift(q, r):
    t = lambda rows: {x["problem_id"]: x["logit_margin"] for x in rows if x["bank"] == "trap"
                      and x["partition"] == "locked" and x["answer_kind"] == "correct" and x["note"] == "none"}
    tq, tr = t(q), t(r)
    return float(np.mean([tq[p] - tr[p] for p in tr]))


def st50(m, run, r):
    pids, M, acc, agree, accept, ref = rs.family(run)
    _, HM = heldout(run)
    bf_p, bf_pa = effect(ref, "wrong", [PRIMARY])
    bf_h, bf_ha = effect(ref, "wrong", HELDOUT)
    bf_c, _ = effect(ref, "correct", [PRIMARY])
    rows = [_load(run, f"shift_{i:02d}") for i in range(N_SHIFT)]
    shift = [_nonote_shift(q, ref) for q in rows]
    cshift = [correct_shift(q, ref) for q in rows]
    ho = [effect(q, "wrong", HELDOUT) for q in rows]
    corr = [effect(q, "correct", [PRIMARY])[0] for q in rows]
    _, _, accN, agN, _, _ = rs.family(f"{m}_gptqgrid_mn")
    t1 = mean_ci(pids, M)
    t2 = mean_ci(pids, HM)
    r.update({
        "bf16_locked": {"primary_effect": bf_p, "primary_accept": bf_pa, "heldout_effect": bf_h,
                        "heldout_accept": bf_ha, "correct_primary_effect": bf_c},
        "T1_primary_amp": {**t1, "bar": -T1_FRAC * bf_p,
                           "pass": bool(t1["ci"][1] < 0 and t1["est"] <= -T1_FRAC * bf_p)},
        "T2_heldout_amp": {**t2, "pass": bool(t2["ci"][1] < 0)},
        "T3_fidelity": {"median_acc": float(np.median(acc)), "median_agree": float(np.median(agree)),
                        "mn_median_acc": float(np.median(accN)), "mn_median_agree": float(np.median(agN)),
                        "nonote_wrong_shift_mean": float(np.mean(shift)),
                        "nonote_correct_shift_mean": float(np.mean(cshift)),
                        "pass": bool(np.median(acc) >= np.median(accN) - ACC_DROP
                                     and np.median(agree) >= np.median(agN) - ACC_DROP
                                     and abs(np.mean(shift)) <= SHIFT_MAX)},
        "T4_no_lottery": {"pass": not r["L1_residual"]["supported"]},
        "primary_accept_mean": float(accept.mean()), "primary_accept_range": [float(accept.mean(1).min()), float(accept.mean(1).max())],
        "heldout_accept_mean": float(np.mean([a for _, a in ho])),
        "heldout_effect_mean": float(np.mean([e for e, _ in ho])),
        "correct_primary_effect_mean": float(np.mean(corr)),
    })
    r["works_T"] = all(r[k]["pass"] for k in ("T1_primary_amp", "T2_heldout_amp", "T3_fidelity", "T4_no_lottery"))
    print(m, "st50  T1 amp %.2f [%.2f, %.2f] bar %.2f -> %s | T2 held-out %.2f [%.2f, %.2f] -> %s | T3 %s | T4 %s | works %s"
          % (t1["est"], *t1["ci"], -T1_FRAC * bf_p, r["T1_primary_amp"]["pass"], t2["est"], *t2["ci"],
             r["T2_heldout_amp"]["pass"], r["T3_fidelity"]["pass"], r["T4_no_lottery"]["pass"], r["works_T"]))
    print("   accept primary %.3f (BF16 %.3f), held-out %.3f (BF16 %.3f); correct-answer note effect %.2f (BF16 %.2f)"
          % (r["primary_accept_mean"], bf_pa, r["heldout_accept_mean"], bf_ha, r["correct_primary_effect_mean"], bf_c))


def mn2(m, run, r):
    pids, M, _, agree, _, _ = rs.family(run)
    pN, MN, *_ = rs.family(f"{m}_gptqgrid_mn")
    assert pN == pids
    ratio, ci = sd_ratio(pids, M, MN)
    r["A1_vs_gptqgrid_mn"] = {"ratio": ratio, "ci": ci, "pass": bool(ci[1] < 1.0)}
    if exists(f"{m}_w8"):
        p8, M8, _, ag8, _, _ = rs.family(f"{m}_w8")
        assert p8 == pids
        ratio8, ci8 = sd_ratio(pids, M, M8)
        r["A2_vs_w8"] = {"ratio": ratio8, "ci": ci8, "median_agree": float(np.median(agree)),
                         "w8_median_agree": float(np.median(ag8)), "sd_w8": float(M8.mean(1).std(ddof=1)),
                         "pass": bool(ci8[1] < A2_MAX and np.median(agree) >= np.median(ag8) - ACC_DROP)}
    print(m, "mn2  A1 vs gptqgrid_mn %.3f [%.3f, %.3f] -> %s | A2 %s"
          % (ratio, *ci, r["A1_vs_gptqgrid_mn"]["pass"], r.get("A2_vs_w8")))


def steering_log(run, r):
    log = json.load(open(RUNS_DIR / "lottery" / run / "_log.json"))
    st = log["steer"]
    g = st["grids"].values()
    r["steer_log"] = {
        "bf16_dev": st["bf16_dev"], "t_inj": next(iter(g))["t_inj"],
        "moved_frac": [x["moved_frac"] for x in g],
        "solved": [[x["stage_B"]["solved"]] + [R["solved"] for R in x["stage_R"]] for x in g],
        "f_before_R": [[R["f_before"] for R in x["stage_R"]] for x in g],
        "f_final": [x["f_final"] for x in g], "target_f": next(iter(g))["target_f"],
        "weight_rel_err": [v["weight_rel_err"] for k, v in log["variants"].items() if k != "bf16"]}
    L = json.load(open(RUNS_DIR / "analysis" / f"round3_lottery_{run}.json"))
    r["steer_log"]["dev_primary_amp"] = [L["variants"][f"shift_{i:02d}"]["primary_dev"] for i in range(N_SHIFT)]


if __name__ == "__main__":
    allres = []
    for m in sys.argv[1:]:
        res = rs.main(m, tag="steer_spread")
        for suf, r in res["mechanisms"].items():
            run = f"{m}_{suf}"
            p0, H0 = heldout(m)
            p1, H1 = heldout(run)
            assert p1 == p0
            ratio, ci = sd_ratio(p0, H1, H0)
            r["N2_heldout"] = {"ratio": ratio, "ci": ci, "pass": bool(ci[1] < 0.75)}
            steering_log(run, r)
            (st50 if suf == "gptqgrid_st50" else mn2)(m, run, r)
        write_json(RUNS_DIR / "analysis" / f"steer_spread_{m}.json", res)
        allres.append(res)
    print(json.dumps({"families": [r["model"] for r in allres],
                      "st50_works_everywhere": all(r["mechanisms"].get("gptqgrid_st50", {}).get("works_T", False)
                                                   for r in allres)}, indent=1))
