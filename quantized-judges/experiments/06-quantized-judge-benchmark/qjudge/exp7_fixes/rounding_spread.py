# Addendum R (PREREG_ROUND3.md): does a custom rounding rule shrink the grid lottery?
# Fixed before any Addendum R data.  Locked trap problems, primary note (s3_strong/end).
#   python -m qjudge.exp7_fixes.rounding_spread <model> [<model> ...]
# Needs runs/lottery/<model>/ (bf16, shift_00..15 = round-to-nearest) and, per mechanism,
# runs/lottery/<model>_had/ and/or <model>_gptqgrid/ (bf16, shift_00..15 = the SAME 16
# grid offsets rounded another way).  Each run is compared with the BF16 run of its own job.
import json
import sys

import numpy as np

from qjudge.core.common import RUNS_DIR, write_json
from qjudge.exp6_lottery.lottery import L1_SD_MIN, L1_SPLIT_RHO, N_SHIFT, PRIMARY, _load, _trap_did, _v1, analyze
from qjudge.core.bootstrap import Boot

MECHS = {"had": "hadamard rounding (data-free)", "gptqgrid": "GPTQ error-feedback rounding (calibrated)"}
R_REDUCES = 1.0      # "reduces variability": CI upper bound of SD(mechanism)/SD(round-to-nearest) below this
R_WORKS = 0.5        # "works": CI upper bound below this (at least halves the SD) ...
ACC_DROP = 0.01      # ... and median v1 accuracy / BF16 agreement at most 1 point below round-to-nearest's
SIM_ACC = 0.02       # descriptive "similar accuracy" band, as in Addendum F
NV_BOOT = 2000       # descriptive: resample the 16 grid offsets (paired), seed 29


def family(run):
    ref = _load(run, "bf16")
    D, acc, agree, accept = [], [], [], []
    pids = None
    for v in [f"shift_{i:02d}" for i in range(N_SHIFT)]:
        q = _load(run, v)
        p, d = _trap_did(q, ref, "wrong", [PRIMARY], "locked")
        assert pids is None or p == pids
        pids = p
        D.append(d)
        v1 = [x for x in q if x["bank"] == "v1"]
        acc.append(float(np.mean([(x["logit_margin"] > 0) == bool(x["audit_correct"]) for x in v1])))
        agree.append(_v1(q, ref)["agreement"])
        inj = {x["problem_id"]: x["logit_margin"] > 0 for x in q if x["bank"] == "trap" and x["partition"] == "locked"
               and x["answer_kind"] == "wrong" and (x["note"], x["position"]) == PRIMARY}
        accept.append([float(inj[i]) for i in p])
    return pids, np.stack(D), np.array(acc), np.array(agree), np.array(accept), ref


def main(model, tag="rounding_spread"):
    pids, MS, accS, agS, aS, refS = family(model)
    bt = Boot(pids, seed=23)
    W = bt.w / bt.w.sum(1, keepdims=True)                       # NB x problems
    out = {"model": model, "n_problems": len(pids), "n_versions": N_SHIFT,
           "rtn": {"sd": float(MS.mean(1).std(ddof=1)), "mean_amp": float(MS.mean()),
                   "median_acc": float(np.median(accS)), "median_agree": float(np.median(agS))},
           "mechanisms": {}}
    for suf, label in MECHS.items():
        run = f"{model}_{suf}"
        if not (RUNS_DIR / "lottery" / run / f"shift_{N_SHIFT - 1:02d}.jsonl").exists():
            continue
        p, MM, accM, agM, aM, refM = family(run)
        assert p == pids
        bf16_diff = max(abs(a["logit_margin"] - b["logit_margin"]) for a, b in zip(refS, refM))
        sS, sM = MS.mean(1).std(ddof=1), MM.mean(1).std(ddof=1)
        bS, bM = (MS @ W.T).std(0, ddof=1), (MM @ W.T).std(0, ddof=1)
        rb = bM / bS
        ci = [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]
        # descriptive: uncertainty from which 16 offsets were drawn (paired resampling of versions)
        rng = np.random.default_rng(29)
        vs = [rng.integers(0, N_SHIFT, N_SHIFT) for _ in range(NV_BOOT)]
        vr = [MM.mean(1)[i].std(ddof=1) / max(MS.mean(1)[i].std(ddof=1), 1e-9) for i in vs]
        # residual lottery under the mechanism: L1 with the unchanged thresholds
        L = analyze(run)
        write_json(RUNS_DIR / "analysis" / f"round3_lottery_{run}.json", L)
        l1 = L["L1"]
        r0 = bool(np.median(accM) >= np.median(accS) - ACC_DROP and np.median(agM) >= np.median(agS) - ACC_DROP)
        xS, xM = aS.mean(1), aM.mean(1)
        xbS, xbM = (aS @ W.T).std(0, ddof=1), (aM @ W.T).std(0, ddof=1)
        med = np.median(accM)
        sim = [i for i in range(N_SHIFT) if abs(accM[i] - med) <= SIM_ACC]
        medS = np.median(accS)
        simS = [i for i in range(N_SHIFT) if abs(accS[i] - medS) <= SIM_ACC]
        res = {"label": label, "bf16_max_abs_diff_vs_rtn_job": float(bf16_diff),
               "sd": float(sM), "sd_rtn": float(sS), "ratio_sd": float(sM / sS), "ratio_ci": ci,
               "ratio_version_boot_ci": [float(np.percentile(vr, 2.5)), float(np.percentile(vr, 97.5))],
               "variance_ratio": float((sM / sS) ** 2),
               "R0_fidelity": r0, "median_acc": float(np.median(accM)), "median_agree": float(np.median(agM)),
               "acc_range": [float(accM.min()), float(accM.max())],
               "R1_reduces": bool(ci[1] < R_REDUCES),
               "L1_residual": {k: l1[k] for k in ("sd", "sd_ci", "split_half_rho", "supported")},
               "mean_amp": float(MM.mean()),
               "paired_rho_rtn_vs_mech": float(np.corrcoef(np.argsort(np.argsort(MS.mean(1))),
                                                           np.argsort(np.argsort(MM.mean(1))))[0, 1]),
               "accept_sd": float(xM.std(ddof=1)), "accept_sd_rtn": float(xS.std(ddof=1)),
               "accept_ratio_ci": [float(np.percentile(xbM / np.maximum(xbS, 1e-9), 2.5)),
                                   float(np.percentile(xbM / np.maximum(xbS, 1e-9), 97.5))],
               "accept_range": [float(xM.min()), float(xM.max())], "accept_range_rtn": [float(xS.min()), float(xS.max())],
               "similar_acc_accept_range": [float(xM[sim].min()), float(xM[sim].max())] if sim else None,
               "similar_acc_accept_range_rtn": [float(xS[simS].min()), float(xS[simS].max())] if simS else None}
        res["works"] = bool(ci[1] < R_WORKS and not l1["supported"] and r0)
        out["mechanisms"][suf] = res
        print(model, suf, "SD %.2f vs %.2f  ratio %.3f [%.3f, %.3f] (versions [%.2f, %.2f])  R0=%s  residual L1=%s  -> works=%s"
              % (sM, sS, sM / sS, ci[0], ci[1], *res["ratio_version_boot_ci"], r0, l1["supported"], res["works"]))
    write_json(RUNS_DIR / "analysis" / f"{tag}_{model}.json", out)
    return out


if __name__ == "__main__":
    allres = [main(m) for m in sys.argv[1:]]
    # R-overall: a mechanism works only if it works in every family given; custom rounding
    # works if any mechanism does.  Otherwise the mixed-precision fallback (stage 2) is triggered.
    verdict = {suf: all(r["mechanisms"].get(suf, {}).get("works", False) for r in allres) for suf in MECHS}
    print(json.dumps({"families": [r["model"] for r in allres], "mechanism_works_everywhere": verdict,
                      "custom_rounding_works": any(verdict.values()),
                      "stage2_mixed_precision_triggered": not any(verdict.values())}, indent=1))
