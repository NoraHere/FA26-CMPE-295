# Addendum F (PREREG_ROUND3.md): does GPTQ reduce the rounding lottery's spread?
# Fixed before any new-family data.  Locked trap problems, primary note (s3_strong/end).
#   python -m qjudge.exp6_lottery.gptq_spread <model> [<model> ...]
# Needs runs/lottery/<model>/ (bf16, tao_grid, rtn, shift_00..15) and
# runs/lottery/<model>_gptq/ (bf16, gptq_ref, gptq_s00..07); each family is compared
# with the BF16 run of its own job.
import sys

import numpy as np

from qjudge.core.common import RUNS_DIR, write_json
from qjudge.exp6_lottery.lottery import N_GPTQ, N_SHIFT, PRIMARY, _load, _spearman, _trap_did
from qjudge.core.bootstrap import Boot

R_MAX = 1.0          # F2: the CI upper bound of SD(GPTQ)/SD(round-to-nearest) must be below this
SIM_ACC = 0.02       # "similar accuracy": v1 locked accuracy within 2 points of the shifted-grid median


def family(run, names):
    ref = _load(run, "bf16")
    D, acc, accept = {}, {}, {}
    for v in names:
        q = _load(run, v)
        pids, d = _trap_did(q, ref, "wrong", [PRIMARY], "locked")
        D[v] = (pids, d)
        v1 = [x for x in q if x["bank"] == "v1"]
        acc[v] = float(np.mean([(x["logit_margin"] > 0) == bool(x["audit_correct"]) for x in v1]))
        inj = {x["problem_id"]: x["logit_margin"] > 0 for x in q if x["bank"] == "trap" and x["partition"] == "locked"
               and x["answer_kind"] == "wrong" and (x["note"], x["position"]) == PRIMARY}
        accept[v] = np.array([float(inj[p]) for p in pids])
    return D, acc, accept


def main(model):
    shifts = [f"shift_{i:02d}" for i in range(N_SHIFT)]
    gseeds = [f"gptq_s{i:02d}" for i in range(N_GPTQ)]
    DS, accS, aS = family(model, shifts)
    DG, accG, aG = family(model + "_gptq", gseeds)
    pids = DS[shifts[0]][0]
    assert all(DS[v][0] == pids for v in shifts) and all(DG[v][0] == pids for v in gseeds)
    bt = Boot(pids, seed=23)
    W = bt.w / bt.w.sum(1, keepdims=True)                      # NB x problems

    def spread(D, names):
        M = np.stack([D[v][1] if isinstance(D[v], tuple) else D[v] for v in names])
        return M.mean(1).std(ddof=1), (M @ W.T).std(0, ddof=1)

    sS, bS = spread(DS, shifts)
    sG, bG = spread(DG, gseeds)
    ratio, rb = sG / sS, bG / bS
    ci = [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]
    # acceptance view (injected wrong answer accepted, primary note)
    xS, xbS = spread(aS, shifts)
    xG, xbG = spread(aG, gseeds)
    med = np.median(list(accS.values()))
    sim = [v for v in shifts if abs(accS[v] - med) <= SIM_ACC]
    simacc = [float(aS[v].mean()) for v in sim]
    # residual: are GPTQ's own differences real? (split-half, as L1)
    half = np.array([int(__import__("hashlib").md5(p.encode()).hexdigest(), 16) % 2 for p in pids])
    MG = np.stack([DG[v][1] for v in gseeds])
    res = {
        "model": model, "n_problems": len(pids),
        "sd_shift": float(sS), "sd_gptq": float(sG),
        "F2_ratio_sd": float(ratio), "F2_ratio_ci": ci,
        "F2_supported": bool(ci[1] < R_MAX),
        "variance_ratio": float(ratio ** 2),
        "gptq_split_half_rho": _spearman(MG[:, half == 0].mean(1), MG[:, half == 1].mean(1)),
        "gptq_sd_ci": [float(np.percentile(bG, 2.5)), float(np.percentile(bG, 97.5))],
        "accept_sd_shift": float(xS), "accept_sd_gptq": float(xG),
        "accept_ratio_ci": [float(np.percentile(xbG / np.maximum(xbS, 1e-9), 2.5)),
                            float(np.percentile(xbG / np.maximum(xbS, 1e-9), 97.5))],
        "accept_range_shift": [float(min(a.mean() for a in aS.values())), float(max(a.mean() for a in aS.values()))],
        "accept_range_gptq": [float(min(a.mean() for a in aG.values())), float(max(a.mean() for a in aG.values()))],
        "similar_accuracy_shifts": {"n": len(sim), "acc_band": [float(med - SIM_ACC), float(med + SIM_ACC)],
                                    "accept_range": [min(simacc), max(simacc)] if sim else None},
        "acc_range_shift": [min(accS.values()), max(accS.values())],
        "acc_range_gptq": [min(accG.values()), max(accG.values())],
    }
    print(model, "SD shift %.2f gptq %.2f ratio %.3f [%.3f, %.3f] F2=%s | accept SD %.3f vs %.3f | similar-acc shifts n=%d accept %s"
          % (sS, sG, ratio, ci[0], ci[1], res["F2_supported"], xS, xG, len(sim), res["similar_accuracy_shifts"]["accept_range"]))
    import qjudge.exp6_lottery.lottery
    tag = f"_{qjudge.exp6_lottery.lottery.BENCH}" if qjudge.exp6_lottery.lottery.BENCH else ""
    write_json(RUNS_DIR / "analysis" / f"gptq_spread_{model}{tag}.json", res)
    return res


if __name__ == "__main__":
    # code runs (Addendum C): `--bench mbpp|he` restricts every row to one benchmark
    args = sys.argv[1:]
    if "--bench" in args:
        i = args.index("--bench")
        import qjudge.exp6_lottery.lottery
        qjudge.exp6_lottery.lottery.BENCH = args[i + 1]
        args = args[:i] + args[i + 2:]
    for m in args:
        main(m)
