# Addendum N (PREREG_ROUND3.md): margin-neutral rounding.  Fixed before any Addendum N data.
# N1 = the R/M/S rules on runs/lottery/<model>_{mn,gptqgrid_mn}/ (rounding_spread.main);
# N2 = the same SD ratio on the locked held-out wordings (6 wordings x 3 positions), CI upper < 0.75.
#   python -m qjudge.exp7_fixes.neutral_spread <model> [<model> ...]
import json
import sys

import numpy as np

from qjudge.exp7_fixes import rounding_spread as rs
from qjudge.core.common import RUNS_DIR, write_json
from qjudge.exp6_lottery.lottery import HELDOUT, N_SHIFT, _load, _trap_did
from qjudge.core.bootstrap import Boot

rs.MECHS = {"mn": "margin-neutral rounding on the shifted grids (Addendum N)",
            "gptqgrid_mn": "margin-neutral rounding on top of GPTQ-grid (Addendum N)"}
N2_MAX = 0.75


def heldout(run):
    ref = _load(run, "bf16")
    pids, D = None, []
    for v in [f"shift_{i:02d}" for i in range(N_SHIFT)]:
        p, d = _trap_did(_load(run, v), ref, "wrong", HELDOUT, "locked")
        assert pids is None or p == pids
        pids = p
        D.append(d)
    return pids, np.stack(D)


def sd_ratio(pids, A, B):
    bt = Boot(pids, seed=23)
    W = bt.w / bt.w.sum(1, keepdims=True)
    r = (A @ W.T).std(0, ddof=1) / (B @ W.T).std(0, ddof=1)
    return float(A.mean(1).std(ddof=1) / B.mean(1).std(ddof=1)), [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


if __name__ == "__main__":
    allres = []
    for m in sys.argv[1:]:
        res = rs.main(m, tag="neutral_spread")
        p0, H0 = heldout(m)
        for suf, r in res["mechanisms"].items():
            p1, H1 = heldout(f"{m}_{suf}")
            assert p1 == p0
            ratio, ci = sd_ratio(p0, H1, H0)
            r["N2_heldout"] = {"ratio": ratio, "ci": ci, "sd": float(H1.mean(1).std(ddof=1)),
                               "sd_rtn": float(H0.mean(1).std(ddof=1)), "pass": bool(ci[1] < N2_MAX)}
            r["N1_works"] = r["works"]
            r["works"] = bool(r["N1_works"] and r["N2_heldout"]["pass"])
            log = json.load(open(RUNS_DIR / "lottery" / f"{m}_{suf}" / "_log.json"))["neutral"]["grids"]
            r["neutralize"] = {"moved_frac": [g["moved_frac"] for g in log.values()],
                               "T_before": [g["T_before"] for g in log.values()],
                               "T_after": [g["T_after"] for g in log.values()]}
            if suf == "gptqgrid_mn" and (RUNS_DIR / "lottery" / f"{m}_gptqgrid" / "shift_15.jsonl").exists():
                pa, MA, *_ = rs.family(f"{m}_gptqgrid_mn")
                pb, MB, *_ = rs.family(f"{m}_gptqgrid")
                assert pa == pb
                r["vs_gptqgrid"] = dict(zip(("ratio", "ci"), sd_ratio(pa, MA, MB)))
            print(m, suf, "N1", r["N1_works"], "| N2 held-out %.3f [%.3f, %.3f]" % (ratio, *ci),
                  "| works", r["works"], "| moved %.2e" % np.mean(r["neutralize"]["moved_frac"]))
        write_json(RUNS_DIR / "analysis" / f"neutral_spread_{m}.json", res)
        allres.append(res)
    print(json.dumps({"families": [r["model"] for r in allres],
                      "works_everywhere": {s: all(r["mechanisms"].get(s, {}).get("works", False) for r in allres)
                                           for s in rs.MECHS}}, indent=1))
