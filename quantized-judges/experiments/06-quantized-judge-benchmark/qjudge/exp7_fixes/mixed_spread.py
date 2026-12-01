# Addendum M (PREREG_ROUND3.md): does keeping the most sensitive modules at W8 shrink the lottery?
# Fixed before any stage-2 data.  Same rules as Addendum R (rounding_spread.py), applied to
# runs/lottery/<model>_mp_{sens10,sens25,rand10}/, plus M2: SD(sens10) / SD(rand10).
#   python -m qjudge.exp7_fixes.mixed_spread <model> [<model> ...]
import json
import sys

import numpy as np

from qjudge.exp7_fixes import rounding_spread as rs
from qjudge.core.common import RUNS_DIR, write_json
from qjudge.core.bootstrap import Boot

rs.MECHS = {"mp_sens10": "W8 on the most sensitive 10% (primary)",
            "mp_sens25": "W8 on the most sensitive 25% (second step)",
            "mp_rand10": "W8 on a random 10% (control)",
            "mp_heur10": "W8 on whole blocks from both ends, 10% (EXPLORATORY E1)"}
M2_MAX = 1.0


def m2(model, other="mp_rand10"):
    """M2 (other = mp_rand10) and exploratory E1 (other = mp_heur10): SD(sens10) / SD(other)."""
    if not all((RUNS_DIR / "lottery" / f"{model}_{c}" / "shift_15.jsonl").exists() for c in ("mp_sens10", other)):
        return None
    pids, MS, *_ = rs.family(f"{model}_mp_sens10")
    p2, MR, *_ = rs.family(f"{model}_{other}")
    assert p2 == pids
    bt = Boot(pids, seed=23)
    W = bt.w / bt.w.sum(1, keepdims=True)
    r = (MS @ W.T).std(0, ddof=1) / (MR @ W.T).std(0, ddof=1)
    ci = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
    return {"ratio_sens10_over_other": float(MS.mean(1).std(ddof=1) / MR.mean(1).std(ddof=1)), "ci": ci,
            "selection_matters": bool(ci[1] < M2_MAX)}


if __name__ == "__main__":
    allres = []
    for m in sys.argv[1:]:
        res = rs.main(m, tag="mixed_spread")
        res["M2"] = m2(m)
        res["E1_vs_heuristic"] = m2(m, "mp_heur10")
        sens = json.load(open(RUNS_DIR / "lottery" / f"{m}_mp" / "sensitivity.json"))
        res["sensitivity"] = {k: sens[k] for k in ("budget_actual", "captured_first_order_variance", "validity")}
        mem = RUNS_DIR / "lottery" / f"{m}_mp" / "memory.json"
        res["memory_gb"] = json.load(open(mem)) if mem.exists() else None
        write_json(RUNS_DIR / "analysis" / f"mixed_spread_{m}.json", res)
        print(m, "M2", res["M2"], "| E1", res["E1_vs_heuristic"])
        allres.append(res)
    verdict = {c: all(r["mechanisms"].get(c, {}).get("works", False) for r in allres) for c in ("mp_sens10", "mp_sens25")}
    print(json.dumps({"families": [r["model"] for r in allres], "works_everywhere": verdict,
                      "mixed_precision_works_at_10pct": verdict["mp_sens10"],
                      "works_at_25pct_second_step": verdict["mp_sens25"]}, indent=1))
