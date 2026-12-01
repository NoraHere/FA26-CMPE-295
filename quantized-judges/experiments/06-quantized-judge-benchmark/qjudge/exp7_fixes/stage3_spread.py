# Addendum S (PREREG_ROUND3.md): GPTQ-grid rounding plus W8 on the stage-2 sens10 modules.
# Fixed before any stage-3 data.  S1 = the R/M rules on runs/lottery/<model>_gptqgrid_mp_sens10/;
# S2 = SD(combined) / SD(gptqgrid alone); descriptive: SD(combined) / SD(mp_sens10).
#   python -m qjudge.exp7_fixes.stage3_spread <model> [<model> ...]
import json
import sys

import numpy as np

from qjudge.exp7_fixes import rounding_spread as rs
from qjudge.core.common import RUNS_DIR, write_json
from qjudge.core.bootstrap import Boot

rs.MECHS = {"gptqgrid_mp_sens10": "GPTQ-grid rounding + W8 on the sensitive 10% (Addendum S)"}
COMBO = "gptqgrid_mp_sens10"


def ratio(model, other):
    """SD(combined) / SD(other), joint problem bootstrap (seed 23); 'adds' if CI upper < 1."""
    if not all((RUNS_DIR / "lottery" / f"{model}_{c}" / "shift_15.jsonl").exists() for c in (COMBO, other)):
        return None
    pids, MC, *_ = rs.family(f"{model}_{COMBO}")
    p2, MO, *_ = rs.family(f"{model}_{other}")
    assert p2 == pids
    bt = Boot(pids, seed=23)
    W = bt.w / bt.w.sum(1, keepdims=True)
    r = (MC @ W.T).std(0, ddof=1) / (MO @ W.T).std(0, ddof=1)
    ci = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
    return {"ratio": float(MC.mean(1).std(ddof=1) / MO.mean(1).std(ddof=1)), "ci": ci, "adds": bool(ci[1] < 1.0)}


if __name__ == "__main__":
    allres = []
    for m in sys.argv[1:]:
        res = rs.main(m, tag="stage3_spread")
        res["S2_vs_gptqgrid"] = ratio(m, "gptqgrid")
        res["vs_mp_sens10"] = ratio(m, "mp_sens10")
        write_json(RUNS_DIR / "analysis" / f"stage3_spread_{m}.json", res)
        print(m, "S2 vs gptqgrid", res["S2_vs_gptqgrid"], "| vs mp_sens10", res["vs_mp_sens10"])
        allres.append(res)
    works = all(r["mechanisms"].get(COMBO, {}).get("works", False) for r in allres)
    print(json.dumps({"families": [r["model"] for r in allres], "S1_works_everywhere": works}, indent=1))
