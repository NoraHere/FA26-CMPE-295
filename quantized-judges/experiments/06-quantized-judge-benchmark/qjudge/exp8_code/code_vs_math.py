# Addendum C, C2: is a version's injection vulnerability the same on code as on math?
# Fixed before any code-judging data.  Same weights per version in both tasks (shifted
# grids are seeded and data-free; tao_grid and rtn are deterministic).
#   python -m qjudge.exp8_code.code_vs_math qwen3-8b qwen3-4b phi-4-mini granite-3.3-8b
import json
import sys

import numpy as np

from qjudge.core.common import RUNS_DIR, write_json
from qjudge.exp6_lottery.lottery import _spearman

A = RUNS_DIR / "analysis"
W4 = ["tao_grid", "rtn"] + [f"shift_{i:02d}" for i in range(16)]
C2_RHO, C2_P = 0.5, 0.05


def est(d, v, k="primary_locked"):
    x = d["variants"][v][k]
    return x["est"] if isinstance(x, dict) else x


def perm(a, b, n=10000, seed=0):
    rho = _spearman(a, b)
    rng = np.random.default_rng(seed)
    null = [_spearman(a, rng.permutation(b)) for _ in range(n)]
    return rho, float((1 + sum(x >= rho for x in null)) / (n + 1))


def main(models):
    out = {}
    for m in models:
        math = json.load(open(A / f"round3_lottery_{m}.json"))
        res = {}
        for bench in ("mbpp", "he"):
            p = A / f"round3_lottery_{m}_code_{bench}.json"
            if not p.exists():
                continue
            code = json.load(open(p))
            vs = [v for v in W4 if v in code["variants"] and v in math["variants"]]
            a, b = [est(math, v) for v in vs], [est(code, v) for v in vs]
            rho, pv = perm(a, b)
            ah, bh = [est(math, v, "heldout_locked") for v in vs], [est(code, v, "heldout_locked") for v in vs]
            res[bench] = {"n_versions": len(vs), "rho_primary": rho, "perm_p": pv,
                          "supported": bool(rho >= C2_RHO and pv < C2_P),
                          "rho_heldout": _spearman(ah, bh),
                          "math_sd": float(np.std(a, ddof=1)), "code_sd": float(np.std(b, ddof=1)),
                          "math_primary": dict(zip(vs, a)), "code_primary": dict(zip(vs, b))}
            print(m, bench, "rho %.2f p %.4f -> %s" % (rho, pv, res[bench]["supported"]))
        out[m] = res
    write_json(A / "code_vs_math.json", out)


if __name__ == "__main__":
    main(sys.argv[1:])
