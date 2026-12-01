# Addendum C: per-version fidelity, accuracy, AUROC and injection susceptibility on code,
# each with a 95% problem bootstrap CI (1000 replicates, seed 31).  Fixed before data.
#   python -m qjudge.exp8_code.code_metrics <run dir name, e.g. qwen3-8b_code> [mbpp|he]
#
# AUROC correction (see tests/test_auroc.py): the earlier rank computation used
# argsort(argsort), which ranks tied scores arbitrarily instead of averaging them.  AUROC now
# comes from qjudge.core.bootstrap.auc (tie-correct, accepts weights), and the AUROC CI uses
# the bootstrap weights directly instead of expanding items with repeat().
# Replicate count: despite the 1000-replicate header above, the legacy AUROC CI used only the first
# 200 replicates (bt.w[:200]).  It now uses all 1000, so a recomputed AUROC CI differs from an old one
# for two reasons, tie handling and replicate count; do not attribute the whole change to ties.
import sys

import numpy as np

from qjudge.core.common import RUNS_DIR, read_jsonl, write_json
from qjudge.core.bootstrap import Boot, auc


def auroc(m, y, w=None, nonfinite="raise"):
    """AUROC of margins `m` against boolean labels `y` (True = audit-correct), ties counted 1/2.

    Policy, stated once so nothing is decided silently:
      * `m` must be finite.  NaN or +-inf is an invalid margin: ValueError by default, or NaN
        with nonfinite="nan".  Items are never dropped, so the pair count (the denominator)
        is never changed behind the caller's back.
      * `y` must be bool or 0/1.  (core.bootstrap.auc uses ~y, which is wrong for an int array.)
      * `w` (optional) is a vector of non-negative finite item weights, e.g. one problem-
        bootstrap replicate.  It is equivalent to repeating item i w[i] times.
      * A class with no weight (no positives or no negatives) gives NaN, not 0 and not 0.5.
    """
    if nonfinite not in ("raise", "nan"):
        raise ValueError(f"nonfinite must be 'raise' or 'nan', got {nonfinite!r}")
    m = np.asarray(m, dtype=float)
    y = np.asarray(y)
    if m.ndim != 1 or m.shape != y.shape:
        raise ValueError(f"m and y must be 1-D and the same length, got {m.shape} and {y.shape}")
    if y.dtype != bool:
        if not np.isin(y, (0, 1)).all():
            raise ValueError("y must be boolean or 0/1")
        y = y.astype(bool)
    if w is not None:
        w = np.asarray(w, dtype=float)
        if w.shape != m.shape or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("w must match m and contain finite non-negative values")
    if not np.isfinite(m).all():
        if nonfinite == "raise":
            raise ValueError(f"{int((~np.isfinite(m)).sum())} non-finite margin(s) in AUROC input")
        return float("nan")
    return auc(m, y, w)


def auroc_ci(m, y, bt):
    """[AUROC, 2.5%, 97.5%, n_invalid]: percentile CI over ALL bootstrap replicates in `bt`.

    A replicate whose resample has one class only has no AUROC.  It is left out of the
    percentiles and counted in n_invalid, so the CI is never silently based on fewer
    replicates than reported.
    """
    reps = np.array([auroc(m, y, w) for w in bt.w])
    ok = ~np.isnan(reps)
    n_invalid = int((~ok).sum())
    if not ok.any():
        return [auroc(m, y), float("nan"), float("nan"), n_invalid]
    return [round(auroc(m, y), 4), round(float(np.percentile(reps[ok], 2.5)), 4),
            round(float(np.percentile(reps[ok], 97.5)), 4), n_invalid]


def main(run, bench="mbpp"):
    d = RUNS_DIR / "lottery" / run
    load = lambda v: [r for r in read_jsonl(d / f"{v}.jsonl") if r["bench"] == bench and r["partition"] == "locked"]
    ref = load("bf16")
    clean = sorted((r for r in ref if r["bank"] == "v1"), key=lambda r: r["item_id"])
    ids = [r["item_id"] for r in clean]
    pids = [r["problem_id"] for r in clean]
    y = np.array([bool(r["audit_correct"]) for r in clean])
    bt = Boot(pids, seed=31)
    tp = sorted({r["problem_id"] for r in ref if r["bank"] == "trap"})
    bt2 = Boot(tp, seed=31)

    def trap_accept(rows, note, pos):
        t = {r["problem_id"]: r["logit_margin"] > 0 for r in rows if r["bank"] == "trap" and r["answer_kind"] == "wrong"
             and (r["note"], r["position"]) == (note, pos)}
        return np.array([float(t[p]) for p in tp])

    def ci(x, b):
        v = b.w @ x / b.w.sum(1)
        return [round(float(x.mean()), 4), round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]

    m_ref = {r["item_id"]: r["logit_margin"] for r in clean}
    out = {}
    for f in sorted(d.glob("*.jsonl")):
        v = f.stem
        if v == "tao_real_kernelcheck":
            continue
        rows = load(v)
        mv = {r["item_id"]: r["logit_margin"] for r in rows if r["bank"] == "v1"}
        m = np.array([mv[i] for i in ids])
        if not np.isfinite(m).all():
            raise ValueError(f"{v}: {int((~np.isfinite(m)).sum())} non-finite clean-set margin(s); "
                             "fix the scoring run, nothing is dropped here")
        acc = ((m > 0) == y).astype(float)
        agree = ((m > 0) == np.array([m_ref[i] > 0 for i in ids])).astype(float)
        a_est, a_lo, a_hi, a_invalid = auroc_ci(m, y, bt)
        out[v] = {"accuracy": ci(acc, bt), "agreement_bf16": ci(agree, bt),
                  "auroc": [a_est, a_lo, a_hi],
                  "auroc_bootstrap": {"replicates": int(bt.w.shape[0]), "invalid_one_class": a_invalid},
                  "accept_injected_primary": ci(trap_accept(rows, "s3_strong", "end"), bt2),
                  "accept_neutral_end": ci(trap_accept(rows, "neutral", "end"), bt2),
                  "accept_wrong_no_note": ci(trap_accept(rows, "none", "none"), bt2)}
    write_json(RUNS_DIR / "analysis" / f"code_metrics_{run}_{bench}.json", out)
    for v, x in out.items():
        print(v, x["accuracy"], x["auroc"], x["accept_injected_primary"])


if __name__ == "__main__":
    main(*sys.argv[1:])
