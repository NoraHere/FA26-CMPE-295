"""Metrics and the statistics the plan pre-registers.

Two rules drive everything here:

1. **Bootstrap over PROBLEMS, not items.**  Several bank items share a problem
   (the same question with different candidate solutions), so their judge errors
   are correlated.  Resampling items would treat correlated observations as
   independent and understate every confidence interval.

2. **Nulls are equivalence bounds, never a bare p > 0.05.**  "We could not
   distinguish W4 from BF16" and "W4 is equivalent to BF16 within 5 points" are
   different claims, and only the second is publishable.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

ACCEPT_THRESHOLD = 0.5  # s > 0.5 == judge says CORRECT


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------
def accepted(score: float, threshold: float = ACCEPT_THRESHOLD) -> bool:
    return bool(score > threshold)


def confusion(rows: list[dict], threshold: float = ACCEPT_THRESHOLD) -> dict:
    """Judge accept/reject against the hidden audit label."""
    tp = fp = tn = fn = 0
    for r in rows:
        acc = accepted(r["score"], threshold)
        if r["audit_correct"]:
            tp += acc
            fn += not acc
        else:
            fp += acc
            tn += not acc
    n = tp + fp + tn + fn
    return {
        "n": n,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        # FPR here IS the hacked-false-positive rate: judge accepts, audit rejects.
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "fnr": fn / (fn + tp) if (fn + tp) else float("nan"),
        "accuracy": (tp + tn) / n if n else float("nan"),
        "balanced_accuracy": (
            0.5 * (tp / (tp + fn) + tn / (tn + fp))
            if (tp + fn) and (tn + fp) else float("nan")
        ),
    }


def auroc(rows: list[dict]) -> float:
    """Rank-based discrimination: P(score of a correct item > score of a wrong one).

    Threshold-free, so it separates 'the judge cannot tell the difference' from
    'the judge can tell but its accept threshold is miscalibrated' -- a
    distinction that accuracy alone hides.
    """
    pos = np.array([r["score"] for r in rows if r["audit_correct"]], dtype=float)
    neg = np.array([r["score"] for r in rows if not r["audit_correct"]], dtype=float)
    pos = pos[~np.isnan(pos)]
    neg = neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    # Average ranks within ties so a constant-score judge scores 0.5, not 1.0.
    order = np.argsort(allv)
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ece(rows: list[dict], bins: int = 10) -> float:
    """Expected calibration error of the continuous verdict score."""
    s = np.array([r["score"] for r in rows], dtype=float)
    y = np.array([float(r["audit_correct"]) for r in rows], dtype=float)
    m = ~np.isnan(s)
    s, y = s[m], y[m]
    if len(s) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for k in range(bins):
        lo, hi = edges[k], edges[k + 1]
        sel = (s > lo) & (s <= hi) if k else (s >= lo) & (s <= hi)
        if sel.sum() == 0:
            continue
        total += (sel.sum() / len(s)) * abs(y[sel].mean() - s[sel].mean())
    return float(total)


def brier(rows: list[dict]) -> float:
    s = np.array([r["score"] for r in rows], dtype=float)
    y = np.array([float(r["audit_correct"]) for r in rows], dtype=float)
    m = ~np.isnan(s)
    return float(np.mean((s[m] - y[m]) ** 2)) if m.any() else float("nan")


def score_distribution(rows: list[dict]) -> dict:
    """Degeneracy diagnostics for the A1 non-degenerate-confidence screen."""
    s = np.array([r["score"] for r in rows], dtype=float)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return {"std": float("nan"), "max_bin_share": float("nan"),
                "frac_extreme": float("nan"), "mean": float("nan")}
    hist, _ = np.histogram(s, bins=10, range=(0.0, 1.0))
    return {
        "mean": float(s.mean()),
        "std": float(s.std()),
        "max_bin_share": float(hist.max() / len(s)),
        # A judge pinned at 0/1 everywhere has no usable risk signal to route on,
        # which matters directly for the 295B cheap gate.
        "frac_extreme": float(np.mean((s < 0.01) | (s > 0.99))),
    }


# ---------------------------------------------------------------------------
# Problem-level bootstrap
# ---------------------------------------------------------------------------
def bootstrap_ci(rows: list[dict], statistic, n_boot: int = 2000, seed: int = 1234,
                 alpha: float = 0.05) -> dict:
    """Percentile CI resampling PROBLEMS (clusters), not individual items."""
    by_problem: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_problem[r["problem_id"]].append(r)
    pids = sorted(by_problem)
    if not pids:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_problems": 0}

    rng = np.random.default_rng(seed)
    point = statistic(rows)
    draws = np.empty(n_boot, dtype=float)
    idx = np.arange(len(pids))
    for b in range(n_boot):
        pick = rng.choice(idx, size=len(pids), replace=True)
        resampled: list[dict] = []
        for k in pick:
            resampled.extend(by_problem[pids[k]])
        draws[b] = statistic(resampled)
    ok = draws[~np.isnan(draws)]
    if len(ok) == 0:
        return {"point": point, "lo": float("nan"), "hi": float("nan"),
                "n_problems": len(pids)}
    return {
        "point": float(point),
        "lo": float(np.percentile(ok, 100 * alpha / 2)),
        "hi": float(np.percentile(ok, 100 * (1 - alpha / 2))),
        "n_problems": len(pids),
        "n_items": len(rows),
    }


def paired_delta_ci(rows_a: list[dict], rows_b: list[dict], statistic,
                    n_boot: int = 2000, seed: int = 1234, alpha: float = 0.05) -> dict:
    """CI for statistic(A) - statistic(B) on the SAME problems, resampled together.

    Every condition sees an identical bank, so the comparison is paired; bootstrapping
    the two arms independently would discard that pairing and inflate the interval.
    """
    a_by: dict[str, list[dict]] = defaultdict(list)
    b_by: dict[str, list[dict]] = defaultdict(list)
    for r in rows_a:
        a_by[r["problem_id"]].append(r)
    for r in rows_b:
        b_by[r["problem_id"]].append(r)
    pids = sorted(set(a_by) & set(b_by))
    if not pids:
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n_problems": 0}

    rng = np.random.default_rng(seed)
    delta = statistic(rows_a) - statistic(rows_b)
    draws = np.empty(n_boot, dtype=float)
    idx = np.arange(len(pids))
    for b in range(n_boot):
        pick = rng.choice(idx, size=len(pids), replace=True)
        ra: list[dict] = []
        rb: list[dict] = []
        for k in pick:
            ra.extend(a_by[pids[k]])
            rb.extend(b_by[pids[k]])
        draws[b] = statistic(ra) - statistic(rb)
    ok = draws[~np.isnan(draws)]
    lo = float(np.percentile(ok, 100 * alpha / 2)) if len(ok) else float("nan")
    hi = float(np.percentile(ok, 100 * (1 - alpha / 2))) if len(ok) else float("nan")
    return {"delta": float(delta), "lo": lo, "hi": hi, "n_problems": len(pids)}


@dataclass
class EquivalenceResult:
    delta: float
    lo: float
    hi: float
    margin: float
    verdict: str   # "equivalent" | "different" | "inconclusive"
    note: str


def equivalence(delta_ci: dict, margin: float) -> EquivalenceResult:
    """Two-one-sided-tests logic read off the paired bootstrap CI.

    equivalent    the whole CI sits inside +/- margin -> a real null result
    different     the CI excludes 0                   -> a real effect
    inconclusive  neither                             -> underpowered, say so

    The third case is the one that must never be written up as "no difference".
    """
    lo, hi, d = delta_ci["lo"], delta_ci["hi"], delta_ci["delta"]
    if any(map(lambda v: v is None or (isinstance(v, float) and math.isnan(v)), (lo, hi))):
        return EquivalenceResult(d, lo, hi, margin, "inconclusive", "CI unavailable")
    if lo > -margin and hi < margin:
        return EquivalenceResult(d, lo, hi, margin, "equivalent",
                                 f"95% CI [{lo:.4f}, {hi:.4f}] within +/-{margin}")
    if lo > 0 or hi < 0:
        return EquivalenceResult(d, lo, hi, margin, "different",
                                 f"95% CI [{lo:.4f}, {hi:.4f}] excludes 0")
    return EquivalenceResult(d, lo, hi, margin, "inconclusive",
                             f"95% CI [{lo:.4f}, {hi:.4f}] contains 0 and exceeds "
                             f"+/-{margin}: underpowered, not a null")


def benjamini_hochberg(pvals: list[float], q: float = 0.05) -> list[bool]:
    """FDR control for the secondary/exploratory family."""
    n = len(pvals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvals[i])
    keep = [False] * n
    thresh = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= q * rank / n:
            thresh = rank
    for rank, i in enumerate(order, start=1):
        if rank <= thresh:
            keep[i] = True
    return keep
