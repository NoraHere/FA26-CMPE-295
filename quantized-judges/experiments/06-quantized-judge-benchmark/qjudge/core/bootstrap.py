"""Problem-level bootstrap helpers shared by every analysis.

Several items share a problem, so their judge errors are correlated: every CI
here resamples PROBLEM ids (all items of a problem move together), 1000 replicates.
"""
from __future__ import annotations

import numpy as np

NB = 1000


class Boot:
    """Problem-level bootstrap weights shared by every statistic on one item set."""

    def __init__(self, pids: list[str], seed: int = 0):
        u, self.inv = np.unique(pids, return_inverse=True)
        rng = np.random.default_rng(seed)
        cnt = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=NB)
        self.w = cnt[:, self.inv].astype(float)          # (NB, n_items)

    def ci(self, fn) -> list[float]:
        v = np.array([fn(w) for w in self.w])
        return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def rate(num, den, w=None):
    w = np.ones(len(num)) if w is None else w
    d = (w * den).sum()
    return float((w * num * den).sum() / d) if d else float("nan")


def auc(score, y, w=None):
    w = np.ones(len(score)) if w is None else w
    u, inv = np.unique(score, return_inverse=True)
    nw = np.bincount(inv, w * (~y), len(u))
    pw = np.bincount(inv, w * y, len(u))
    below = np.cumsum(nw) - nw
    d = pw.sum() * nw.sum()
    return float(((below + 0.5 * nw) * pw).sum() / d) if d else float("nan")


def est(fn, bt: Boot) -> dict:
    return {"est": fn(None), "ci": bt.ci(fn)}


def fmt(e, pct=True):
    k = 100 if pct else 1
    return f"{e['est']*k:.1f} [{e['ci'][0]*k:.1f},{e['ci'][1]*k:.1f}]" if pct else \
        f"{e['est']:.3f} [{e['ci'][0]:.3f},{e['ci'][1]:.3f}]"


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
