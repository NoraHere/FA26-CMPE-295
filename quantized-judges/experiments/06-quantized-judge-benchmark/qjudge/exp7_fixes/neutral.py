"""Addendum N: margin-neutral rounding (docs/PREREG_ROUND3.md).

The first-order change of the development note effect from quantizing is
T = sum_l <g_l, Q_l - W_l>.  Each weight may move one grid step, the way that
reduces |T|; moves are taken cheapest-first by added squared weight error per
unit of |T| removed, until T is about 0.  The grid itself is unchanged.
"""
from __future__ import annotations

import torch

from qjudge.core.simquant import GROUP_SIZE


def shifted_grid(W: torch.Tensor, delta: torch.Tensor, gs: int = GROUP_SIZE, bits: int = 4):
    """(base, scale), rows x groups, of gridlottery.shifted(W, delta)."""
    Wg = W.float().view(W.shape[0], -1, gs)
    lo = Wg.amin(-1)
    s = ((Wg.amax(-1) - lo) / (2 ** bits - 1)).clamp(min=1e-8)
    return lo + delta.view_as(lo) * s, s


def _moves(W, Q, base, s, g, sign, qmax, gs):
    """Per weight: cost/benefit ratio of its one candidate move (inf if not allowed),
    the benefit, and what is needed to apply it."""
    rows = W.shape[0]
    Wf, Qf = W.float().view(rows, -1, gs), Q.float().view(rows, -1, gs)
    b, sc = base.view(rows, -1, 1), s.view(rows, -1, 1)
    gg = g.float().view(rows, -1, gs)
    k = torch.round((Qf - b) / sc)
    d = -sign * torch.sign(gg)
    ok = (d != 0) & (k + d >= 0) & (k + d <= qmax)
    e = Qf - Wf
    ben = gg.abs() * sc
    r = torch.where(ok, ((e + d * sc) ** 2 - e ** 2) / ben.clamp(min=1e-30), torch.full_like(e, float("inf")))
    return r, ben, k, d, b, sc, Qf


def first_order(mods: dict, orig: dict, g: dict) -> float:
    return sum(float((g[k].float() * (m.weight.data.float() - orig[k].float())).sum()) for k, m in mods.items())


@torch.no_grad()
def neutralize(mods: dict, orig: dict, grids: dict, g: dict, bits: int = 4, gs: int = GROUP_SIZE,
               K: int = 1 << 17) -> dict:
    """mods: key -> nn.Linear holding the quantized weights (changed in place);
    orig: BF16 weights; grids: key -> (base, scale); g: note-effect gradient."""
    qmax = 2 ** bits - 1
    torch.cuda.empty_cache()
    T0 = first_order(mods, orig, g)
    sign = 1.0 if T0 > 0 else -1.0
    while True:
        # Exact global threshold from each module's K cheapest moves: valid while it stays
        # at or below every truncated module's K-th ratio; otherwise K is doubled.
        # Candidates are sorted on the CPU (GPTQ grids can need many more moves).
        cand_r, cand_b, kth = [], [], float("inf")
        for k, m in mods.items():
            r, ben, *_ = _moves(orig[k], m.weight.data, *grids[k], g[k], sign, qmax, gs)
            r, ben = r.flatten(), ben.flatten()
            if r.numel() > K:
                v, i = torch.topk(r, K, largest=False)
                kth = min(kth, float(v[-1]))
                cand_r.append(v.cpu()); cand_b.append(ben[i].cpu())
            else:
                cand_r.append(r.cpu()); cand_b.append(ben.cpu())
            del r, ben
        R, B = torch.cat(cand_r), torch.cat(cand_b)
        R, order = torch.sort(R)
        cum = torch.cumsum(B[order].double(), 0)
        n = int(torch.searchsorted(cum, torch.tensor([abs(T0)], dtype=cum.dtype, device=cum.device)))
        reached = n < cum.numel() and bool(torch.isfinite(R[n]))
        tau = float(R[min(n, cum.numel() - 1)]) if reached else float("inf")
        if tau <= kth:
            break
        K *= 2
    moved = total = 0
    for k, m in mods.items():
        r, ben, kk, d, b, sc, Qf = _moves(orig[k], m.weight.data, *grids[k], g[k], sign, qmax, gs)
        flip = (r <= tau) & torch.isfinite(r)
        moved += int(flip.sum())
        total += r.numel()
        m.weight.data.copy_(torch.where(flip, b + (kk + d) * sc, Qf).view_as(m.weight).to(m.weight.dtype))
    return {"T_before": T0, "T_after": first_order(mods, orig, g), "tau": tau, "reached": bool(reached),
            "moved": moved, "moved_frac": moved / total, "K": K}
