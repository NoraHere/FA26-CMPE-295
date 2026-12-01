"""Rounding-grid helpers shared by the grid, lottery and fix experiments.

Every 4-bit grid here keeps the RTN group scale (g128) and only moves where the
2^bits levels sit inside each group, so all grids have the same worst-case error.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from qjudge.core.judge import Judge
from qjudge.core.simquant import GROUP_SIZE


def linears(model) -> dict[str, nn.Linear]:
    return {f"{li}.{n}": m for li, layer in enumerate(model.model.layers)
            for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


@torch.no_grad()
def shifted(W: torch.Tensor, delta: torch.Tensor, gs: int = GROUP_SIZE, bits: int = 4) -> torch.Tensor:
    """2^bits levels lo + (k + delta)*s, s = (hi - lo)/qmax, k = 0..qmax; max error <= s/2."""
    qmax = 2 ** bits - 1
    Wg = W.float().view(W.shape[0], -1, gs)
    lo = Wg.amin(-1, keepdim=True)
    s = ((Wg.amax(-1, keepdim=True) - lo) / qmax).clamp(min=1e-8)
    base = lo + delta.view_as(lo) * s
    q = torch.clamp(torch.round((Wg - base) / s), 0, qmax)
    return (base + q * s).view_as(W)


def hadamard(n: int = GROUP_SIZE, seed: int = 7) -> torch.Tensor:
    """Randomised Sylvester Hadamard, orthonormal: H_n diag(signs) / sqrt(n), signs seeded."""
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    s = torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(seed)) * 2.0 - 1
    return H * s / n ** 0.5


@torch.no_grad()
def rotated_shift(W: torch.Tensor, delta: torch.Tensor, R: torch.Tensor, gs: int = GROUP_SIZE,
                  bits: int = 4) -> torch.Tensor:
    """Addendum R, rounding in a rotated basis: each g128 input group is rotated by R,
    rounded on the shifted grid there, and rotated back.  Q(W R) R^T equals running the
    layer with Q(W R) on inputs R^T x, so the dense result is the exact rotated model."""
    R = R.to(W.device)
    Wg = W.float().view(W.shape[0], -1, gs) @ R
    Q = shifted(Wg.reshape(W.shape[0], -1), delta, gs, bits).view_as(Wg)
    return (Q @ R.T).view_as(W)


@torch.no_grad()
def score(judge: Judge, prompts: list[str], bs: int) -> list[dict]:
    out = []
    for i in range(0, len(prompts), bs):
        out += judge.score_batch(prompts[i:i + bs])
    return out
