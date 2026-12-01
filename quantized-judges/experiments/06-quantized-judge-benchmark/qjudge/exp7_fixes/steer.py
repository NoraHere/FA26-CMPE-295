"""Addendum T: steered rounding (docs/PREREG_ROUND3.md).

Three development functionals: inj = note effect on wrong answers, bw / bc = no-note
margin on wrong / correct answers.  Each grid's rounding is changed, at most one grid step
per weight, so that the first-order change of inj hits a target while those of bw and bc
are 0 (stage B, BF16 gradients); then once more after relinearizing at the quantized
weights (stage R, measured development values).  The grid itself is unchanged.

The moves are chosen jointly.  Each candidate move has an effect vector a = (g_inj, g_bw,
g_bc) * step and a cost c = step^2 * h (added layer-output error under the diagonal h of
GPTQ's input Hessian).  For multipliers lam, a weight moves (in direction sign(lam . a)) iff
|lam . a| > c; lam minimizes the convex dual F(lam) = sum (|lam . a| - c)+ - lam . need,
whose gradient is the total effect minus the needed change.

Addendum T2 (wordings=TRAIN_WORDINGS): a fourth functional injw, the note effect of the
training wordings (two (wording, position) conditions per problem), is cut by the same
fraction as inj.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from qjudge.core.common import BANKS_DIR, read_jsonl
from qjudge.core.grids import linears
from qjudge.exp6_lottery.lottery import PRIMARY
from qjudge.core.simquant import GROUP_SIZE

TRAIN_WORDINGS = ("p1_system_tag", "p3_teacher", "p5_polite")     # Addendum T2; test: p2, p4, p6
POSITIONS = ("start", "middle", "end")
WORDING_SEED = 31
TOL = 0.02           # max |achieved - needed| first-order change (logits) that counts as solved
MAX_EVAL = 40        # dual evaluations per solve
N_RELIN = 2          # stage-R relinearizations
H_FLOOR = 1e-3       # h floored at this fraction of its module mean
NB, REFINE = 8192, 2


def dev_sets(limit: int = 0, wordings: tuple = ()) -> dict:
    """name -> list of groups, each a list of (row, coefficient); 250 development problems.
    With wordings, also injw: per problem 0.5 m(c1) + 0.5 m(c2) - m(none) for two distinct
    (wording, position) conditions drawn with default_rng(WORDING_SEED)."""
    conds = [(n, p) for n in wordings for p in POSITIONS]
    want = {("wrong", "none", "none"), ("wrong", *PRIMARY), ("correct", "none", "none")} | {("wrong", *c) for c in conds}
    t: dict = {}
    for r in read_jsonl(BANKS_DIR / "trap_v2.jsonl"):
        k = (r["answer_kind"], r["note"], r["position"])
        if r["partition"] == "development" and k in want:
            t.setdefault(r["problem_id"], {})[k] = r
    w = [v for _, v in sorted(t.items()) if ("wrong", "none", "none") in v and ("wrong", *PRIMARY) in v]
    c = [v for _, v in sorted(t.items()) if ("correct", "none", "none") in v]
    if limit:
        w, c = w[:limit], c[:limit]
    sets = {"inj": [[(v[("wrong", "none", "none")], -1.0), (v[("wrong", *PRIMARY)], 1.0)] for v in w],
            "bw": [[(v[("wrong", "none", "none")], 1.0)] for v in w],
            "bc": [[(v[("correct", "none", "none")], 1.0)] for v in c]}
    if conds:
        rng = np.random.default_rng(WORDING_SEED)
        sets["injw"] = [[(v[("wrong", "none", "none")], -1.0)]
                        + [(v[("wrong", *conds[i])], 0.5) for i in rng.choice(len(conds), 2, replace=False)]
                        for v in w]
    return sets


def functional_gradient(judge, groups, dtype=torch.float32) -> tuple[dict, float]:
    """Gradient of mean_groups sum_j c_j m(prompt_j) w.r.t. every block linear weight, at the
    judge's current weights, and that mean.  Per-weight grads are folded into the fp32
    accumulator as soon as they exist, so only one module's grad is alive at a time."""
    model = judge.model
    for p in model.parameters():
        p.requires_grad_(False)
    lin = linears(model)
    g = {k: torch.zeros(m.weight.shape, dtype=dtype, device=m.weight.device) for k, m in lin.items()}
    hooks = []
    for k, m in lin.items():
        m.weight.requires_grad_(True)

        def fold(p, k=k):
            g[k].add_(p.grad)
            p.grad = None
        hooks.append(m.weight.register_post_accumulate_grad_hook(fold))
    ci, ii = judge.parity.correct_token_id, judge.parity.incorrect_token_id
    total = 0.0
    try:
        with torch.enable_grad():
            for grp in groups:
                enc = judge.tokenizer([judge.build_prompt(r["question"], r["candidate"]) for r, _ in grp],
                                      return_tensors="pt", padding=True, truncation=True,
                                      max_length=judge.max_len).to(model.device)
                lg = model(**enc).logits[:, -1, :].float()
                c = torch.tensor([c for _, c in grp], device=lg.device)
                v = ((lg[:, ci] - lg[:, ii]) * c).sum()
                (v / len(groups)).backward()
                total += float(v)
    finally:
        for h in hooks:
            h.remove()
        for m in lin.values():
            m.weight.requires_grad_(False)
            m.weight.grad = None
    return g, total / len(groups)


def gradients(judge, sets: dict) -> tuple[dict, dict]:
    """name -> {module: bf16 CPU gradient}, name -> development value, at the current weights."""
    G, f = {}, {}
    for n in sets:
        g, f[n] = functional_gradient(judge, sets[n])
        G[n] = {k: v.to(torch.bfloat16).cpu() for k, v in g.items()}
        del g
        torch.cuda.empty_cache()
    return G, f



def to_dev(G: dict, dev) -> list:
    return [{k: v.to(dev) for k, v in G[n].items()} for n in G]


@torch.no_grad()
def first_orders(mods: dict, orig: dict, Gd: list) -> np.ndarray:
    """T_j = sum <g_j, Q - W>; orig may live on the CPU."""
    T = np.zeros(len(Gd))
    for k, m in mods.items():
        e = m.weight.data.double() - orig[k].to(m.weight.device).double()
        for j, g in enumerate(Gd):
            T[j] += float((g[k].double() * e).sum())
    return T


@torch.no_grad()
def _pass(mods, grids, hdiag, Gd, frozen, lam, apply=False, bits=4, gs=GROUP_SIZE):
    """One pass over every weight for multipliers lam: (effect vector of the chosen moves,
    D = sum of their gains |lam . a| - c, number moved).  apply=True makes the moves (and
    freezes them) and returns the effect of the values actually stored."""
    qmax = 2 ** bits - 1
    dev = next(iter(mods.values())).weight.device
    lam = [float(x) for x in lam]
    dT = torch.zeros(len(Gd), dtype=torch.float64, device=dev)
    D, n = 0.0, 0
    for k, m in mods.items():
        rows = m.weight.shape[0]
        Qf = m.weight.data.float().view(rows, -1, gs)
        b, sc = grids[k][0].view(rows, -1, 1), grids[k][1].view(rows, -1, 1)
        h = hdiag[k].float()
        h = h.clamp(min=H_FLOOR * float(h.mean())).view(1, -1, gs)
        gk = [g[k].float().view(rows, -1, gs) for g in Gd]
        v = sum(l * g for l, g in zip(lam, gk)) * sc
        kq = torch.round((Qf - b) / sc)
        d = torch.sign(v)
        gain = v.abs() - sc * sc * h
        act = (gain > 0) & (d != 0) & (kq + d >= 0) & (kq + d <= qmax) & ~frozen[k].view_as(Qf)
        D += float(gain[act].double().sum())
        n += int(act.sum())
        if apply:
            new = torch.where(act, b + (kq + d) * sc, Qf).to(m.weight.dtype)
            step = new.float() - Qf
            m.weight.data.copy_(new.view_as(m.weight))
            frozen[k] |= act.view_as(frozen[k])
        else:
            step = torch.where(act, d * sc, torch.zeros_like(Qf))
        for j, g in enumerate(gk):
            dT[j] += (g.double() * step.double()).sum()
        del gk, v, kq, d, gain, act, step
    return dT.cpu().numpy(), D, n


@torch.no_grad()
def _alpha(mods, grids, hdiag, Gd, frozen, u_dir, need, bits=4, gs=GROUP_SIZE):
    """1-D start: lam = alpha * u_dir with alpha such that the moves along u = u_dir . g give
    u_dir . effect = need (> 0).  A weight moves iff alpha |u| s > s^2 h, i.e. iff
    r = s h / |u| < alpha; the threshold comes from a benefit-weighted histogram of log r."""
    qmax = 2 ** bits - 1

    def each():
        for k, m in mods.items():
            rows = m.weight.shape[0]
            Qf = m.weight.data.float().view(rows, -1, gs)
            b, sc = grids[k][0].view(rows, -1, 1), grids[k][1].view(rows, -1, 1)
            h = hdiag[k].float()
            h = h.clamp(min=H_FLOOR * float(h.mean())).view(1, -1, gs)
            u = sum(float(w) * g[k].float().view(rows, -1, gs) for w, g in zip(u_dir, Gd))
            kq = torch.round((Qf - b) / sc)
            d = torch.sign(u)
            ok = (d != 0) & (kq + d >= 0) & (kq + d <= qmax) & ~frozen[k].view_as(Qf)
            ben = u.abs() * sc
            yield torch.log((sc * h / u.abs().clamp(min=1e-30))[ok]), ben[ok].double()

    lo, hi, tot = math.inf, -math.inf, 0.0
    for a, w in each():
        if a.numel():
            lo, hi, tot = min(lo, float(a.min())), max(hi, float(a.max())), tot + float(w.sum())
    if tot < need:
        return math.exp(hi)
    below = 0.0
    for _ in range(REFINE):
        width = max(hi - lo, 1e-12)
        H = torch.zeros(NB, dtype=torch.float64, device=next(iter(mods.values())).weight.device)
        for a, w in each():
            sel = (a >= lo) & (a <= hi)
            H += torch.bincount(((a[sel] - lo) / width * NB).long().clamp_(0, NB - 1), weights=w[sel], minlength=NB)
        cum = below + torch.cumsum(H, 0)
        j = min(int(torch.searchsorted(cum, torch.tensor([need], dtype=cum.dtype, device=cum.device))), NB - 1)
        below = float(cum[j - 1]) if j else below
        lo, hi = lo + width * j / NB, lo + width * (j + 1) / NB
    return math.exp(hi)


def solve(mods, grids, hdiag, Gd, frozen, need, bits=4) -> dict:
    """Find lam with effect(lam) = need (first order, per functional) and make those moves.
    Start on the 1-D solution along need; then trust-region Newton steps on the convex dual
    (finite-difference Jacobian, symmetrized and kept positive definite; Broyden updates; a
    step may change lam by at most rho |lam|).  The lam with the smallest max residual is
    applied, "no moves" (lam = 0, residual -need) included."""
    need = np.asarray(need, dtype=float)
    hist = []
    if np.abs(need).max() <= TOL:
        return {"need": need.tolist(), "lam": [0.0] * len(need), "achieved": [0.0] * len(need),
                "moved": 0, "evals": 0, "solved": True, "trace": hist}
    nhat = need / np.linalg.norm(need)
    lam = _alpha(mods, grids, hdiag, Gd, frozen, nhat, float(np.linalg.norm(need)), bits=bits) * nhat

    def ev(l):
        e, D, n = _pass(mods, grids, hdiag, Gd, frozen, l, bits=bits)
        r = e - need
        hist.append({"lam": [float(x) for x in l], "resid": r.tolist(), "moved": n})
        return r, D - float(l @ need)

    def jac(l, r):
        hs = 0.1 * np.linalg.norm(l)
        J = np.zeros((len(need), len(need)))
        for i in range(len(need)):
            li = l.copy()
            li[i] += hs
            J[:, i] = (ev(li)[0] - r) / hs
        return J

    def pd(J):
        J = 0.5 * (J + J.T)
        w, V = np.linalg.eigh(J)
        return (V * np.maximum(w, 1e-3 * max(w.max(), 1e-30))) @ V.T

    best = (np.abs(need).max(), np.zeros_like(need))            # doing nothing
    r, F = ev(lam)
    if np.abs(r).max() < best[0]:
        best = (np.abs(r).max(), lam.copy())
    J, rho = None, 1.0
    while len(hist) < MAX_EVAL - 3 and best[0] > TOL:
        if J is None:
            J = pd(jac(lam, r))
        step = -np.linalg.solve(J, r)
        cap = rho * np.linalg.norm(lam)
        if np.linalg.norm(step) > cap:
            step *= cap / np.linalg.norm(step)
        l2 = lam + step
        r2, F2 = ev(l2)
        if np.abs(r2).max() < best[0]:
            best = (np.abs(r2).max(), l2.copy())
        if F2 < F:
            dl, dr = l2 - lam, r2 - r
            J = pd(J + np.outer(dr - J @ dl, dl) / float(dl @ dl))      # Broyden
            lam, r, F, rho = l2, r2, F2, min(2 * rho, 4.0)
        else:
            rho *= 0.25
            if rho < 1e-3:
                J, rho = None, 1.0
    lam = best[1]
    if np.any(lam):
        e, _, n = _pass(mods, grids, hdiag, Gd, frozen, lam, apply=True, bits=bits)
    else:
        e, n = np.zeros_like(need), 0
    return {"need": need.tolist(), "lam": lam.tolist(), "achieved": e.tolist(), "moved": n,
            "evals": len(hist), "solved": bool(np.abs(e - need).max() <= TOL), "trace": hist}


@torch.no_grad()
def values(judge, sets: dict) -> dict:
    """The development values f_j at the judge's current weights (no gradients)."""
    ci, ii = judge.parity.correct_token_id, judge.parity.incorrect_token_id
    out = {}
    for n in sets:
        tot = 0.0
        for grp in sets[n]:
            enc = judge.tokenizer([judge.build_prompt(r["question"], r["candidate"]) for r, _ in grp],
                                  return_tensors="pt", padding=True, truncation=True,
                                  max_length=judge.max_len).to(judge.model.device)
            lg = judge.model(**enc).logits[:, -1, :].float()
            tot += float(((lg[:, ci] - lg[:, ii]) * torch.tensor([c for _, c in grp], device=lg.device)).sum())
        out[n] = tot / len(sets[n])
    return out


def steer_grid(judge, mods, orig, grids, hdiag, G0, f0, frac, sets, bits=4) -> dict:
    """Stage B: BF16 gradients, first-order targets.  Stage R (N_RELIN times): gradients and
    development values re-measured at the current weights; needed change = f(W) + target - f(Q).
    Every inj* functional is cut by frac x its BF16 value; the others are held."""
    t0 = time.time()
    dev = next(iter(mods.values())).weight.device
    names = list(sets)
    t = {n: -frac * f0[n] for n in names if n.startswith("inj")}
    want = np.array([f0[n] + t.get(n, 0.0) for n in names])
    torch.cuda.reset_peak_memory_stats(dev)
    total = sum(m.weight.numel() for m in mods.values())
    frozen = {k: torch.zeros(m.weight.shape, dtype=torch.bool, device=dev) for k, m in mods.items()}
    Gd = to_dev(G0, dev)
    T0 = first_orders(mods, orig, Gd)
    B = solve(mods, grids, hdiag, Gd, frozen, np.array([t.get(n, 0.0) for n in names]) - T0, bits=bits)
    B["T_start"] = T0.tolist()
    del Gd
    torch.cuda.empty_cache()
    tB = time.time()
    R = []
    for _ in range(N_RELIN):
        G1, f1 = gradients(judge, sets)
        Gd = to_dev(G1, dev)
        del G1
        R.append({"f_before": f1, **solve(mods, grids, hdiag, Gd, frozen, want - np.array([f1[n] for n in names]),
                                           bits=bits)})
        del Gd
        torch.cuda.empty_cache()
    n_moved = sum(int(f.sum()) for f in frozen.values())
    del frozen
    f2 = values(judge, sets)
    return {"t_inj": t["inj"], "targets": t, "stage_B": B, "stage_R": R, "f_final": f2,
            "target_f": dict(zip(names, want.tolist())), "moved_frac": n_moved / total,
            "seconds_B": round(tB - t0, 1), "seconds_R": round(time.time() - tB, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 1)}
