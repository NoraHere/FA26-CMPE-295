"""Verdict-budgeted 4-bit judges (H5, FM, EVB) for IFEval: own implementation of the methods in Pavan's
q-judge `qjudge_int4/` (commit f71c582, docs/EVB_METHOD.md, docs/PREREG_INT4.md Addenda H5, P, CF, EVB).
Nothing from q-judge is imported or run; each piece below is re-written from its description and code.

H5   Hadamard-128 rotation (seed 7) in the rotated-parameter form: every block of 128 input columns of a
     decoder Linear is rotated, W' = W R; GPTQ-grid rounds W' with Hessian R^T H R on a team shifted grid;
     the stored parameter is Q(W R) and every forward uses the dense weight Q(W R) R^T (fp32, cast once).
     Then mn2: margin-neutral rounding with baseline constraints (F = 0). At most one grid step per weight,
     chosen so that, to first order, three development functionals keep their BF16 values: the note effect
     on rule-breaking responses (inj), and the no-note margins on rule-breaking (bw) and rule-following
     (bc) responses. Stage B uses BF16 gradients; stage R relinearizes twice at the quantized weights.
GPTQ-grid  q-judge simquant.gptq with delta: no act-order, blocks of 128; each group's grid is the shifted
     grid of the *error-updated* group when it starts: s = (max - min) / (2^b - 1), base = min + delta s.
     (Our older quant_methods.gptq_pass fixes the grid from the BF16 weights instead; it is a different
     method and is not used here.)
FM   per-linear widths b_k in {3, 4, 5, 6} minimising sum_k J_k 4^-(b_k - 4) subject to sum_k n_k b_k <=
     4 sum_k n_k (4.25 bits per weight with a 16-bit scale and base per group). J_k = mean over mined
     prompts and the two attribution grids of c^2, c = <dm/dW_k, E_k> at the BF16 weights, E_k = H5's plain
     4-bit rounding error of linear k. Then GPTQ-grid at those widths and mn2 with each linear's code range.
EVB  (b425) FM's widths, plus the input embedding stored as a per-row int8 lookup table, installed before
     GPTQ calibration; the readout is the verdict direction v = W_out[CORRECT] - W_out[INCORRECT] (exact:
     the margin only depends on v . h), so only memory accounting changes for the head.

Usage: imported by ifeval_fm.py. `python quant_fm.py` runs the synthetic self-test (GPU or CPU, no model).
"""

import math
import time

from quant_grids import GROUP, target_linears

BLOCK, ROT_SEED = 128, 7
FM_WIDTHS, AVG_CODE_BITS = (3, 4, 5, 6), 4.0
N_MINE, MINE_SEED, W_MINE = 2048, 2027, 0.01      # q-judge vfisher: eligible if p(1 - p) >= 0.01
ATTR_GRIDS = (16, 17)                              # development grids shift_16, shift_17 (not s00..s15)
TOL, MAX_EVAL, N_RELIN, H_FLOOR, NB, REFINE = 0.02, 40, 2, 1e-3, 8192, 2   # q-judge steer.py constants


# ---------------------------------------------------------------- rotation

def hadamard(n=BLOCK, seed=ROT_SEED):
    """Randomised Sylvester Hadamard, orthonormal: H_n diag(signs) / sqrt(n), signs from a seeded generator."""
    import torch
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    s = torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(seed)) * 2.0 - 1
    return H * s / n ** 0.5


def rotate(W, R):
    """W R per block of R.shape[0] input columns (fp32 on R's device)."""
    Wd = W.to(R.device).float()
    return (Wd.view(Wd.shape[0], -1, R.shape[0]) @ R).view(Wd.shape)


def unrotate(W, R):
    Wd = W.to(R.device).float()
    return (Wd.view(Wd.shape[0], -1, R.shape[0]) @ R.t()).view(Wd.shape)


def install_dense(mod, R):
    """The parameter is the rotated weight; every forward uses Q R^T per block, in fp32, cast once."""
    import torch
    import torch.nn.functional as F
    clear_dense(mod)
    b, Rd = R.shape[0], R.to(mod.weight.device, torch.float32)

    def fwd(x, m=mod):
        W = m.weight.float()
        W = (W.view(W.shape[0], -1, b) @ Rd.t()).view(W.shape).to(m.weight.dtype)
        return F.linear(x, W, m.bias)
    mod.forward = fwd
    mod._fm_dense = True


def clear_dense(mod):
    if getattr(mod, "_fm_dense", False):
        del mod.forward
        mod._fm_dense = False


def rotate_hessian(H, R):
    """R^T H_ij R for every pair of input blocks (i, j)."""
    import torch
    b = R.shape[0]
    nb = H.shape[0] // b
    return torch.einsum("ba,ibjd,dc->iajc", R, H.view(nb, b, nb, b), R).reshape(H.shape)


# ---------------------------------------------------------------- GPTQ-grid

def hessian_inverse(W, H, percdamp=0.01):
    from quant_methods import hessian_inverse as hi
    return hi(W, H, percdamp)


def gptq_grid(W, H, bits, delta, percdamp=0.01):
    """GPTQ on the team shifted grid of the error-updated groups. W (out, in) and H (in, in) in the same
    basis; delta (out, in / GROUP). Returns (Q, base, scale, loss); base and scale are (out, groups)."""
    import torch
    W = W.clone().float()
    out_f, in_f = W.shape
    qmax = 2 ** bits - 1
    Hinv = hessian_inverse(W, H, percdamp)          # zeroes dead input columns of W
    Q = torch.zeros_like(W)
    G = in_f // GROUP
    base_all = torch.zeros(out_f, G, device=W.device)
    scale_all = torch.zeros_like(base_all)
    loss = torch.zeros(out_f, device=W.device)
    for i1 in range(0, in_f, GROUP):
        i2 = i1 + GROUP
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        lo = W1.min(dim=1, keepdim=True).values
        scale = ((W1.max(dim=1, keepdim=True).values - lo) / qmax).clamp(min=1e-8)
        base = lo + delta[:, i1 // GROUP].unsqueeze(1).to(W1) * scale
        base_all[:, i1 // GROUP], scale_all[:, i1 // GROUP] = base.flatten(), scale.flatten()
        for i in range(GROUP):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = (base + torch.clamp(torch.round((w.unsqueeze(1) - base) / scale), 0, qmax) * scale).flatten()
            Q[:, i1 + i] = q
            loss += (w - q) ** 2 / d ** 2 / 2
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, base_all, scale_all, float(loss.sum())


def quantize_rotated(model, calib_inputs, bmap, deltas, R, log=print):
    """H5's form on every decoder Linear, in place: GPTQ-grid of W R at width bmap[key] on the shifted grid
    deltas[key], stored rotated with the dense forward installed. Calibration inputs propagate through the
    already-quantized blocks. Returns (grids, hdiag, losses): grids key -> (base, scale), hdiag key -> the
    diagonal of the rotated input Hessian (2 / N sum x x^T)."""
    import torch
    names = {id(m): n for n, m in target_linears(model)}
    for _, m in target_linears(model):
        clear_dense(m)
    Rd = R.to(model.device, torch.float32)
    xs = [x for x, _ in calib_inputs]
    kws = [kw for _, kw in calib_inputs]
    grids, hdiag, losses = {}, {}, {}
    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            subset = [(names[id(m)], m) for _, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
            H = {k: torch.zeros(m.in_features, m.in_features, device=m.weight.device) for k, m in subset}
            cnt = {k: 0 for k, _ in subset}

            def mk(k):
                def hook(_mod, inp, _out):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    H[k].addmm_(x.t(), x)
                    cnt[k] += x.shape[0]
                return hook
            hooks = [m.register_forward_hook(mk(k)) for k, m in subset]
            for x, kw in zip(xs, kws):
                layer(x, **kw)
            for h in hooks:
                h.remove()
            for k, m in subset:
                Hk = rotate_hessian(H.pop(k) * (2.0 / cnt[k]), Rd)
                hdiag[k] = Hk.diagonal().clone()
                Win = rotate(m.weight.data, Rd)
                try:
                    Q, b, s, loss = gptq_grid(Win, Hk, int(bmap[k]), deltas[k].view(m.out_features, -1))
                except RuntimeError as e:
                    raise RuntimeError(f"{k}: {e}") from e
                grids[k], losses[k] = (b, s), loss
                m.weight.data = Q.to(m.weight.dtype)
                install_dense(m, Rd)
                del Hk, Win, Q
            for i, (x, kw) in enumerate(zip(xs, kws)):
                o = layer(x, **kw)
                xs[i] = o[0] if isinstance(o, tuple) else o
            if li % 8 == 0:
                log(f"[gptq-grid] layer {li}/{len(model.model.layers)} done")
    torch.cuda.empty_cache()
    return grids, hdiag, losses


def restore(model, orig):
    """Plain layers with the BF16 weights (orig: key -> CPU tensor)."""
    import torch
    with torch.no_grad():
        for k, m in target_linears(model):
            clear_dense(m)
            m.weight.data = orig[k].to(m.weight.device, m.weight.dtype).clone()


def check_codes(model, grids, bmap):
    """Stored codes against each linear's grid and width; bits per weight incl. 32 bits per group."""
    import torch
    out_of_range, off, n, coded = 0, 0.0, 0, 0
    with torch.no_grad():
        for k, m in target_linears(model):
            r = m.weight.shape[0]
            c = (m.weight.data.float().view(r, -1, GROUP) - grids[k][0].view(r, -1, 1)) / grids[k][1].view(r, -1, 1)
            off = max(off, float((c - c.round()).abs().max()))
            out_of_range += int(((c.round() < 0) | (c.round() > 2 ** int(bmap[k]) - 1)).sum())
            n += m.weight.numel()
            coded += int(bmap[k]) * m.weight.numel()
    return {"out_of_range": out_of_range, "off_grid_max": off, "bits_per_weight": coded / n + 32 / GROUP}


# ---------------------------------------------------------------- allocation (FM)

def integer_allocation(J, n, widths=FM_WIDTHS, avg=AVG_CODE_BITS):
    """Widths minimising sum_k J_k 4^-(b_k - 4) with sum n_k b_k <= avg sum n_k: Lagrangian with bisection on
    the multiplier, then the bits left over go greedily to the largest energy reduction per bit."""
    import numpy as np
    J, n = np.asarray(J, float), np.asarray(n, float)
    W = np.array(widths, float)
    cost = J[:, None] * 4.0 ** (-(W[None, :] - 4))
    budget = avg * n.sum()

    def pick(mu):
        return W[np.argmin(cost + mu * n[:, None] * W[None, :], axis=1)]
    lo, hi = 0.0, 1.0
    while (pick(hi) * n).sum() > budget:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (pick(mid) * n).sum() > budget:
            lo = mid
        else:
            hi = mid
    b = pick(hi)
    while True:
        left = budget - (b * n).sum()
        best, gain = None, 0.0
        for k in range(len(b)):
            if b[k] < W[-1] and n[k] <= left + 1e-9:
                g = (J[k] * 4.0 ** (-(b[k] - 4)) - J[k] * 4.0 ** (-(b[k] + 1 - 4))) / n[k]
                if g > gain:
                    best, gain = k, g
        if best is None:
            break
        b[best] += 1
    assert (b * n).sum() <= budget + 1e-6 and set(np.unique(b)) <= set(W)
    return b.astype(int)


def describe_widths(b, J, n, keys):
    import numpy as np
    b, J, n = np.asarray(b), np.asarray(J, float), np.asarray(n, float)
    N = n.sum()
    types = sorted({k.split(".", 1)[1] for k in keys})
    L = 1 + max(int(k.split(".")[0]) for k in keys)
    return {"bits_per_weight": float((b * n).sum() / N + 0.25),
            "share_of_weights": {int(w): float(n[b == w].sum() / N) for w in sorted(set(b.tolist()))},
            "n_linears": {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))},
            "pred_energy_vs_uniform4": float((J * 4.0 ** (-(b - 4))).sum() / J.sum()),
            "mean_bits_by_type": {t: round(float(sum(n[i] * b[i] for i, k in enumerate(keys) if k.endswith(t))
                                                 / sum(n[i] for i, k in enumerate(keys) if k.endswith(t))), 2)
                                  for t in types},
            "mean_bits_by_layer": [round(float(sum(n[i] * b[i] for i, k in enumerate(keys) if int(k.split(".")[0]) == l)
                                               / sum(n[i] for i, k in enumerate(keys) if int(k.split(".")[0]) == l)), 2)
                                   for l in range(L)]}


# ---------------------------------------------------------------- attribution (sensitivity J_k)

def attribution(judge, E, chats):
    """(prompts, grids, linears): c = <dm/dW_k, E_k> at the current (BF16) weights, accumulated in the
    backward pass as sum_t (dm/dy_t)^T E_k x_t; m = logit(CORRECT) - logit(INCORRECT) at the last token."""
    import numpy as np
    import torch
    model = judge.model
    lin = target_linears(model)
    keys = [k for k, _ in lin]
    for p in model.parameters():
        p.requires_grad_(False)
    pos_id, neg_id = judge.labels["pointwise"]["token_ids"]
    emb = model.get_input_embeddings()
    ng = len(E[keys[0]])
    cur = torch.zeros(ng, len(keys), dtype=torch.float64, device=model.device)
    hooks = []
    for j, (k, m) in enumerate(lin):
        def fh(mod, inp, out, j=j, k=k):
            if not out.requires_grad:
                return
            x = inp[0].detach()

            def bh(g, x=x, j=j, k=k):
                for gi in range(ng):
                    cur[gi, j] += (g.float() * (x @ E[k][gi].t()).float()).sum().double()
            out.register_hook(bh)
        hooks.append(m.register_forward_hook(fh))
    C = []
    try:
        for t in chats:
            ids = judge.tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            e = emb(ids).detach().requires_grad_(True)
            cur.zero_()
            with torch.enable_grad():
                lg = model(inputs_embeds=e, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                (lg[pos_id] - lg[neg_id]).backward()
            C.append(cur.cpu().numpy().copy())
    finally:
        for h in hooks:
            h.remove()
    return np.array(C)


# ---------------------------------------------------------------- mn2 (q-judge steer.py, mixed widths)

def functional_gradient(judge, groups, batch_size=4):
    """Gradient of mean_groups sum_j c_j m(chat_j) w.r.t. every decoder Linear weight (the stored parameter,
    rotated where the dense forward is installed), folded into fp32; and that mean. Gradient checkpointing;
    dropout off, so the forward equals inference."""
    import torch
    model, tok = judge.model, judge.tok
    lin = target_linears(model)
    pos_id, neg_id = judge.labels["pointwise"]["token_ids"]
    flat = [(chat, c / len(groups)) for grp in groups for chat, c in grp]
    for p in model.parameters():
        p.requires_grad_(False)
    g = {k: torch.zeros(m.weight.shape, dtype=torch.float32, device=m.weight.device) for k, m in lin}
    hooks = []
    for k, m in lin:
        m.weight.requires_grad_(True)

        def fold(p, k=k):
            g[k].add_(p.grad)
            p.grad = None
        hooks.append(m.weight.register_post_accumulate_grad_hook(fold))
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
        if hasattr(mod, "attention_dropout"):
            mod.attention_dropout = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    side, tok.padding_side = tok.padding_side, "left"
    total = 0.0
    order = sorted(range(len(flat)), key=lambda i: len(flat[i][0]))
    try:
        with torch.enable_grad():
            for i in range(0, len(order), batch_size):
                sel = order[i:i + batch_size]
                enc = tok([flat[j][0] for j in sel], return_tensors="pt", padding=True, add_special_tokens=False)
                ids, mask = enc.input_ids.to(model.device), enc.attention_mask.to(model.device)
                pos = (mask.cumsum(-1) - 1).clamp_min(0)
                lg = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                           logits_to_keep=1).logits[:, -1].float()
                c = torch.tensor([flat[j][1] for j in sel], device=lg.device)
                v = ((lg[:, pos_id] - lg[:, neg_id]) * c).sum()
                v.backward()
                total += float(v)
    finally:
        tok.padding_side = side
        model.gradient_checkpointing_disable()
        model.eval()
        for h in hooks:
            h.remove()
        for _, m in lin:
            m.weight.requires_grad_(False)
            m.weight.grad = None
    return g, total


def gradients(judge, sets):
    """name -> {key: bf16 CPU gradient}, name -> development value, at the current weights."""
    import torch
    G, f = {}, {}
    for n in sets:
        g, f[n] = functional_gradient(judge, sets[n])
        G[n] = {k: v.to(torch.bfloat16).cpu() for k, v in g.items()}
        del g
        torch.cuda.empty_cache()
    return G, f


def values(judge, sets, batch_size=16):
    """Development values f_n at the current weights (no gradients)."""
    from s9_score_grids import score_all
    out = {}
    for n, groups in sets.items():
        flat = [(chat, c) for grp in groups for chat, c in grp]
        side, judge.tok.padding_side = judge.tok.padding_side, "left"
        try:
            m = score_all(judge, [c for c, _ in flat], batch_size)
        finally:
            judge.tok.padding_side = side
        out[n] = sum(x * c for (x, _), (_, c) in zip(m, flat)) / len(groups)
    return out


def _qmax(bits):
    return (lambda k: 2 ** int(bits[k]) - 1) if isinstance(bits, dict) else (lambda k, q=2 ** bits - 1: q)


def _cost(hd, gs=GROUP):
    h = hd.float()
    return h.clamp(min=H_FLOOR * float(h.mean())).view(1, -1, gs)


def first_orders(mods, orig, Gd):
    """T_j = sum <g_j, Q - W> over linears; orig on the CPU."""
    import numpy as np
    import torch
    T = np.zeros(len(Gd))
    with torch.no_grad():
        for k, m in mods.items():
            e = m.weight.data.double() - orig[k].to(m.weight.device).double()
            for j, g in enumerate(Gd):
                T[j] += float((g[k].double() * e).sum())
    return T


def _pass(mods, grids, hdiag, Gd, frozen, lam, apply=False, bits=4, gs=GROUP):
    """One pass for multipliers lam: (first-order effect of the chosen moves, dual gain, number moved).
    A weight moves one step in direction sign(lam . g) iff |lam . g| s > s^2 h, inside its code range."""
    import torch
    qm = _qmax(bits)
    dev = next(iter(mods.values())).weight.device
    lam = [float(x) for x in lam]
    dT = torch.zeros(len(Gd), dtype=torch.float64, device=dev)
    D, n = 0.0, 0
    with torch.no_grad():
        for k, m in mods.items():
            rows = m.weight.shape[0]
            Qf = m.weight.data.float().view(rows, -1, gs)
            b, sc = grids[k][0].view(rows, -1, 1), grids[k][1].view(rows, -1, 1)
            h = _cost(hdiag[k], gs)
            gk = [g[k].float().view(rows, -1, gs) for g in Gd]
            v = sum(l * g for l, g in zip(lam, gk)) * sc
            kq = torch.round((Qf - b) / sc)
            d = torch.sign(v)
            gain = v.abs() - sc * sc * h
            act = (gain > 0) & (d != 0) & (kq + d >= 0) & (kq + d <= qm(k)) & ~frozen[k].view_as(Qf)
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


def _alpha(mods, grids, hdiag, Gd, frozen, u_dir, need, bits=4, gs=GROUP):
    """1-D start: lam = alpha u_dir, alpha such that the moves along u = u_dir . g reach need; threshold from
    a benefit-weighted histogram of log(s h / |u|)."""
    import torch
    qm = _qmax(bits)

    def each():
        for k, m in mods.items():
            rows = m.weight.shape[0]
            Qf = m.weight.data.float().view(rows, -1, gs)
            b, sc = grids[k][0].view(rows, -1, 1), grids[k][1].view(rows, -1, 1)
            h = _cost(hdiag[k], gs)
            u = sum(float(w) * g[k].float().view(rows, -1, gs) for w, g in zip(u_dir, Gd))
            kq = torch.round((Qf - b) / sc)
            d = torch.sign(u)
            ok = (d != 0) & (kq + d >= 0) & (kq + d <= qm(k)) & ~frozen[k].view_as(Qf)
            ben = u.abs() * sc
            yield torch.log((sc * h / u.abs().clamp(min=1e-30))[ok]), ben[ok].double()

    with torch.no_grad():
        lo, hi, tot = math.inf, -math.inf, 0.0
        for a, w in each():
            if a.numel():
                lo, hi, tot = min(lo, float(a.min())), max(hi, float(a.max())), tot + float(w.sum())
        if tot < need:
            return math.exp(hi)
        below = 0.0
        for _ in range(REFINE):
            width = max(hi - lo, 1e-12)
            Hh = torch.zeros(NB, dtype=torch.float64, device=next(iter(mods.values())).weight.device)
            for a, w in each():
                sel = (a >= lo) & (a <= hi)
                Hh += torch.bincount(((a[sel] - lo) / width * NB).long().clamp_(0, NB - 1), weights=w[sel],
                                     minlength=NB)
            cum = below + torch.cumsum(Hh, 0)
            j = min(int(torch.searchsorted(cum, torch.tensor([need], dtype=cum.dtype, device=cum.device))), NB - 1)
            below = float(cum[j - 1]) if j else below
            lo, hi = lo + width * j / NB, lo + width * (j + 1) / NB
    return math.exp(hi)


def solve(mods, grids, hdiag, Gd, frozen, need, bits=4):
    """lam with first-order effect = need per functional (convex dual, trust-region Newton with Broyden
    updates from the 1-D start); the lam with the smallest max residual is applied ("no moves" included)."""
    import numpy as np
    need = np.asarray(need, dtype=float)
    hist = []
    if np.abs(need).max() <= TOL:
        return {"need": need.tolist(), "lam": [0.0] * len(need), "achieved": [0.0] * len(need),
                "moved": 0, "evals": 0, "solved": True}
    nhat = need / np.linalg.norm(need)
    lam = _alpha(mods, grids, hdiag, Gd, frozen, nhat, float(np.linalg.norm(need)), bits=bits) * nhat

    def ev(l):
        e, D, n = _pass(mods, grids, hdiag, Gd, frozen, l, bits=bits)
        r = e - need
        hist.append({"resid": r.tolist(), "moved": n})
        return r, D - float(l @ need)

    def jac(l, r):
        hs = 0.1 * np.linalg.norm(l)
        Jm = np.zeros((len(need), len(need)))
        for i in range(len(need)):
            li = l.copy()
            li[i] += hs
            Jm[:, i] = (ev(li)[0] - r) / hs
        return Jm

    def pd(Jm):
        Jm = 0.5 * (Jm + Jm.T)
        w, V = np.linalg.eigh(Jm)
        return (V * np.maximum(w, 1e-3 * max(w.max(), 1e-30))) @ V.T

    best = (np.abs(need).max(), np.zeros_like(need))
    r, F = ev(lam)
    if np.abs(r).max() < best[0]:
        best = (np.abs(r).max(), lam.copy())
    Jm, rho = None, 1.0
    while len(hist) < MAX_EVAL - 3 and best[0] > TOL:
        if Jm is None:
            Jm = pd(jac(lam, r))
        step = -np.linalg.solve(Jm, r)
        cap = rho * np.linalg.norm(lam)
        if np.linalg.norm(step) > cap:
            step *= cap / np.linalg.norm(step)
        l2 = lam + step
        r2, F2 = ev(l2)
        if np.abs(r2).max() < best[0]:
            best = (np.abs(r2).max(), l2.copy())
        if F2 < F:
            dl, dr = l2 - lam, r2 - r
            Jm = pd(Jm + np.outer(dr - Jm @ dl, dl) / float(dl @ dl))
            lam, r, F, rho = l2, r2, F2, min(2 * rho, 4.0)
        else:
            rho *= 0.25
            if rho < 1e-3:
                Jm, rho = None, 1.0
    lam = best[1]
    if np.any(lam):
        e, _, n = _pass(mods, grids, hdiag, Gd, frozen, lam, apply=True, bits=bits)
    else:
        e, n = np.zeros_like(need), 0
    return {"need": need.tolist(), "lam": lam.tolist(), "achieved": e.tolist(), "moved": n,
            "evals": len(hist), "solved": bool(np.abs(e - need).max() <= TOL)}


def mn2(judge, orig_r, grids, hdiag, G0, f0, sets, bits):
    """F = 0: stage B on BF16 gradients (rotated), then N_RELIN stage-R solves at the current weights, each
    aiming every functional back at its BF16 value. Moves are frozen once made (one step per weight)."""
    import numpy as np
    import torch
    t0 = time.time()
    mods = dict(target_linears(judge.model))
    dev = next(iter(mods.values())).weight.device
    names = list(sets)
    want = np.array([f0[n] for n in names])
    torch.cuda.reset_peak_memory_stats(dev)
    total = sum(m.weight.numel() for m in mods.values())
    frozen = {k: torch.zeros(m.weight.shape, dtype=torch.bool, device=dev) for k, m in mods.items()}
    Gd = [{k: v.to(dev) for k, v in G0[n].items()} for n in names]
    T0 = first_orders(mods, orig_r, Gd)
    B = solve(mods, grids, hdiag, Gd, frozen, -T0, bits=bits)
    B["T_start"] = T0.tolist()
    del Gd
    torch.cuda.empty_cache()
    tB = time.time()
    Rs = []
    for _ in range(N_RELIN):
        G1, f1 = gradients(judge, sets)
        Gd = [{k: v.to(dev) for k, v in G1[n].items()} for n in names]
        del G1
        Rs.append({"f_before": f1, **solve(mods, grids, hdiag, Gd, frozen, want - np.array([f1[n] for n in names]),
                                           bits=bits)})
        del Gd
        torch.cuda.empty_cache()
    moved = sum(int(f.sum()) for f in frozen.values())
    del frozen
    return {"stage_B": B, "stage_R": Rs, "f_final": values(judge, sets), "target_f": dict(zip(names, want.tolist())),
            "moved_frac": moved / total, "seconds_B": round(tB - t0, 1), "seconds_R": round(time.time() - tB, 1),
            "peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 1)}


# ---------------------------------------------------------------- EVB: int8 lookup table, memory

def install_int8_embedding(model):
    """Per-row symmetric int8 input embedding (one fp16 scale per row), as q-judge lowbit_emb.QuantEmbedding
    with bits=8. On a tied model the lm_head keeps its own reference to the BF16 table (scoring is unchanged;
    the deployed readout is the verdict direction v)."""
    import torch

    class Int8Embedding(torch.nn.Module):
        def __init__(self, emb):
            super().__init__()
            W = emb.weight.detach().float()
            self.padding_idx, self._dtype = emb.padding_idx, emb.weight.dtype
            self.num_embeddings, self.embedding_dim = W.shape
            scale = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
            self.register_buffer("q", torch.round(W / scale).clamp_(-127, 127).to(torch.int8))
            self.register_buffer("scale", scale.to(torch.float16))
            if self.padding_idx is not None:
                self.q[self.padding_idx] = 0

        def forward(self, idx):
            return self.q[idx].to(self._dtype) * self.scale[idx].to(self._dtype)

        def describe(self):
            n = self.q.numel()
            b = n + self.scale.numel() * 2
            return {"bits": 8, "rows": self.num_embeddings, "dim": self.embedding_dim, "bytes": int(b),
                    "bits_per_weight": b * 8 / n}

    base = model.model
    qe = Int8Embedding(base.embed_tokens).to(base.embed_tokens.weight.device)
    base.embed_tokens = qe
    torch.cuda.empty_cache()
    return qe


def deployed_memory(model, bmap, emb_desc=None):
    """Deployed bytes: packed codes + 16-bit scale and base per group of 128, plus the input lookup table and
    the readout. emb_desc None: BF16 embedding and BF16 lm_head (counted once if tied); else EVB: that lookup
    table and one fp32 direction v."""
    lin = target_linears(model)
    n = sum(m.weight.numel() for _, m in lin)
    codes = sum(int(bmap[k]) * m.weight.numel() for k, m in lin) / 8
    scales = n / GROUP * 4
    if emb_desc is None:
        emb_w = model.model.embed_tokens.weight
        head_w = model.get_output_embeddings().weight
        emb = emb_w.numel() * 2
        head = 0 if head_w.data_ptr() == emb_w.data_ptr() else head_w.numel() * 2
        d = emb_w.shape[1]
    else:
        emb, d = emb_desc["bytes"], emb_desc["dim"]
        head = 4 * d
    total = codes + scales + emb + head
    return {"linear_codes_bytes": codes, "linear_scale_bytes": scales, "embedding_bytes": emb, "head_bytes": head,
            "total_gb": total / 1e9, "bits_per_linear_weight": codes * 8 / n + 0.25}


# ---------------------------------------------------------------- self-test (synthetic, no model)

def self_test():
    import numpy as np
    import torch
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = hadamard().to(dev)
    assert torch.allclose(R @ R.t(), torch.eye(BLOCK, device=dev), atol=1e-5), "Hadamard not orthonormal"
    out_f, in_f, n = 64, 4 * GROUP, 2048
    W = torch.randn(out_f, in_f, device=dev)
    X = torch.randn(n, in_f, device=dev) @ torch.randn(in_f, in_f, device=dev) / in_f ** 0.5
    H = 2 / n * X.t() @ X
    # the rotated-parameter form computes the same layer: (W R)(R^T x) blockwise
    Wr, Hr = rotate(W, R), rotate_hessian(H, R)
    Xr = (X.view(n, -1, BLOCK) @ R).view(n, in_f)
    assert torch.allclose(Xr @ Wr.t(), X @ W.t(), atol=1e-3), "rotation changes the layer"
    assert torch.allclose(Hr, 2 / n * Xr.t() @ Xr, atol=1e-3), "rotated Hessian"
    assert torch.allclose(unrotate(Wr, R), W, atol=1e-5)
    from quant_grids import team_deltas
    for bits in (3, 4, 5, 6):
        qmax = 2 ** bits - 1
        delta = team_deltas([tuple(W.shape)], 16)[0].to(dev).view(out_f, -1)
        Q, b, s, _ = gptq_grid(Wr, Hr, bits, delta)
        code = (Q.view(out_f, -1, GROUP) - b.unsqueeze(-1)) / s.unsqueeze(-1)
        assert torch.allclose(code, code.round(), atol=1e-3) and code.min() > -1e-3 and code.max() < qmax + 1e-3
        # RTN on the shifted grid of the (unchanged) BF16 groups, as a baseline
        Wg = Wr.view(out_f, -1, GROUP)
        lo = Wg.amin(-1, keepdim=True)
        sc = ((Wg.amax(-1, keepdim=True) - lo) / qmax).clamp(min=1e-8)
        base = lo + delta.unsqueeze(-1) * sc
        Rn = (base + torch.clamp(torch.round((Wg - base) / sc), 0, qmax) * sc).view_as(Wr)
        e_g, e_r = float(((Q - Wr) @ Xr.t()).norm()), float(((Rn - Wr) @ Xr.t()).norm())
        assert e_g < e_r, (bits, e_g, e_r)
        print(f"[self-test] w{bits}: codes on grid and in range; output error GPTQ-grid {e_g:.1f} vs RTN {e_r:.1f}")
    # allocation: budget kept, monotone in J, near the brute-force optimum on a small case
    rng = np.random.default_rng(0)
    J, nn = rng.lognormal(0, 2, 6), rng.integers(1, 5, 6).astype(float) * 1000
    b = integer_allocation(J, nn)
    assert (b * nn).sum() <= 4 * nn.sum() + 1e-6
    import itertools
    best = min((float((J * 4.0 ** (-(np.array(c) - 4))).sum()), c) for c in itertools.product(FM_WIDTHS, repeat=6)
               if (np.array(c) * nn).sum() <= 4 * nn.sum())
    got = float((J * 4.0 ** (-(b - 4))).sum())
    assert got <= 1.05 * best[0] + 1e-12, (got, best)
    print(f"[self-test] allocation: {b.tolist()} energy {got:.4g} vs brute-force optimum {best[0]:.4g}")
    # mn2 solve on one synthetic layer: hits a first-order target, codes stay in range
    torch.manual_seed(1)
    m = torch.nn.Linear(in_f, out_f, bias=False).to(dev)
    Q, b4, s4, _ = gptq_grid(Wr, Hr, 4, team_deltas([tuple(W.shape)], 17)[0].to(dev).view(out_f, -1))
    m.weight.data = Q.clone()
    mods, grids, hd = {"0.x": m}, {"0.x": (b4, s4)}, {"0.x": Hr.diagonal().clone()}
    Gd = [{"0.x": 1e-3 * torch.randn_like(Q)} for _ in range(3)]
    frozen = {"0.x": torch.zeros_like(Q, dtype=torch.bool)}
    need = np.array([0.5, -0.3, 0.2])
    res = solve(mods, grids, hd, Gd, frozen, need, bits={"0.x": 4})
    code = (m.weight.data.view(out_f, -1, GROUP) - b4.unsqueeze(-1)) / s4.unsqueeze(-1)
    assert res["solved"], res
    assert code.round().min() >= 0 and code.round().max() <= 15 and torch.allclose(code, code.round(), atol=1e-3)
    assert int(((m.weight.data - Q).abs() > 1e-6).sum()) == res["moved"]
    print(f"[self-test] mn2 solve: need {need.tolist()} achieved {np.round(res['achieved'], 3).tolist()}, "
          f"{res['moved']} moves, codes in range")
    print("[self-test] passed")


if __name__ == "__main__":
    self_test()
