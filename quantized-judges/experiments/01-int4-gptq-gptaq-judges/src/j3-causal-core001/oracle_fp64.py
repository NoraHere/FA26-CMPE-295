"""Test-only FP64 mathematical oracle; not a production precision mode."""
import math

import torch
import torch.nn.functional as F

import toy_causal as toy

PROMPTS = [[1, 2, 3], [4, 5, 6], [7, 8], [9, 10, 11],
           [12, 13], [14, 15, 16], [17, 18], [19, 20, 21]]
BINDING = {"CORRECT": [3, 7, 255], "INCORRECT": [5, 9, 12, 255]}
TEACHER = 0.5
SIGMA = 12.155303389461697


def _codes(module):
    k, n = module.g_idx.numel(), module.parent.shape[1]
    out = []
    for i in range(k):
        out.append([int((int(module.qweight[i // 8, j]) >> (4 * (i % 8))) & 15) - 8
                    for j in range(n)])
    return torch.tensor(out, dtype=torch.float64)


def _rounded(a, parent, lo, hi):
    """(stored FP16 STE, effective BF16 STE, raw stored, raw effective)."""
    p = parent.double() * torch.exp(a)
    with torch.no_grad():
        s16 = p.to(torch.float16)
        s16 = torch.maximum(torch.minimum(s16, hi.to(torch.float16)),
                            lo.to(torch.float16))
        eff = s16.to(torch.bfloat16).double()
    stored_ste = p + (s16.double() - p).detach()
    effective_ste = p + (eff - p).detach()
    return stored_ste, effective_ste, s16.double(), eff


def _effective_weight(a, parent, codes, g_idx, lo, hi):
    _, effective_ste, _, _ = _rounded(a, parent, lo, hi)
    product = effective_ste[g_idx.long()] * codes
    with torch.no_grad():
        rounded = product.to(torch.bfloat16).double()
    return product + (rounded - product).detach()


class _ManualQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, parent, codes, g_idx, lo, hi):
        w = _effective_weight(a, parent, codes, g_idx, lo, hi)
        ctx.save_for_backward(x, a, parent, codes, g_idx, lo, hi)
        return x @ w

    @staticmethod
    def backward(ctx, dy):
        x, a, parent, codes, g_idx, lo, hi = ctx.saved_tensors
        w = _effective_weight(a, parent, codes, g_idx, lo, hi)
        dx = dy @ w.t()
        dW = dy.transpose(-1, -2) @ x
        de = torch.zeros_like(a)
        for g in range(a.shape[0]):
            ks = slice(g * 128, (g + 1) * 128)
            de[g] = torch.sum(dW[:, :, ks] * codes[ks].t(), dim=(0, 2))
        da = de * (parent.double() * torch.exp(a))
        return dx, da, None, None, None, None, None


def _norm(x, weight):
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6) * weight.double()


def _layer(layer, x, leaves, manual):
    b, t, _ = x.shape
    h = _norm(x, layer.norm1.weight)
    def lin(mod, h):
        key = id(mod)
        a, parent, codes, gidx, lo, hi = leaves[key]
        if manual:
            return _ManualQuant.apply(h, a, parent, codes, gidx, lo, hi)
        return F.linear(h, _effective_weight(a, parent, codes, gidx, lo, hi).t())
    q = lin(layer.q, h).view(b, t, toy.HEADS, toy.HIDDEN // toy.HEADS).transpose(1, 2)
    k = lin(layer.k, h).view(b, t, toy.KV_HEADS, toy.HIDDEN // toy.HEADS).transpose(1, 2)
    v = lin(layer.v, h).view(b, t, toy.KV_HEADS, toy.HIDDEN // toy.HEADS).transpose(1, 2)
    k = k.repeat_interleave(toy.HEADS // toy.KV_HEADS, dim=1)
    v = v.repeat_interleave(toy.HEADS // toy.KV_HEADS, dim=1)
    scores = (q @ k.transpose(-1, -2)) / (toy.HIDDEN // toy.HEADS) ** 0.5
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)
    a = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1) @ v
    x = x + lin(layer.o, a.transpose(1, 2).reshape(b, t, toy.HIDDEN))
    h = _norm(x, layer.norm2.weight)
    x = x + lin(layer.down, F.silu(lin(layer.gate, h)) * lin(layer.up, h))
    return x


def _leaves(model):
    out = {}
    for m in model.modules():
        if isinstance(m, toy.ToyQuant):
            out[id(m)] = (m.a.detach().double().clone().requires_grad_(True),
                          m.parent.double(), _codes(m), m.g_idx,
                          m.binding.bounds["L16"].double(),
                          m.binding.bounds["U16"].double())
    return out


def _objective(model, manual):
    leaves = _leaves(model)
    total = torch.zeros((), dtype=torch.float64)
    margins = []
    for prompt in PROMPTS:
        margin = None
        for name in ("CORRECT", "INCORRECT"):
            cont = BINDING[name]
            ids = prompt + cont[:-1]
            x = F.embedding(torch.tensor([ids]), model.embed.double())
            for layer in model.layers:
                x = _layer(layer, x, leaves, manual)
            logits = F.linear(_norm(x, model.norm.weight), model.embed.double())
            pos = torch.arange(len(prompt) - 1, len(prompt) - 1 + len(cont))
            lp = torch.log_softmax(logits[0, pos], dim=-1)
            val = torch.sum(lp.gather(1, torch.tensor(cont)[:, None]).squeeze(1))
            margin = val if margin is None else margin - val
        margins.append(margin.detach())
        total = total + ((margin - TEACHER) / SIGMA) ** 2
    total = total / 8.0
    # Entry-weighted regularizer over rounded stored scales, once.
    total = total + regularizer_term(model, leaves)
    return total, margins, leaves


def regularizer_term(model, leaves=None):
    """.001/M * sum log(storedFP16/parent)^2 using only the STORED STE."""
    if leaves is None:
        leaves = _leaves(model)
    acc = torch.zeros((), dtype=torch.float64)
    count = 0
    for _, m in sorted(model.named_modules()):
        if isinstance(m, toy.ToyQuant):
            a, parent, codes, gidx, lo, hi = leaves[id(m)]
            stored_ste, _, _, _ = _rounded(a, parent, lo, hi)
            ratio = stored_ste / parent.double()
            acc = acc + torch.sum(torch.log(ratio) ** 2)
            count += ratio.numel()
    return 0.001 * acc / count


def manual_objective(model):
    return _objective(model, True)


def dense_objective(model):
    return _objective(model, False)


def dense_fp64_margin(model, prompt_ids, binding):
    """Compatibility wrapper: one dense FP64 margin on a full path per suffix."""
    leaves = _leaves(model)
    vals = []
    for name in ("CORRECT", "INCORRECT"):
        cont = binding[name]
        ids = list(prompt_ids) + cont[:-1]
        x = F.embedding(torch.tensor([ids]), model.embed.double())
        for layer in model.layers:
            x = _layer(layer, x, leaves, False)
        logits = F.linear(_norm(x, model.norm.weight), model.embed.double())
        pos = torch.arange(len(prompt_ids) - 1, len(prompt_ids) - 1 + len(cont))
        lp = torch.log_softmax(logits[0, pos], dim=-1)
        vals.append(torch.sum(lp.gather(1, torch.tensor(cont)[:, None]).squeeze(1)))
    return vals[0] - vals[1]
