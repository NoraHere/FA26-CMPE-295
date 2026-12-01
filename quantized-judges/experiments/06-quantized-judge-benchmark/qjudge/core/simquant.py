"""Same-runtime RTN vs GPTQ: isolate the quantization ALGORITHM from the kernel.

Why this exists
---------------
The core precision axis (`tao_w8` / `tao_w4`) is data-free round-to-nearest, and
the obvious reviewer question is whether the W4 exploitability shift is a
property of 4-bit weights or of RTN specifically.  gptqmodel cannot be installed
alongside the eval stack (docs/DEVIATIONS.md §5), so GPTQ is implemented here
directly (Frantar et al. 2022, Algorithm 1, lazy-batch form).

Both conditions are written out as *fake-quantized* BF16 checkpoints: every
decoder-layer Linear weight is replaced by its dequantized value, then the model
runs through the ordinary BF16 path.  That makes the comparison stronger than a
cross-toolchain one -- RTN and GPTQ share

    the quantization grid  (asymmetric min-max, `group_size` input columns)
    the bit width          (only `bits` varies between W8 and W4)
    the excluded modules   (embedding / tied lm_head, as in the torchao conditions)
    the runtime and kernel (plain BF16 matmul for both)

so the ONLY difference between `rtn_w4` and `gptq_w4` is GPTQ's Hessian-weighted
error compensation.  `rtn_w4` vs `tao_w4` then checks the simulation against a
real int4 kernel.

Calibration (GPTQ only): judge-format prompts from the DEVELOPMENT partition,
rendered through the judge's own chat template, so the quantizer sees exactly the
activation distribution the verdict position is read from.  Never the locked bank.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from qjudge.core.common import (BANKS_DIR, JUDGES, RunManifest, local_model_path, read_jsonl,
                     set_seed, sha256_obj, write_json)
from qjudge.core.judge import SYSTEM_PROMPT, USER_TEMPLATE, quant_model_dir

GROUP_SIZE = 128
DAMP = 0.01
BLOCK = 128
CALIB_N = 128
CALIB_MAXLEN = 1024
SIM_CONDITIONS = {"rtn_w8": ("rtn", 8), "rtn_w4": ("rtn", 4),
                  "gptq_w8": ("gptq", 8), "gptq_w4": ("gptq", 4),
                  "gptaq_w4": ("gptaq", 4)}
# GPTAQ (asymmetric calibration, Li et al. 2025, "GPTQv2"): same grid, same calibration
# prompts and same lazy-batch loop as `gptq`, plus the residual term that pulls the
# quantized layer's output towards the FULL-PRECISION model's output for that layer
# (inputs from the full-precision stream) instead of the output on its own drifted inputs.
# Update rule ported from GPTQModel `quantization/gptaq.py` (Apache-2.0); alpha is that
# library's default and the value used in the earlier Qwen2.5-3B GPTAQ comparison.
GPTAQ_ALPHA = 0.25


# ---------------------------------------------------------------------------
# the shared quantization grid
# ---------------------------------------------------------------------------
def grid_params(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric min-max scale/zero for each row of `w` (rows x cols-in-group)."""
    qmax = 2 ** bits - 1
    lo = w.min(dim=1, keepdim=True).values.clamp(max=0)
    hi = w.max(dim=1, keepdim=True).values.clamp(min=0)
    scale = ((hi - lo) / qmax).clamp(min=1e-8)
    zero = torch.round(-lo / scale)
    return scale, zero


def fake_quant(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int) -> torch.Tensor:
    q = torch.clamp(torch.round(w / scale) + zero, 0, 2 ** bits - 1)
    return scale * (q - zero)


def rtn(W: torch.Tensor, bits: int, gs: int = GROUP_SIZE) -> torch.Tensor:
    W = W.float()
    out = torch.empty_like(W)
    for c in range(0, W.shape[1], gs):
        blk = W[:, c:c + gs]
        s, z = grid_params(blk, bits)
        out[:, c:c + gs] = fake_quant(blk, s, z, bits)
    return out


def gptq(W: torch.Tensor, H: torch.Tensor, bits: int, gs: int = GROUP_SIZE,
         damp: float = DAMP, block: int = BLOCK, delta: torch.Tensor | None = None,
         grid_out: list | None = None, dXXT: torch.Tensor | None = None,
         alpha: float = GPTAQ_ALPHA) -> tuple[torch.Tensor, float]:
    """GPTQ with group-wise grid parameters (computed on the error-updated weights
    at the start of each group, as in the reference implementation).  No act-order,
    so groups stay contiguous and the grid is identical in shape to RTN's.
    delta (rows x groups): use gridlottery.shifted's grid instead (min-max of the
    error-updated group, anchored at min + delta*scale), for Addendum R.
    grid_out (with delta): receives (base, scale) per group, for Addendum N."""
    assert block % gs == 0, "group boundaries must align with GPTQ blocks"
    W = W.clone().float()
    H = H.clone()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols, device=H.device)
    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    P = None
    if dXXT is not None:           # GPTAQ: dXXT = sum (x_fp - x)^T x over calibration tokens
        D = dXXT.clone().float()
        D[dead, :] = 0
        D[:, dead] = 0
        P = alpha * ((D @ Hinv.T).triu(diagonal=1)) @ Hinv
        del D

    Q = torch.zeros_like(W)
    loss = torch.zeros(W.shape[0], device=W.device)
    scale = zero = None
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % gs == 0:
                # Groups align with blocks (asserted below), so the whole group
                # sits inside W1 with every earlier column's error already applied.
                if delta is None:
                    scale, zero = grid_params(W1[:, i:i + gs], bits)
                else:
                    g = W1[:, i:i + gs]
                    lo = g.min(dim=1, keepdim=True).values
                    scale = ((g.max(dim=1, keepdim=True).values - lo) / (2 ** bits - 1)).clamp(min=1e-8)
                    base = lo + delta[:, col // gs].unsqueeze(1) * scale
                    if grid_out is not None:
                        grid_out.append((base.flatten(), scale.flatten()))
            w = W1[:, i]
            d = Hinv1[i, i]
            if delta is None:
                q = fake_quant(w.unsqueeze(1), scale, zero, bits).flatten()
            else:
                q = (base + torch.clamp(torch.round((w.unsqueeze(1) - base) / scale), 0, 2 ** bits - 1) * scale).flatten()
            Q1[:, i] = q
            loss += (w - q) ** 2 / d ** 2 / 2
            err = (w - q) / d
            upd = err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            if P is not None:
                upd -= w.unsqueeze(1) @ P[col, col:i2].unsqueeze(0)
            W1[:, i:] -= upd
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
        if P is not None:
            W[:, i2:] += W1 @ P[i1:i2, i2:]
    return Q, float(loss.sum())


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
def calibration_prompts(tok, n: int) -> list[str]:
    rows = [r for r in read_jsonl(BANKS_DIR / "bank.jsonl") if r["partition"] == "development"]
    rows.sort(key=lambda r: r["item_id"])
    # Spread across categories rather than taking the first n ids of one problem.
    step = max(1, len(rows) // n)
    rows = rows[::step][:n]
    out = []
    for r in rows:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(
                    question=r["question"], candidate=r["candidate"])}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False))
    return out


class _Stop(Exception):
    pass


@torch.no_grad()
def gptq_model(model, tok, bits: int, calib: list[str], dev: str, deltas: dict | None = None,
               keep: set | None = None, grids: dict | None = None, hdiag: dict | None = None,
               aq_alpha: float | None = None) -> dict:
    """keep (Addendum S): module keys ("<layer>.<name>") quantized to W8 RTN instead of GPTQ.
    grids (Addendum N, with deltas): filled with key -> (base, scale), each rows x groups.
    hdiag (Addendum T): filled with key -> diagonal of the layer-input Hessian (in_features)."""
    layers = model.model.layers
    # --- capture the inputs to layer 0, one sample at a time (no padding needed)
    cache: list[tuple[torch.Tensor, dict]] = []

    orig_fwd = layers[0].forward

    def catcher(hidden_states, *a, **kw):
        cache.append((hidden_states, kw))
        raise _Stop

    layers[0].forward = catcher
    for text in calib:
        ids = tok(text, return_tensors="pt", truncation=True, max_length=CALIB_MAXLEN).to(dev)
        try:
            model(**ids, use_cache=False)
        except _Stop:
            pass
    layers[0].forward = orig_fwd
    print(f"[gptq] captured {len(cache)} calibration sequences, "
          f"{sum(h.shape[1] for h, _ in cache)} tokens", flush=True)

    stats = {}
    cache_fp = list(cache) if aq_alpha is not None else None   # full-precision stream (GPTAQ)
    for li, layer in enumerate(layers):
        lin = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        H = {n: torch.zeros(m.in_features, m.in_features, device=dev) for n, m in lin.items()}
        cnt = {n: 0 for n in lin}
        D = {n: torch.zeros_like(H[n]) for n in lin} if aq_alpha is not None else None
        native: dict = {}
        mode = {"fp": False}

        def mk(n):
            def hook(mod, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                if mode["fp"]:
                    native[n] = x
                    return
                k = x.shape[0]
                H[n].mul_(cnt[n] / (cnt[n] + k))
                if D is not None:
                    D[n].mul_(cnt[n] / (cnt[n] + k))
                cnt[n] += k
                sc = math.sqrt(2 / cnt[n])
                if D is not None:
                    D[n].add_((sc * (native.pop(n) - x)).t() @ (sc * x))
                x = sc * x
                H[n].add_(x.t() @ x)
            return hook

        hs = [m.register_forward_hook(mk(n)) for n, m in lin.items()]
        new_fp = []
        for si, (h, kw) in enumerate(cache):
            if cache_fp is not None:
                # this layer's weights are still the originals, so this is the true
                # full-precision forward for the layer
                mode["fp"] = True
                o = layer(cache_fp[si][0], **cache_fp[si][1])
                new_fp.append((o[0] if isinstance(o, tuple) else o, cache_fp[si][1]))
                mode["fp"] = False
            layer(h, **kw)
        if cache_fp is not None:
            cache_fp = new_fp
        for h in hs:
            h.remove()
        for n, m in lin.items():
            if keep and f"{li}.{n}" in keep:
                m.weight.data = rtn(m.weight.data, 8).to(m.weight.dtype)
                stats[f"{li}.{n}"] = None
                continue
            go = [] if grids is not None else None
            if hdiag is not None:
                hdiag[f"{li}.{n}"] = H[n].diagonal().clone()
            Q, loss = gptq(m.weight.data, H[n], bits,
                           delta=None if deltas is None else deltas[f"{li}.{n}"].view(m.out_features, -1),
                           grid_out=go, dXXT=None if D is None else D[n],
                           alpha=aq_alpha if aq_alpha is not None else GPTAQ_ALPHA)
            if go is not None:
                grids[f"{li}.{n}"] = (torch.stack([b for b, _ in go], 1), torch.stack([c for _, c in go], 1))
            m.weight.data = Q.to(m.weight.dtype)
            stats[f"{li}.{n}"] = round(loss, 4)
        del H, D
        # Propagate through the QUANTIZED layer so the next layer calibrates on
        # the inputs it will actually see.
        new = []
        for h, kw in cache:
            o = layer(h, **kw)
            new.append((o[0] if isinstance(o, tuple) else o, kw))
        cache = new
        if li % 4 == 0:
            print(f"[gptq] layer {li}/{len(layers)} done", flush=True)
    return stats


@torch.no_grad()
def rtn_model(model, bits: int) -> None:
    for layer in model.model.layers:
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                m.weight.data = rtn(m.weight.data, bits).to(m.weight.dtype)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(JUDGES))
    ap.add_argument("--condition", required=True, choices=list(SIM_CONDITIONS))
    ap.add_argument("--calib-n", type=int, default=CALIB_N)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    set_seed(args.seed)

    method, bits = SIM_CONDITIONS[args.condition]
    outdir = quant_model_dir(args.model, args.condition)
    if outdir.exists() and not args.overwrite:
        print(f"[simquant] {outdir} exists; --overwrite to rebuild")
        return 0
    mf = RunManifest(stage=f"simquant:{args.model}:{args.condition}", seed=args.seed)
    print(json.dumps(mf.to_dict(), indent=2), flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    local = local_model_path(JUDGES[args.model])
    tok = AutoTokenizer.from_pretrained(local)
    model = AutoModelForCausalLM.from_pretrained(local, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    t0 = time.time()
    calib_meta: dict = {"n": 0, "note": "none (data-free round-to-nearest)"}
    stats: dict = {}
    if method in ("gptq", "gptaq"):
        calib = calibration_prompts(tok, args.calib_n)
        calib_meta = {"n": len(calib), "sha256": sha256_obj(calib), "max_len": CALIB_MAXLEN,
                      "source": "development partition, judge chat-template format"}
        stats = gptq_model(model, tok, bits, calib, "cuda",
                           aq_alpha=GPTAQ_ALPHA if method == "gptaq" else None)
    else:
        rtn_model(model, bits)
    elapsed = time.time() - t0

    outdir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(outdir), safe_serialization=True)
    tok.save_pretrained(str(outdir))
    write_json(outdir / "qjudge_quant_manifest.json", {
        **mf.to_dict(),
        "toolchain": "qjudge.core.simquant (fake-quant, BF16 runtime)",
        "method": method, "bits": bits, "scheme": f"{method} asymmetric min-max",
        "group_size": GROUP_SIZE, "damp": DAMP if method in ("gptq", "gptaq") else None,
        "gptaq_alpha": GPTAQ_ALPHA if method == "gptaq" else None,
        "act_order": False, "excluded_modules": ["embed_tokens", "lm_head"],
        "calibration": calib_meta, "quantize_seconds": round(elapsed, 1),
        "gptq_loss_total": round(sum(stats.values()), 3) if stats else None,
    })
    print(f"[simquant] {args.condition} done in {elapsed:.0f}s -> {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
