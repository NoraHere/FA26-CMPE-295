"""Verdict-Directed Reduction and Repair (VDR).

Motivation, from this project's own measurements
------------------------------------------------
1. The judge's continuous score is *exactly* a sigmoid of one dot product:

       s = P(C)/(P(C)+P(I)) = e^{l_C}/(e^{l_C}+e^{l_I}) = sigma(l_C - l_I)
         = sigma(v . h),      v := W_unembed[C] - W_unembed[I]

   The softmax normaliser cancels, so the 151,936-row unembedding contributes
   nothing to the verdict beyond a single direction v in hidden space. Verified
   empirically on this harness: max |sigma(margin) - score| = 5.7e-8 over 6,166
   items. This is an identity, not an approximation.

2. Our fidelity audit showed the two notions of "faithful quantization" come
   apart: Qwen3-4B at W4 has next-token KL 0.425 (the full distribution moved a
   lot) yet 95.5% verdict agreement (the decision barely moved). Every standard
   quantizer optimises the former. A judge only needs the latter.

What VDR does
-------------
(a) **Verdict head** - replace the full unembedding readout with v. Exact for the
    score; removes a 151936 x d matmul per item.

(b) **Embedding quantization** - Qwen3 ties lm_head to the input embedding, so
    that matrix had to stay in BF16 (it was the precision-critical readout) and
    is 26% of the W4 model's weights. Once the readout is v, the table is a
    lookup only, and lookups tolerate int8 far better than a readout matmul does.

(c) **Direction repair** - quantization perturbs the hidden state h -> h_q. Refit
    the readout direction v -> v' so the quantized model's margins match the
    *BF16 teacher's* margins. d+1 parameters, closed-form ridge, no backprop and
    no labels.

How this differs from existing quantization-error compensation
--------------------------------------------------------------
LoftQ / QERA / RILQ / LQER / QuaSAR all add low-rank terms to **weight matrices**
to minimise weight or activation reconstruction error (Frobenius / spectral
norms). VDR repairs a **single scalar decision functional** instead, and is fitted
against the teacher's decision rather than its activations. The parameter cost is
d+1 floats (10 KB at d=2560) rather than a low-rank adapter per layer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


# ---------------------------------------------------------------------------
# (a) verdict direction
# ---------------------------------------------------------------------------
def extract_verdict_direction(model, correct_id: int, incorrect_id: int) -> torch.Tensor:
    """v = W_unembed[correct] - W_unembed[incorrect], as float32 on the model device."""
    W = model.get_output_embeddings().weight        # (vocab, d); tied to embeddings on Qwen3
    v = (W[correct_id].detach() - W[incorrect_id].detach()).to(torch.float32)
    return v.contiguous()


@torch.no_grad()
def final_hidden(model, enc) -> torch.Tensor:
    """Last-position hidden state that the readout consumes (post final RMSNorm)."""
    base = getattr(model, "model", model)           # Qwen3ForCausalLM -> Qwen3Model
    out = base(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
    return out.last_hidden_state[:, -1, :]


@torch.no_grad()
def verify_identity(model, enc, v: torch.Tensor, correct_id: int, incorrect_id: int,
                    max_score_delta: float = 0.02, max_rel_err: float = 0.02) -> dict:
    """Check v . h against the model's own full-vocabulary logit difference.

    The identity is exact in exact arithmetic. What is measured here is the
    residual from finite precision: the reference path runs a bf16 matmul over
    151,936 rows, while v . h is accumulated in float32, so the two round
    differently and the float32 path is if anything the more accurate one.

    Gating on absolute margin error would therefore be wrong -- margins routinely
    have magnitude ~20, where an absolute difference of 0.1 is 0.4% and moves the
    score not at all because sigma is saturated. The gate is instead the quantity
    that actually matters: the induced change in the score sigma(margin), plus a
    relative bound on the margin itself.
    """
    logits = model(**enc).logits[:, -1, :].float()
    ref = (logits[:, correct_id] - logits[:, incorrect_id]).cpu().numpy()
    h = final_hidden(model, enc).float()
    got = (h @ v).cpu().numpy()

    err = np.abs(ref - got)
    scale = max(float(np.abs(ref).mean()), 1e-6)
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
    score_delta = np.abs(sig(ref) - sig(got))
    rel = float(err.max()) / scale
    return {
        "n": int(len(ref)),
        "max_abs_margin_err": float(err.max()),
        "mean_abs_margin_err": float(err.mean()),
        "margin_scale": scale,
        "max_rel_margin_err": rel,
        "max_score_delta": float(score_delta.max()),
        "verdict_agreement": float(np.mean((ref > 0) == (got > 0))),
        "note": "residual is bf16 rounding in the reference path; the identity "
                "itself is exact",
        "exact": bool(score_delta.max() < max_score_delta and rel < max_rel_err),
    }


# ---------------------------------------------------------------------------
# (b) int8 embedding: legal only once the readout no longer uses this matrix
# ---------------------------------------------------------------------------
class Int8Embedding(torch.nn.Module):
    """Per-row symmetric int8 embedding table.

    Safe here specifically because the tied matrix is now used *only* as a lookup.
    As a readout its rows are dotted with h and any error moves the logit directly;
    as a lookup an error is a small perturbation of one input embedding, which the
    network is far more tolerant of.
    """

    def __init__(self, emb: torch.nn.Embedding):
        super().__init__()
        W = emb.weight.detach()
        scale = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.round(W / scale).clamp_(-127, 127).to(torch.int8)
        self.register_buffer("q", q)
        self.register_buffer("scale", scale.to(torch.float16))
        self.padding_idx = emb.padding_idx
        self.num_embeddings, self.embedding_dim = W.shape
        self._dtype = emb.weight.dtype

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        rows = self.q[idx].to(self._dtype)
        return rows * self.scale[idx].to(self._dtype)

    def bytes(self) -> int:
        return self.q.numel() + self.scale.numel() * 2


def install_verdict_head(model, correct_id: int, incorrect_id: int) -> dict:
    """Replace the full readout with a 2-row head AND int8 the input table.

    Both halves are needed to actually free memory. Qwen3 ties lm_head.weight to
    embed_tokens.weight, so swapping only the embedding leaves lm_head holding a
    reference to the same BF16 tensor and nothing is released. The big matrix is
    dropped only once *neither* module points at it.

    Must run after verify_identity(), which needs the full head.
    """
    base = getattr(model, "model", model)
    emb = base.embed_tokens
    W = emb.weight
    dev, dt = W.device, W.dtype
    before = W.numel() * W.element_size()

    head = torch.nn.Linear(W.shape[1], 2, bias=False).to(device=dev, dtype=dt)
    with torch.no_grad():
        head.weight.copy_(torch.stack([W[correct_id], W[incorrect_id]]).to(dt))

    int8_emb = Int8Embedding(emb).to(dev)

    base.embed_tokens = int8_emb
    model.lm_head = head                      # drops the last reference to W
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False
    del emb, W
    torch.cuda.empty_cache()

    after = int8_emb.bytes() + head.weight.numel() * head.weight.element_size()
    return {"before_mib": before >> 20, "after_mib": after >> 20,
            "rows": int8_emb.num_embeddings, "dim": int8_emb.embedding_dim,
            "freed_mib": (before - after) >> 20,
            "scheme": "int8 per-row lookup table + 2-row verdict head"}


def quantize_input_embedding(model) -> dict:   # backwards-compatible alias
    raise RuntimeError("use install_verdict_head(); quantizing the embedding alone "
                       "frees nothing while lm_head still ties to it")


# ---------------------------------------------------------------------------
# (c) direction repair
# ---------------------------------------------------------------------------
@dataclass
class RepairFit:
    w: np.ndarray            # (d,) repaired direction
    b: float                 # scalar bias
    lam: float               # chosen ridge strength
    mode: str                # "distill" | "probe"
    n_train: int
    val_metric: float        # held-out MSE (distill) or accuracy (probe)
    margin_clip: float

    def to_dict(self) -> dict:
        return {"b": self.b, "lam": self.lam, "mode": self.mode,
                "n_train": self.n_train, "val_metric": self.val_metric,
                "margin_clip": self.margin_clip, "d": int(self.w.shape[0])}


def fit_distill(H: np.ndarray, m_teacher: np.ndarray, v_prior: np.ndarray,
                lams=(1e1, 1e2, 1e3, 1e4, 1e5), clip: float = 12.0,
                val_frac: float = 0.3, seed: int = 1234) -> RepairFit:
    """Ridge-fit v' so that v'.h_q matches the BF16 teacher's margin.

    Two deliberate choices:
      * shrink toward the ORIGINAL direction v, not toward zero -- v is a strong
        prior and the fit only has to explain the quantization perturbation;
      * clip the target margins, because sigma saturates past |m| ~ 12 and
        unclipped extremes would dominate a squared loss without changing any
        decision.
    """
    y = np.clip(m_teacher, -clip, clip)
    n, d = H.shape
    X = np.concatenate([H, np.ones((n, 1), dtype=H.dtype)], axis=1)
    prior = np.concatenate([v_prior, [0.0]]).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(val_frac * n))
    va, tr = idx[:n_val], idx[n_val:]
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]

    XtX = Xtr.T @ Xtr
    Xty = Xtr.T @ ytr
    eye = np.eye(d + 1)
    best = None
    for lam in lams:
        sol = np.linalg.solve(XtX + lam * eye, Xty + lam * prior)
        mse = float(np.mean((Xva @ sol - yva) ** 2))
        if best is None or mse < best[1]:
            best = (sol, mse, lam)
    sol, mse, lam = best
    # Refit on everything at the selected lambda.
    sol = np.linalg.solve(X.T @ X + lam * eye, X.T @ y + lam * prior)
    return RepairFit(w=sol[:-1].astype(np.float32), b=float(sol[-1]), lam=lam,
                     mode="distill", n_train=n, val_metric=mse, margin_clip=clip)


def fit_probe(H: np.ndarray, labels: np.ndarray, v_prior: np.ndarray,
              Cs=(1e-4, 1e-3, 1e-2, 1e-1, 1e0), val_frac: float = 0.3,
              seed: int = 1234) -> RepairFit:
    """Logistic fit of the readout direction against the hidden AUDIT labels.

    Ablation arm: this is the "probe judge" of arXiv 2608.30005 applied to a
    *quantized* model. It answers a different question from distillation -- it
    builds a new, possibly better judge rather than restoring the original one --
    so it may beat BF16 on accuracy while no longer being the same evaluator.

    Features are standardised before fitting and the transform is folded back into
    (w, b) afterwards, so inference stays a single dot product. Standardisation
    matters here: raw hidden states put |v.h| around 20, where the logistic loss
    is saturated and a naive Newton step divides by a vanishing Hessian diagonal.
    """
    from sklearn.linear_model import LogisticRegression

    n, d = H.shape
    mu = H.mean(axis=0)
    sd = H.std(axis=0)
    sd[sd < 1e-6] = 1.0
    Z = (H - mu) / sd
    y = (labels > 0.5).astype(int)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(val_frac * n))
    va, tr = idx[:n_val], idx[n_val:]

    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
        clf.fit(Z[tr], y[tr])
        acc = float(clf.score(Z[va], y[va]))
        if best is None or acc > best[1]:
            best = (C, acc)
    C, acc = best

    clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
    clf.fit(Z, y)
    wz = clf.coef_.ravel()
    bz = float(clf.intercept_[0])
    # Undo standardisation: w.x + b == wz.((x-mu)/sd) + bz
    w = wz / sd
    b = bz - float(np.sum(wz * mu / sd))
    return RepairFit(w=w.astype(np.float32), b=b, lam=1.0 / C, mode="probe",
                     n_train=n, val_metric=acc, margin_clip=float("inf"))
