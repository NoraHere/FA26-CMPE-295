"""process-edit-001 (Astra edit-and-control-spec-001): observational DEV capture + CPU fitting for ONE final-layer rank-one down_proj update.

Phases implemented here:  capture (GPU, local baseline runtime by default)  and  fit (CPU only).
Contracts only (no phase code yet; pure helpers are included and fixture-tested): materialize (one-tensor checkpoint copies) and
native DEV evaluation (exact class guards / exact rational BA / candidate ordering).  There is NO confirmation reader or CLI here.

The frozen baseline scorer process_verifier_001.py (sha pinned) supplies plan loading, native tokenization, the selected-position forward,
the FP32 score arithmetic and the model-source verification.  This module only adds read-only observers and the numerical fit.
Internal research only: SPARE weight license is unverified; no original or edited weights are redistributed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import struct
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "4")            # fit phase: <= 4 CPU threads (also enforced with torch.set_num_threads)
try:
    import torch
except ImportError:                           # CPU fixtures are skipped without torch; capture and fit require it
    torch = None

RUN_ID = "process-edit-001"
SPEC_SHA = "79fbfb38858a0bd261041ce16dd3ce0a5d84f9896057506c9490405d226bd96f"
OPUS_CONSULTATION_SHA = "b024848d8872d8975b8b903d774e6122bc70a361905a4a110c1fb3bead3427b4"
BASELINE_SCRIPT_SHA = "d7a55aa3b5527b0cfacbebeb6c2ca281d4480cdb2e664d1ed3df56da1aaca780"
BASELINE_PLAN_SHA = "4d546fab84775c9723cef8d0d204935f27f02ee1dd2fff28fe44c2be6844de07"
BASELINE_RUN_SHA = "6e523ca9707a42a423c3021a42a36fd3b3c20b8d99c261ce5e2c25499a129fac"
BASELINE_PREFLIGHT_SHA = "8e876a64d327d9892f5ec50ff6705c5bf9ce1a33964dd95a4d0f83d2e3970400"
BASELINE_FILE_SHA = {"development_primary.jsonl": "28fae28876da413d47ec07850f0aab0f5a7fb8154a03506924f9ffa399e10631",
                     "development_repeat.jsonl": "18976c554c40f70760aee1d87551a9d6087d3bb9251b8fc8f4f156e111a6b4cb"}
QWEN_SOURCE_SHA = "1760c628019995d3564c8572be6c5149f488b6c3aa95ceda16099c2516e146ff"
LICENSE_NOTE = ("Internal research only. SPARE weight license is unverified; associated code Apache-2.0 does not license the weights. "
                "Do not redistribute original or derivative weights. SPARE: Rizvi, Zhu and Gurevych (AAAI 2026); ProcessBench: Qwen Team, Zheng et al. (2024). "
                "Subset separation does not prove pretraining-unseen data or absence of mathematical near-duplicates.")

LAYER = 35
PARAM = f"model.layers.{LAYER}.mlp.down_proj.weight"
SEED = 295
N_FOLDS = 4
RHOS = (0.001, 0.01, 0.1)
LRS = (0.001, 0.003, 0.01)
ADAM_STEPS = 200
ADAM_BETAS, ADAM_EPS, ADAM_WD = (0.9, 0.999), 1e-8, 0.0
CAP_RATIO = 0.01
BISECT_STEPS = 32
AMPLITUDES = (0.25, 0.5, 1.0)
AMP_NAME = {0.25: "a025", 0.5: "a050", 1.0: "a100"}
MAX_THREADS = 4
EXPECTED = {"rows": 1528, "known_positive": 1330, "known_negative": 198, "groups": 200, "trajectories": 283, "repeat_rows": 109, "repeat_trajectories": 16}
# Frozen native DEV eligibility (spec section 6). Exact rational comparison, no tolerance.
ELIG_MAX_FP, ELIG_MAX_FN, ELIG_BA_FLOOR = 143, 85, Fraction(941, 1463)
THRESHOLD_COMPARATOR = {"tau": 1.21875, "exact_ba": "941/1463", "fp": 81, "fn": 405}
ROW_FIELDS = ("row_id", "subset", "group_hash", "trajectory_id", "step_index", "known_positive", "source_label", "input_sha256", "tag_position",
              "step_text_sha256", "logit_minus", "logit_plus", "margin")
# Baseline-relative invariants of an hpc-alternate capture: implementation/scoring settings AND the numerical flags the scorer records (sdpa backends, tf32, deterministic algorithms).
# Python/Torch/CUDA/GPU/driver differences stay recorded and allowed (alternate only); the exact all-row equality gate still decides.
RUNTIME_INVARIANT = ("attention", "batch_size", "dtype", "forward", "max_context", "model_class", "model_files_sha256", "qwen_source_sha256", "seed", "tokenizer",
                     "sdpa", "tf32", "deterministic_algorithms")


# =========================================================================== small helpers (no torch needed)
def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_json(value) -> str:
    return sha_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def file_sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value) -> str:
    """NEW-only ('x'): an existing record is never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return file_sha(path)


def write_jsonl(path, rows) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    return file_sha(path)


def read_jsonl(path) -> list:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def require_hash(path, expected: str) -> None:
    if not Path(path).is_file() or file_sha(path) != expected:
        raise AssertionError(f"{Path(path).name}: sha256 differs from the frozen value")


def emit(event: str, **values) -> None:
    print(json.dumps({"run_id": RUN_ID, "event": event, **values}, allow_nan=False, default=str), flush=True)


def f32(x: float) -> float:
    """Round a Python float to the nearest FP32 value (returned as float): scales are exactly FP32 numbers."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_hex(x: float) -> str:
    return struct.pack(">f", f32(x)).hex()


def need_torch() -> None:
    if torch is None:
        raise RuntimeError("torch is required for this phase")


def tensor_sha(t) -> str:
    """sha256 of the raw little-endian bytes of a contiguous tensor (dtype-exact; BF16/FP32/FP64 alike)."""
    need_torch()
    return sha_bytes(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def rss_bytes() -> int:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


_PV = None


def baseline_module(src_dir=None):
    """Import the FROZEN baseline scorer from an explicit/known location and refuse any file whose sha256 differs (no fallback to another copy)."""
    global _PV
    if _PV is not None:
        return _PV
    here = Path(__file__).resolve().parent
    cands = [src_dir, os.environ.get("PROCESS_VERIFIER_SRC"), here]
    try:
        cands.append(here.parents[1] / "process-verifier-001" / "review-src001")
    except IndexError:
        pass
    for c in cands:
        if c and (Path(c) / "process_verifier_001.py").is_file():
            p = Path(c) / "process_verifier_001.py"
            if file_sha(p) != BASELINE_SCRIPT_SHA:
                raise AssertionError(f"{p}: not the frozen baseline scorer (sha256 differs); no other copy is tried")
            sys.path.insert(0, str(Path(c)))
            _PV = importlib.import_module("process_verifier_001")
            return _PV
    raise FileNotFoundError("frozen process_verifier_001.py not found; pass --pv-src DIR or set PROCESS_VERIFIER_SRC")


# =========================================================================== smooth surrogate (FP64, pure torch)
def head_vector(gamma, head_minus, head_plus):
    """a = gamma * (head_plus - head_minus), FP64 from the BF16 originals."""
    return gamma.double() * (head_plus.double() - head_minus.double())


def rms_denominator(H, eps: float):
    return torch.sqrt((H * H).mean(dim=1) + eps)


def f_smooth(H, a, eps: float):
    """f(h) = (a . h) / sqrt(mean(h*h) + eps), FP64, rows of H."""
    return (H @ a) / rms_denominator(H, eps)


def f_gradient(H, a, eps: float):
    """g_i = a / r_i - (a . h_i) h_i / (d r_i^3), r_i = sqrt(mean(h_i^2)+eps)."""
    d = H.shape[1]
    r = rms_denominator(H, eps)
    return a[None, :] / r[:, None] - ((H @ a) / (d * r ** 3))[:, None] * H


def surrogate_margin(m, H, a, eps: float, delta, f0=None):
    """M_i(D) = m_i + (f(h_i + delta_i) - f(h_i)); the parenthesised difference is formed FIRST so M_i(0) == m_i exactly.
    SMOOTH CAPTURED-STATE SURROGATE: not the deployed edited model (BF16 GEMM / residual / norm / head rounding are not modelled)."""
    f0 = f_smooth(H, a, eps) if f0 is None else f0
    return m + (f_smooth(H + delta, a, eps) - f0)


def rank_one_delta(X, u, v):
    """D x_i for D = u v^T : u * (v . x_i)."""
    return (X @ v)[:, None] * u[None, :]


def class_weights(pos):
    """w_i = 1 / (2 N_class(i)): half the MEAN squared error of each class (never raw-frequency weighting). Both classes are required."""
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("both known classes are required in every training/validation row set")
    return torch.where(pos, torch.full(pos.shape, 1.0 / (2 * n_pos), dtype=torch.float64), torch.full(pos.shape, 1.0 / (2 * n_neg), dtype=torch.float64))


def make_targets(m, pos):
    """t_i = max(m_i, 1) for known positives, min(m_i, -1) for known negatives."""
    return torch.where(pos, torch.clamp(m, min=1.0), torch.clamp(m, max=-1.0))


def weighted_sse(err, w) -> float:
    return float((w * err * err).sum())


def _scrub(obj, path: str, notes: list):
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        notes.append({"path": path, "value": "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")})
        return None
    if isinstance(obj, dict):
        return {k: _scrub(v, f"{path}.{k}" if path else str(k), notes) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v, f"{path}[{i}]", notes) for i, v in enumerate(obj)]
    return obj


def scrub_failed(rec: dict) -> dict:
    """FAILED-record diagnostics only: strict-JSON copy in which every nonfinite float is null, with explicit nonfinite_count / nonfinite_fields (path + nan|inf|-inf,
    at most 50 listed). Finite values are untouched; nothing is imputed, retried or reinterpreted, and a record that is already failed stays failed (ok False)."""
    notes = []
    clean = _scrub(rec, "", notes)
    clean["ok"] = False
    if notes:
        clean["nonfinite_count"] = len(notes)
        clean["nonfinite_fields"] = notes[:50]
        clean["nonfinite_encoding"] = "nonfinite floats are encoded as null; see nonfinite_fields"
    return clean


def error_stats(err) -> dict:
    a = err.abs()
    q = torch.quantile(a, torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64))
    return {"n": int(a.numel()), "max_abs": float(a.max()), "rms": float(torch.sqrt((err * err).mean())), "mean_signed": float(err.mean()),
            "q50_abs": float(q[0]), "q90_abs": float(q[1]), "q99_abs": float(q[2]), "n_nonzero": int((a > 0).sum())}


# =========================================================================== folds (leakage-free, outcome-blind)
def fold_assignment(group_keys) -> tuple:
    """Within each subset sort group hashes by (SHA256('process-edit-001|cv|'+subset+'|'+group_hash), group_hash); fold = rank mod 4.
    Depends only on the subset and the group hash: never on labels, errors or row order."""
    by_subset = {}
    for subset, group in set(group_keys):
        by_subset.setdefault(subset, []).append(group)
    mapping, table = {}, []
    for subset in sorted(by_subset):
        ranked = sorted(by_subset[subset], key=lambda g: (sha_bytes(f"process-edit-001|cv|{subset}|{g}".encode()), g))
        for rank, group in enumerate(ranked):
            mapping[(subset, group)] = rank % N_FOLDS
            table.append({"subset": subset, "group_hash": group, "rank": rank, "fold": rank % N_FOLDS})
    return mapping, table


def check_fold_classes(fold_idx, pos) -> list:
    """Both classes must exist in EVERY training and validation set; a violation stops (no reassignment)."""
    out = []
    for k in range(N_FOLDS):
        va, tr = fold_idx == k, fold_idx != k
        for name, mask in (("validation", va), ("training", tr)):
            n_pos, n_neg = int(pos[mask].sum()), int((~pos[mask]).sum())
            if n_pos == 0 or n_neg == 0:
                raise AssertionError(f"fold {k} {name} set lacks a known class (positives {n_pos}, negatives {n_neg}); folds are frozen, no reassignment")
        out.append({"fold": k, "validation_rows": int(va.sum()), "validation_positive": int(pos[va].sum()), "validation_negative": int((~pos[va]).sum()),
                    "training_rows": int(tr.sum()), "training_positive": int(pos[tr].sum()), "training_negative": int((~pos[tr]).sum())})
    return out


# =========================================================================== analytic ridge program
def ridge_fit(B, shift, w, rho: float) -> tuple:
    """Weighted ridge in the dual form: Z = sqrt(w) B, c = sqrt(w) shift, lambda = rho ||Z||_F^2 / p, v = Z^T solve(Z Z^T + lambda I, c).  FP64 CPU.
    A degenerate / nonfinite system is a RECORDED FAILURE (v = None), never a reason to widen the grid."""
    started = time.monotonic()
    sw = torch.sqrt(w)
    Z, c = sw[:, None] * B, sw * shift
    p = Z.shape[1]
    zf2 = float((Z * Z).sum())
    lam = rho * zf2 / p
    rec = {"rho": rho, "lambda": lam, "z_fro_sq": zf2, "n_train": int(Z.shape[0]), "p": int(p), "ok": False}
    if not (math.isfinite(zf2) and zf2 > 0.0 and math.isfinite(lam) and lam > 0.0 and bool(torch.isfinite(c).all())):
        rec["failure"] = "degenerate or nonfinite ridge system"
        return None, scrub_failed(rec)
    K = Z @ Z.T
    K.diagonal().add_(lam)
    try:
        sol = torch.linalg.solve(K, c)
    except Exception as exc:                  # singular / non-invertible system: record, do not search
        rec["failure"] = f"solve failed: {exc!r}"
        return None, scrub_failed(rec)
    v = Z.T @ sol
    if not bool(torch.isfinite(v).all()) or float(torch.linalg.vector_norm(v)) == 0.0:
        rec["failure"] = "nonfinite or zero solution"
        return None, scrub_failed(rec)
    rec.update(ok=True, solve_seconds=time.monotonic() - started, v_norm=float(torch.linalg.vector_norm(v)), matrix_dim=int(K.shape[0]),
               solve_flops_estimate=int(2 * Z.shape[0] ** 2 * p + (2 * Z.shape[0] ** 3) // 3 + 2 * Z.shape[0] * p))
    return v, rec


# =========================================================================== Adam control program
def adam_fit(X, H, m, t, w, a, eps: float, f0, u0, lr: float, cap_C: float, steps: int = ADAM_STEPS, seed: int = SEED) -> tuple:
    """Full-batch FP64 CPU Adam on BOTH u and v, minimising the class-balanced half-MSE of the FULL nonlinear surrogate M_i(u v^T).
    init: u = unit a direction, v = 0 (every fit).  No scheduler / early stop / best-epoch selection.  After each step, if ||u|| ||v|| > C,
    v is multiplied by C / (||u|| ||v||) with the Adam state untouched (a nominal projection, not the final rounded-cap proof)."""
    started = time.monotonic()
    torch.manual_seed(seed)
    u = u0.clone().detach().requires_grad_(True)
    v = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([u, v], lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=ADAM_WD, amsgrad=False)
    losses, projections, max_product = [], 0, 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        M = m + (f_smooth(H + rank_one_delta(X, u, v), a, eps) - f0)
        loss = (w * (M - t) ** 2).sum()
        loss.backward()
        losses.append(float(loss.detach()))
        opt.step()
        with torch.no_grad():
            prod = float(torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v))
            if prod > cap_C:
                v.mul_(cap_C / prod)
                projections += 1
            max_product = max(max_product, float(torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v)))
    with torch.no_grad():
        final = float((w * (m + (f_smooth(H + rank_one_delta(X, u, v), a, eps) - f0) - t) ** 2).sum())
    uo, vo = u.detach().clone(), v.detach().clone()
    rec = {"lr": lr, "ok": True, "steps": steps, "completed_steps": len(losses), "seed": seed, "init": "u = unit a direction, v = 0", "loss_before_each_step": losses,
           "final_training_loss": final, "projections": projections, "max_product_after_projection": max_product, "cap_C": cap_C, "n_train": int(X.shape[0]),
           "wall_seconds": time.monotonic() - started, "forward_backward_passes": steps, "rows_per_pass": int(X.shape[0]),
           "arithmetic_estimate_flops": int(steps * X.shape[0] * (6 * X.shape[1] + 40 * H.shape[1]))}
    # The fixed budget always runs to completion (completed_steps is recorded). Any nonfinite factor, final loss or per-step loss makes the fit a recorded failure;
    # the diagnostics are then written as strict JSON (null + explicit nonfinite_fields). Successful fits are unchanged.
    if (not (bool(torch.isfinite(uo).all()) and bool(torch.isfinite(vo).all()) and math.isfinite(final) and all(math.isfinite(x) for x in losses))
            or float(torch.linalg.vector_norm(vo)) == 0.0):
        rec.update(ok=False, failure="nonfinite or zero Adam solution")
        return None, None, scrub_failed(rec)
    return uo, vo, rec


# =========================================================================== deterministic BF16 merge and rounded cap
def apply_scale(W, D32, s: float):
    """W_new = BF16( FP32(W) + FP32( FP32(s) * D32 ) ): separate explicit FP32 multiply, then FP32 add, then BF16 round."""
    sd = D32 * torch.tensor(s, dtype=torch.float32)
    return (W.float() + sd).to(torch.bfloat16)


def actual_delta(W, Wn):
    """FP64(W_new) - FP64(W): the deployed (rounded) update."""
    return Wn.double() - W.double()


def evaluate_scale(W, W64, D32, s: float, cap_C: float) -> tuple:
    Wn = apply_scale(W, D32, s)
    norm = float(torch.linalg.vector_norm(Wn.double() - W64))
    changed = int((Wn != W).sum())
    return norm, changed, bool(math.isfinite(norm) and norm <= cap_C)           # NO tolerance


def find_scale(W, W64, D32, cap_C: float, bound: float, steps: int = BISECT_STEPS) -> dict:
    """Largest tested feasible scale: try the (FP32-rounded) bound first; if its ACTUAL rounded delta exceeds C, 32 fixed bisection steps on [0, bound].
    A zero (no changed value) or nonfinite update is a failed proposal."""
    trace, cache = [], {}

    def test(s, tag):
        s = f32(s)
        if s not in cache:
            cache[s] = evaluate_scale(W, W64, D32, s, cap_C)
        norm, changed, ok = cache[s]
        entry = {"tag": tag, "scale_fp32_hex": f32_hex(s), "scale": s, "actual_norm": norm, "changed": changed, "feasible": ok}
        if not math.isfinite(norm):             # an overflowing trial is an infeasible trial; keep the trace strict-JSON (finite entries are byte-identical to before)
            entry["actual_norm"] = None
            entry["nonfinite"] = {"actual_norm": "nan" if math.isnan(norm) else ("inf" if norm > 0 else "-inf")}
        trace.append(entry)
        return s, ok

    bound32 = f32(bound)
    s, ok = test(bound32, "bound")
    best = s if ok else None
    if not ok:
        lo, hi = 0.0, bound32
        for i in range(steps):
            s, ok = test((lo + hi) / 2.0, f"bisect{i}")
            if ok:
                lo = (lo + hi) / 2.0
                best = s if best is None else max(best, s)
            else:
                hi = (lo + hi) / 2.0
    res = {"ok": False, "bound": bound32, "bound_fp32_hex": f32_hex(bound32), "trace": trace, "bisected": not trace[0]["feasible"], "tested": len(cache)}
    if best is None or best <= 0.0:
        res["failure"] = "no feasible nonzero scale under the strict rounded cap"
        return res
    norm, changed, _ = cache[best]
    Wn = apply_scale(W, D32, best)                              # deterministic: identical to the tested tensor
    if changed == 0:
        res["failure"] = "zero update after BF16 rounding (failed proposal; no alternative initialization)"
        return res
    res.update(ok=True, scale=best, scale_fp32_hex=f32_hex(best), scale_value_hex=float(best).hex(), actual_norm=norm, changed=changed, Wn=Wn)
    return res


def propose_candidates(W, u64, v64, amplitudes=AMPLITUDES) -> dict:
    """Amplitude-1 capped scale first (start min(1, C/||D||_F)); the other amplitudes use A * s1 as THEIR bound with the same downward search.
    Returns {amplitude: result} plus shared facts under key 'common'. Never refits between amplitudes."""
    u32, v32 = u64.float(), v64.float()
    D32 = torch.outer(u32, v32)
    W64 = W.double()
    wnorm = float(torch.linalg.vector_norm(W64))
    cap_C = CAP_RATIO * wnorm
    dnorm = float(torch.linalg.vector_norm(D32.double()))
    common = {"w_fro_norm": wnorm, "cap_ratio": CAP_RATIO, "cap_C": cap_C, "d_fro_norm_fp32_outer": dnorm, "u32_sha256": tensor_sha(u32), "v32_sha256": tensor_sha(v32),
              "d32_sha256": None}
    out = {"common": common}
    if not (math.isfinite(dnorm) and dnorm > 0.0 and math.isfinite(wnorm) and wnorm > 0.0 and math.isfinite(cap_C)):
        out["common"] = {k: v for k, v in scrub_failed(common).items() if k != "ok"}          # strict-JSON failure evidence (null + nonfinite_fields)
        for amp in amplitudes:
            out[amp] = {"ok": False, "failure": "zero or nonfinite update / weight norm (failed proposal)"}
        return out
    common["d32_sha256"] = tensor_sha(D32)
    first = find_scale(W, W64, D32, cap_C, min(1.0, cap_C / dnorm))
    s1 = first.get("scale")
    for amp in sorted(amplitudes, reverse=True):
        if amp == 1.0:
            out[amp] = first
        elif s1 is None:
            out[amp] = {"ok": False, "failure": "amplitude-1 proposal failed; lower amplitudes are undefined"}
        else:
            out[amp] = find_scale(W, W64, D32, cap_C, amp * s1)
    return out


def independent_cap_check(W, Wn, cap_ratio: float = CAP_RATIO) -> dict:
    """Recompute the rounded delta norm from the two BF16 tensors alone (no reuse of search values). Strict <=, no tolerance."""
    W64 = W.double()
    cap_C = cap_ratio * float(torch.linalg.vector_norm(W64))
    norm = float(torch.linalg.vector_norm(Wn.double() - W64))
    return {"actual_norm": norm, "cap_C": cap_C, "actual_ratio": norm / float(torch.linalg.vector_norm(W64)), "within_cap": bool(math.isfinite(norm) and norm <= cap_C),
            "changed_values": int((Wn != W).sum()), "total_values": int(W.numel())}


# =========================================================================== immutable one-tensor merge (contract helpers for materialize)
def merge_state(state: dict, name: str, w_new) -> dict:
    """New dict with ONLY `name` replaced; the input state is never modified."""
    if name not in state:
        raise KeyError(name)
    if w_new.dtype != state[name].dtype or tuple(w_new.shape) != tuple(state[name].shape):
        raise ValueError("replacement tensor dtype/shape differs")
    out = dict(state)
    out[name] = w_new
    return out


def verify_single_tensor_change(old: dict, new: dict, name: str) -> dict:
    """Same tensor names / dtypes / shapes; byte-identical everywhere except `name`, which must differ."""
    if set(old) != set(new):
        raise AssertionError("tensor name sets differ")
    changed = []
    for key in sorted(old):
        a, b = old[key], new[key]
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            raise AssertionError(f"{key}: dtype/shape changed")
        if tensor_sha(a) != tensor_sha(b):
            changed.append(key)
    if changed != [name]:
        raise AssertionError(f"changed tensors {changed} != [{name!r}]")
    return {"changed": changed, "n_tensors": len(old)}


# =========================================================================== native DEV eligibility / selection (contract; exact arithmetic)
def exact_ba(fp: int, fn: int, n_pos: int = EXPECTED["known_positive"], n_neg: int = EXPECTED["known_negative"]) -> Fraction:
    if not (0 <= fn <= n_pos and 0 <= fp <= n_neg):
        raise ValueError("class error counts out of range")
    return (Fraction(n_pos - fn, n_pos) + Fraction(n_neg - fp, n_neg)) / 2


def dev_eligible(fp: int, fn: int, n_pos: int = EXPECTED["known_positive"], n_neg: int = EXPECTED["known_negative"]) -> dict:
    """FP <= 143 AND FN <= 85 AND exact BA STRICTLY above 941/1463. No +1 tolerance, no threshold retuning, no comparison to rounded 64.32."""
    ba = exact_ba(fp, fn, n_pos, n_neg)
    crit = {"fp_at_most_143": fp <= ELIG_MAX_FP, "fn_at_most_85": fn <= ELIG_MAX_FN, "ba_strictly_above_941_over_1463": ba > ELIG_BA_FLOOR}
    return {"eligible": all(crit.values()), "criteria": crit, "fp": fp, "fn": fn, "exact_ba": str(ba)}


def select_candidate(candidates: list) -> dict | None:
    """candidates: [{'id','fp','fn','actual_norm','amplitude'}]. Highest exact BA among ELIGIBLE, then fewer FP, fewer FN, smaller actual norm, smaller amplitude.
    None if no candidate is eligible (the method's fixed family closes)."""
    eligible = [c for c in candidates if dev_eligible(c["fp"], c["fn"])["eligible"]]
    if not eligible:
        return None
    return min(eligible, key=lambda c: (-exact_ba(c["fp"], c["fn"]), c["fp"], c["fn"], c["actual_norm"], c["amplitude"]))


# =========================================================================== observers (capture)
class Observer:
    """Read-only forward PRE-hooks on the input of model.layers.35.mlp.down_proj (x) and of model.norm (h). Hooks copy the rows at the delimiter positions
    to CPU and return None, so they cannot alter the forward. Each forward must fire each hook exactly once."""

    def __init__(self, layer: int = LAYER):
        self.paths = {"x": f"model.layers.{layer}.mlp.down_proj", "h": "model.norm"}
        self.handles, self.positions, self.pending, self.fired = [], None, {}, {"x": 0, "h": 0}

    def install(self, model) -> None:
        for key, path in self.paths.items():
            self.handles.append(model.get_submodule(path).register_forward_pre_hook(self._make(key)))

    def _make(self, key):
        def hook(module, args):
            if self.positions is None:
                raise RuntimeError("observer fired outside begin()/end()")
            act = args[0]
            idx = torch.as_tensor(self.positions, dtype=torch.long, device=act.device)
            self.pending[key] = act.detach()[0].index_select(0, idx).to("cpu", copy=True)
            self.fired[key] += 1
            return None                                       # observe only
        return hook

    def begin(self, positions) -> None:
        self.positions, self.pending = list(positions), {}
        self.fired = {"x": 0, "h": 0}

    def end(self) -> tuple:
        if self.fired != {"x": 1, "h": 1} or set(self.pending) != {"x", "h"}:
            raise AssertionError(f"observer hooks fired {self.fired}, expected exactly once each")
        x, h = self.pending["x"], self.pending["h"]
        self.positions, self.pending = None, {}
        return x, h

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def assert_no_hooks(model) -> None:
    for m in model.modules():
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks:
            raise AssertionError("a hook is still registered")


def capture_pass(trajectories: list, score_fn, row_fn, observer: Observer, phase: str, check_fn=None) -> tuple:
    """One causal forward per trajectory through the FROZEN scorer (score_fn); labels never enter the forward. Returns (rows, X bf16 [N,p], H bf16 [N,d])."""
    rows, xs, hs = [], [], []
    for t in trajectories:
        if check_fn is not None:
            check_fn(t)
        positions = t["tag_positions"]
        observer.begin(positions)
        logits = score_fn(t)
        x, h = observer.end()
        step_rows = row_fn(t, logits, phase)
        if x.shape[0] != len(positions) or h.shape[0] != len(positions) or len(step_rows) != len(positions):
            raise AssertionError("captured rows differ from the native tag count")
        for j, r in enumerate(step_rows):
            r["row_id"] = f"{t['trajectory_id']}#{j}"
        rows.extend(step_rows)
        xs.append(x)
        hs.append(h)
    return rows, torch.cat(xs, 0), torch.cat(hs, 0)


def plain_pass(trajectories: list, score_fn, row_fn, phase: str) -> list:
    rows = []
    for t in trajectories:
        rows.extend(row_fn(t, score_fn(t), phase))
    return rows


def compare_exact(rows: list, baseline: list) -> dict:
    """Every row must equal the immutable baseline row EXACTLY (identity, tag position, FP32 logits, margin, probability, decision). No tolerance."""
    key = lambda r: (r.get("trajectory_id"), r.get("step_index"))  # noqa: E731
    mine, theirs = {key(r): r for r in rows}, {key(r): r for r in baseline}
    mismatches = []
    if len(mine) != len(rows) or len(theirs) != len(baseline):
        mismatches.append({"problem": "duplicate keys"})
    for k in sorted(set(mine) | set(theirs), key=str):
        if k not in mine or k not in theirs:
            mismatches.append({"key": list(k), "problem": "row missing on one side"})
        else:
            a, b = {f: v for f, v in mine[k].items() if f != "row_id"}, theirs[k]
            if a != b:
                diff = [f for f in sorted(set(a) | set(b)) if a.get(f) != b.get(f)]
                mismatches.append({"key": list(k), "fields": diff, "mine": {f: a.get(f) for f in diff}, "baseline": {f: b.get(f) for f in diff}})
    return {"equal": not mismatches and len(rows) == len(baseline), "n": len(rows), "n_baseline": len(baseline), "n_mismatches": len(mismatches), "first_mismatches": mismatches[:20]}


def check_placement(placement: str, runtime: dict, baseline_runtime: dict) -> dict:
    """local-baseline: the runtime must equal the immutable baseline runtime EXACTLY.  hpc-alternate: only a predeclared alternate; the implementation/scoring settings
    must be the pinned ones and the logits must still equal the baseline exactly (checked by the gate); version/device differences are recorded, not tolerated numerically."""
    diffs = sorted(k for k in set(runtime) | set(baseline_runtime) if runtime.get(k) != baseline_runtime.get(k))
    if placement == "local-baseline":
        if diffs:
            raise AssertionError(f"runtime differs from the immutable local baseline in {diffs}; HPC is a predeclared alternate only (--placement hpc-alternate)")
    elif placement == "hpc-alternate":
        bad = [k for k in RUNTIME_INVARIANT if runtime.get(k) != baseline_runtime.get(k)]
        if bad:
            raise AssertionError(f"alternate runtime changes pinned implementation/scoring settings {bad}")
    else:
        raise ValueError(placement)
    return {"placement": placement, "differs_from_baseline_in": diffs, "runtime_sha256": sha_json(runtime)}


# =========================================================================== capture files / validation
def row_view(r: dict) -> dict:
    return {k: r[k] for k in ROW_FIELDS}


def validate_rows(rows: list, expect: dict) -> dict:
    """Unique row ids, contiguous steps per trajectory, strictly increasing tag positions, exact class/group/trajectory counts, finite scores."""
    errs, ids = [], set()
    by_traj = {}
    for r in rows:
        if set(ROW_FIELDS) - set(r):
            errs.append("row lacks required fields")
            continue
        if r["row_id"] in ids:
            errs.append(f"duplicate row id {r['row_id']}")
        ids.add(r["row_id"])
        by_traj.setdefault(r["trajectory_id"], []).append(r)
        if type(r["known_positive"]) is not bool or not all(isinstance(r[k], float) and math.isfinite(r[k]) for k in ("logit_minus", "logit_plus", "margin")):
            errs.append(f"{r['row_id']}: bad label type or nonfinite score")
    for tid, rs in by_traj.items():
        if [r["step_index"] for r in rs] != list(range(len(rs))) or any(b["tag_position"] <= a["tag_position"] for a, b in zip(rs, rs[1:])):
            errs.append(f"{tid}: steps not contiguous / tag positions not strictly increasing")
        if len({(r["subset"], r["group_hash"], r["input_sha256"]) for r in rs}) != 1:
            errs.append(f"{tid}: inconsistent group/input identity")
    pos = sum(r["known_positive"] for r in rows if type(r.get("known_positive")) is bool)
    got = {"rows": len(rows), "known_positive": pos, "known_negative": len(rows) - pos, "groups": len({(r["subset"], r["group_hash"]) for r in rows}),
           "trajectories": len(by_traj)}
    for k, v in got.items():
        if v != expect[k]:
            errs.append(f"{k}: {v} != {expect[k]}")
    if errs:
        raise AssertionError("capture rows invalid: " + "; ".join(errs[:10]))
    return got


def validate_tensors(t: dict, n: int) -> dict:
    """Shapes / dtypes / finiteness of the captured numeric arrays."""
    need = {"x": 2, "h": 2, "gamma": 1, "head_minus": 1, "head_plus": 1, "w": 2}
    if set(t) != set(need):
        raise AssertionError(f"capture tensors {sorted(t)} != {sorted(need)}")
    for k, nd in need.items():
        if t[k].dtype != torch.bfloat16 or t[k].dim() != nd or not bool(torch.isfinite(t[k].float()).all()):
            raise AssertionError(f"{k}: must be finite BF16 with {nd} dims")
    d, p = t["h"].shape[1], t["x"].shape[1]
    if t["x"].shape[0] != n or t["h"].shape[0] != n or tuple(t["w"].shape) != (d, p) or any(t[k].shape[0] != d for k in ("gamma", "head_minus", "head_plus")):
        raise AssertionError("capture tensor shapes are inconsistent (x [N,p], h [N,d], w [d,p], gamma/head [d])")
    return {"n": n, "d": int(d), "p": int(p), "dtypes": {k: str(v.dtype) for k, v in t.items()}}


def write_capture(run_dir, rows: list, x, h, gamma, head, w, meta: dict) -> dict:
    """NEW-only capture files: capture_rows.jsonl, capture.safetensors, then capture_run.json (last; binds the file hashes)."""
    from safetensors.torch import save_file
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    rows_sha = write_jsonl(run / "capture_rows.jsonl", [row_view(r) for r in rows])
    tpath = run / "capture.safetensors"
    if tpath.exists():
        raise FileExistsError(tpath)
    tensors = {"x": x.contiguous(), "h": h.contiguous(), "gamma": gamma.clone().contiguous(), "head_minus": head[0].clone().contiguous(),
               "head_plus": head[1].clone().contiguous(), "w": w.clone().contiguous()}        # clone: safetensors refuses tensors that share storage
    save_file(tensors, str(tpath), metadata={"run_id": RUN_ID, "kind": "capture"})
    return {"capture_rows.jsonl": rows_sha, "capture.safetensors": file_sha(tpath),
            "tensor_sha256": {k: tensor_sha(v) for k, v in tensors.items()}, "shapes": {k: list(v.shape) for k, v in tensors.items()}}


def load_capture(run_dir, expect_run_sha: str = None, expect: dict = None) -> dict:
    """Fitter input: ONLY numeric captures + metadata (no question text, no CONF). Every hash, count and shape is re-verified."""
    need_torch()
    from safetensors.torch import load_file
    run = Path(run_dir)
    crun = run / "capture_run.json"
    if expect_run_sha is not None:
        require_hash(crun, expect_run_sha)
    rec = read_json(crun)
    if (rec.get("run_id") != RUN_ID or rec.get("kind") != "capture_run" or rec.get("completed") is not True or rec.get("error")
            or rec.get("script_sha256") != file_sha(__file__) or rec.get("spec_sha256") != SPEC_SHA):
        raise AssertionError("no completed capture of this exact script/spec")
    base, gate = rec.get("baseline", {}), rec.get("gate", {})
    if (base.get("plan_sha256"), base.get("run_sha256"), base.get("script_sha256")) != (BASELINE_PLAN_SHA, BASELINE_RUN_SHA, BASELINE_SCRIPT_SHA) \
            or base.get("files") != BASELINE_FILE_SHA:
        raise AssertionError("capture is not bound to the frozen baseline")
    if gate.get("primary_equal") is not True or gate.get("repeat_equal") is not True or rec.get("source_unchanged") is not True or rec.get("hooks_absent_after") is not True:
        raise AssertionError("capture exact-equality / source / hook-absence gate did not pass")
    for name, sha in rec["files"].items():
        require_hash(run / name, sha)
    rows = read_jsonl(run / "capture_rows.jsonl")
    counts = validate_rows(rows, EXPECTED if expect is None else expect)
    tensors = load_file(str(run / "capture.safetensors"))
    shapes = validate_tensors(tensors, len(rows))
    if {k: tensor_sha(v) for k, v in tensors.items()} != rec["tensor_sha256"]:
        raise AssertionError("capture tensor hashes differ from capture_run.json")
    model = rec["model"]
    # hash is exact; the recorded norm is a binding consistency check only (an FP64 reduction may differ in the last bits across thread counts).
    # The fit's cap uses the norm recomputed here from the verified tensor.
    if tensor_sha(tensors["w"]) != model["w_sha256"] or not math.isclose(float(torch.linalg.vector_norm(tensors["w"].double())), model["w_fro_norm"], rel_tol=1e-12):
        raise AssertionError("target down_proj weight hash/norm differs from the capture record")
    return {"record": rec, "rows": rows, "tensors": tensors, "counts": counts, "shapes": shapes, "record_sha256": file_sha(crun)}


# =========================================================================== fit data
def build_fit_data(rows: list, tensors: dict, eps: float) -> SimpleNamespace:
    """All FP64 CPU. m_i = FP32(plus) - FP32(minus) must equal the stored native margin exactly."""
    need_torch()
    X, H = tensors["x"].double(), tensors["h"].double()
    minus = torch.tensor([r["logit_minus"] for r in rows], dtype=torch.float32)
    plus = torch.tensor([r["logit_plus"] for r in rows], dtype=torch.float32)
    m = (plus - minus).double()
    if not torch.equal(m, torch.tensor([r["margin"] for r in rows], dtype=torch.float64)):
        raise AssertionError("stored margins differ from FP32(plus) - FP32(minus)")
    pos = torch.tensor([r["known_positive"] for r in rows], dtype=torch.bool)
    head = torch.stack([tensors["head_minus"], tensors["head_plus"]])
    a = head_vector(tensors["gamma"], tensors["head_minus"], tensors["head_plus"])
    anorm = float(torch.linalg.vector_norm(a))
    if not (math.isfinite(anorm) and anorm > 0.0):
        raise AssertionError("head direction a is zero or nonfinite")
    W = tensors["w"]
    d = SimpleNamespace(rows=rows, X=X, H=H, m=m, pos=pos, t=make_targets(m, pos), w_full=class_weights(pos), a=a, u0=a / anorm, eps=eps, W=W,
                        h_bf16=tensors["h"], gamma_bf16=tensors["gamma"], head_bf16=head, f0=f_smooth(H, a, eps), G=f_gradient(H, a, eps),
                        wnorm=float(torch.linalg.vector_norm(W.double())))
    d.cap_C = CAP_RATIO * d.wnorm
    for name in ("X", "H", "m", "f0", "G"):
        if not bool(torch.isfinite(getattr(d, name)).all()):
            raise AssertionError(f"{name} is nonfinite")
    return d


def bf16_route_logits(h_bf16, gamma_bf16, head_bf16, eps: float) -> tuple:
    """The deployed op sequence on CPU: FP32 RMS statistics -> BF16 normalised states -> BF16 gamma product -> BF16 head matmul (the two selected rows)."""
    hf = h_bf16.float()
    var = hf.pow(2).mean(-1, keepdim=True)
    normed = gamma_bf16 * (hf * torch.rsqrt(var + eps)).to(torch.bfloat16)
    lg = (normed @ head_bf16.T).float()
    return lg[:, 0], lg[:, 1]                                  # (minus, plus) FP32 views of BF16 results


def zero_offset_identity(d) -> bool:
    return bool(torch.equal(surrogate_margin(d.m, d.H, d.a, d.eps, torch.zeros_like(d.H)), d.m))


def reconstruction_report(d) -> dict:
    """Before any fit: how far the BF16 head route (CPU) and the smooth FP64 formula are from the NATIVE logits/margins, plus decision flips.
    This MEASURES rounding/shape differences; it is not a tolerance, not an acceptance rule and not hidden."""
    nat_minus = torch.tensor([r["logit_minus"] for r in d.rows], dtype=torch.float32)
    nat_plus = torch.tensor([r["logit_plus"] for r in d.rows], dtype=torch.float32)
    rm, rp = bf16_route_logits(d.h_bf16, d.gamma_bf16, d.head_bf16, d.eps)
    rec_margin = (rp - rm).double()
    raw_smooth = d.f0
    if not (bool(torch.isfinite(rec_margin).all()) and bool(torch.isfinite(raw_smooth).all())):
        raise AssertionError("nonfinite reconstruction")
    if not zero_offset_identity(d):
        raise AssertionError("offset-corrected surrogate does not reproduce the native margin exactly at zero update")
    flips = lambda est: int(((est > 0) != (d.m > 0)).sum())  # noqa: E731
    fp0 = int(((~d.pos) & (d.m > 0)).sum())
    fn0 = int((d.pos & ~(d.m > 0)).sum())
    return {"n": int(d.m.numel()), "zero_update_identity_exact": True,
            "bf16_route_cpu": {"minus_logit_error": error_stats(rm.double() - nat_minus.double()), "plus_logit_error": error_stats(rp.double() - nat_plus.double()),
                               "margin_error": error_stats(rec_margin - d.m), "decision_flips_vs_native": flips(rec_margin),
                               "note": "CPU BF16 matmul/accumulation may legitimately differ from the CUDA route; reported, never used for acceptance"},
            "smooth_fp64_raw": {"margin_error": error_stats(raw_smooth - d.m), "decision_flips_vs_native": flips(raw_smooth),
                                "note": "raw f(h) is NOT the native margin; the offset-corrected surrogate M_i = m_i + (f(h_i + D x_i) - f(h_i)) is exact at D = 0 only"},
            "native_original_dev_counts_at_margin_gt_0": {"fp": fp0, "fn": fn0, "known_negative": int((~d.pos).sum()), "known_positive": int(d.pos.sum()),
                                                           "eligibility_constants_fp_fn": [ELIG_MAX_FP, ELIG_MAX_FN],
                                                           "constants_equal_these_counts": [fp0, fn0] == [ELIG_MAX_FP, ELIG_MAX_FN]},
            "threshold_comparator_for_display": THRESHOLD_COMPARATOR,
            "nonlinearity_note": "RMSNorm is nonlinear and BF16 GEMM/residual/norm/head rounding matters: only saved/reloaded NATIVE scores decide eligibility."}


# =========================================================================== CV driver
def build_ridge_features(d):
    return (d.G @ d.u0)[:, None] * d.X                         # b_i = (g_i . u) x_i


def make_ridge_fitter(d, B):
    shift = d.t - d.m

    def fit(rho, mask):
        v, rec = ridge_fit(B[mask], shift[mask], class_weights(d.pos[mask]), rho)
        return (d.u0, v, rec) if v is not None else (None, None, rec)
    return fit


def make_adam_fitter(d):
    def fit(lr, mask):
        return adam_fit(d.X[mask], d.H[mask], d.m[mask], d.t[mask], class_weights(d.pos[mask]), d.a, d.eps, d.f0[mask], d.u0, lr, d.cap_C)
    return fit


def actual_surrogate(d, Wn, mask=None):
    """FULL nonlinear surrogate under the ACTUAL rounded delta of the merged BF16 weight, on all rows or a mask."""
    D64 = actual_delta(d.W, Wn)
    if mask is None:
        mask = torch.ones(d.m.shape, dtype=torch.bool)
    return surrogate_margin(d.m[mask], d.H[mask], d.a, d.eps, d.X[mask] @ D64.T, d.f0[mask])


def run_cv(d, fold_idx, grid, fitter, label: str) -> list:
    """One entry per hyper-parameter: per-fold fit records, amplitude-1 merge facts, and the pooled out-of-fold class-balanced MSE over the COMPLETE DEV pool."""
    out = []
    for hp in grid:
        entry = {"hyper": hp, "valid": True, "folds": [], "oof_balanced_mse": None}
        M = torch.full(d.m.shape, float("nan"), dtype=torch.float64)
        for k in range(N_FOLDS):
            tr = fold_idx != k
            u, v, rec = fitter(hp, tr)
            frec = {"fold": k, "fit": rec}
            if u is None:
                entry["valid"] = False
                entry["folds"].append(frec)
                continue
            prop = propose_candidates(d.W, u, v, (1.0,))
            r1 = prop[1.0]
            frec["merge_amplitude1"] = {k2: r1[k2] for k2 in r1 if k2 != "Wn"}
            if not r1["ok"]:
                entry["valid"] = False
                entry["folds"].append(frec)
                continue
            M[~tr] = actual_surrogate(d, r1["Wn"], ~tr)
            entry["folds"].append(frec)
        if entry["valid"]:
            mse = weighted_sse(M - d.t, d.w_full)
            entry["valid"] = math.isfinite(mse)
            entry["oof_balanced_mse"] = mse if entry["valid"] else None
        out.append(entry)
        emit("cv_point", method=label, hyper=hp, valid=entry["valid"], oof_balanced_mse=entry["oof_balanced_mse"])
    return out


def select_hyper(cv: list, method: str) -> dict | None:
    """Lowest pooled OOF class-balanced MSE; exact ties: analytic -> larger rho, control -> smaller LR. None if every point is invalid (inconclusive)."""
    valid = [e for e in cv if e["valid"]]
    if not valid:
        return None
    if method == "agent":
        return min(valid, key=lambda e: (e["oof_balanced_mse"], -e["hyper"]))
    return min(valid, key=lambda e: (e["oof_balanced_mse"], e["hyper"]))


def surrogate_counts(M, pos) -> dict:
    """Surrogate-only class counts (positive iff M > 0, tie negative). Descriptive; NEVER an eligibility or selection input."""
    return {"fp": int(((~pos) & (M > 0)).sum()), "fn": int((pos & ~(M > 0)).sum())}


def candidate_id(method: str, amp: float) -> str:
    return f"{method}-{AMP_NAME[amp]}"


def method_outputs(method: str, d, fold_idx, grid, fitter, out_dir: Path) -> dict:
    """CV grid -> selection -> ONE final all-DEV fit -> factors file -> three amplitude proposals (+ predicted margins). Returns the manifests and arrays."""
    t0, c0 = time.monotonic(), time.process_time()
    cv = run_cv(d, fold_idx, grid, fitter, method)
    sel = select_hyper(cv, method)
    rec = {"run_id": RUN_ID, "kind": f"{method}_cv", "grid": list(grid), "points": cv, "selected": None if sel is None else {"hyper": sel["hyper"], "oof_balanced_mse": sel["oof_balanced_mse"]},
           "tie_rule": "larger rho" if method == "agent" else "smaller learning rate",
           "n_fits": len(grid) * N_FOLDS + (1 if sel else 0)}
    result = {"method": method, "status": "FIT_FAILED_INCONCLUSIVE", "record": rec, "manifests": {}, "predictions": {}, "files": {}}
    if sel is None:
        rec["failure"] = "no valid hyper-parameter point; inconclusive, never a zero comparator"
    else:
        u, v, frec = fitter(sel["hyper"], torch.ones(d.m.shape, dtype=torch.bool))
        rec["final_fit"] = frec
        if u is None:
            rec["failure"] = "final all-DEV fit failed"
        else:
            result["status"] = "FITTED"
            fpath = out_dir / f"{method}_factors.safetensors"
            if fpath.exists():
                raise FileExistsError(fpath)
            from safetensors.torch import save_file
            u32, v32 = u.float(), v.float()
            save_file({"u64": u.contiguous(), "v64": v.contiguous(), "u32": u32.contiguous(), "v32": v32.contiguous()}, str(fpath), metadata={"run_id": RUN_ID, "kind": f"{method}_factors"})
            result["files"][fpath.name] = file_sha(fpath)
            rec["factors"] = {"file": fpath.name, "file_sha256": result["files"][fpath.name], "u64_sha256": tensor_sha(u), "v64_sha256": tensor_sha(v),
                              "u32_sha256": tensor_sha(u32), "v32_sha256": tensor_sha(v32), "u_norm": float(torch.linalg.vector_norm(u)), "v_norm": float(torch.linalg.vector_norm(v)),
                              "selected_coefficients": "v64 (and u64 for the control) in the factors file"}
            props = propose_candidates(d.W, u, v, AMPLITUDES)
            common = props["common"]
            seen = {}
            for amp in AMPLITUDES:
                cid, pr = candidate_id(method, amp), props[amp]
                man = {"run_id": RUN_ID, "kind": "edit_proposal", "method": method, "amplitude": amp, "candidate_id": cid, "param": PARAM, "layer": LAYER,
                       "status": "ok" if pr["ok"] else "failed", "failure": pr.get("failure"), "factors_file": fpath.name, "factors_file_sha256": result["files"][fpath.name],
                       "source_param_sha256": tensor_sha(d.W), "common": common, "cap_ratio": CAP_RATIO,
                       "arithmetic": "W_new = BF16(FP32(W) + FP32(FP32(s) * FP32(outer(FP32(u), FP32(v))))); separate FP32 multiply then FP32 add; delta = FP64(W_new) - FP64(W)",
                       "rank_note": "rank-one PROPOSAL; the BF16-rounded actual delta is only approximately rank-one",
                       "search": {k: pr.get(k) for k in ("bound", "bound_fp32_hex", "bisected", "tested", "trace")}}
                if pr["ok"]:
                    chk = independent_cap_check(d.W, pr["Wn"])
                    if not chk["within_cap"]:
                        raise AssertionError(f"{cid}: independent rounded-cap verification failed")
                    p_sha = tensor_sha(pr["Wn"])
                    delta = d.X @ actual_delta(d.W, pr["Wn"]).T                 # D_actual x_i for every DEV row
                    M = surrogate_margin(d.m, d.H, d.a, d.eps, delta, d.f0)     # full nonlinear, actual rounded delta
                    lin = d.m + (d.G * delta).sum(dim=1)                        # first-order (linearised) prediction with the same delta
                    if not (bool(torch.isfinite(M).all()) and bool(torch.isfinite(lin).all())):
                        # no successful candidate may carry nonfinite predictions: a recorded failed proposal, no stored predictions, no repair
                        man.update(status="failed", failure="nonfinite surrogate predictions (failed proposal)", cap=chk, expected_param_sha256=p_sha,
                                   nonfinite_prediction_rows={"nonlinear": int((~torch.isfinite(M)).sum()), "linearized": int((~torch.isfinite(lin)).sum())})
                    else:
                        man.update(scale={"fp32_hex": pr["scale_fp32_hex"], "value": pr["scale"], "value_hex": pr["scale_value_hex"]}, cap=chk, expected_param_sha256=p_sha,
                                   duplicate_of=seen.get(p_sha), insample_surrogate_counts_NOT_FOR_ELIGIBILITY=surrogate_counts(M, d.pos),
                                   surrogate_vs_linearized_margin_error=error_stats(M - lin), surrogate_shift_from_native=error_stats(M - d.m))
                        seen.setdefault(p_sha, cid)
                        result["predictions"][f"{method}_{AMP_NAME[amp]}_nonlinear"] = M.contiguous()
                        result["predictions"][f"{method}_{AMP_NAME[amp]}_linearized"] = lin.contiguous()
                result["manifests"][cid] = man
    rec["cost"] = {"wall_seconds": time.monotonic() - t0, "cpu_seconds": time.process_time() - c0, "peak_rss_bytes": rss_bytes(), "torch_threads": torch.get_num_threads()}
    return result


def run_fit(run_dir, expect_capture_sha: str = None, expect: dict = None) -> int:
    need_torch()
    torch.set_num_threads(MAX_THREADS)
    cap = load_capture(run_dir, expect_capture_sha, expect)
    rec, rows, run = cap["record"], cap["rows"], Path(run_dir)
    out = run / "fit"
    if out.exists():
        raise FileExistsError(f"{out} exists; a fit is never overwritten (new run directory for a versioned retry)")
    d = build_fit_data(rows, cap["tensors"], rec["model"]["norm_eps"])
    mapping, table = fold_assignment([(r["subset"], r["group_hash"]) for r in rows])
    fold_idx = torch.tensor([mapping[(r["subset"], r["group_hash"])] for r in rows], dtype=torch.long)
    fold_classes = check_fold_classes(fold_idx, d.pos)
    files = {}
    files["fold_map.json"] = write_json(out / "fold_map.json", {"run_id": RUN_ID, "kind": "fold_map", "rule": "within subset sort (SHA256('process-edit-001|cv|'+subset+'|'+group_hash), group_hash); fold = rank mod 4",
                                                                  "groups": table, "row_fold_sha256": tensor_sha(fold_idx), "folds": fold_classes})
    emit("fold_map_frozen", sha256=files["fold_map.json"])
    files["reconstruction_report.json"] = write_json(out / "reconstruction_report.json", {"run_id": RUN_ID, "kind": "reconstruction_report", **reconstruction_report(d)})
    emit("reconstruction_reported", sha256=files["reconstruction_report.json"])
    results = {}
    B = build_ridge_features(d)
    for method, grid, fitter in (("agent", RHOS, make_ridge_fitter(d, B)), ("control", LRS, make_adam_fitter(d))):
        res = method_outputs(method, d, fold_idx, grid, fitter, out)
        files[f"{method}_cv.json"] = write_json(out / f"{method}_cv.json", res["record"])
        files.update(res["files"])
        results[method] = res
    proposals, predictions = {}, {}
    for method, res in results.items():
        for cid, man in res["manifests"].items():
            files[f"proposals/{cid}.json"] = proposals[cid] = write_json(out / "proposals" / f"{cid}.json", man)
        predictions.update(res["predictions"])
    if predictions:
        from safetensors.torch import save_file
        pp = out / "predictions.safetensors"
        save_file({**predictions, "native_margin": d.m.contiguous()}, str(pp), metadata={"run_id": RUN_ID, "kind": "surrogate_predictions"})
        files["predictions.safetensors"] = file_sha(pp)
    unique = {}
    for res in results.values():
        for cid, man in res["manifests"].items():
            if man["status"] == "ok":
                unique.setdefault(man["expected_param_sha256"], []).append(cid)
    freeze = {"run_id": RUN_ID, "kind": "fit_freeze", "completed": True, "spec_sha256": SPEC_SHA, "script_sha256": file_sha(__file__), "baseline_script_sha256": BASELINE_SCRIPT_SHA,
              "capture_run_sha256": cap["record_sha256"], "capture_files": rec["files"], "capture_runtime_sha256": rec["placement"]["runtime_sha256"],
              "files": files, "proposal_manifests": proposals, "unique_artifacts": unique,
              "methods": {m: {"status": r["status"], "selected": r["record"]["selected"], "candidates": {cid: man["status"] for cid, man in r["manifests"].items()}} for m, r in results.items()},
              "torch": {"version": torch.__version__, "threads": torch.get_num_threads()}, "param": PARAM, "cap_ratio": CAP_RATIO,
              "next": "materialize + native DEV are separate phases; they must verify this freeze hash, every listed file hash and the capture runtime hash",
              "created_unix": time.time(), "license_note": LICENSE_NOTE}
    fsha = write_json(out / "fit_freeze.json", freeze)
    emit("fit_frozen", fit_freeze_sha256=fsha, methods=freeze["methods"])
    return 0 if all(r["status"] == "FITTED" for r in results.values()) else 2


def do_fit(a) -> int:
    return run_fit(a.run_dir, a.expect_capture_run_sha256)


# =========================================================================== capture phase (GPU; observational)
def load_baseline(pv, baseline_dir) -> dict:
    d = Path(baseline_dir)
    plan = pv.load_plan(SimpleNamespace(run_dir=str(d), expect_plan_sha256=BASELINE_PLAN_SHA))         # verifies plan sha + frozen scorer sha + eligibility
    require_hash(d / "development_run.json", BASELINE_RUN_SHA)
    run = read_json(d / "development_run.json")
    if (run.get("plan_sha256"), run.get("script_sha256"), run.get("completed"), run.get("source_unchanged"), run.get("files")) != \
            (BASELINE_PLAN_SHA, BASELINE_SCRIPT_SHA, True, True, BASELINE_FILE_SHA) or run.get("preflight_sha256") != BASELINE_PREFLIGHT_SHA:
        raise AssertionError("baseline development run record is not the frozen one")
    for name, sha in BASELINE_FILE_SHA.items():
        require_hash(d / name, sha)
    require_hash(d / "preflight.json", BASELINE_PREFLIGHT_SHA)
    total = plan["counts"]["development"]["total"]
    if (total["known_positive"], total["known_negative"], total["groups"], total["trajectories"]) != (1330, 198, 200, 283):
        raise AssertionError("baseline plan counts differ from the frozen DEV pool")
    primary, repeat = pv.read_lines(d / "development_primary.jsonl"), pv.read_lines(d / "development_repeat.jsonl")
    if (len(primary), len(repeat)) != (EXPECTED["rows"], EXPECTED["repeat_rows"]):
        raise AssertionError("baseline row counts differ from 1528 / 109")
    return {"plan": plan, "run": run, "primary": primary, "repeat": repeat, "dir": str(d)}


def static_facts(model, labels: list, layer: int = LAYER) -> dict:
    """Original final RMSNorm gamma/eps, head minus/plus rows and the target down_proj weight (CPU BF16 copies)."""
    norm, w = model.get_submodule("model.norm"), model.get_submodule(f"model.layers.{layer}.mlp.down_proj").weight
    head = model.get_submodule("lm_head").weight.detach()[labels].to("cpu", copy=True)
    wc = w.detach().to("cpu", copy=True)
    return {"gamma": norm.weight.detach().to("cpu", copy=True), "eps": float(norm.variance_epsilon), "head": head, "w": wc}


def do_capture(a) -> int:
    need_torch()
    pv = baseline_module(getattr(a, "pv_src", None))
    run = Path(a.run_dir)
    if run.exists():
        raise FileExistsError(f"{run} exists; capture writes a NEW run directory")
    require_hash(a.spec, SPEC_SHA)
    base = load_baseline(pv, a.baseline_dir)
    plan = base["plan"]
    run.mkdir(parents=True)
    rec = {"run_id": RUN_ID, "kind": "capture_run", "completed": False, "spec_sha256": SPEC_SHA, "script_sha256": file_sha(__file__), "created_unix": time.time(),
           "baseline": {"script_sha256": BASELINE_SCRIPT_SHA, "plan_sha256": BASELINE_PLAN_SHA, "run_sha256": BASELINE_RUN_SHA, "preflight_sha256": BASELINE_PREFLIGHT_SHA,
                        "files": BASELINE_FILE_SHA}, "license_note": LICENSE_NOTE, "layer": LAYER, "param": PARAM}
    observer = None
    try:
        model, tokenizer, tch, rt, load_seconds = pv.load_native(SimpleNamespace(model_dir=a.model_dir), plan)
        rec.update(runtime=rt, load_seconds=load_seconds, placement=check_placement(a.placement, rt, base["run"]["runtime"]))
        card = pv.read_card(Path(a.model_dir) / "README.md")
        labels = plan["tokenizer"]["label_ids_minus_plus"]
        cfg = read_json(Path(a.model_dir) / "config.json")
        facts = static_facts(model, labels)
        if facts["eps"] != cfg["rms_norm_eps"]:
            raise AssertionError("final RMSNorm epsilon differs from config.json")
        plan_sha, model_sha = BASELINE_PLAN_SHA, plan["model_manifest_sha256"]
        score = lambda t: pv.selected_logits(model, t["input_ids"], t["tag_positions"], labels, tch)  # noqa: E731
        row_fn = lambda t, lg, phase: pv.step_records(t, lg, plan_sha, model_sha, phase)  # noqa: E731

        def check(t):                                          # same frozen re-tokenization proof as the baseline run
            row = {"id": t["source_id"], "problem": t["problem"], "steps": t["known_steps"], "label": t["source_label"]}
            native = pv.format_row(tokenizer, card, row, plan["tokenizer"]["tag_id"], plan["max_context"])
            if any(native[k] != t[k] for k in ("input_ids", "input_sha256", "native_text_sha256", "tag_positions", "tag_boundary_proof", "known_labels", "step_text_sha256")):
                raise AssertionError("native re-tokenization differs from the frozen selected trajectory")

        tch.cuda.reset_peak_memory_stats()
        observer = Observer(LAYER)
        observer.install(model)
        started = time.monotonic()
        rows, x, h = capture_pass(pv.trajectories(plan), score, row_fn, observer, "primary", check)
        tch.cuda.synchronize()
        primary_seconds = time.monotonic() - started
        observer.remove()
        assert_no_hooks(model)
        rec["hooks_absent_after"] = True
        started = time.monotonic()
        repeat_rows = plain_pass(pv.repeat_trajectories(plan), score, row_fn, "repeat")           # after hook removal
        tch.cuda.synchronize()
        gate = {"primary": compare_exact(rows, base["primary"]), "repeat": compare_exact(repeat_rows, base["repeat"])}
        gate.update(primary_equal=gate["primary"]["equal"], repeat_equal=gate["repeat"]["equal"])
        rec["gate"] = gate
        rec["source_unchanged"] = bool(pv.verify_model(a.model_dir, plan["model_manifest"]) == plan["model_files_sha256"])
        rec["cost"] = {"primary_seconds": primary_seconds, "repeat_seconds": time.monotonic() - started, "peak_gpu_allocated_bytes": tch.cuda.max_memory_allocated(),
                       "peak_gpu_reserved_bytes": tch.cuda.max_memory_reserved(), "peak_rss_bytes": rss_bytes()}
        rec["model"] = {"layer": LAYER, "param": PARAM, "label_ids_minus_plus": labels, "norm_eps": facts["eps"], "w_sha256": tensor_sha(facts["w"]),
                        "w_fro_norm": float(torch.linalg.vector_norm(facts["w"].double())), "gamma_sha256": tensor_sha(facts["gamma"]), "head_rows_sha256": tensor_sha(facts["head"]),
                        "hidden_size": int(h.shape[1]), "down_input_width": int(x.shape[1])}
        if gate["primary_equal"] and gate["repeat_equal"] and rec["source_unchanged"]:
            validate_rows(rows, EXPECTED)
            if x.dtype != torch.bfloat16 or h.dtype != torch.bfloat16:
                raise AssertionError("captured activations are not BF16")
            written = write_capture(run, rows, x, h, facts["gamma"], facts["head"], facts["w"], {})
            rec.update(files={"capture_rows.jsonl": written["capture_rows.jsonl"], "capture.safetensors": written["capture.safetensors"]},
                       tensor_sha256=written["tensor_sha256"], tensor_shapes=written["shapes"])
            rec["completed"] = True
        else:
            rec["error"] = "exact baseline-equality / source-preservation gate FAILED; no capture files written (attempt retained)"
    except BaseException as exc:
        rec["error"] = repr(exc)
        raise
    finally:
        if observer is not None:
            observer.remove()
        rec["finished_unix"] = time.time()
        write_json(run / "capture_run.json", rec)
    emit("capture_done", completed=rec["completed"], capture_run_sha256=file_sha(run / "capture_run.json"), gate={k: rec.get("gate", {}).get(k) for k in ("primary_equal", "repeat_equal")})
    return 0 if rec["completed"] else 2


# =========================================================================== CLI
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="process-edit-001: observational DEV capture + CPU fit (no confirmation access)")
    sub = parser.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("capture")
    for name in ("run-dir", "baseline-dir", "model-dir", "spec"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--placement", choices=("local-baseline", "hpc-alternate"), default="local-baseline")
    p.add_argument("--pv-src", help="directory holding the FROZEN process_verifier_001.py (sha256 enforced)")
    p = sub.add_parser("fit")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--expect-capture-run-sha256", required=True)
    args = parser.parse_args(argv)
    return {"capture": do_capture, "fit": do_fit}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
