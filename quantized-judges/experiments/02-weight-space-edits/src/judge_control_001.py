"""judge-control-001: the approved CONVENTIONAL rank-one control (Astra conventional-control-spec.txt + approval addendum).
This module FITS and MATERIALIZES exactly ONE control and nothing else: no evaluation, no model inference, no alternative recipe, no outcome-driven change.

Program (all CPU FP64, deterministic, full batch):  u in R^2048 initialised to the frozen candidate-2 `output_direction` (NEVER its learned input_gate), v in R^11008
initialised to exact zeros.  Z = H + (X @ v)[:,None] * u[None,:],  m(Z) = (Z @ c) / sqrt(mean(Z*Z) + 1e-6),  loss = mean((m(Z) - t)^2) with the frozen per-row targets
t = max(m0, 2) (correct label) / min(m0, -2) (incorrect label).  torch.optim.Adam, 4 rates x 4 grouped folds x 200 steps, Frobenius-ball projection after EVERY step,
pooled out-of-fold MSE selects the rate (ties -> smaller), one final 200-step fit on all 256 FIT rows from the same initialisation (17 fits, 3,400 steps).
Then deterministic BF16 weight-rounding enforcement of the absolute cap B (alpha bisection) and a merge into a NEW checkpoint directory.

Phases (each independently re-runnable by root; every record embeds the sha256 of the previous phase's record, optional --expect-* seals are checked):
  freeze       verify pinned inputs, build the frozen surrogate (targets, folds, init hashes, versions, optimizer kwargs) and write control_freeze.json BEFORE any optimisation
  fit          re-verify against the freeze, 16 CV fits + rate selection + final fit; writes fit_log.jsonl, cv_predictions.json, fit_factors.safetensors, control_fit.json
  cap          verify the fitted factors, deterministic alpha bisection on the actual rounded BF16 norm; writes control_factors.safetensors + control_cap.json (no checkpoint yet)
  materialize  verify cap + factors, write the ONE merged control checkpoint to a NEW directory and independently re-verify it; writes control_materialization.json (accepted artifact)
An accepted artifact exists ONLY if control_materialization.json says completed=true. Any error / no-op leaves a *_failed.json and no accepted record.
"""
from __future__ import annotations

import os

# Spec: OMP_NUM_THREADS=4, MKL_NUM_THREADS=4 and torch.set_num_threads(4), set before torch is loaded.
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_baseline_001 as jb  # noqa: E402
import judge_edit_001 as je  # noqa: E402  (read-only reuse: tensor_sha, verify_shard_equality, verify_dir_against_record, read_source)
import judge_followup_001 as jf  # noqa: E402  (hash recorded only)

RUN_ID = "judge-control-001"
PARAM = je.PARAM                                    # model.layers.35.mlp.down_proj.weight
LAYER = 35
SHAPE = (2048, 11008)
TOK_CORRECT, TOK_INCORRECT = 52320, 38439           # embedding rows of the combined first-verdict head direction
RMS_EPS = 1e-6
TARGET_MARGIN = 2.0
SEED = 295
THREADS = 4
RATES = (0.001, 0.003, 0.01, 0.03)
STEPS = 200
N_FOLDS = 4
ADAM_KWARGS = {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False, "maximize": False, "foreach": False, "fused": False}
CAP_B = 1.4464123900485397                          # absolute Frobenius cap = actual rounded candidate-2 delta norm (authoritative; the percentage is display only)
CAP_RATIO = 0.012389005854150882
SOURCE_NORM = 116.74967362808418
BISECT_ITERS = 64
PROJECTION_ROUNDOFF = 1e-14                         # optimisation-roundoff tolerance ONLY; never applies to the saved weight cap
FOLD_SALT = "ridge-fit-001|"
VARIANTS = (1, 2, 3, 8)
CORRECT_VARIANTS = (1, 2)
SOURCE_PARAM_SHA = "ca8a90022cb3584a90927030c8b71214a51a9cd49a1355688edce3a5cde7713b"
PINNED = {  # sha256 of every frozen input file (conventional-control-spec.txt section 1 / addendum)
    "inputs_json": "18866cccc7388e15f3f90d3d0359bd8fff59a2735c52f89836f0b6a0706ea700",
    "activations": "8f578146be5667609cc77dcc6acad038e754b0d249ff8e62b3f2cd506ea2d942",
    "activations_meta": "3d98180513361ff8e76f0dc01e4c11602e32482ed96f9d82efe507ed59b998c5",
    "split": "7add9b1206cf4d0011e5537367251c3573928937dcdc37ca32134c3c39f03094",
    "base_manifest": "c9e216c11dd638bbfa8b473a62dcd47c5001d92b68f930728258acd10307ac4f",
    "numeric_manifest": "e6bb120c387e17ec8c91f0a390547d8947d06c3dccf3add2ef130416931834cb",
    "factors_file": "956420d2b67ef0db1170d0f9943c1005a44910016c4cfa8087cff58dd4113387"}
# top-level fields of the companion inputs JSON -> the PINNED key they must equal
INPUTS_JSON_BINDINGS = {"activation_sha256": "activations", "activation_meta_sha256": "activations_meta", "split_sha256": "split",
                        "original_model_manifest_sha256": "base_manifest", "candidate2_numeric_manifest_sha256": "numeric_manifest",
                        "direction_factors_file_sha256": "factors_file"}
ARITHMETIC = ("c32=(E_C-E_I)*gamma (separate FP32 ops) -> c=c32.float64; Delta32 = u_base[:,None]*v_scaled[None,:] (FP32 multiply); W32_new = W_orig.float32 + Delta32 "
              "(separate FP32 add, no fused multiply-add); W_new = W32_new.to(bfloat16); D = W_new.float32 - W_orig.float32; norm = ||D.float64||_F; "
              "alpha=1 first, else exactly 64 bisection steps on [0,1] (low=0 feasible, high=1 infeasible), v_scaled=(v_base.float64*alpha).float32; final norm <= B with NO tolerance")


class ControlStop(RuntimeError):
    """A frozen-recipe stop condition (no eligible rate, degenerate no-op, ...): never answered by changing the recipe."""


class NonFinite(RuntimeError):
    pass


# =========================================================================== small helpers
def emit(event: str, **kw) -> None:
    print(json.dumps({"event": event, "run_id": RUN_ID, **kw}, default=str), flush=True)


def new_file(path) -> Path:
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"{p} exists; control outputs are NEW files only")
    return p


def write_record(path, rec: dict) -> str:
    jb.write_new_json(new_file(path), rec)
    return jb.sha256_file(path)


def check_seal(actual: str, expected, what: str) -> None:
    if expected is not None and actual != expected:
        raise AssertionError(f"{what}: sha256 {actual} != the root-sealed {expected}")


def code_hashes() -> dict:
    return {"script_sha256": jb.sha256_file(__file__), "judge_baseline_001": jb.sha256_file(Path(jb.__file__)),
            "judge_edit_001": jb.sha256_file(Path(je.__file__)), "judge_followup_001": jb.sha256_file(Path(jf.__file__))}


def versions() -> dict:
    import importlib.metadata as md
    import torch
    out = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
           "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS")}
    for n in ("safetensors", "numpy"):
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    return out


class Cost:
    """Wall + process CPU seconds and peak RSS of one phase / fit (recorded, never used for decisions)."""

    def __init__(self):
        self.w, self.c = time.monotonic(), time.process_time()

    def snap(self) -> dict:
        return {"wall_seconds": time.monotonic() - self.w, "cpu_seconds": time.process_time() - self.c,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def setup_cpu(torch) -> None:
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)


def raw_sha(t) -> str:
    return je.tensor_sha(t.detach().contiguous().cpu())


def contains_float(obj, value: float) -> bool:
    if isinstance(obj, float):
        return obj == value
    if isinstance(obj, dict):
        return any(contains_float(v, value) for v in obj.values())
    if isinstance(obj, list):
        return any(contains_float(v, value) for v in obj)
    return False


# =========================================================================== folds / manifest (pure)
def fold_sort_key(pid: str, hasher=None):
    h = hashlib.sha256((FOLD_SALT + pid).encode("utf-8")).hexdigest() if hasher is None else hasher(pid)
    return (h, pid)                                              # tie by problem_id


def compute_folds(problem_ids, hasher=None, n_folds: int = N_FOLDS) -> dict:
    """Sort unique problem ids by (SHA256('ridge-fit-001|'+id), id); fold = sorted_rank mod 4. Every question keeps all its variants together."""
    order = sorted(set(problem_ids), key=lambda p: fold_sort_key(p, hasher))
    return {pid: rank % n_folds for rank, pid in enumerate(order)}


def validate_inputs(inputs: dict, n_groups: int = 64, pinned: dict = None) -> dict:
    """Structural / identity checks of the companion inputs JSON (labels, variants, folds, positions). Returns the fold index sets. pinned=None skips file-hash binding
    (synthetic fixtures); the real run passes PINNED."""
    errs = []
    rows = inputs.get("row_manifest")
    if not isinstance(rows, list):
        raise AssertionError("inputs JSON has no row_manifest")
    if inputs.get("run_id") != RUN_ID or inputs.get("fit_only") is not True or inputs.get("layer") != LAYER or inputs.get("parameter") != PARAM:
        errs.append("inputs header (run_id / fit_only / layer / parameter) differs from the frozen control")
    if inputs.get("rows") != len(rows) or len(rows) != 4 * n_groups or inputs.get("groups") != n_groups:
        errs.append(f"row/group counts: rows {inputs.get('rows')}/{len(rows)}, groups {inputs.get('groups')}, expected {4 * n_groups}/{n_groups}")
    if pinned is not None:
        for k, pk in INPUTS_JSON_BINDINGS.items():
            if inputs.get(k) != pinned[pk]:
                errs.append(f"inputs field {k} != pinned {pk}")
        if inputs.get("source_parameter_raw_sha256") != SOURCE_PARAM_SHA:
            errs.append("source parameter raw sha differs from the pin")
    jb._raise_if(errs, "control inputs")
    pids = [r["problem_id"] for r in rows]
    folds = compute_folds(pids)
    if sorted(set(inputs.get("group_order", []))) != sorted(set(pids)) or len(inputs["group_order"]) != n_groups:
        errs.append("group_order is not the set of the manifest's problem ids")
    seen = {}
    for i, r in enumerate(rows):
        if r.get("row") != i:
            errs.append(f"row {i}: index {r.get('row')}")
        if r["variant_index"] not in VARIANTS:
            errs.append(f"row {i}: variant {r['variant_index']}")
        if r["label_correct"] is not (r["variant_index"] in CORRECT_VARIANTS):
            errs.append(f"row {i}: label {r['label_correct']} != variant rule")
        if r.get("capture_position") != r.get("n_prompt_tokens", -1) - 1:
            errs.append(f"row {i}: capture_position is not n_prompt_tokens-1")
        if r["fold"] != folds[r["problem_id"]]:
            errs.append(f"row {i}: fold {r['fold']} != recomputed {folds[r['problem_id']]}")
        seen.setdefault(r["problem_id"], []).append(r["variant_index"])
    for pid, vs in seen.items():
        if sorted(vs) != sorted(VARIANTS):
            errs.append(f"{pid}: variants {sorted(vs)} != {sorted(VARIANTS)}")
    if sum(r["label_correct"] for r in rows) != 2 * n_groups:
        errs.append("correct/incorrect rows are not balanced")
    fold_rows = {k: [i for i, r in enumerate(rows) if r["fold"] == k] for k in range(N_FOLDS)}
    fold_groups = {k: sorted({rows[i]["problem_id"] for i in idx}) for k, idx in fold_rows.items()}
    if any(len(g) != n_groups // N_FOLDS for g in fold_groups.values()):
        errs.append(f"folds do not hold {n_groups // N_FOLDS} groups each")
    jb._raise_if(errs, "control inputs")
    return {"fold_rows": fold_rows, "fold_groups": fold_groups,
            "group_order_is_rank_order": list(inputs["group_order"]) == sorted(set(pids), key=fold_sort_key)}


def check_meta_rows(manifest_rows: list, meta_rows: list) -> None:
    """The capture's own row records must equal the manifest rows (identity, prompt/token hashes, capture position, first-verdict tokens)."""
    if len(meta_rows) != len(manifest_rows):
        raise AssertionError("activation meta row count differs from the manifest")
    errs = []
    for i, (r, m) in enumerate(zip(manifest_rows, meta_rows)):
        for k in ("row", "item_id", "problem_id", "variant_index", "capture_position", "n_prompt_tokens", "prompt_sha256", "token_sha256"):
            if r[k] != m.get(k):
                errs.append(f"row {i}: {k} differs between manifest and capture meta")
        want = {"CORRECT": TOK_CORRECT, "INCORRECT": TOK_INCORRECT}
        if m.get("first_tokens") != want:
            errs.append(f"row {i}: first tokens {m.get('first_tokens')} != {want}")
    jb._raise_if(errs, "capture meta")


# =========================================================================== surrogate (torch)
def margin(Z, c):
    """m(Z) = (Z @ c) / sqrt(mean(Z*Z, dim=-1) + 1e-6): the analytic first-verdict margin (final RMSNorm weight is folded into c)."""
    import torch
    return (Z @ c) / torch.sqrt((Z * Z).mean(dim=-1) + RMS_EPS)


def frozen_targets(m0, labels):
    """t = max(m0, 2) for correct labels, min(m0, -2) for incorrect labels; already-safe rows keep m0 (they are not omitted)."""
    import torch
    return torch.where(labels, torch.clamp(m0, min=TARGET_MARGIN), torch.clamp(m0, max=-TARGET_MARGIN))


def project_ball(u, v, B: float) -> tuple:
    """Frobenius-ball projection of Delta = u v^T, in place, under no_grad. s = ||u||*||v||; if s > B scale BOTH by sqrt(B/s) (Delta -> Delta*B/s); if rounding
    leaves s > B apply once more; then assert s <= B*(1+1e-14). Returns (s_after, n_applications). Adam moments are not touched."""
    import torch
    with torch.no_grad():
        s = float(torch.linalg.vector_norm(u)) * float(torch.linalg.vector_norm(v))
        applied = 0
        while s > B and applied < 2:
            q = math.sqrt(B / s)
            u.mul_(q)
            v.mul_(q)
            applied += 1
            s = float(torch.linalg.vector_norm(u)) * float(torch.linalg.vector_norm(v))
        if s > B * (1.0 + PROJECTION_ROUNDOFF):
            raise AssertionError(f"projection left ||u||*||v|| = {s!r} > B(1+1e-14)")
    return s, applied


def _finite(*tensors) -> bool:
    import torch
    return all(bool(torch.isfinite(t).all()) for t in tensors if t is not None)


def fit_one(X, H, c, t, train_idx, val_idx, rate: float, u0, B: float = CAP_B, steps: int = STEPS) -> tuple:
    """ONE independent fit: u=u0 (copy, FP64), v=0, plain torch.optim.Adam, full-batch mean loss, exactly `steps` steps, projection after every step, no early stopping.
    Returns (record, u, v); a non-finite loss / gradient / parameter ends the fit with status 'nonfinite' (u=v=None) and NO retry."""
    import torch
    cost = Cost()
    tr, va = torch.tensor(sorted(train_idx), dtype=torch.long), torch.tensor(sorted(val_idx), dtype=torch.long)
    Xt, Ht, tt = X[tr], H[tr], t[tr]
    u = u0.detach().clone().to(torch.float64).requires_grad_(True)
    v = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    rec = {"kind": "fit", "rate": rate, "n_train": int(tr.numel()), "n_val": int(va.numel()), "train_rows": tr.tolist(), "val_rows": va.tolist(), "steps_planned": steps,
           "init": {"u0_fp64_sha256": raw_sha(u.detach()), "v0_fp64_sha256": raw_sha(v.detach())}, "optimizer": {"class": "torch.optim.Adam", "lr": rate, **ADAM_KWARGS},
           "steps": [], "status": "ok", "error": None}
    opt = torch.optim.Adam([u, v], lr=rate, **ADAM_KWARGS)
    try:
        for k in range(1, steps + 1):
            opt.zero_grad()
            Z = Ht + (Xt @ v).unsqueeze(1) * u.unsqueeze(0)
            loss = ((margin(Z, c) - tt) ** 2).mean()
            loss.backward()
            if not (_finite(loss) and _finite(u.grad, v.grad)):
                raise NonFinite(f"non-finite loss/gradient at step {k}")
            if k == 1:
                rec["step1_grad_norms"] = {"u": float(u.grad.norm()), "v": float(v.grad.norm())}
            opt.step()
            if not _finite(u.detach(), v.detach()):
                raise NonFinite(f"non-finite parameters after step {k}")
            s, applied = project_ball(u.data, v.data, B)
            rec["steps"].append({"step": k, "train_loss": float(loss), "proj_norm": s, "projected": applied})
        with torch.no_grad():
            rec["final_train_mse"] = float(((margin(Ht + (Xt @ v).unsqueeze(1) * u.unsqueeze(0), c) - tt) ** 2).mean())
            if va.numel():
                pv = margin(H[va] + (X[va] @ v).unsqueeze(1) * u.unsqueeze(0), c)
                if not _finite(pv, t[va]):
                    raise NonFinite("non-finite step-final validation prediction / target")
                rec["val_predictions"] = pv.tolist()
                rec["val_mse"] = float(((pv - t[va]) ** 2).mean())
        rec["final_norm"] = rec["steps"][-1]["proj_norm"] if steps else None
        rec["final_u_fp64_sha256"], rec["final_v_fp64_sha256"] = raw_sha(u.detach()), raw_sha(v.detach())
        out = (rec, u.detach().clone(), v.detach().clone())
    except NonFinite as e:
        rec["status"], rec["error"] = "nonfinite", str(e)
        out = (rec, None, None)
    rec["cost"] = cost.snap()
    return out


def select_rate(rates: list, pooled: dict) -> dict:
    """Minimum pooled CV MSE over FINITE rates (pooled[rate] is None for an ineligible rate). Rates are visited ascending with a STRICT '<', so exact numerical
    equality goes to the smaller rate; no tolerance, no behavioural secondary criterion. No eligible rate -> ControlStop."""
    best = None
    for r in sorted(rates):
        m = pooled.get(r)
        if m is None or not math.isfinite(m):
            continue
        if best is None or m < pooled[best]:
            best = r
    if best is None:
        raise ControlStop("every rate is ineligible (non-finite fold); stop with no artifact")
    return {"selected_rate": best, "selected_cv_mse": pooled[best], "rule": "min pooled FP64 CV MSE; exact ties -> smaller rate"}


def descriptives(m0, preds, labels) -> dict:
    """DESCRIPTIVE label-based counts only (never used for selection). The predicted verdict is CORRECT iff the margin > 0."""
    out = {"rescues": 0, "losses": 0, "wrong_accepts": 0, "right_before": 0, "right_after": 0}
    for a, b, lab in zip(m0.tolist(), preds.tolist(), labels.tolist()):
        before, after = (a > 0) == lab, (b > 0) == lab
        out["right_before"] += int(before)
        out["right_after"] += int(after)
        out["rescues"] += int(after and not before)
        out["losses"] += int(before and not after)
        out["wrong_accepts"] += int((not lab) and b > 0)
    return out


def run_cv(X, H, c, t, labels, u0, fold_rows: dict, rates, B: float = CAP_B, steps: int = STEPS, log=None) -> dict:
    """All (rate, fold) fits: train on the other folds' groups, evaluate ONLY the post-projection step-`steps` state on the held-out fold. Returns
    {rate: {'fits': [...], 'eligible': bool, 'preds': tensor[n] or None, 'pooled_mse': float|None, 'errors': [...]}}."""
    import torch
    n = X.shape[0]
    res = {}
    for rate in sorted(rates):
        preds, fits, errors = torch.zeros(n, dtype=torch.float64), [], []
        for k in range(N_FOLDS):
            val = fold_rows[k]
            train = [i for kk in range(N_FOLDS) if kk != k for i in fold_rows[kk]]
            assert not set(train) & set(val)
            rec, uu, vv = fit_one(X, H, c, t, train, val, rate, u0, B, steps)
            rec["fold"] = k
            fits.append(rec)
            if log is not None:
                log(rec)
            if rec["status"] != "ok":
                errors.append({"fold": k, "error": rec["error"]})
            else:
                preds[val] = torch.tensor(rec["val_predictions"], dtype=torch.float64)
        eligible = not errors
        res[rate] = {"fits": fits, "eligible": eligible, "errors": errors, "preds": preds if eligible else None,
                     "pooled_mse": float(((preds - t) ** 2).mean()) if eligible else None}
    return res


# =========================================================================== BF16 reconstruction / cap (torch)
def reconstruct(W_bf16, u32, v32):
    """Delta32 = u[:,None]*v[None,:]; W32_new = W.float32 + Delta32 (separate ops, no FMA); W_new = W32_new.to(bf16)."""
    import torch
    delta32 = u32[:, None] * v32[None, :]
    w32 = W_bf16.to(torch.float32) + delta32
    return w32.to(torch.bfloat16)


def rounded_stats(W_bf16, W_new) -> dict:
    import torch
    D = W_new.to(torch.float32) - W_bf16.to(torch.float32)
    norm = float(torch.linalg.vector_norm(D.to(torch.float64)))
    src = float(torch.linalg.vector_norm(W_bf16.to(torch.float32).to(torch.float64)))
    return {"actual_norm": norm, "relative_norm": norm / src, "source_norm": src, "max_abs_delta": float(D.abs().max()),
            "changed_bf16_values": int((W_new != W_bf16).sum()), "total_values": int(W_bf16.numel())}


def scale_v(v_base, alpha: float):
    import torch
    return (v_base.to(torch.float64) * alpha).to(torch.float32)


def bisect_alpha(measure, B: float = CAP_B, iters: int = BISECT_ITERS) -> dict:
    """measure(alpha) -> actual rounded Frobenius norm. alpha=1 first; if its norm <= B accept it, else EXACTLY `iters` bisection steps on [0,1] with low=0 (feasible
    original) / high=1 (infeasible): feasible midpoint -> low, else high. Final alpha = low. The caller must re-form and require norm <= B without tolerance.
    Rounding can make norm non-monotone in alpha, so the result is a feasible endpoint, NOT the globally largest feasible alpha. No labels / margins are consulted."""
    trace = []

    def probe(alpha, phase, **kw):
        n = float(measure(alpha))
        if not math.isfinite(n):
            raise NonFinite(f"non-finite rounded norm at alpha={alpha!r}")
        trace.append({"phase": phase, "alpha": alpha, "actual_norm": n, "feasible": n <= B, **kw})
        return n <= B

    if probe(1.0, "alpha1"):
        return {"alpha": 1.0, "accepted_at_one": True, "bisection_iterations": 0, "trace": trace}
    low, high = 0.0, 1.0
    for i in range(iters):
        mid = (low + high) / 2.0
        if probe(mid, "bisection", iteration=i + 1, low=low, high=high):
            low = mid
        else:
            high = mid
    return {"alpha": low, "accepted_at_one": False, "bisection_iterations": iters, "final_low": low, "final_high": high, "trace": trace}


def require_not_noop(alpha: float, stats: dict) -> None:
    if alpha <= 0.0 or stats["changed_bf16_values"] == 0:
        raise ControlStop(f"degenerate no-op control (alpha={alpha!r}, changed BF16 values={stats['changed_bf16_values']}); stop, no artifact")


def merge_into_shard(tensors: dict, param: str, w_new) -> dict:
    new = dict(tensors)
    new[param] = w_new
    return new


def write_control_checkpoint(src, out, entry: dict, shard: str, param: str, w_new, expected_sha: str) -> dict:
    """Same proven pattern as judge_edit_001.do_materialize with a separate control identity: plain copies of every other file, ONE modified shard, independent re-read."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    src, out = Path(src), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; the control checkpoint directory must be new")
    src_before = jb.verify_model_dir(src, entry)
    with safe_open(str(src / shard), framework="pt", device="cpu") as f:
        meta = f.metadata()
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    if je.tensor_sha(w_new) != expected_sha:
        raise AssertionError("merged tensor hash differs from the expected patched hash")
    pre = je.verify_shard_equality(tensors, merge_into_shard(tensors, param, w_new), param)
    out.mkdir(parents=True, exist_ok=False)
    for name in sorted(entry["files"]):
        if name != shard:
            shutil.copyfile(src / name, out / name)
    save_file({k: x.contiguous() for k, x in merge_into_shard(tensors, param, w_new).items()}, str(out / shard), metadata=meta)
    with safe_open(str(out / shard), framework="pt", device="cpu") as f:
        new_meta = f.metadata()
        reread = {k: f.get_tensor(k) for k in f.keys()}
    post = je.verify_shard_equality(tensors, reread, param)
    if new_meta != meta:
        raise AssertionError("safetensors metadata was not preserved")
    if post["per_tensor"][param]["edited_sha256"] != expected_sha:
        raise AssertionError("saved control tensor hash differs from the expected hash")
    out_hashes = {p.name: jb.sha256_file(p) for p in sorted(out.iterdir())}
    if set(out_hashes) != set(entry["files"]):
        raise AssertionError("control directory file set differs from the base manifest file set")
    for name, want in src_before.items():
        if name != shard and out_hashes[name] != want:
            raise AssertionError(f"{name}: copied file differs from the source")
        if os.path.samefile(src / name, out / name):
            raise AssertionError(f"{name}: control file is the same file as the source (hard link / symlink)")
    if out_hashes[shard] == src_before[shard]:
        raise AssertionError("control shard is byte-identical to the source shard")
    if jb.verify_model_dir(src, entry) != src_before:
        raise AssertionError("source checkpoint changed during materialization")
    return {"modified_shard": shard, "source_file_sha256": src_before, "output_file_sha256": out_hashes, "changed_tensors": post["changed"],
            "per_tensor_in_modified_shard": post["per_tensor"], "safetensors_metadata": meta, "reread_param": reread[param],
            "unchanged_files_identical": sorted(n for n in out_hashes if n != shard), "pre_changed": pre["changed"]}


# =========================================================================== input loading
def read_slice(path, name: str, layer: int):
    """ONLY the layer slice of a [n, layers, dim] capture tensor (BF16)."""
    import torch
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        sl = f.get_slice(name)
        shape = list(sl.get_shape())
        t = sl[:, layer:layer + 1, :]
    if t.dtype != torch.bfloat16:
        raise AssertionError(f"{name} capture is {t.dtype}, expected bfloat16")
    return t.reshape(shape[0], shape[2]), shape


def read_direction(path):
    """output_direction ONLY (FP32). The learned input_gate of that file is never read, used to initialise, train, choose or constrain anything."""
    import torch
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        u = f.get_tensor("output_direction")
    if u.dtype != torch.float32 or tuple(u.shape) != (SHAPE[0],):
        raise AssertionError(f"output_direction is {u.dtype} {tuple(u.shape)}, expected float32 ({SHAPE[0]},)")
    return u.contiguous()


def head_direction(emb_rows_bf16, gamma_bf16):
    """c32 = (E_C - E_I) * gamma with separate FP32 subtraction and multiplication; c = c32.float64."""
    import torch
    e = emb_rows_bf16.to(torch.float32)
    c32 = (e[0] - e[1]) * gamma_bf16.to(torch.float32)
    return c32, c32.to(torch.float64)


def build_inputs(paths: dict, full_source_check: bool) -> dict:
    """Verify every pinned input and derive the frozen surrogate tensors. full_source_check additionally verifies EVERY source checkpoint file (BF16 manifest) and the
    original down_proj raw hash / norm; the fit phase relies on the freeze's recorded derived hashes instead."""
    import torch
    got = {k: jb.sha256_file(paths[k]) for k in PINNED}
    bad = [k for k in PINNED if got[k] != PINNED[k]]
    if bad:
        raise AssertionError(f"pinned input file hash differs: {bad}")
    inputs = json.loads(Path(paths["inputs_json"]).read_text(encoding="utf-8"))
    struct = validate_inputs(inputs, 64, PINNED)
    rows = inputs["row_manifest"]
    meta = json.loads(Path(paths["activations_meta"]).read_text(encoding="utf-8"))
    if meta.get("sha256") != PINNED["activations"] or meta.get("n_layers") != 36 or meta["layout"]["down_input"] != [256, 36, 11008] or meta["layout"]["block_output"] != [256, 36, 2048]:
        raise AssertionError("activation meta layout / hash differs from the frozen capture")
    if meta["dtypes"]["down_input"] != "torch.bfloat16" or meta["dtypes"]["block_output"] != "torch.bfloat16":
        raise AssertionError("captured down_input / block_output are not BF16")
    check_meta_rows(rows, meta["rows"])
    numeric = json.loads(Path(paths["numeric_manifest"]).read_text(encoding="utf-8"))
    if not contains_float(numeric, CAP_B):
        raise AssertionError("the candidate-2 numerical manifest does not contain the frozen cap B as an exact float (cap provenance not confirmed)")
    _, entry = jb.load_manifest_entry(paths["base_manifest"])
    src = Path(paths["source_dir"])
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if cfg.get("rms_norm_eps") != RMS_EPS or cfg.get("tie_word_embeddings") is not True or cfg.get("num_hidden_layers") != 36 or cfg.get("hidden_size") != SHAPE[0] \
            or cfg.get("intermediate_size") != SHAPE[1]:
        raise AssertionError("source config.json differs from Qwen2.5-3B (rms eps / tied embedding / layers / sizes)")
    src_files = jb.verify_model_dir(src, entry) if full_source_check else None
    X_bf, _ = read_slice(paths["activations"], "down_input", LAYER)
    H_bf, _ = read_slice(paths["activations"], "block_output", LAYER)
    emb = je.read_source(src, "model.embed_tokens.weight", rows=[TOK_CORRECT, TOK_INCORRECT])
    gamma = je.read_source(src, "model.norm.weight")
    c32, c = head_direction(emb, gamma)
    u32 = read_direction(paths["factors_file"])
    X, H = X_bf.to(torch.float64), H_bf.to(torch.float64)
    labels = torch.tensor([r["label_correct"] for r in rows], dtype=torch.bool)
    m0 = margin(H, c)
    t = frozen_targets(m0, labels)
    u0 = u32.to(torch.float64)
    out = {"paths": paths, "file_sha256": got, "inputs": inputs, "rows": rows, "structure": struct, "entry": entry, "source_file_sha256": src_files,
           "X": X, "H": H, "c": c, "m0": m0, "t": t, "labels": labels, "u0": u0, "u32": u32,
           "tensor_sha256": {"down_input_bf16": raw_sha(X_bf), "block_output_bf16": raw_sha(H_bf), "embedding_rows_bf16": raw_sha(emb), "final_norm_bf16": raw_sha(gamma),
                             "c32_fp32": raw_sha(c32), "u0_fp32": raw_sha(u32), "u0_fp64": raw_sha(u0), "v0_fp64": raw_sha(torch.zeros(SHAPE[1], dtype=torch.float64)),
                             "m0_fp64": raw_sha(m0), "targets_fp64": raw_sha(t)}}
    cos = float((u0 @ c) / (torch.linalg.vector_norm(u0) * torch.linalg.vector_norm(c)))
    out["diagnostics"] = {"u0_norm": float(torch.linalg.vector_norm(u0)), "c_norm": float(torch.linalg.vector_norm(c)), "cosine_u0_c": cos,
                          "baseline_margin_min": float(m0.min()), "baseline_margin_max": float(m0.max()),
                          "rows_already_safe": int((((m0 >= TARGET_MARGIN) & labels) | ((m0 <= -TARGET_MARGIN) & ~labels)).sum()),
                          "rows_target_changed": int((t != m0).sum())}
    if not (cos > 0.999):                            # operational integrity: output_direction must BE the normalized head/norm direction (wrong file otherwise)
        raise AssertionError(f"output_direction is not parallel to the head/norm direction (cosine {cos})")
    if full_source_check:
        W = je.read_source(src, PARAM)
        if tuple(W.shape) != SHAPE or W.dtype != torch.bfloat16 or je.tensor_sha(W) != SOURCE_PARAM_SHA:
            raise AssertionError("original down_proj weight differs from the pinned tensor")
        nrm = float(torch.linalg.vector_norm(W.to(torch.float32).to(torch.float64)))
        out["diagnostics"]["source_norm_measured"] = nrm
        if abs(nrm - SOURCE_NORM) > 1e-9 * SOURCE_NORM or abs(CAP_B / SOURCE_NORM - CAP_RATIO) > 1e-12:
            raise AssertionError(f"source norm {nrm} / cap ratio differ from the frozen values")
    return out


# =========================================================================== phase: freeze
def paths_from_args(a) -> dict:
    return {"inputs_json": a.inputs_json, "activations": a.activations, "activations_meta": a.activations_meta, "split": a.split, "base_manifest": a.base_manifest,
            "numeric_manifest": a.numeric_manifest, "factors_file": a.factors_file, "source_dir": a.source_dir}


def do_freeze(a) -> int:
    run = Path(a.run_dir)
    if run.exists():
        raise FileExistsError(f"{run} exists; freeze creates the NEW control run directory")
    import torch
    cost = Cost()
    setup_cpu(torch)
    d = build_inputs(paths_from_args(a), True)
    run.mkdir(parents=True)
    extra = {n: {"path": str(p), "sha256": jb.sha256_file(p)} for n, p in (("spec", a.spec_file), ("addendum", a.addendum_file)) if p}
    rec = {"run_id": RUN_ID, "kind": "control_freeze", "status": "FROZEN_BEFORE_OPTIMIZATION", "created_unix": time.time(), "code": code_hashes(), "versions": versions(),
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "seed": SEED, "paths": d["paths"], "input_file_sha256": d["file_sha256"],
           "extra_spec_files": extra, "source_file_sha256": d["source_file_sha256"],
           "optimizer": {"class": "torch.optim.Adam", "kwargs": ADAM_KWARGS, "rates": list(RATES), "steps": STEPS, "full_batch": True, "folds": N_FOLDS,
                         "init": "u = candidate-2 output_direction (FP32->FP64), v = FP64 zeros; no warm start; input_gate never read"},
           "budget": {"fits": N_FOLDS * len(RATES) + 1, "steps_per_fit": STEPS, "total_steps": (N_FOLDS * len(RATES) + 1) * STEPS},
           "constants": {"cap_B": CAP_B, "cap_ratio": CAP_RATIO, "source_norm": SOURCE_NORM, "rms_eps": RMS_EPS, "target_margin": TARGET_MARGIN,
                         "tokens": [TOK_CORRECT, TOK_INCORRECT], "projection_roundoff": PROJECTION_ROUNDOFF, "bisection_iterations": BISECT_ITERS,
                         "fold_salt": FOLD_SALT, "arithmetic": ARITHMETIC},
           "folds": {"fold_rows": d["structure"]["fold_rows"], "fold_groups": d["structure"]["fold_groups"],
                     "group_order_is_rank_order": d["structure"]["group_order_is_rank_order"]},
           "tensor_sha256": d["tensor_sha256"], "diagnostics": d["diagnostics"], "baseline_margins": d["m0"].tolist(), "targets": d["t"].tolist(),
           "labels": d["labels"].tolist(), "cost": cost.snap()}
    sha = write_record(run / "control_freeze.json", rec)
    emit("control_frozen", run_dir=str(run), record_sha256=sha, tensor_sha256=d["tensor_sha256"], diagnostics=d["diagnostics"])
    return 0


def load_record(run: Path, name: str, expect=None) -> tuple:
    p = run / name
    sha = jb.sha256_file(p)
    check_seal(sha, expect, name)
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get("run_id") != RUN_ID:
        raise AssertionError(f"{name}: wrong run id")
    return rec, sha


def guarded(run: Path, name: str, fn) -> int:
    try:
        return fn()
    except BaseException as e:   # noqa: BLE001
        failed = run / f"{name}_failed.json"
        if not failed.exists():
            jb.write_new_json(failed, {"run_id": RUN_ID, "phase": name, "error": repr(e), "accepted_artifact": False, "finished_unix": time.time()})
        emit(f"{name}_failed", error=repr(e))
        raise


# =========================================================================== phase: fit
def do_fit(a) -> int:
    run = Path(a.run_dir)
    return guarded(run, "fit", lambda: _fit(a, run))


def _fit(a, run: Path) -> int:
    import torch
    from safetensors.torch import save_file
    for n in ("control_fit.json", "fit_log.jsonl", "cv_predictions.json", "fit_factors.safetensors"):
        new_file(run / n)
    frz, frz_sha = load_record(run, "control_freeze.json", a.expect_freeze_sha256)
    cost = Cost()
    setup_cpu(torch)
    if versions()["torch"] != frz["versions"]["torch"] or platform.python_version() != frz["versions"]["python"]:
        raise AssertionError("torch / python version differs from the frozen run")
    if frz["code"]["script_sha256"] != jb.sha256_file(__file__):
        raise AssertionError("judge_control_001.py changed since the freeze")
    d = build_inputs(frz["paths"], False)
    if d["tensor_sha256"] != frz["tensor_sha256"] or d["m0"].tolist() != frz["baseline_margins"] or d["t"].tolist() != frz["targets"] \
            or d["structure"]["fold_rows"] != {int(k): v for k, v in frz["folds"]["fold_rows"].items()}:
        raise AssertionError("inputs / targets / folds differ from the frozen record")
    log_f = open(run / "fit_log.jsonl", "x", encoding="utf-8")

    def log(rec):
        log_f.write(json.dumps(rec, default=str) + "\n")
        log_f.flush()
    try:
        X, H, c, t, labels, u0 = d["X"], d["H"], d["c"], d["t"], d["labels"], d["u0"]
        fold_rows = {int(k): v for k, v in frz["folds"]["fold_rows"].items()}
        cv = run_cv(X, H, c, t, labels, u0, fold_rows, RATES, CAP_B, STEPS, log)
        pooled = {r: cv[r]["pooled_mse"] for r in RATES}
        sel = select_rate(list(RATES), pooled)
        rate = sel["selected_rate"]
        final, uf, vf = fit_one(X, H, c, t, list(range(X.shape[0])), [], rate, u0, CAP_B, STEPS)
        final["fold"] = "final"
        log(final)
    finally:
        log_f.close()
    if final["status"] != "ok":
        raise ControlStop(f"the selected-rate final fit is non-finite: {final['error']}")
    u_base, v_base = uf.to(torch.float32).contiguous(), vf.to(torch.float32).contiguous()
    save_file({"output_direction": u_base, "input_gate": v_base}, str(run / "fit_factors.safetensors"))
    preds = {str(r): (cv[r]["preds"].tolist() if cv[r]["eligible"] else None) for r in RATES}
    (run / "cv_predictions.json").write_text(json.dumps({"order": "manifest row order (256)", "targets": d["t"].tolist(), "predictions_by_rate": preds}), encoding="utf-8")
    per_rate = {str(r): {"eligible": cv[r]["eligible"], "pooled_cv_mse": cv[r]["pooled_mse"], "errors": cv[r]["errors"],
                         "fold_val_mse": [f.get("val_mse") for f in cv[r]["fits"]], "fold_final_norms": [f.get("final_norm") for f in cv[r]["fits"]],
                         "fold_cpu_seconds": [f["cost"]["cpu_seconds"] for f in cv[r]["fits"]],
                         "oof_predictions_sha256": raw_sha(cv[r]["preds"]) if cv[r]["eligible"] else None,
                         "descriptive_label_counts_NOT_USED_FOR_SELECTION": descriptives(d["m0"], cv[r]["preds"], labels) if cv[r]["eligible"] else None}
                for r in RATES}
    n_steps = sum(len(f["steps"]) for r in RATES for f in cv[r]["fits"]) + len(final["steps"])
    rec = {"run_id": RUN_ID, "kind": "control_fit", "completed": True, "freeze_sha256": frz_sha, "code": code_hashes(), "versions": versions(), "selection": sel,
           "per_rate": per_rate, "final_fit": {k: v for k, v in final.items() if k != "steps"}, "final_trajectory_in": "fit_log.jsonl (line 17, fold='final')",
           "n_fits": 4 * len(RATES) + 1, "n_steps_executed": n_steps, "planned_steps": (N_FOLDS * len(RATES) + 1) * STEPS,
           "factor_sha256": {"output_direction_fp32": raw_sha(u_base), "input_gate_fp32": raw_sha(v_base), "u_fp64": final["final_u_fp64_sha256"], "v_fp64": final["final_v_fp64_sha256"]},
           "factors_file_sha256": jb.sha256_file(run / "fit_factors.safetensors"), "fit_log_sha256": jb.sha256_file(run / "fit_log.jsonl"),
           "cv_predictions_sha256": jb.sha256_file(run / "cv_predictions.json"), "final_projected_norm": final["final_norm"], "cap_B": CAP_B,
           "cost": cost.snap(), "cost_note": "measured CPU time/peak RSS of this 17-fit, 3,400-step program; not comparable by assertion to the original ridge search"}
    sha = write_record(run / "control_fit.json", rec)
    emit("control_fit_done", record_sha256=sha, selected_rate=rate, factors_file_sha256=rec["factors_file_sha256"], cost=rec["cost"])
    return 0


# =========================================================================== phase: cap
def load_fit_factors(run: Path, fit_rec: dict, expect_factors=None) -> tuple:
    import torch
    from safetensors import safe_open
    p = run / "fit_factors.safetensors"
    sha = jb.sha256_file(p)
    check_seal(sha, expect_factors, "fit_factors.safetensors")
    if sha != fit_rec["factors_file_sha256"]:
        raise AssertionError("fit_factors.safetensors differs from control_fit.json")
    with safe_open(str(p), framework="pt", device="cpu") as f:
        if sorted(f.keys()) != ["input_gate", "output_direction"]:
            raise AssertionError("fit factor file tensor names differ")
        u, v = f.get_tensor("output_direction"), f.get_tensor("input_gate")
    if u.dtype != torch.float32 or v.dtype != torch.float32 or tuple(u.shape) != (SHAPE[0],) or tuple(v.shape) != (SHAPE[1],) or not _finite(u, v):
        raise AssertionError("fit factors are not finite FP32 of the expected shapes")
    if raw_sha(u) != fit_rec["factor_sha256"]["output_direction_fp32"] or raw_sha(v) != fit_rec["factor_sha256"]["input_gate_fp32"]:
        raise AssertionError("fit factor tensor hashes differ from control_fit.json")
    return u.contiguous(), v.contiguous(), sha


def do_cap(a) -> int:
    run = Path(a.run_dir)
    return guarded(run, "cap", lambda: _cap(a, run))


def _cap(a, run: Path) -> int:
    import torch
    from safetensors.torch import save_file
    new_file(run / "control_cap.json")
    new_file(run / "control_factors.safetensors")
    cost = Cost()
    setup_cpu(torch)
    frz, frz_sha = load_record(run, "control_freeze.json", a.expect_freeze_sha256)
    fit, fit_sha = load_record(run, "control_fit.json", a.expect_fit_sha256)
    if fit.get("completed") is not True or fit["freeze_sha256"] != frz_sha:
        raise AssertionError("control_fit.json is not a completed fit of this freeze")
    u_base, v_base, ffile_sha = load_fit_factors(run, fit, a.expect_factors_sha256)
    src = Path(frz["paths"]["source_dir"])
    W = je.read_source(src, PARAM)
    if tuple(W.shape) != SHAPE or W.dtype != torch.bfloat16 or je.tensor_sha(W) != SOURCE_PARAM_SHA:
        raise AssertionError("original down_proj weight differs from the pinned tensor")
    res = bisect_alpha(lambda alpha: rounded_stats(W, reconstruct(W, u_base, scale_v(v_base, alpha)))["actual_norm"], CAP_B, BISECT_ITERS)
    alpha = res["alpha"]
    v_scaled = scale_v(v_base, alpha)
    w_new = reconstruct(W, u_base, v_scaled)
    stats = rounded_stats(W, w_new)
    if not stats["actual_norm"] <= CAP_B:                                                # NO additive tolerance
        raise ControlStop(f"final rounded norm {stats['actual_norm']!r} exceeds B {CAP_B!r}")
    require_not_noop(alpha, stats)
    expected_sha = je.tensor_sha(w_new)
    save_file({"output_direction": u_base, "input_gate": v_scaled.contiguous()}, str(run / "control_factors.safetensors"))
    rec = {"run_id": RUN_ID, "kind": "control_cap", "completed": True, "freeze_sha256": frz_sha, "fit_record_sha256": fit_sha, "fit_factors_file_sha256": ffile_sha,
           "selected_rate": fit["selection"]["selected_rate"], "code": code_hashes(), "versions": versions(), "arithmetic": ARITHMETIC,
           "alpha": alpha, "accepted_at_alpha_one": res["accepted_at_one"], "bisection_iterations": res["bisection_iterations"], "bisection_trace": res["trace"],
           "monotonicity_note": "BF16 rounding can make norm non-monotone in alpha: alpha is a feasible endpoint, not the globally largest feasible alpha",
           "cap_B": CAP_B, "stats": stats, "cap_respected_without_tolerance": stats["actual_norm"] <= CAP_B, "source_parameter_raw_sha256": SOURCE_PARAM_SHA,
           "expected_patched_parameter_raw_sha256": expected_sha,
           "factor_sha256": {"output_direction_u_base": raw_sha(u_base), "input_gate_v_base": raw_sha(v_base), "input_gate_v_scaled": raw_sha(v_scaled)},
           "control_factors_file_sha256": jb.sha256_file(run / "control_factors.safetensors"), "cost": cost.snap()}
    sha = write_record(run / "control_cap.json", rec)
    emit("control_cap_done", record_sha256=sha, alpha=alpha, actual_norm=stats["actual_norm"], expected_patched_parameter_raw_sha256=expected_sha,
         changed_bf16_values=stats["changed_bf16_values"], control_factors_file_sha256=rec["control_factors_file_sha256"])
    return 0


# =========================================================================== phase: materialize
def do_materialize(a) -> int:
    run = Path(a.run_dir)
    return guarded(run, "materialize", lambda: _materialize(a, run))


def _materialize(a, run: Path) -> int:
    import torch
    from safetensors import safe_open
    new_file(run / "control_materialization.json")
    out = Path(a.output_model_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; the control checkpoint directory must be new")
    cost = Cost()
    setup_cpu(torch)
    frz, frz_sha = load_record(run, "control_freeze.json", a.expect_freeze_sha256)
    cap, cap_sha = load_record(run, "control_cap.json", a.expect_cap_sha256)
    if cap.get("completed") is not True or cap["freeze_sha256"] != frz_sha:
        raise AssertionError("control_cap.json is not a completed cap of this freeze")
    fp = run / "control_factors.safetensors"
    fsha = jb.sha256_file(fp)
    check_seal(fsha, a.expect_factors_sha256, "control_factors.safetensors")
    if fsha != cap["control_factors_file_sha256"]:
        raise AssertionError("control_factors.safetensors differs from control_cap.json")
    with safe_open(str(fp), framework="pt", device="cpu") as f:
        if sorted(f.keys()) != ["input_gate", "output_direction"]:
            raise AssertionError("control factor file tensor names differ")
        u, v = f.get_tensor("output_direction").contiguous(), f.get_tensor("input_gate").contiguous()
    if raw_sha(u) != cap["factor_sha256"]["output_direction_u_base"] or raw_sha(v) != cap["factor_sha256"]["input_gate_v_scaled"]:
        raise AssertionError("control factor tensors differ from control_cap.json")
    src = Path(frz["paths"]["source_dir"])
    _, entry = jb.load_manifest_entry(frz["paths"]["base_manifest"])
    if jb.sha256_file(frz["paths"]["base_manifest"]) != PINNED["base_manifest"]:
        raise AssertionError("BF16 manifest differs from the pin")
    shard = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"][PARAM]
    W = je.read_source(src, PARAM)
    if je.tensor_sha(W) != SOURCE_PARAM_SHA:
        raise AssertionError("original down_proj weight differs from the pinned tensor")
    w_new = reconstruct(W, u, v)
    stats = rounded_stats(W, w_new)
    expected = cap["expected_patched_parameter_raw_sha256"]
    if je.tensor_sha(w_new) != expected or stats != cap["stats"] or not stats["actual_norm"] <= CAP_B:
        raise AssertionError("recomputed merge differs from control_cap.json or violates the cap")
    require_not_noop(cap["alpha"], stats)
    info = write_control_checkpoint(src, out, entry, shard, PARAM, w_new, expected)
    post = rounded_stats(W, info["reread_param"])                                    # independent recompute from what was SAVED
    if je.tensor_sha(info["reread_param"]) != expected or post != stats or not post["actual_norm"] <= CAP_B or info["changed_tensors"] != [PARAM]:
        raise AssertionError("saved control tensor differs from the capped expectation")
    rec = {"run_id": RUN_ID, "kind": "control_materialization", "completed": True, "freeze_sha256": frz_sha, "cap_record_sha256": cap_sha, "control_factors_file_sha256": fsha,
           "code": code_hashes(), "versions": versions(), "control_dir": str(out), "source_dir": str(src), "arithmetic": ARITHMETIC, "alpha": cap["alpha"],
           "selected_rate": cap["selected_rate"], "parameter": PARAM, "cap_B": CAP_B, "stats": post, "edited_param_sha256": je.tensor_sha(info["reread_param"]),
           "source_parameter_raw_sha256": SOURCE_PARAM_SHA, **{k: v2 for k, v2 in info.items() if k != "reread_param"}, "cost": cost.snap(),
           "no_deployment_dependencies": "dense BF16 checkpoint only; no optimizer state, factors, offsets, hooks or adapters are required"}
    sha = write_record(run / "control_materialization.json", rec)
    emit("control_materialized", record_sha256=sha, control_dir=str(out), edited_param_sha256=rec["edited_param_sha256"], stats=post)
    return 0


# =========================================================================== CLI
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("freeze")
    for n in ("inputs-json", "activations", "activations-meta", "split", "base-manifest", "numeric-manifest", "factors-file", "source-dir", "run-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--spec-file")
    s.add_argument("--addendum-file")
    s = sub.add_parser("fit")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--expect-freeze-sha256")
    s = sub.add_parser("cap")
    s.add_argument("--run-dir", required=True)
    for n in ("freeze", "fit", "factors"):
        s.add_argument(f"--expect-{n}-sha256", help="root-sealed sha256 (fit factors file for --expect-factors-sha256)")
    s = sub.add_parser("materialize")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--output-model-dir", required=True)
    for n in ("freeze", "cap", "factors"):
        s.add_argument(f"--expect-{n}-sha256", help="root-sealed sha256 (control_factors.safetensors for --expect-factors-sha256)")
    a = p.parse_args(argv)
    return {"freeze": do_freeze, "fit": do_fit, "cap": do_cap, "materialize": do_materialize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
