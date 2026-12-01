"""Pure J3 scale projection, STE, regularizer, Adam/coherence and schedule core."""
import hashlib
import json
import math

import torch

PROGRAMS = {
    "C_ADAM_0001": (1e-4, 0.0), "C_ADAM_0003": (3e-4, 0.0),
    "C_ADAM_0010": (1e-3, 0.0), "A_COHERENCE_025": (3e-4, 0.25),
    "A_COHERENCE_050": (3e-4, 0.50), "A_COHERENCE_075": (3e-4, 0.75),
}
EPS32 = torch.tensor(1e-8, dtype=torch.float32)  # test/display constant only


def _parent(parent):
    if not isinstance(parent, torch.Tensor):
        raise TypeError("parent must be a tensor")
    if parent.dtype != torch.float16:
        raise ValueError("parent must be FP16")
    if parent.ndim != 2 or parent.numel() == 0:
        raise ValueError("parent must be nonempty 2D [G,N]")
    if not bool(torch.all(torch.isfinite(parent))) or bool(torch.any(parent <= 0)):
        raise ValueError("parent scales must be positive finite nonzero FP16")
    return parent


def _adjust_lower(target, s0):
    dev = s0.device
    f16_min = torch.nextafter(torch.tensor(0.0, dtype=torch.float16, device=dev),
                              torch.tensor(float("inf"), dtype=torch.float16, device=dev))
    pos_inf = torch.tensor(float("inf"), dtype=torch.float16, device=dev)
    neg_inf = torch.tensor(-float("inf"), dtype=torch.float16, device=dev)
    cand = torch.maximum(target.to(torch.float16), f16_min)
    cond = 20.0 * cand.to(torch.float64) >= 19.0 * s0.to(torch.float64)
    for _ in range(8):
        if bool(torch.all(cond)):
            break
        cand = torch.where(cond, cand, torch.nextafter(cand, pos_inf))
        cond = 20.0 * cand.to(torch.float64) >= 19.0 * s0.to(torch.float64)
    prev = torch.nextafter(cand, neg_inf)
    prev_ok = 20.0 * prev.to(torch.float64) >= 19.0 * s0.to(torch.float64)
    for _ in range(8):
        if not bool(torch.any(prev_ok)):
            break
        cand = torch.where(prev_ok, prev, cand)
        prev = torch.nextafter(prev, neg_inf)
        prev_ok = 20.0 * prev.to(torch.float64) >= 19.0 * s0.to(torch.float64)
    return cand


def _adjust_upper(target, s0):
    dev = s0.device
    f16_max = torch.tensor(torch.finfo(torch.float16).max, dtype=torch.float16, device=dev)
    pos_inf = torch.tensor(float("inf"), dtype=torch.float16, device=dev)
    neg_inf = torch.tensor(-float("inf"), dtype=torch.float16, device=dev)
    cand = torch.minimum(target.to(torch.float16), f16_max)
    cond = 20.0 * cand.to(torch.float64) <= 21.0 * s0.to(torch.float64)
    for _ in range(8):
        if bool(torch.all(cond)):
            break
        cand = torch.where(cond, cand, torch.nextafter(cand, neg_inf))
        cond = 20.0 * cand.to(torch.float64) <= 21.0 * s0.to(torch.float64)
    nxt = torch.nextafter(cand, pos_inf)
    nxt_ok = 20.0 * nxt.to(torch.float64) <= 21.0 * s0.to(torch.float64)
    for _ in range(8):
        if not bool(torch.any(nxt_ok)):
            break
        cand = torch.where(nxt_ok, nxt, cand)
        nxt = torch.nextafter(nxt, pos_inf)
        nxt_ok = 20.0 * nxt.to(torch.float64) <= 21.0 * s0.to(torch.float64)
    return cand


def make_bounds(parent_fp16):
    """Exact feasible FP16 endpoints and FP32 latent bounds for 20L>=19s0,20U<=21s0."""
    s0 = _parent(parent_fp16)
    sd = s0.to(torch.float64)
    low_target = sd * (19.0 / 20.0)
    high_target = sd * (21.0 / 20.0)
    lo = _adjust_lower(low_target, s0)
    hi = _adjust_upper(high_target, s0)
    if bool(torch.any(20.0 * lo.to(torch.float64) < 19.0 * sd)):
        raise ValueError("lower endpoint feasibility failed")
    if bool(torch.any(20.0 * hi.to(torch.float64) > 21.0 * sd)):
        raise ValueError("upper endpoint feasibility failed")
    prev = torch.nextafter(lo, torch.tensor(-float("inf"), dtype=torch.float16,
                                             device=s0.device))
    nxt = torch.nextafter(hi, torch.tensor(float("inf"), dtype=torch.float16,
                                           device=s0.device))
    if bool(torch.any((prev > 0) & (20.0 * prev.to(torch.float64) >= 19.0 * sd))):
        raise ValueError("lower endpoint is not minimal")
    if bool(torch.any(torch.isfinite(nxt) & (20.0 * nxt.to(torch.float64) <= 21.0 * sd))):
        raise ValueError("upper endpoint is not maximal")
    if bool(torch.any(lo <= 0)) or bool(torch.any(~torch.isfinite(lo))) \
            or bool(torch.any(~torch.isfinite(hi))):
        raise ValueError("endpoint finite-positive postcondition failed")
    if bool(torch.any(lo > s0)) or bool(torch.any(hi < s0)):
        raise ValueError("parent is not inside the endpoint interval")
    alo = torch.log(lo.to(torch.float64) / sd).to(torch.float32)
    ahi = torch.log(hi.to(torch.float64) / sd).to(torch.float32)
    return {"L16": lo, "U16": hi, "alo": alo, "ahi": ahi,
            "a0": torch.zeros_like(s0, dtype=torch.float32)}


def _check_bounds_shape(parent, bounds):
    if not isinstance(bounds, dict) or set(bounds) != {"L16", "U16", "alo", "ahi", "a0"}:
        raise ValueError("bounds must contain exactly L16/U16/alo/ahi/a0")
    for key in ("L16", "U16"):
        value = bounds[key]
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float16
                or value.shape != parent.shape or value.device != parent.device):
            raise ValueError(f"bounds.{key} dtype/shape/device differs")
        if not bool(torch.all(torch.isfinite(value))) or bool(torch.any(value <= 0)):
            raise ValueError(f"bounds.{key} must be positive finite")
    for key in ("alo", "ahi", "a0"):
        value = bounds[key]
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                or value.shape != parent.shape or value.device != parent.device):
            raise ValueError(f"bounds.{key} dtype/shape/device differs")
        if not bool(torch.all(torch.isfinite(value))):
            raise ValueError(f"bounds.{key} must be finite")
    if bool(torch.any(bounds["L16"] > bounds["U16"])):
        raise ValueError("bounds L16 exceeds U16")
    if bool(torch.any(bounds["alo"] > bounds["ahi"])):
        raise ValueError("bounds alo exceeds ahi")
    if bool(torch.any(bounds["a0"] != 0)):
        raise ValueError("bounds a0 must be exactly zero")
    return bounds


def validate_bounds(parent_fp16, bounds):
    """Reject fabricated/wrong-parent bounds by exact endpoint recomputation."""
    parent = _parent(parent_fp16)
    _check_bounds_shape(parent, bounds)
    expected = make_bounds(parent)
    for key in ("L16", "U16", "alo", "ahi", "a0"):
        if not torch.equal(bounds[key], expected[key]):
            raise ValueError(f"bounds.{key} differs from exact parent endpoints")
    return True


class BoundBinding:
    """Initialization-validated parent/bounds pair for hot-path reuse."""
    __slots__ = ("parent", "bounds")

    def __init__(self, parent_fp16):
        parent = _parent(parent_fp16)
        self.parent = parent.detach().clone()
        self.bounds = make_bounds(parent)
        _check_bounds_shape(parent, self.bounds)


def make_bound_binding(parent_fp16):
    return BoundBinding(parent_fp16)


def _resolve_bounds(parent, bounds):
    if isinstance(bounds, BoundBinding):
        if (bounds.parent.shape != parent.shape or bounds.parent.device != parent.device
                or not torch.equal(bounds.parent, parent)):
            raise ValueError("bound binding does not belong to this exact parent")
        _check_bounds_shape(parent, bounds.bounds)
        return bounds.bounds
    if bounds is None:
        bounds = make_bounds(parent)
    validate_bounds(parent, bounds)
    return bounds


def _check_bounds_like(a, bounds):
    if not isinstance(bounds, dict) or set(bounds) != {"L16", "U16", "alo", "ahi", "a0"}:
        raise ValueError("bounds must contain exactly L16/U16/alo/ahi/a0")
    for key in ("L16", "U16"):
        value = bounds[key]
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float16
                or value.shape != a.shape or value.device != a.device):
            raise ValueError(f"bounds.{key} dtype/shape/device differs")
        if not bool(torch.all(torch.isfinite(value))) or bool(torch.any(value <= 0)):
            raise ValueError(f"bounds.{key} must be positive finite")
    if bool(torch.any(bounds["L16"] > bounds["U16"])):
        raise ValueError("bounds L16 exceeds U16")
    for key in ("alo", "ahi", "a0"):
        value = bounds[key]
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                or value.shape != a.shape or value.device != a.device):
            raise ValueError(f"bounds.{key} dtype/shape/device differs")
        if not bool(torch.all(torch.isfinite(value))):
            raise ValueError(f"bounds.{key} must be finite")
    if bool(torch.any(bounds["alo"] > bounds["ahi"])):
        raise ValueError("bounds alo exceeds ahi")
    if bool(torch.any(bounds["a0"] != 0)):
        raise ValueError("bounds a0 must be exactly zero")
    return bounds


def _check_a(a, parent, bounds):
    if not isinstance(a, torch.Tensor) or a.dtype != torch.float32:
        raise ValueError("latent a must be FP32")
    if a.shape != parent.shape or a.device != parent.device:
        raise ValueError("latent a shape/device differs from parent")
    if not bool(torch.all(torch.isfinite(a))):
        raise ValueError("latent a must be finite")
    _check_bounds_shape(parent, bounds)
    if not bool(torch.all(a >= bounds["alo"])) or not bool(torch.all(a <= bounds["ahi"])):
        raise ValueError("latent a outside bounds")
    return a


def project_scale(parent_fp16, a_fp32, bounds=None):
    """Project FP32 latent to stored FP16 and effective BF16 FP32 values."""
    parent = _parent(parent_fp16)
    bounds = _resolve_bounds(parent, bounds)
    a = _check_a(a_fp32, parent, bounds)
    with torch.no_grad():
        p = parent.to(torch.float32) * torch.exp(a)
        s16 = p.to(torch.float16)
        s16 = torch.maximum(torch.minimum(s16, bounds["U16"]), bounds["L16"])
        effective = s16.to(torch.bfloat16).to(torch.float32)
    return {"p": p.detach(), "stored_fp16": s16.detach(),
            "effective_fp32": effective.detach()}


class _ScaleSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, lo, hi):
        s16 = p.to(torch.float16)
        s16 = torch.maximum(torch.minimum(s16, hi), lo)
        return s16.to(torch.bfloat16).to(torch.float32)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


class _StoredSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, lo, hi):
        s16 = p.to(torch.float16)
        s16 = torch.maximum(torch.minimum(s16, hi), lo)
        return s16.to(torch.float32)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


def ste_effective_scale(parent_fp16, a_fp32, bounds=None):
    """Exact two-cast forward, identity FP32 derivative through both quantizers."""
    parent = _parent(parent_fp16)
    bounds = _resolve_bounds(parent, bounds)
    a = _check_a(a_fp32, parent, bounds)
    p = parent.to(torch.float32) * torch.exp(a)
    return _ScaleSTE.apply(p, bounds["L16"], bounds["U16"])


def ste_stored_scale(parent_fp16, a_fp32, bounds=None):
    """Stored FP16 promoted to FP32 with identity FP32 derivative (for R)."""
    parent = _parent(parent_fp16)
    bounds = _resolve_bounds(parent, bounds)
    a = _check_a(a_fp32, parent, bounds)
    p = parent.to(torch.float32) * torch.exp(a)
    return _StoredSTE.apply(p, bounds["L16"], bounds["U16"])


def stored_scale_export(parent_fp16, a_fp32, bounds=None):
    """Detached stored FP16 export bytes; not a differentiable cast-back."""
    return project_scale(parent_fp16, a_fp32, bounds)["stored_fp16"].detach()


def clamp_latent(a_fp32, bounds):
    """Outside-autograd latent clamp after an optimizer step; no snapping."""
    if not isinstance(a_fp32, torch.Tensor) or a_fp32.dtype != torch.float32:
        raise ValueError("latent a must be FP32")
    if not bool(torch.all(torch.isfinite(a_fp32))):
        raise ValueError("latent a must be finite")
    if isinstance(bounds, BoundBinding):
        bounds = bounds.bounds
    _check_bounds_like(a_fp32, bounds)
    with torch.no_grad():
        out = torch.maximum(torch.minimum(a_fp32, bounds["ahi"]), bounds["alo"])
    return out.detach()


def _named_pair(stored, parent):
    if not isinstance(stored, dict) or not isinstance(parent, dict):
        raise ValueError("named maps must be dicts")
    if set(stored) != set(parent) or not stored:
        raise ValueError("named maps must have identical nonempty names")
    total, device = 0, None
    for name in sorted(parent):
        p = _parent(parent[name])
        s = stored[name]
        if not isinstance(s, torch.Tensor) or s.dtype != torch.float32:
            raise ValueError(f"{name}: stored values must be FP32")
        if s.shape != p.shape or s.device != p.device:
            raise ValueError(f"{name}: stored shape/device differs")
        if device is None:
            device = p.device
        elif p.device != device:
            raise ValueError("named maps mix devices")
        if not bool(torch.all(torch.isfinite(s))):
            raise ValueError(f"{name}: stored finite differs")
        if bool(torch.any(s <= 0)):
            raise ValueError(f"{name}: stored must be positive")
        total += s.numel()
    return total, device


def regularizer(named_stored_ste_fp32, named_parent_fp16):
    """FP32 R=(1/M) sum_tensors sum log(s16/s0)^2, lexicographic names."""
    total, device = _named_pair(named_stored_ste_fp32, named_parent_fp16)
    acc = torch.zeros((), dtype=torch.float32, device=device)
    for name in sorted(named_parent_fp16):
        ratio = named_stored_ste_fp32[name] / named_parent_fp16[name].to(torch.float32)
        acc = acc + torch.sum(torch.log(ratio) ** 2, dtype=torch.float32)
    return acc / float(total)


def regularizer_fp64(named_stored_ste_fp32, named_parent_fp16):
    """Independent FP64 diagnostic of the same actual stored values."""
    total, _ = _named_pair(named_stored_ste_fp32, named_parent_fp16)
    acc = 0.0
    for name in sorted(named_parent_fp16):
        ratio = (named_stored_ste_fp32[name].to(torch.float64)
                 / named_parent_fp16[name].to(torch.float64))
        acc += float(torch.sum(torch.log(ratio) ** 2, dtype=torch.float64))
    return acc / float(total)


def _program(program_id):
    if program_id not in PROGRAMS:
        raise ValueError("unknown closed program ID")
    return PROGRAMS[program_id]


def _named_state(named):
    if not isinstance(named, dict) or not named:
        raise ValueError("named state must be a nonempty dict")
    names, device = set(named), None
    for name, value in named.items():
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise ValueError(f"{name}: state must be FP32")
        if value.ndim != 2 or value.numel() == 0:
            raise ValueError(f"{name}: state must be 2D")
        if device is None:
            device = value.device
        elif value.device != device:
            raise ValueError("named state mixes devices")
        if not bool(torch.all(torch.isfinite(value))):
            raise ValueError(f"{name}: state must be finite")
    return names, device


def coherence_projection(u):
    """P(U)[g,n]=mean_n U + mean_g U - mean_all U, per tensor, FP32."""
    if not isinstance(u, torch.Tensor) or u.dtype != torch.float32 or u.ndim != 2:
        raise ValueError("coherence input must be a 2D FP32 tensor")
    return (torch.mean(u, dim=1, keepdim=True)
            + torch.mean(u, dim=0, keepdim=True) - torch.mean(u))


def adam_coherence_step(named_a, named_m, named_v, named_g, step, program_id, bounds):
    """One explicit FP32 Adam/coherence update for the six frozen programs."""
    if type(step) is not int or not 1 <= step <= 256:
        raise ValueError("step must be integer 1..256")
    lr, alpha = _program(program_id)
    if isinstance(bounds, BoundBinding):
        bounds = bounds.bounds
    names, device = _named_state(named_a)
    for label, named in (("m", named_m), ("v", named_v), ("g", named_g)):
        other_names, other_device = _named_state(named)
        if other_names != names or other_device != device:
            raise ValueError(f"{label} names/device differ")
        for name in names:
            if named[name].shape != named_a[name].shape:
                raise ValueError(f"{name}: {label} shape differs")
    for name in names:
        _check_bounds_like(named_a[name], bounds[name])
    c1 = torch.tensor(1.0 - 0.9 ** step, dtype=torch.float32, device=device)
    c2 = torch.tensor(1.0 - 0.999 ** step, dtype=torch.float32, device=device)
    eps = torch.tensor(1e-8, dtype=torch.float32, device=device)
    out_a, out_m, out_v, out_u = {}, {}, {}, {}
    out_p, out_d, out_update = {}, {}, {}
    with torch.no_grad():
        for name in sorted(names):
            a, m, v, g = (named_a[name], named_m[name], named_v[name], named_g[name])
            if bool(torch.any(v < 0)):
                raise ValueError(f"{name}: input Adam v is negative")
            nm = 0.9 * m + 0.1 * g
            nv = 0.999 * v + 0.001 * (g * g)
            if not bool(torch.all(torch.isfinite(nm))) or not bool(torch.all(torch.isfinite(nv))):
                raise ValueError(f"{name}: Adam state update is nonfinite")
            if bool(torch.any(nv < 0)):
                raise ValueError(f"{name}: Adam v became negative")
            u = (nm / c1) / (torch.sqrt(nv / c2) + eps)
            if not bool(torch.all(torch.isfinite(u))):
                raise ValueError(f"{name}: preconditioned U is nonfinite")
            p = coherence_projection(u)
            if not bool(torch.all(torch.isfinite(p))):
                raise ValueError(f"{name}: coherence P is nonfinite")
            update = u if alpha == 0.0 else (1.0 - alpha) * u + alpha * p
            if not bool(torch.all(torch.isfinite(update))):
                raise ValueError(f"{name}: coherence D/update is nonfinite")
            na = a - lr * update
            if not bool(torch.all(torch.isfinite(na))):
                raise ValueError(f"{name}: pre-clamp latent is nonfinite")
            out_a[name] = torch.maximum(torch.minimum(na, bounds[name]["ahi"]),
                                        bounds[name]["alo"])
            if not bool(torch.all(torch.isfinite(out_a[name]))):
                raise ValueError(f"{name}: updated latent is nonfinite")
            out_m[name], out_v[name], out_u[name] = nm, nv, u
            out_p[name], out_d[name], out_update[name] = p, update, update
    for named in (out_a, out_m, out_v, out_u, out_p, out_d, out_update):
        for value in named.values():
            value.detach_()
    return {"a": out_a, "m": out_m, "v": out_v, "U": out_u,
            "P": out_p, "D": out_d, "update": out_update,
            "step": step, "program_id": program_id, "lr": lr, "alpha": alpha}


def make_schedule(rows):
    """Frozen 1200-row cyclic order and compact 2048-ID schedule hash."""
    if not isinstance(rows, list) or len(rows) != 1200:
        raise ValueError("schedule requires exactly 1200 rows")
    seen, groups = set(), {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("schedule row must be an object")
        item_id, problem_id = row.get("item_id"), row.get("problem_id")
        variant = row.get("variant_index")
        if (not isinstance(item_id, str) or not isinstance(problem_id, str)
                or type(variant) is not int or not 1 <= variant <= 6):
            raise ValueError("schedule row fields are invalid")
        if item_id != problem_id + "|v" + str(variant) or item_id in seen:
            raise ValueError("schedule item_id identity/duplicate differs")
        seen.add(item_id)
        groups.setdefault(problem_id, set()).add(variant)
    if len(groups) != 200 or any(v != set(range(1, 7)) for v in groups.values()):
        raise ValueError("schedule requires 200 complete variant groups")
    def key(row):
        raw = ("direct-int4-judge-001|fit-order|" + row["item_id"]).encode("utf-8")
        return (hashlib.sha256(raw).digest(), row["item_id"])
    ordered = sorted(rows, key=key)
    ids = [ordered[(8 * t + j) % 1200]["item_id"] for t in range(256) for j in range(8)]
    if len(ids) != 2048 or len(set(ids)) != 1200:
        raise ValueError("schedule exposure construction differs")
    compact = json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return {"ordered": [r["item_id"] for r in ordered], "schedule_ids": ids,
            "sha256": hashlib.sha256(compact).hexdigest()}
