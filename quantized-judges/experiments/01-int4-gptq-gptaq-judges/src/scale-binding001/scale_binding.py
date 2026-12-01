"""Pure canonical GPTQv2 / Marlin scale binding and STE engineering seams."""
import torch

P64 = tuple(i + 8 * j for i in range(8) for j in range(8))
_INV_P64 = tuple(sorted(range(64), key=P64.__getitem__))


def _cpu_tensor(value, label):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor")
    if value.device.type != "cpu":
        raise ValueError(f"{label} must be CPU")
    return value


def _canonical_shapes(qweight, qzeros, scales, g_idx, group_size):
    qweight = _cpu_tensor(qweight, "qweight")
    qzeros = _cpu_tensor(qzeros, "qzeros")
    scales = _cpu_tensor(scales, "scales")
    g_idx = _cpu_tensor(g_idx, "g_idx")
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise ValueError("qweight/qzeros must be int32")
    if g_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("g_idx must be int32/int64")
    if not scales.is_floating_point():
        raise ValueError("scales must be floating point")
    if type(group_size) is not int or group_size <= 0 or group_size % 8:
        raise ValueError("group_size must be a positive multiple of 8")
    if qweight.ndim != 2 or scales.ndim != 2 or qzeros.ndim != 2 or g_idx.ndim != 1:
        raise ValueError("canonical tensors have unexpected rank")
    k8, n = qweight.shape
    if k8 <= 0 or n <= 0 or n % 8:
        raise ValueError("qweight shape must be [K/8,N] with N divisible by 8")
    k = k8 * 8
    if k % group_size:
        raise ValueError("K must be divisible by group_size")
    if g_idx.numel() != k:
        raise ValueError("g_idx length must equal K")
    if qzeros.shape != (k // group_size, n // 8):
        raise ValueError("qzeros must be [K/group_size,N/8]")
    if scales.shape != (k // group_size, n):
        raise ValueError("scales must be [K/group_size,N]")
    if bool(torch.any(g_idx < 0)) or bool(torch.any(g_idx >= k // group_size)):
        raise ValueError("g_idx group index out of bounds")
    return qweight, qzeros, scales, g_idx, k, n, group_size


def decode_canonical(qweight, qzeros, scales, g_idx, group_size=128):
    """Decode GPTQv2 packed nibbles with the declared scale dtype, no +1."""
    qweight, qzeros, scales, g_idx, k, n, group_size = _canonical_shapes(
        qweight, qzeros, scales, g_idx, group_size)
    rows = torch.arange(k, device="cpu")
    cols = torch.arange(n, device="cpu")
    gidx64 = g_idx.to(torch.int64)
    code = (qweight.index_select(0, rows // 8) >> (4 * (rows % 8))[:, None]) & 15
    zero_rows = qzeros.index_select(0, gidx64)
    zero = (zero_rows[:, cols // 8] >> (4 * (cols % 8))[None, :]) & 15
    scale_rows = scales.index_select(0, gidx64)
    values = scale_rows[:, cols]
    delta = (code - zero).to(dtype=scales.dtype)
    return values * delta


def validate_symmetric_layout(qweight, qzeros, scales, g_idx, group_size=128):
    """Prove source g_idx is floor(k/group) and every packed zero nibble is 8."""
    qweight, qzeros, scales, g_idx, k, n, group_size = _canonical_shapes(
        qweight, qzeros, scales, g_idx, group_size)
    expected = torch.arange(k, device="cpu", dtype=g_idx.dtype) // group_size
    if not torch.equal(g_idx, expected):
        return False
    shifts = torch.arange(0, 32, 4, device="cpu", dtype=torch.int64)
    nibbles = (qzeros.to(torch.int64)[..., None] >> shifts) & 15
    return bool(torch.all(nibbles == 8))


def _validate_group_scales(scales):
    scales = _cpu_tensor(scales, "scales")
    if not scales.is_floating_point() or scales.ndim != 2:
        raise ValueError("group scales must be a 2D floating tensor")
    if scales.shape[0] <= 0 or scales.shape[1] <= 0 or scales.shape[1] % 64:
        raise ValueError("group scales require N divisible by 64 and nonempty rows")
    return scales


def canonical_to_marlin_group_scales(scales):
    """Canonical [K/group,N] -> Marlin P64-permuted [K/group,N]."""
    scales = _validate_group_scales(scales)
    rows, n = scales.shape
    return scales.reshape(-1, 64)[:, list(P64)].reshape(rows, n)


def marlin_to_canonical_group_scales(scales):
    """Inverse of the independent P64 permutation (argsort(P64))."""
    scales = _validate_group_scales(scales)
    rows, n = scales.shape
    return scales.reshape(-1, 64)[:, list(_INV_P64)].reshape(rows, n)


def _validate_proposal(proposed):
    proposed = _cpu_tensor(proposed, "proposed")
    if proposed.dtype != torch.float32:
        raise ValueError("proposed scale must be FP32")
    if not bool(torch.all(torch.isfinite(proposed))):
        raise ValueError("proposed scale must be finite")
    return proposed


def effective_scale_values(proposed):
    """Exact FP32(FP16(proposal)->BF16); never direct FP32->BF16."""
    proposed = _validate_proposal(proposed)
    with torch.no_grad():
        return proposed.to(torch.float16).to(torch.bfloat16).to(torch.float32)


class _EffectiveScaleSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, proposed):
        return effective_scale_values(proposed)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def ste_effective_scale_values(proposed):
    """Identity-STE through the two serialization casts; FP32 backward identity."""
    proposed = _validate_proposal(proposed)
    return _EffectiveScaleSTE.apply(proposed)


def _scale_pair(parent, stored):
    parent = _cpu_tensor(parent, "parent")
    stored = _cpu_tensor(stored, "stored")
    if parent.dtype != torch.float16 or stored.dtype != torch.float16:
        raise ValueError("scale pair must be FP16")
    if parent.shape != stored.shape:
        raise ValueError("scale pair shapes differ")
    for name, value in (("parent", parent), ("stored", stored)):
        if not bool(torch.all(torch.isfinite(value))):
            raise ValueError(f"{name} scale must be finite")
        if bool(torch.any(value == 0)):
            raise ValueError(f"{name} scale must be nonzero")
        if bool(torch.any(torch.signbit(value) != torch.signbit(parent))):
            raise ValueError(f"{name} scale changed sign")
    return parent, stored


def validate_stored_scales(parent_fp16, stored_fp16):
    """Finite/nonzero/sign-preserving and actual stored/parent ratio in [.95,1.05]."""
    parent, stored = _scale_pair(parent_fp16, stored_fp16)
    ratio = stored.to(torch.float32) / parent.to(torch.float32)
    outside = (ratio < 0.95) | (ratio > 1.05)
    return {"passed": not bool(torch.any(outside)),
            "ratio_min": float(torch.min(ratio)), "ratio_max": float(torch.max(ratio)),
            "outside_count": int(torch.sum(outside))}


def changed_scale_counts(parent_fp16, new_fp16):
    """Count raw stored FP16 and effective BF16 bit changes separately."""
    parent, new = _scale_pair(parent_fp16, new_fp16)
    stored_changed = parent.view(torch.int16) != new.view(torch.int16)
    effective_changed = (parent.to(torch.bfloat16).view(torch.int16)
                         != new.to(torch.bfloat16).view(torch.int16))
    ratio = new.to(torch.float32) / parent.to(torch.float32)
    return {"stored_changed": int(torch.sum(stored_changed)),
            "effective_changed": int(torch.sum(effective_changed)),
            "total": parent.numel(),
            "ratio_min": float(torch.min(ratio)), "ratio_max": float(torch.max(ratio))}
