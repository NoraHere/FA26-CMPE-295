"""Pure custom-autograd GPTQv2 quantized linear for the fixed J3 pilot."""
import torch
import torch.nn.functional as F

CHUNK_N = 128
GROUP = 128


def _validate(x, e, qweight, qzeros, g_idx, bias):
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16")
    if x.ndim < 1 or x.shape[-1] <= 0:
        raise ValueError("x must have a nonempty last dimension")
    if not bool(torch.all(torch.isfinite(x))):
        raise ValueError("x must be finite")
    if not isinstance(e, torch.Tensor) or e.dtype != torch.float32:
        raise ValueError("e must be FP32")
    if e.ndim != 2 or e.numel() == 0 or not bool(torch.all(torch.isfinite(e))):
        raise ValueError("e must be nonempty finite 2D FP32")
    if bool(torch.any(e <= 0)):
        raise ValueError("e must be positive")
    for name, value, dtype in (("qweight", qweight, torch.int32),
                               ("qzeros", qzeros, torch.int32)):
        if not isinstance(value, torch.Tensor) or value.dtype != dtype:
            raise ValueError(f"{name} must be int32")
    if not isinstance(g_idx, torch.Tensor) or g_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("g_idx must be int32/int64")
    if g_idx.ndim != 1:
        raise ValueError("g_idx must be 1D")
    k = x.shape[-1]
    if k % GROUP or k <= 0:
        raise ValueError("K must be divisible by 128")
    if qweight.ndim != 2 or qweight.shape[0] != k // 8 or qweight.shape[1] <= 0:
        raise ValueError("qweight must be [K/8,N]")
    n = qweight.shape[1]
    if n % 64:
        raise ValueError("N must be divisible by 64")
    if e.shape != (k // GROUP, n):
        raise ValueError("e must be [K/128,N]")
    if qzeros.shape != (k // GROUP, n // 8):
        raise ValueError("qzeros must be [K/128,N/8]")
    if g_idx.numel() != k:
        raise ValueError("g_idx length must equal K")
    if not torch.equal(g_idx.to(torch.int64), torch.arange(k, device=g_idx.device) // GROUP):
        raise ValueError("this pilot requires proven g_idx == floor(k/128)")
    shifts = torch.arange(0, 32, 4, device=qzeros.device, dtype=torch.int64)
    if not bool(torch.all(((qzeros.to(torch.int64)[..., None] >> shifts) & 15) == 8)):
        raise ValueError("this pilot requires every packed zero nibble to be 8")
    if x.device != e.device or x.device != qweight.device or x.device != qzeros.device \
            or x.device != g_idx.device:
        raise ValueError("x/e/packed metadata devices differ")
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.dtype != torch.bfloat16:
            raise ValueError("bias must be BF16 or None")
        if bias.shape != (n,) or bias.device != x.device:
            raise ValueError("bias shape/device differs")
        if not bool(torch.all(torch.isfinite(bias))):
            raise ValueError("bias must be finite")
    return k, n


def _decode_chunk(e, qweight, qzeros, g_idx, n0, n1):
    k = g_idx.numel()
    rows = torch.arange(k, device=e.device)
    cols = torch.arange(n0, n1, device=e.device)
    gidx64 = g_idx.to(torch.int64)
    code = (qweight[:, n0:n1].index_select(0, rows // 8)
            >> (4 * (rows % 8))[:, None]) & 15
    w0 = n0 // 8
    w1 = (n1 - 1) // 8 + 1
    zero_words = qzeros[:, w0:w1].index_select(0, gidx64)
    zero = (zero_words[:, cols // 8 - w0]
            >> (4 * (cols % 8))[None, :]) & 15
    delta = code - zero
    scale = e[:, n0:n1].index_select(0, gidx64)
    weight = (scale * delta.to(torch.float32)).to(torch.bfloat16)
    return weight, delta


def _backward_fp32(flat, e, qweight, qzeros, g_idx, dy_f, n, k):
    dx = torch.zeros((flat.shape[0], k), dtype=torch.float32, device=flat.device)
    de = torch.zeros_like(e, dtype=torch.float32)
    x_f = flat.to(torch.float32)
    for n0 in range(0, n, CHUNK_N):
        n1 = min(n0 + CHUNK_N, n)
        weight, delta = _decode_chunk(e, qweight, qzeros, g_idx, n0, n1)
        dy_chunk = dy_f[:, n0:n1]
        dw = dy_chunk.t() @ x_f
        dx += dy_chunk @ weight.to(torch.float32).t()
        for g in range(e.shape[0]):
            ks = slice(g * GROUP, (g + 1) * GROUP)
            de[g, n0:n1] += torch.sum(
                dw[:, ks] * delta[ks, :].to(torch.float32).t(), dim=1)
    if not bool(torch.all(torch.isfinite(dx))) or not bool(torch.all(torch.isfinite(de))):
        raise ValueError("nonfinite quant-linear gradients")
    return dx, de


def quant_linear_backward_fp32(x, e, qweight, qzeros, g_idx, bias, grad_output):
    """Diagnostic FP32 dx/de before the BF16 input-gradient cast."""
    k, n = _validate(x, e, qweight, qzeros, g_idx, bias)
    if grad_output.dtype != torch.bfloat16 or grad_output.shape != (*x.shape[:-1], n):
        raise ValueError("grad_output dtype/shape differs")
    if grad_output.device != x.device:
        raise ValueError("grad_output device differs")
    if not bool(torch.all(torch.isfinite(grad_output))):
        raise ValueError("grad_output must be finite")
    return _backward_fp32(x.reshape(-1, k), e, qweight, qzeros, g_idx,
                          grad_output.reshape(-1, n).to(torch.float32), n, k)


class _QuantLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, e, qweight, qzeros, g_idx, bias):
        k, n = _validate(x, e, qweight, qzeros, g_idx, bias)
        shape = x.shape
        flat = x.reshape(-1, k)
        weight = torch.empty((n, k), dtype=torch.bfloat16, device=x.device)
        for n0 in range(0, n, CHUNK_N):
            n1 = min(n0 + CHUNK_N, n)
            block, _ = _decode_chunk(e, qweight, qzeros, g_idx, n0, n1)
            weight[n0:n1] = block.t()
        if bias is None:
            out = F.linear(flat, weight, bias).reshape(*shape[:-1], n)
        else:
            product = F.linear(flat, weight, None)
            out = (product + bias).reshape(*shape[:-1], n)
        ctx.save_for_backward(flat, e, qweight, qzeros, g_idx)
        ctx.input_shape = shape
        ctx.n = n
        ctx.k = k
        return out

    @staticmethod
    def backward(ctx, grad_output):
        flat, e, qweight, qzeros, g_idx = ctx.saved_tensors
        if grad_output.dtype != torch.bfloat16:
            raise ValueError("output gradient must be BF16")
        if grad_output.device != flat.device:
            raise ValueError("output gradient device differs")
        if not bool(torch.all(torch.isfinite(grad_output))):
            raise ValueError("output gradient must be finite")
        dy_f = grad_output.reshape(-1, ctx.n).to(torch.float32)
        dx, de = _backward_fp32(flat, e, qweight, qzeros, g_idx,
                                dy_f, ctx.n, ctx.k)
        return dx.to(flat.dtype).view(ctx.input_shape), de, None, None, None, None


def quant_linear(x, e, qweight, qzeros, g_idx, bias=None):
    """BF16 x[...,K] through frozen packed GPTQv2 weights; FP32 e[G,N]."""
    return _QuantLinear.apply(x, e, qweight, qzeros, g_idx, bias)
