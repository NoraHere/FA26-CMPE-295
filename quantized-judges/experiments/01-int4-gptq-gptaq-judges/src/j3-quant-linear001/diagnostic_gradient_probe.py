"""Standalone alternate-order diagnostic; NOT a qualification test."""
import argparse
import hashlib
import json

import torch
import torch.nn.functional as F

import quant_linear as q

RTOL, ATOL = 1e-5, 1e-6
SHAPES = ((128, 64), (256, 128), (128, 192), (256, 256))


def signed32(word):
    return word - (1 << 32) if word >= (1 << 31) else word


def pack(codes):
    k, n = codes.shape
    words = [[0] * n for _ in range(k // 8)]
    for i in range(k):
        for j in range(n):
            words[i // 8][j] |= int(codes[i, j]) << (4 * (i % 8))
    return torch.tensor([[signed32(w) for w in row] for row in words],
                        dtype=torch.int32)


def zeros8(n):
    word = 0
    for i in range(8):
        word |= 8 << (4 * i)
    return torch.full((n // 8,), signed32(word), dtype=torch.int32)


def fixture(k, n, seed):
    gen = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (k, n), generator=gen, dtype=torch.int32)
    qweight = pack(codes)
    qzeros = torch.stack([zeros8(n) for _ in range(k // 128)])
    g_idx = torch.arange(k, dtype=torch.int32) // 128
    e = torch.rand((k // 128, n), generator=gen, dtype=torch.float32) + 0.25
    x = torch.randn(2, k, generator=gen, dtype=torch.bfloat16)
    dy = torch.randn(2, n, generator=gen, dtype=torch.bfloat16)
    return codes, qweight, qzeros, g_idx, e, x, dy


def tensor_sha(t):
    raw = t.detach().cpu().contiguous()
    if raw.dtype == torch.bfloat16:
        raw = raw.view(torch.int16)
    elif raw.dtype == torch.float16:
        raw = raw.view(torch.int16)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def fp64_oracle(e, codes, x, dy):
    k, n = codes.shape
    w32 = (e.reshape(k // 128, 1, n)
           * (codes.to(torch.float32) - 8).reshape(k // 128, 128, n)).reshape(k, n)
    w = w32.to(torch.bfloat16).double()
    dW = dy.double().t() @ x.double()
    de = torch.zeros_like(e.double())
    for g in range(k // 128):
        ks = slice(g * 128, (g + 1) * 128)
        de[g] = torch.sum(dW[:, ks] * (codes[ks].double() - 8).t(), dim=1)
    dx = dy.double() @ w.t()
    return dx, de


def rounded_weight(e, codes):
    k, n = codes.shape
    w32 = (e.reshape(k // 128, 1, n)
           * (codes.to(torch.float32) - 8).reshape(k // 128, 128, n)).reshape(k, n)
    return w32.to(torch.bfloat16)


def broadcast_ref(e, codes, x, dy):
    k, n = codes.shape
    delta = codes.to(torch.float32) - 8
    er = e.detach().clone().requires_grad_(True)
    w = (er.reshape(k // 128, 1, n) * delta.reshape(k // 128, 128, n)).reshape(k, n)
    w_round = w.detach().to(torch.bfloat16).float()
    w_ste = w + (w_round - w).detach()
    xr = x.detach().float().requires_grad_(True)
    out = F.linear(xr, w_ste.t())
    (out * dy.float()).sum().backward()
    if er.grad is None or not bool(torch.all(torch.isfinite(er.grad))):
        raise RuntimeError("broadcast diagnostic did not reach/finite er.grad")
    return er.grad, xr.grad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tensor-out-dir")
    args = parser.parse_args()
    from pathlib import Path
    if Path(args.out).exists():
        raise FileExistsError(f"receipt already exists: {args.out}")
    tensor_dir = None
    if args.tensor_out_dir:
        tensor_dir = Path(args.tensor_out_dir)
        if tensor_dir.exists():
            raise FileExistsError(f"tensor output dir already exists: {tensor_dir}")
        tensor_dir.mkdir()
    torch.set_num_threads(4)
    cases = []
    for seed in range(295, 301):
        for k, n in SHAPES:
            codes, qweight, qzeros, g_idx, e, x, dy = fixture(k, n, seed)
            x.requires_grad_(True)
            e.requires_grad_(True)
            out = q.quant_linear(x, e, qweight, qzeros, g_idx)
            (out.float() * dy.float()).sum().backward()
            dx_fp32, de_fp32 = q.quant_linear_backward_fp32(
                x.detach(), e.detach(), qweight, qzeros, g_idx, None, dy)
            re, rx = broadcast_ref(e, codes, x, dy)
            de = (e.grad - re).abs()
            dx = (dx_fp32 - rx).abs()
            oracle_dx, oracle_de = fp64_oracle(e, codes, x, dy)
            prod_de_oracle = (de_fp32.double() - oracle_de).abs()
            prod_dx_oracle = (dx_fp32.double() - oracle_dx).abs()
            cases.append({
                "seed": seed, "K": k, "N": n,
                "tensor_sha256": {
                    "x": tensor_sha(x), "dy": tensor_sha(dy),
                    "codes": tensor_sha(codes), "e": tensor_sha(e)},
                "layout": {
                    "x_shape": list(x.shape), "x_stride": list(x.stride()),
                    "x_dtype": str(x.dtype), "x_contiguous": x.is_contiguous(),
                    "dy_shape": list(dy.shape), "dy_stride": list(dy.stride()),
                    "dy_dtype": str(dy.dtype), "dy_contiguous": dy.is_contiguous(),
                    "raw_endian": "little", "raw_hash_encoding": "int16/uint8"},
                "tensor_meta": {
                    "x": {"dtype": str(x.dtype), "shape": list(x.shape)},
                    "dy": {"dtype": str(dy.dtype), "shape": list(dy.shape)},
                    "codes": {"dtype": str(codes.dtype), "shape": list(codes.shape)},
                    "e": {"dtype": str(e.dtype), "shape": list(e.shape)},
                    "roundedW": {"dtype": "torch.bfloat16",
                                 "shape": [k, n]}},
                "de_max_abs": float(de.max()), "dx_max_abs": float(dx.max()),
                "de_failing_entries": int((de > ATOL + RTOL * re.abs()).sum()),
                "dx_failing_entries": int((dx > ATOL + RTOL * rx.abs()).sum()),
                "de_failing_indices": [[int(i), int(j)] for i, j in
                                       torch.nonzero(de > ATOL + RTOL * re.abs())[:10]],
                "dx_failing_indices": [[int(i), int(j)] for i, j in
                                       torch.nonzero(dx > ATOL + RTOL * rx.abs())[:10]],
                "de_at_tolerance": bool(torch.allclose(de_fp32, re, rtol=RTOL, atol=ATOL)),
                "dx_at_tolerance": bool(torch.allclose(dx_fp32, rx, rtol=RTOL, atol=ATOL)),
                "returned_dx_bf16_exact": bool(torch.equal(
                    x.grad, dx_fp32.to(torch.bfloat16))),
                "returned_dx_bf16_vs_explicit_cast_max_abs": float(
                    (x.grad.float() - dx_fp32.to(torch.bfloat16).float()).abs().max()),
                "production_dx_fp32_vs_broadcast_max_abs": float(dx.max()),
                "production_de_fp32_vs_broadcast_max_abs": float(de.max()),
                "production_de_vs_fp64_max_abs": float(prod_de_oracle.max()),
                "production_dx_vs_fp64_max_abs": float(prod_dx_oracle.max()),
                "broadcast_de_vs_fp64_max_abs": float((re.double() - oracle_de).abs().max()),
                "broadcast_dx_vs_fp64_max_abs": float((rx.double() - oracle_dx).abs().max()),
                "first_failing_stage": ("de" if not bool(torch.allclose(
                    de_fp32, re, rtol=RTOL, atol=ATOL)) else
                    ("dx" if not bool(torch.allclose(
                        dx_fp32, rx, rtol=RTOL, atol=ATOL)) else None)),
            })
            if tensor_dir is not None:
                from safetensors.torch import save_file
                save_file({"x": x.detach().cpu(), "dy": dy.detach().cpu(),
                           "codes": codes.cpu(), "e": e.detach().cpu(),
                           "roundedW": rounded_weight(e.detach(), codes).cpu(),
                           "ref_dx": rx.cpu(), "ref_de": re.cpu(),
                           "prod_dx_fp32": dx_fp32.cpu(), "prod_de_fp32": de_fp32.cpu()},
                          str(tensor_dir / f"case_{seed}_{k}_{n}.safetensors"))
    u = 2.0 ** -24
    r = 128.0
    gamma_r = r * u / (1.0 - r * u)
    from pathlib import Path
    source_sha = hashlib.sha256(Path(q.__file__).read_bytes()).hexdigest()
    test_path = Path(__file__).with_name("test_quant_linear.py")
    receipt = {"kind": "alternate_order_diagnostic_not_qualification",
               "tolerances": {"rtol": RTOL, "atol": ATOL},
               "threads": 4,
               "gamma_r": {"r": r, "u": u, "value": gamma_r,
                            "scope": "formula_only_not_a_validated_bound"},
               "source_sha256": source_sha,
               "test_sha256": (hashlib.sha256(test_path.read_bytes()).hexdigest()
                               if test_path.is_file() else None),
               "diagnostic_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "all_at_tolerance": all(c["de_at_tolerance"] and c["dx_at_tolerance"]
                                        for c in cases),
               "cases": cases}
    with open(args.out, "x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1, sort_keys=True)
    print(json.dumps({"all_at_tolerance": receipt["all_at_tolerance"],
                      "cases": len(cases)}, sort_keys=True))


if __name__ == "__main__":
    main()
