import unittest

import torch
import torch.nn.functional as F

import quant_linear as q


def signed32(word):
    return word - (1 << 32) if word >= (1 << 31) else word


def packed_zero(value=8):
    word = 0
    for i in range(8):
        word |= (value & 15) << (4 * i)
    return signed32(word)


def pack_codes(codes):
    k, n = codes.shape
    words = [[0] * n for _ in range(k // 8)]
    for i in range(k):
        for j in range(n):
            words[i // 8][j] |= int(codes[i, j]) << (4 * (i % 8))
    return torch.tensor([[signed32(w) for w in row] for row in words],
                        dtype=torch.int32)


def metadata(k, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (k, n), generator=g, dtype=torch.int32)
    qweight = pack_codes(codes)
    qzeros = torch.full((k // 128, n // 8), packed_zero(), dtype=torch.int32)
    g_idx = torch.arange(k, dtype=torch.int32) // 128
    e = (torch.rand((k // 128, n), generator=g, dtype=torch.float32) + 0.25)
    return codes, qweight, qzeros, g_idx, e


def ref_weight(e, codes, zeros_value=8):
    k, n = codes.shape
    delta = codes.to(torch.float32) - zeros_value
    return (e.reshape(k // 128, 1, n)
            * delta.reshape(k // 128, 128, n)).reshape(k, n)


class QuantLinearTest(unittest.TestCase):
    def test_forward_matches_independent_loop_decoder_and_bias_frozen(self):
        for k, n in ((128, 64), (256, 128), (128, 192), (128, 256)):
            codes, qweight, qzeros, g_idx, e = metadata(k, n, k + n)
            x = torch.randn(2, 3, k, dtype=torch.bfloat16)
            bias = torch.randn(n, dtype=torch.bfloat16)
            bias.requires_grad_(True)
            got = q.quant_linear(x, e, qweight, qzeros, g_idx, bias)
            weight = ref_weight(e, codes).to(torch.bfloat16)
            ref = F.linear(x.reshape(-1, k), weight.t().contiguous(), bias)
            self.assertEqual(got.shape, (2, 3, n))
            self.assertTrue(torch.equal(got.reshape(-1, n), ref))
            self.assertIsNone(bias.grad)

    def test_three_dimensional_backward_restores_input_shape(self):
        k, n = 128, 64
        codes, qweight, qzeros, g_idx, e = metadata(k, n, 21)
        x = torch.randn(2, 3, k, dtype=torch.bfloat16, requires_grad=True)
        out = q.quant_linear(x, e, qweight, qzeros, g_idx)
        out.float().pow(2).sum().backward()
        self.assertEqual(x.grad.shape, x.shape)
        self.assertTrue(bool(torch.any(x.grad != 0)))

    def test_noncontiguous_and_leading_dimensions(self):
        k, n = 128, 64
        codes, qweight, qzeros, g_idx, e = metadata(k, n, 4)
        x = torch.randn(2, 3, k, dtype=torch.bfloat16).transpose(0, 1)
        self.assertFalse(x.is_contiguous())
        got = q.quant_linear(x, e, qweight, qzeros, g_idx)
        ref = F.linear(x.reshape(-1, k), ref_weight(e, codes).to(torch.bfloat16).t())
        self.assertTrue(torch.equal(got.reshape(-1, n), ref))

    def _strict_contract_reference(self, x, e, codes, grad_out, bias):
        k, n = codes.shape
        flat = x.reshape(-1, k)
        dy = grad_out.reshape(-1, n).to(torch.float32)
        xf = flat.to(torch.float32)
        weight = ref_weight(e.detach(), codes).to(torch.bfloat16)
        dx = torch.zeros_like(xf)
        de = torch.zeros_like(e.detach())
        for n0 in range(0, n, q.CHUNK_N):
            n1 = min(n0 + q.CHUNK_N, n)
            values = weight[:, n0:n1].float()
            # dW/de reference: independent contiguous [Nblock,K] leaf.
            w_nk = values.t().contiguous().requires_grad_(True)
            x_leaf_dw = xf.clone().requires_grad_(True)
            b = None if bias is None else bias[n0:n1].detach().float()
            F.linear(x_leaf_dw, w_nk, b).backward(dy[:, n0:n1])
            dw = w_nk.grad
            for g in range(e.shape[0]):
                ks = slice(g * 128, (g + 1) * 128)
                de[g, n0:n1] += torch.sum(
                    dw[:, ks] * (codes[ks, n0:n1].to(torch.float32) - 8).t(), dim=1)
            # dx reference: separate canonical contiguous [K,Nblock] leaf,
            # F.linear with W.T and no contiguous() on the transpose.
            w_kn = values.contiguous().requires_grad_(True)
            x_leaf_dx = xf.clone().requires_grad_(True)
            self.assertTrue(torch.equal(w_nk.detach().t(), w_kn.detach()))
            F.linear(x_leaf_dx, w_kn.t(), b).backward(dy[:, n0:n1])
            dx = dx + x_leaf_dx.grad
        return dx, de

    def test_strict_contract_order_reference_all_seeds_and_shapes(self):
        shapes = ((128, 64), (256, 128), (128, 192), (256, 256))
        for seed in range(295, 301):
            for k, n in shapes:
                codes, qweight, qzeros, g_idx, e = metadata(k, n, seed)
                gen = torch.Generator().manual_seed(seed + k + n)
                x = torch.randn(2, k, generator=gen, dtype=torch.bfloat16)
                grad_out = torch.randn(2, n, generator=gen, dtype=torch.bfloat16)
                bias = None if seed % 2 else torch.randn(
                    n, generator=gen, dtype=torch.bfloat16)
                if bias is not None:
                    bias.requires_grad_(True)
                x.requires_grad_(True)
                e.requires_grad_(True)
                out = q.quant_linear(x, e, qweight, qzeros, g_idx, bias)
                (out.float() * grad_out.float()).sum().backward()
                if bias is not None:
                    self.assertIsNone(bias.grad)
                dx_fp32, de_fp32 = q.quant_linear_backward_fp32(
                    x.detach(), e.detach(), qweight, qzeros, g_idx, bias, grad_out)
                want_dx, want_de = self._strict_contract_reference(
                    x.detach(), e.detach(), codes, grad_out, bias)
                self.assertTrue(torch.allclose(de_fp32, want_de, rtol=1e-5, atol=1e-6),
                                (seed, k, n, "de"))
                self.assertTrue(torch.allclose(e.grad, want_de, rtol=1e-5, atol=1e-6),
                                (seed, k, n, "egrad"))
                self.assertTrue(torch.allclose(dx_fp32, want_dx, rtol=1e-5, atol=1e-6),
                                (seed, k, n, "dx"))
                self.assertTrue(torch.equal(x.grad, dx_fp32.to(torch.bfloat16)))
                if bias is not None:
                    self.assertIsNone(bias.grad)
                self.assertTrue(bool(torch.any(x.grad != 0)))
                self.assertTrue(bool(torch.any(e.grad != 0)))

    def test_dyadic_exact_and_fp64_oracle(self):
        k, n = 256, 192
        codes = torch.tensor([[(i + j) % 3 + 7 for j in range(n)] for i in range(k)],
                             dtype=torch.int32)  # q-z in {-1,0,+1}
        qweight = pack_codes(codes)
        qzeros = torch.full((2, n // 8), packed_zero(), dtype=torch.int32)
        g_idx = torch.arange(k, dtype=torch.int32) // 128
        e = torch.tensor([[1.0, 2.0, 0.5, 4.0] * (n // 4),
                          [0.25, 0.5, 1.0, 2.0] * (n // 4)], dtype=torch.float32)
        x = torch.tensor([[1.0, -1.0, 2.0, 0.5] * (k // 4),
                          [0.5, 2.0, -1.0, 1.0] * (k // 4)], dtype=torch.bfloat16)
        dy = torch.tensor([[1.0, -2.0, 0.5, 0.25] * (n // 4),
                           [0.25, 0.5, -1.0, 2.0] * (n // 4)], dtype=torch.bfloat16)
        dx, de = q.quant_linear_backward_fp32(
            x, e, qweight, qzeros, g_idx, None, dy)
        want_dx, want_de = self._strict_contract_reference(x, e, codes, dy, None)
        self.assertTrue(torch.equal(de, want_de))
        self.assertTrue(torch.equal(dx, want_dx))
        w64 = (e.double().reshape(2, 1, n)
               * (codes.double() - 8).reshape(2, 128, n)).reshape(k, n)
        dW64 = dy.double().t() @ x.double()
        de64 = torch.zeros_like(e.double())
        for g in range(2):
            ks = slice(g * 128, (g + 1) * 128)
            de64[g] = torch.sum(dW64[:, ks] * (codes[ks].double() - 8).t(), dim=1)
        dx64 = dy.double() @ w64.t()
        self.assertTrue(torch.equal(de, de64.float()))
        self.assertTrue(torch.equal(dx, dx64.float()))

    def test_composed_quant_linears_and_nonlinearity(self):
        k, n = 128, 128
        c1, q1, z1, g1, e1 = metadata(k, n, 11)
        c2, q2, z2, g2, e2 = metadata(k, n, 12)
        x = torch.randn(2, k, dtype=torch.bfloat16, requires_grad=True)
        e1.requires_grad_(True)
        e2.requires_grad_(True)
        y = torch.tanh(q.quant_linear(x, e1, q1, z1, g1))
        z = q.quant_linear(y, e2, q2, z2, g2)
        z.float().pow(2).mean().backward()
        for value in (x.grad, e1.grad, e2.grad):
            self.assertIsNotNone(value)
            self.assertTrue(bool(torch.any(value != 0)))

    def test_rejections(self):
        k, n = 128, 64
        codes, qweight, qzeros, g_idx, e = metadata(k, n, 1)
        x = torch.randn(2, k, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            q.quant_linear(x.float(), e, qweight, qzeros, g_idx)
        with self.assertRaises(ValueError):
            q.quant_linear(x, e.float().to(torch.float16), qweight, qzeros, g_idx)
        bad = qzeros.clone()
        bad[0, 0] = packed_zero(7)
        with self.assertRaises(ValueError):
            q.quant_linear(x, e, qweight, bad, g_idx)
        bad_g = g_idx.clone()
        bad_g[-1] = 1
        self.assertFalse(torch.equal(bad_g, g_idx))
        with self.assertRaises(ValueError):
            q.quant_linear(x, e, qweight, qzeros, bad_g)
        with self.assertRaises(ValueError):
            q.quant_linear(x, e[:, :-1], qweight, qzeros, g_idx)
        with self.assertRaises(ValueError):
            q.quant_linear(torch.randn(2, 64, dtype=torch.bfloat16),
                           torch.ones((1, n), dtype=torch.float32),
                           torch.zeros((8, n), dtype=torch.int32), qzeros, g_idx)
        with self.assertRaises(ValueError):
            q.quant_linear(x, e, qweight.to(torch.int64), qzeros, g_idx)


if __name__ == "__main__":
    unittest.main()
