import unittest

import torch

import scale_binding as s


def _signed32(word):
    return word - (1 << 32) if word >= (1 << 31) else word


def packed_zero(value, n_nibbles=8):
    word = 0
    for i in range(n_nibbles):
        word |= (value & 15) << (4 * i)
    return _signed32(word)


def pack_codes(codes):
    k, n = codes.shape
    words = [[0 for _ in range(n)] for _ in range(k // 8)]
    for i in range(k):
        for j in range(n):
            words[i // 8][j] |= int(codes[i, j]) << (4 * (i % 8))
    return torch.tensor([[_signed32(w) for w in row] for row in words],
                        dtype=torch.int32)


class DecodeTest(unittest.TestCase):
    def test_exhaustive_nibbles_signed_words_and_no_plus_one(self):
        k, n = 128, 8
        codes = torch.tensor([[i % 16 for _ in range(n)] for i in range(k)],
                             dtype=torch.int32)
        qweight = pack_codes(codes)
        qzeros = torch.full((1, 1), packed_zero(8), dtype=torch.int32)
        scales = torch.arange(1, n + 1, dtype=torch.float16).reshape(1, n)
        g_idx = torch.zeros(k, dtype=torch.int32)
        before = (qweight.clone(), qzeros.clone(), scales.clone(), g_idx.clone())
        out = s.decode_canonical(qweight, qzeros, scales, g_idx)
        self.assertEqual(out.dtype, scales.dtype)
        self.assertEqual(tuple(out.shape), (k, n))
        for i in (0, 1, 7, 8, 15, 31, 63, 127):
            for j in (0, 3, 7):
                want = float(scales[0, j].float() * (int(codes[i, j]) - 8))
                self.assertEqual(float(out[i, j]), want)
        self.assertTrue(torch.equal(out[8, 0], scales[0, 0] * 0))
        for x, y in zip(before, (qweight, qzeros, scales, g_idx)):
            self.assertTrue(torch.equal(x, y))

    def test_different_zeros_gidx_nonsquare_and_boundaries(self):
        k, n, group = 256, 16, 128
        codes = torch.tensor([[((i * 3 + j) % 16) for j in range(n)] for i in range(k)],
                             dtype=torch.int32)
        qweight = pack_codes(codes)
        qzeros = torch.tensor([[packed_zero(3), packed_zero(5)],
                               [packed_zero(6), packed_zero(7)]], dtype=torch.int32)
        scales = (torch.arange(1, 2 * n + 1, dtype=torch.float16).reshape(2, n) / 17)
        g_idx = torch.tensor([0] * group + [1] * group, dtype=torch.int32)
        out = s.decode_canonical(qweight, qzeros, scales, g_idx, group)
        self.assertEqual(tuple(out.shape), (k, n))
        for i in (0, 127, 128, 255):
            for j in (0, 7, 8, 15):
                g = int(g_idx[i])
                z = (int(qzeros[g, j // 8]) >> (4 * (j % 8))) & 15
                want = float(scales[g, j].float() * (int(codes[i, j]) - z))
                self.assertEqual(float(out[i, j]), want)
        self.assertFalse(s.validate_symmetric_layout(qweight, qzeros, scales, g_idx, group))
        qzeros8 = torch.full((2, 2), packed_zero(8), dtype=torch.int32)
        gidx_floor = torch.arange(k, dtype=torch.int32) // group
        self.assertTrue(s.validate_symmetric_layout(qweight, qzeros8, scales, gidx_floor, group))
        with self.assertRaises(ValueError):
            s.decode_canonical(qweight[:, :15], qzeros, scales, g_idx, group)

    def test_shape_dtype_and_device_rejections(self):
        k, n = 128, 8
        q = torch.zeros((16, n), dtype=torch.int32)
        z = torch.full((1, 1), packed_zero(8), dtype=torch.int32)
        sc = torch.ones((1, n), dtype=torch.float16)
        g = torch.zeros(k, dtype=torch.int32)
        with self.assertRaises(ValueError):
            s.decode_canonical(q.to(torch.int64), z, sc, g)
        with self.assertRaises(ValueError):
            s.decode_canonical(q, z, sc.to(torch.int32), g)
        with self.assertRaises(ValueError):
            s.decode_canonical(q, z, sc, g[:-1])
        with self.assertRaises(ValueError):
            s.decode_canonical(q, z, sc, torch.full((k,), 2, dtype=torch.int32))


class MarlinTest(unittest.TestCase):
    def test_p64_forward_expected_order_inverse_and_wrong_p32(self):
        values = torch.arange(128, dtype=torch.float16).reshape(2, 64)
        out = s.canonical_to_marlin_group_scales(values)
        expected_indices = [0, 8, 16, 24, 32, 40, 48, 56,
                            1, 9, 17, 25, 33, 41, 49, 57,
                            2, 10, 18, 26, 34, 42, 50, 58,
                            3, 11, 19, 27, 35, 43, 51, 59,
                            4, 12, 20, 28, 36, 44, 52, 60,
                            5, 13, 21, 29, 37, 45, 53, 61,
                            6, 14, 22, 30, 38, 46, 54, 62,
                            7, 15, 23, 31, 39, 47, 55, 63]
        expected = values.reshape(-1, 64)[:, expected_indices]
        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(int(out[0, 0]), 0)
        self.assertEqual(int(out[0, 63]), 63)
        self.assertTrue(torch.equal(s.marlin_to_canonical_group_scales(out), values))
        p32 = tuple((i * 7 + 3) % 64 for i in range(64))
        wrong = values.reshape(-1, 64)[:, list(p32)]
        self.assertFalse(torch.equal(wrong, out))
        inv32 = tuple(sorted(range(64), key=p32.__getitem__))
        self.assertTrue(torch.equal(wrong[:, list(inv32)].reshape(2, 64), values))
        with self.assertRaises(ValueError):
            s.canonical_to_marlin_group_scales(torch.ones((1, 32), dtype=torch.float16))
        with self.assertRaises(ValueError):
            s.canonical_to_marlin_group_scales(torch.ones((1, 64, 1), dtype=torch.float16))


class RoundingTest(unittest.TestCase):
    def test_double_cast_differs_from_direct_and_parent_zero(self):
        proposed = torch.tensor([1.00395, 2.0], dtype=torch.float32)
        got = s.effective_scale_values(proposed)
        explicit = proposed.to(torch.float16).to(torch.bfloat16).to(torch.float32)
        direct = proposed.to(torch.bfloat16).to(torch.float32)
        self.assertTrue(torch.equal(got.view(torch.int32), explicit.view(torch.int32)))
        self.assertFalse(torch.equal(got, direct))
        parent = torch.tensor([1.0, 2.0], dtype=torch.float16)
        parent_bits = parent.view(torch.int16).clone()
        at_zero = s.effective_scale_values(parent.to(torch.float32))
        self.assertTrue(torch.equal(at_zero.to(torch.bfloat16).view(torch.int16),
                                    parent.to(torch.bfloat16).view(torch.int16)))
        self.assertTrue(torch.equal(at_zero.view(torch.int32),
                                    parent.to(torch.bfloat16).to(torch.float32).view(torch.int32)))
        self.assertTrue(torch.equal(parent.view(torch.int16), parent_bits))
        overflow = s.effective_scale_values(torch.tensor([1e5], dtype=torch.float32))
        self.assertTrue(bool(torch.isinf(overflow).all()))
        with self.assertRaises(ValueError):
            s.validate_stored_scales(parent[:1],
                                     torch.tensor([float("inf")], dtype=torch.float16))
        with self.assertRaises(ValueError):
            s.effective_scale_values(torch.tensor([float("nan")], dtype=torch.float32))
        with self.assertRaises(ValueError):
            s.effective_scale_values(torch.tensor([1.0], dtype=torch.float64))

    def test_stored_ratio_boundaries_and_validation(self):
        parent = torch.tensor([20.0, 20.0], dtype=torch.float16)
        good = torch.tensor([19.0, 21.0], dtype=torch.float16)
        self.assertTrue(s.validate_stored_scales(parent, good)["passed"])
        below = torch.nextafter(good[:1], torch.tensor([-float("inf")], dtype=torch.float16))
        above = torch.nextafter(good[1:], torch.tensor([float("inf")], dtype=torch.float16))
        bad = torch.cat([below, above])
        self.assertFalse(s.validate_stored_scales(parent, bad)["passed"])
        for value in (float("nan"), 0.0, -1.0):
            with self.assertRaises(ValueError):
                s.validate_stored_scales(parent[:1], torch.tensor([value], dtype=torch.float16))

    def test_changed_counts_separate_stored_and_effective(self):
        parent = torch.tensor([1.0, 1.0], dtype=torch.float16)
        new = torch.tensor([1.0005, 1.01], dtype=torch.float16)
        counts = s.changed_scale_counts(parent, new)
        self.assertEqual(counts["stored_changed"], 2)
        self.assertEqual(counts["effective_changed"], 1)
        self.assertEqual(counts["total"], 2)

    def test_ste_exact_forward_identity_backward_and_exp_chain(self):
        proposed = torch.tensor([1.00395, 2.0], dtype=torch.float32, requires_grad=True)
        out = s.ste_effective_scale_values(proposed)
        ref = s.effective_scale_values(proposed)
        self.assertTrue(torch.equal(out.view(torch.int32), ref.view(torch.int32)))
        out.sum().backward()
        self.assertTrue(torch.equal(proposed.grad, torch.ones_like(proposed)))
        s0 = torch.tensor([1.25, 2.5], dtype=torch.float32)
        a = torch.tensor([0.1, -0.2], dtype=torch.float32, requires_grad=True)
        coeff = torch.tensor([3.0, 4.0], dtype=torch.float32)
        loss = (coeff * s.ste_effective_scale_values(s0 * torch.exp(a))).sum()
        loss.backward()
        want = coeff * s0 * torch.exp(a)
        self.assertTrue(torch.equal(a.grad, want))
        parent = torch.tensor([1.25, 2.5], dtype=torch.float16)
        parent_bits = parent.view(torch.int16).clone()
        a0 = torch.tensor([0.0, 0.0], dtype=torch.float32, requires_grad=True)
        at_zero = s.ste_effective_scale_values(parent.to(torch.float32) * torch.exp(a0))
        self.assertTrue(torch.equal(at_zero.to(torch.bfloat16).view(torch.int16),
                                    parent.to(torch.bfloat16).view(torch.int16)))
        self.assertTrue(torch.equal(parent.view(torch.int16), parent_bits))


if __name__ == "__main__":
    unittest.main()
