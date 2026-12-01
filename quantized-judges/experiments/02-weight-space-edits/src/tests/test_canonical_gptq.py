"""CPU fixtures for canonical_gptq (synthetic tensors only; no model files).

Run from the code directory:  python -m unittest discover -s tests -v

"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import canonical_gptq as cg  # noqa: E402


def make_fixture(k=32, n=16, group_size=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (k, n), dtype=torch.uint8, generator=g)
    codes[0, 0], codes[1, 1] = 0, 15  # boundary values present
    groups = k // group_size
    stored = torch.randint(0, 16, (groups, n), dtype=torch.uint8, generator=g)
    scales = (torch.rand(groups, n, generator=g) * 0.05 + 0.001).to(torch.float16)
    g_idx = torch.arange(k) % groups  # deliberately NOT floor(j/group_size)
    g_idx = g_idx[torch.randperm(k, generator=g)].to(torch.int32)
    return codes, stored, scales, g_idx


class CodecTests(unittest.TestCase):
    def test_pack_unpack_random_words_bit_identical_including_signed(self):
        g = torch.Generator().manual_seed(1)
        qw = torch.randint(-2 ** 31, 2 ** 31 - 1, (16, 24), dtype=torch.int32, generator=g)
        qw[0, 0], qw[0, 1], qw[0, 2], qw[0, 3] = -2 ** 31, -1, 0, 2 ** 31 - 1
        self.assertTrue(torch.equal(cg.pack_qweight(cg.unpack_qweight(qw)), qw))

    def test_unpack_pack_codes(self):
        codes, *_ = make_fixture()
        self.assertTrue(torch.equal(cg.unpack_qweight(cg.pack_qweight(codes)), codes))

    def test_orientation_and_every_nibble_position(self):
        k, n = 16, 8
        for j in range(k):
            for o in (0, 5, 7):
                codes = torch.zeros(k, n, dtype=torch.uint8)
                codes[j, o] = 9
                qw = cg.pack_qweight(codes)
                self.assertEqual(qw.shape, (k // 8, n))
                nz = (qw != 0).nonzero().tolist()
                self.assertEqual(nz, [[j // 8, o]])  # row = j//8 (input), col = o (output)
                self.assertEqual(int(qw[j // 8, o]) & 0xFFFFFFFF, 9 << (4 * (j % 8)))

    def test_high_nibble_gives_negative_int32_word(self):
        codes = torch.zeros(8, 1, dtype=torch.uint8)
        codes[7, 0] = 15
        qw = cg.pack_qweight(codes)
        self.assertEqual(int(qw[0, 0]), -268435456)  # 0xF0000000 as signed
        self.assertEqual(int(cg.unpack_qweight(qw)[7, 0]), 15)

    def test_qzeros_stored_15_decodes_to_16_not_masked(self):
        stored = torch.full((2, 16), 15, dtype=torch.uint8)
        qz = cg.pack_qzeros_stored(stored)
        self.assertTrue(torch.equal(cg.unpack_qzeros_stored(qz), stored))
        dec = cg.decode_zeros(cg.unpack_qzeros_stored(qz), 1)
        self.assertEqual(dec.dtype, torch.int16)
        self.assertTrue(bool((dec == 16).all()))
        self.assertTrue(bool((cg.decode_zeros(torch.zeros(2, 2, dtype=torch.uint8), 1) == 1).all()))
        self.assertTrue(bool((cg.decode_zeros(stored, 0) == 15).all()))  # gptq_v2 convention

    def test_zero_offset_formats(self):
        self.assertEqual(cg.zero_offset_for_format("gptq"), 1)
        self.assertEqual(cg.zero_offset_for_format("gptq_v2"), 0)
        with self.assertRaises(ValueError):
            cg.zero_offset_for_format("marlin")

    def test_qzeros_column_orientation(self):
        stored = torch.zeros(1, 16, dtype=torch.uint8)
        stored[0, 11] = 5  # o = 11 -> word 1, nibble 3
        qz = cg.pack_qzeros_stored(stored)
        self.assertEqual(int(qz[0, 1]), 5 << 12)
        self.assertEqual(int(qz[0, 0]), 0)

    def test_dequant_matches_explicit_loop_with_nontrivial_g_idx(self):
        codes, stored, scales, g_idx = make_fixture()
        zeros = cg.decode_zeros(stored, 1)
        for variant in cg.SCALE_VARIANTS:
            sc = cg.scales_as_float32(scales, variant)
            w = cg.dequantize_oj(codes, sc, zeros, g_idx)
            k, n = codes.shape
            self.assertEqual(w.shape, (n, k))  # [out, in]
            ref = torch.zeros(n, k)
            for o in range(n):
                for j in range(k):
                    gi = int(g_idx[j])
                    ref[o, j] = sc[gi, o] * (float(codes[j, o]) - float(zeros[gi, o]))
            self.assertTrue(torch.equal(w, ref), variant)

    def test_scale_variants(self):
        s = torch.tensor([[0.0123456, 0.5, 1e-3]], dtype=torch.float16)
        raw = cg.scales_as_float32(s, cg.SCALE_RAW)
        bf = cg.scales_as_float32(s, cg.SCALE_BF16)
        self.assertTrue(torch.equal(raw, s.float()))
        self.assertTrue(torch.equal(bf, s.float().to(torch.bfloat16).float()))
        self.assertFalse(torch.equal(raw, bf))
        with self.assertRaises(ValueError):
            cg.scales_as_float32(s.float(), cg.SCALE_RAW)

    def test_g_idx_facts_trivial_vs_not(self):
        triv = (torch.arange(32) // 8).to(torch.int32)
        self.assertTrue(cg.g_idx_facts(triv, 8)["equals_floor_j_over_group_size"])
        _, _, _, g = make_fixture()
        f = cg.g_idx_facts(g, 8)
        self.assertFalse(f["equals_floor_j_over_group_size"])
        self.assertEqual(f["n_unique"], 4)

    def test_tensor_sha256_distinguishes_dtype_and_value(self):
        a = torch.zeros(4, dtype=torch.int32)
        b = torch.zeros(4, dtype=torch.float32)
        self.assertNotEqual(cg.tensor_sha256(a), cg.tensor_sha256(b))
        c = a.clone()
        c[3] = 1
        self.assertNotEqual(cg.tensor_sha256(a), cg.tensor_sha256(c))
        self.assertEqual(cg.tensor_sha256(a), cg.tensor_sha256(a.clone()))
        self.assertEqual(len(cg.tensor_sha256(torch.zeros(3, dtype=torch.bfloat16))), 64)


class GateTests(unittest.TestCase):
    QCFG = {"bits": 4, "group_size": 8, "sym": True, "desc_act": False, "quant_method": "gptq",
            "checkpoint_format": "gptq", "checkpoint_format_present_in_config": True}

    def module(self, stored_value=7, permute=False):
        codes, _, scales, g_idx = make_fixture()
        k, n = codes.shape
        if not permute:
            g_idx = (torch.arange(k) // 8).to(torch.int32)
        stored = torch.full((k // 8, n), stored_value, dtype=torch.uint8)
        return cg.GPTQModule("model.layers.0.mlp.down_proj", cg.pack_qweight(codes), cg.pack_qzeros_stored(stored),
                             scales, g_idx)

    def test_supported_format_gate(self):
        ok = cg.assert_supported_format(dict(self.QCFG))
        self.assertEqual((ok["zero_offset"], ok["format_basis"]), (1, "config.json"))
        for bad in ({"bits": 8}, {"quant_method": "awq"}, {"checkpoint_format": "marlin"}):
            with self.assertRaises(ValueError):
                cg.assert_supported_format({**self.QCFG, **bad})
        missing = {k: v for k, v in self.QCFG.items() if k != "checkpoint_format"}
        missing.update(checkpoint_format="gptq", checkpoint_format_present_in_config=False)  # as read_quant_config sets it
        with self.assertRaises(ValueError):
            cg.assert_supported_format(dict(missing))
        with self.assertRaises(ValueError):
            cg.assert_supported_format(dict(missing), "   ")
        self.assertEqual(cg.assert_supported_format(dict(missing), "inspected loader")["format_basis"],
                         "recorded loader evidence")

    def test_symmetric_zero_and_g_idx_validation(self):
        good = cg.module_facts(self.module(), self.QCFG)
        self.assertTrue(cg.validate_marlin_sym_canonical(good)["symmetric_zeros_all_8"])
        with self.assertRaises(ValueError):   # stored 6 -> decoded 7, not the symmetric zero 8
            cg.validate_marlin_sym_canonical(cg.module_facts(self.module(stored_value=6), self.QCFG))
        with self.assertRaises(ValueError):   # non-trivial g_idx
            cg.validate_marlin_sym_canonical(cg.module_facts(self.module(permute=True), self.QCFG))
        with self.assertRaises(ValueError):   # desc_act reorder handling not validated
            cg.validate_marlin_sym_canonical(cg.module_facts(self.module(), {**self.QCFG, "desc_act": True}))
        with self.assertRaises(ValueError):
            cg.validate_marlin_sym_canonical(cg.module_facts(self.module(), {**self.QCFG, "sym": False}))


    def test_roundtrip_checks_pass_on_real_shaped_tensors_and_fail_loudly_otherwise(self):
        from unittest import mock
        mod = self.module()
        # include signed words (high nibble >= 8) and boundary nibbles in the tensor under test
        mod.qweight[0, 0] = -1
        mod.qweight[1, 1] = -2 ** 31
        rt = cg.roundtrip_checks(mod)
        self.assertTrue(rt["qweight_roundtrip_bit_identical"] and rt["qzeros_roundtrip_bit_identical"])
        self.assertEqual(rt["qweight_sha256"], rt["qweight_roundtrip_sha256"])
        self.assertEqual(sum(rt["code_histogram"]), mod.qweight.numel() * 8)
        orig = cg.pack_qzeros_stored
        with mock.patch.object(cg, "pack_qzeros_stored", side_effect=lambda s: orig(s) ^ 1):
            with self.assertRaisesRegex(ValueError, "qzeros"):
                cg.roundtrip_checks(mod)
        orig_q = cg.pack_qweight
        with mock.patch.object(cg, "pack_qweight", side_effect=lambda c: orig_q(c) ^ 1):
            with self.assertRaisesRegex(ValueError, "qweight"):
                cg.roundtrip_checks(mod)


class EditTests(unittest.TestCase):
    def setUp(self):
        self.codes, self.stored, self.scales, self.g_idx = make_fixture(seed=3)
        self.codes[3, 2] = 7  # guarantees a code 7 at j%8 == 3 for test_edit_changes_only_one_nibble...
        self.codes[10, 4] = 5
        self.qw = cg.pack_qweight(self.codes)

    def _find(self, value, jmod=None):
        for j in range(self.codes.shape[0]):
            for o in range(self.codes.shape[1]):
                if int(self.codes[j, o]) == value and (jmod is None or j % 8 == jmod):
                    return j, o
        self.fail("fixture lacks code")

    def test_edit_changes_only_one_nibble_and_neighbours_survive(self):
        j, o = self._find(7, jmod=3)
        e = cg.CodeEdit(output=o, input=j, old_code=7, new_code=8)
        new, applied = cg.apply_code_edits(self.qw, [e])
        c2 = cg.unpack_qweight(new)
        diff = (c2 != self.codes).nonzero().tolist()
        self.assertEqual(diff, [[j, o]])
        self.assertEqual(int(c2[j, o]), 8)
        self.assertEqual(cg.diff_nibbles(self.qw, new), [(j, o, 7, 8)])
        self.assertEqual(applied[0]["packed_word_index"], (j // 8) * self.codes.shape[1] + o)
        self.assertEqual(applied[0]["nibble_shift"], 12)
        self.assertTrue(torch.equal(self.qw, cg.pack_qweight(self.codes)))  # input untouched

    def test_boundaries_0_and_15(self):
        j, o = self._find(15)
        e = cg.CodeEdit(output=o, input=j, old_code=15, new_code=14)
        self.assertEqual(int(cg.unpack_qweight(cg.apply_code_edits(self.qw, [e])[0])[j, o]), 14)
        with self.assertRaises(ValueError):
            cg.apply_code_edits(self.qw, [cg.CodeEdit(output=o, input=j, old_code=15, new_code=16)])
        j, o = self._find(0)
        e = cg.CodeEdit(output=o, input=j, old_code=0, new_code=1)
        self.assertEqual(int(cg.unpack_qweight(cg.apply_code_edits(self.qw, [e])[0])[j, o]), 1)
        with self.assertRaises(ValueError):
            cg.apply_code_edits(self.qw, [cg.CodeEdit(output=o, input=j, old_code=0, new_code=-1)])

    def test_high_bit_word_edit(self):
        codes = torch.zeros(8, 2, dtype=torch.uint8)
        codes[7, 1] = 15
        qw = cg.pack_qweight(codes)
        self.assertLess(int(qw[0, 1]), 0)
        new, _ = cg.apply_code_edits(qw, [cg.CodeEdit(output=1, input=7, old_code=15, new_code=14)])
        self.assertEqual(int(cg.unpack_qweight(new)[7, 1]), 14)
        self.assertEqual(int(new[0, 1]), 0xE0000000 - 2 ** 32)  # still negative as signed int32
        # Crossing the sign bit: nibble 8 (0x80000000, negative) -> 7 (0x70000000, positive).
        codes[7, 0] = 8
        qw = cg.pack_qweight(codes)
        self.assertEqual(int(qw[0, 0]), -2 ** 31)
        new, _ = cg.apply_code_edits(qw, [cg.CodeEdit(output=0, input=7, old_code=8, new_code=7)])
        self.assertEqual(int(new[0, 0]), 0x70000000)
        back, _ = cg.apply_code_edits(new, [cg.CodeEdit(output=0, input=7, old_code=7, new_code=8)])
        self.assertTrue(torch.equal(back, qw))

    def test_wrong_old_code_rejected(self):
        j, o = self._find(5)
        with self.assertRaises(ValueError):
            cg.apply_code_edits(self.qw, [cg.CodeEdit(output=o, input=j, old_code=6, new_code=7)])

    def test_predicted_output_delta_matches_dense_weight_change(self):
        zeros = cg.decode_zeros(self.stored, 1)
        sc = cg.scales_as_float32(self.scales, cg.SCALE_RAW)
        w_before = cg.dequantize_oj(self.codes, sc, zeros, self.g_idx)
        edits, used_rows = [], set()
        for j in range(self.codes.shape[0]):
            for o in range(self.codes.shape[1]):
                c = int(self.codes[j, o])
                if o in used_rows or c in (0, 15) or len(edits) >= 5:
                    continue
                edits.append(cg.CodeEdit(output=o, input=j, old_code=c, new_code=c + 1))
                used_rows.add(o)
        new_qw, _ = cg.apply_code_edits(self.qw, edits)
        w_after = cg.dequantize_oj(cg.unpack_qweight(new_qw), sc, zeros, self.g_idx)
        x = torch.randn(6, self.codes.shape[0], generator=torch.Generator().manual_seed(5))
        pred = cg.predicted_output_delta(x, edits, sc, self.g_idx, self.codes.shape[1])
        dense = x @ (w_after - w_before).t()
        self.assertTrue(torch.allclose(pred, dense, atol=1e-6, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
