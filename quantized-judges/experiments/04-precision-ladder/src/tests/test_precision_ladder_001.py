"""Focused CPU fixtures for precision_ladder_001.py. Tiny INVENTED tensors / metadata / fake events / toy models only: no real weights, no questions, no GPU, no vLLM, no CONF.
Run:  python -m unittest discover -s work/precision-ladder-001/code/tests -p test_precision_ladder_001.py -v
(skips visibly when torch / safetensors is unavailable; evaluate.py-dependent cases skip if the frozen contract is absent)"""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
    from safetensors.torch import save_file
    import precision_ladder_001 as pl
    SKIP = None
except Exception as exc:                                                        # noqa: BLE001
    torch, pl, SKIP = None, None, f"unavailable: {exc!r}"
need = unittest.skipIf(SKIP is not None, f"fixtures skipped, {SKIP}")


# ------------------------------------------------------------------ independent reference packer (Python big-int bitstream; shares no code with the decoder)
def ref_pack_column(values, bits):
    acc = 0
    for i, v in enumerate(values):
        acc |= int(v) << (bits * i)
    n_words = (len(values) * bits + 31) // 32
    words = [(acc >> (32 * j)) & 0xFFFFFFFF for j in range(n_words)]
    return [w - (1 << 32) if w >= (1 << 31) else w for w in words]


def ref_pack_matrix_rows(q, bits):
    """q: [K,N] nested list -> int32 tensor [R,N] packed along K."""
    k, n = len(q), len(q[0])
    cols = [ref_pack_column([q[i][j] for i in range(k)], bits) for j in range(n)]
    return torch.tensor([[cols[j][r] for j in range(n)] for r in range(len(cols[0]))], dtype=torch.int32)


def signed(w):
    return w - (1 << 32) if w >= (1 << 31) else w


@need
class BitPackingTests(unittest.TestCase):
    def test_three_bit_words_crossing_32_bit_boundaries_by_hand(self):
        q = [[7]] * 32                                                             # all ones -> three full words
        w = pl.pack_rows(torch.tensor(q), 3)
        self.assertEqual(w[:, 0].tolist(), [-1, -1, -1])
        self.assertTrue(torch.equal(pl.unpack_rows(w, 3), torch.tensor(q)))
        col = [0] * 32
        col[10], col[21] = 5, 3                                                    # value 10 = 0b101 spans word0 bits30-31 + word1 bit0; value 21 = 0b011 spans word1 bit31 + word2 bits0-1
        w = pl.pack_rows(torch.tensor([[v] for v in col]), 3)
        self.assertEqual(w[:, 0].tolist(), [signed(0x40000000), signed(0x80000001), 1])        # hand-derived words
        self.assertEqual(ref_pack_column(col, 3), [0x40000000, signed(0x80000001), 1])
        self.assertTrue(torch.equal(pl.unpack_rows(w, 3)[:, 0], torch.tensor(col)))
        col2 = [0] * 32
        col2[11] = 1                                                               # first value fully inside word1 starts at bit 1
        self.assertEqual(pl.pack_rows(torch.tensor([[v] for v in col2]), 3)[:, 0].tolist(), [0, 1 << 1, 0])
        col3 = [0] * 32
        col3[22] = 1                                                               # first value fully inside word2 starts at bit 2
        self.assertEqual(pl.pack_rows(torch.tensor([[v] for v in col3]), 3)[:, 0].tolist(), [0, 0, 1 << 2])

    def test_decoder_matches_independent_bigint_packer_for_3_4_8_bits(self):
        g = torch.Generator().manual_seed(1)
        for bits in (3, 4, 8):
            k = 96
            q = torch.randint(0, 1 << bits, (k, 5), generator=g)
            ref = ref_pack_matrix_rows(q.tolist(), bits)
            self.assertTrue(torch.equal(pl.pack_rows(q, bits), ref), bits)
            self.assertTrue(torch.equal(pl.unpack_rows(ref, bits), q), bits)
        with self.assertRaises(ValueError):
            pl.pack_rows(torch.tensor([[8]] * 32), 3)                              # value outside the bit width
        with self.assertRaises(ValueError):
            pl.unpack_rows(torch.zeros(2, 1, dtype=torch.int32), 3)                # 64 bits is not a whole number of 3-bit values

    def test_qzeros_pack_along_columns(self):
        z = torch.tensor([[i % 8 for i in range(32)], [(3 * i) % 8 for i in range(32)]])
        words = torch.tensor([ref_pack_column(r.tolist(), 3) for r in z], dtype=torch.int32)        # [2, 3]
        self.assertEqual(tuple(words.shape), (2, 3))
        self.assertTrue(torch.equal(pl.unpack_cols(words, 3), z))
        self.assertTrue(torch.equal(pl.pack_cols(z, 3), words))


@need
class DequantTests(unittest.TestCase):
    def build(self, bits, k=64, n=32, group=32, seed=3, v1=True):
        g = torch.Generator().manual_seed(seed)
        q = torch.randint(0, 1 << bits, (k, n), generator=g)
        groups = k // group
        stored_z = torch.randint(0, (1 << bits) - 1, (groups, n), generator=g)
        scales = (torch.rand(groups, n, generator=g) * 0.1 + 0.01).to(torch.float16)
        gidx = torch.arange(k) // group
        perm = torch.randperm(k, generator=g)
        gidx = gidx[perm].to(torch.int32)                                            # act-order style permuted g_idx
        qweight = ref_pack_matrix_rows(q.tolist(), bits)
        qzeros = torch.tensor([ref_pack_column(r.tolist(), bits) for r in stored_z], dtype=torch.int32)
        return q, stored_z, scales, gidx, qweight, qzeros

    def test_dense_decode_matches_hand_loop_gptq_v1_and_v2_zero_conventions(self):
        for bits in (3, 4, 8):
            n = 32
            q, z, sc, gi, qw, qz = self.build(bits, n=n)
            for off in (1, 0):
                W = pl.dequant_dense(qw, qz, sc, gi, bits, 32, off)
                for kk in (0, 5, 31, 40, 63):
                    for nn in (0, 7, 31):
                        e = torch.tensor(float(int(q[kk, nn]) - (int(z[int(gi[kk]), nn]) + off)), dtype=torch.float32) * sc[int(gi[kk]), nn].float()
                        self.assertEqual(float(W[kk, nn]), float(e), (bits, off, kk, nn))
            self.assertFalse(torch.equal(pl.dequant_dense(qw, qz, sc, gi, bits, 32, 1), pl.dequant_dense(qw, qz, sc, gi, bits, 32, 0)))   # the convention matters
        W = pl.dequant_dense(qw, qz, sc, None, 8, 32, 1)                              # no g_idx -> k // group
        self.assertEqual(tuple(W.shape), (64, 32))
        with self.assertRaises(ValueError):
            pl.dequant_dense(qw, qz, sc, gi + 5, 8, 32, 1)                            # out-of-range group index
        with self.assertRaises(ValueError):
            pl.dequant_dense(qw, qz, sc, gi, 8, -1, 1)

    def test_zero_offset_convention_is_explicit(self):
        self.assertEqual(pl.zero_offset({"checkpoint_format": "gptq"}), 1)
        self.assertEqual(pl.zero_offset({"checkpoint_format": pl.ABSENT}), 1)
        self.assertEqual(pl.zero_offset({"checkpoint_format": "gptq_v2"}), 0)
        with self.assertRaises(ValueError):
            pl.zero_offset({"checkpoint_format": "something-else"})

    def test_decode_layer_roundtrip_and_facts_from_saved_tensors(self):
        q, z, sc, gi, qw, qz = self.build(3)
        with tempfile.TemporaryDirectory() as d:
            pre = "model.layers.35.mlp.down_proj"
            save_file({f"{pre}.qweight": qw, f"{pre}.qzeros": qz, f"{pre}.scales": sc, f"{pre}.g_idx": gi}, str(Path(d) / "model.safetensors"))
            inv = pl.tensor_inventory(d, ["model.safetensors"])
            W, facts = pl.decode_layer(d, inv, pre, 3, 32, 1)
            self.assertTrue(facts["qweight_repack_exact"] and facts["qzeros_repack_exact"] and facts["dense_fp32_finite"])
            self.assertEqual((facts["K"], facts["N"], facts["q_max"] <= 7), (64, 32, True))
            self.assertTrue(facts["g_idx"]["permuted_balanced"])
            self.assertEqual(facts["dense_fp32_sha256"], pl.tensor_sha(W))


@need
class GIdxTests(unittest.TestCase):
    def test_analysis_and_tie_robust_runtime_relationship(self):
        seq = (torch.arange(64) // 32).to(torch.int32)
        self.assertTrue(pl.g_idx_analysis(seq, 32)["sequential"])
        g = torch.Generator().manual_seed(2)
        canon = seq[torch.randperm(64, generator=g)]
        an = pl.g_idx_analysis(canon, 32)
        self.assertTrue(an["permuted_balanced"] and not an["sequential"])
        self.assertFalse(pl.g_idx_analysis(torch.zeros(64, dtype=torch.int32), 32)["balanced_groups"])
        stable = torch.argsort(canon.long(), stable=True)
        self.assertTrue(pl.check_runtime_g_idx(canon, stable.to(torch.int32))["ok"])
        # same sort, DIFFERENT tie order (as an unstable GPU argsort may give): still accepted
        order = stable.clone()
        first_group = (canon.long()[stable] == 0).nonzero().flatten()
        order[first_group] = order[first_group].flip(0)
        r = pl.check_runtime_g_idx(canon, order.to(torch.int32))
        self.assertTrue(r["ok"] and not r["equals_cpu_stable_argsort"])
        self.assertFalse(pl.check_runtime_g_idx(canon, torch.arange(64, dtype=torch.int32))["ok"])          # identity does not sort a permuted g_idx
        bad = stable.clone()
        bad[0] = bad[1]
        self.assertFalse(pl.check_runtime_g_idx(canon, bad.to(torch.int32))["ok"])                          # not a permutation
        self.assertFalse(pl.check_runtime_g_idx(canon, torch.empty(0, dtype=torch.int32))["ok"])


@need
class CastAuditTests(unittest.TestCase):
    def test_overflow_nonfinite_underflow_counts_and_no_clamp(self):
        x = torch.tensor([1.0, 65536.0, -1e30, 1e-8, 1e-6, 0.0, float("inf"), float("nan"), 65280.0], dtype=torch.bfloat16)
        s = pl.cast_chunk_stats(x)
        self.assertEqual((s["source_nonfinite"], s["source_outside_finite_fp16_range"], s["converted_nonfinite"], s["rounded_to_max_finite_magnitude"]), (2, 2, 4, 0))
        self.assertEqual((s["underflow_to_zero"], s["converted_subnormal"], s["changed_values"]), (1, 1, 2))
        self.assertTrue(bool(torch.isinf(x.to(torch.float16)[1])))                    # the plain cast overflows to inf: nothing clamps it
        summ = pl.summarize_cast({"t": {**s}})
        self.assertFalse(summ["profile_valid"])
        self.assertEqual(summ["tensors_with_overflow_or_nonfinite"], ["t"])

    def test_chunked_streaming_matches_whole_tensor_and_hash_is_raw_fp16_bytes(self):
        g = torch.Generator().manual_seed(5)
        x = (torch.randn(7, 3, generator=g) * 100).to(torch.bfloat16)
        whole = pl.cast_chunk_stats(x)
        out = pl.cast_tensor(lambda a, b: x[a:b], list(x.shape), chunk_elems=6)                  # forces several chunks
        self.assertEqual({k: out[k] for k in whole}, whole)
        self.assertEqual(out["cast_fp16_sha256"], pl.tensor_sha(x.to(torch.float16)))
        self.assertTrue(pl.summarize_cast({"t": out})["profile_valid"])

    def test_audit_over_a_tiny_checkpoint_flags_non_bf16_and_overflow(self):
        with tempfile.TemporaryDirectory() as d:
            save_file({"a.weight": torch.ones(4, 4, dtype=torch.bfloat16), "b.weight": torch.tensor([70000.0, 1.0], dtype=torch.bfloat16)}, str(Path(d) / "model.safetensors"))
            inv = pl.tensor_inventory(d, ["model.safetensors"])
            res = pl.run_cast_audit(d, inv)
            self.assertFalse(res["summary"]["profile_valid"])
            self.assertEqual(res["summary"]["tensors_with_overflow_or_nonfinite"], ["b.weight"])
            self.assertEqual(res["per_tensor"]["a.weight"]["cast_fp16_sha256"], pl.tensor_sha(torch.ones(4, 4, dtype=torch.float16)))
        with tempfile.TemporaryDirectory() as d:
            save_file({"a.weight": torch.ones(4, dtype=torch.float32)}, str(Path(d) / "model.safetensors"))
            res = pl.run_cast_audit(d, pl.tensor_inventory(d, ["model.safetensors"]))
            self.assertEqual(res["non_bf16_tensors"], ["a.weight"])
            self.assertFalse(res["summary"]["profile_valid"])


def ev_cuda(name):
    return SimpleNamespace(name=name, device_type=SimpleNamespace(name="CUDA"))


def ev_cpu(name):
    return SimpleNamespace(name=name, device_type=SimpleNamespace(name="CPU"))


class FakeProf:
    def __init__(self, names):
        self.names = names

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def events(self):
        return [ev_cpu("aten::gptq_gemm"), ev_cpu("GPTQLinearMethod.apply")] + [ev_cuda(n) for n in self.names]


PACKED3 = "void gemm_half_q_half_gptq_3bit_kernel<true, 1>(__half const*, unsigned int const*, ...)"
RECON = "void vllm::gptq::reconstruct_gptq_3bit_kernel(unsigned int const*, ...)"
CUBLAS = "ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_32x5_nn"


@need
class KernelEvidenceTests(unittest.TestCase):
    def test_only_cuda_events_count_and_bit_width_must_match(self):
        names = pl.cuda_kernel_names(FakeProf([PACKED3, CUBLAS]).events())
        self.assertEqual(names, [PACKED3, CUBLAS])                                    # CPU op / class names are not evidence
        lab = pl.classify_kernels(names, 3)
        self.assertEqual((lab["packed_decode"], lab["dense_gemm"]), ([PACKED3], [CUBLAS]))
        other = pl.classify_kernels(["void gemm_half_q_half_gptq_4bit_kernel<true, 1>()"], 3)
        self.assertEqual((other["packed_decode"], len(other["other_gptq"])), ([], 1))   # a 4-bit kernel is never accepted as the 3-bit arm's decode
        self.assertTrue(pl.classify_kernels([RECON], 3)["reconstruct"])

    def test_gate_labels_each_dispatch_honestly(self):
        packed = pl.classify_kernels([PACKED3], 3)
        recon = pl.classify_kernels([RECON, CUBLAS], 3)
        self.assertTrue(pl.kernel_gate(1, packed, True)["ok"] and pl.kernel_gate(16, packed, True)["ok"])
        self.assertFalse(pl.kernel_gate(1, recon, True)["ok"])                        # M=1 reconstruct+dense is a hidden substitute
        self.assertFalse(pl.kernel_gate(16, recon, True)["ok"])
        g64 = pl.kernel_gate(64, recon, True)
        self.assertTrue(g64["ok"] and g64["label"] == "reconstruct_then_dense_cublas")   # expected, but LABELED
        self.assertFalse(pl.kernel_gate(64, pl.classify_kernels([CUBLAS], 3), True)["ok"])   # unidentified path
        self.assertTrue(pl.kernel_gate(64, pl.classify_kernels([CUBLAS], None), False)["ok"])   # dense FP16 reference: dense inventory only
        self.assertFalse(pl.kernel_gate(1, packed, False)["ok"])                       # a low-bit kernel in the reference arm is wrong

    def run_parity(self, apply_fn, names=(PACKED3,), bits=3):
        k, n = 64, 32
        g = torch.Generator().manual_seed(9)
        W = torch.randn(k, n, generator=g) * 0.05
        x_all = pl.parity_inputs(k)
        return pl.run_layer_parity(apply_fn(W), x_all, W, pl.PARITY_MS, lambda: None, lambda: FakeProf(list(names)), bits, True)

    def test_parity_pass_and_failures(self):
        good = lambda W: (lambda x: (x.float() @ W).half())  # noqa: E731
        res = self.run_parity(good)
        self.assertTrue(all(r["pass"] for r in res), res)
        self.assertEqual([r["M"] for r in res], [1, 16, 64])
        self.assertTrue(all(r["repeat_exact"] for r in res))
        noisy = lambda W: (lambda x: ((x.float() @ W) * 1.05).half())  # noqa: E731
        res = self.run_parity(noisy)
        self.assertTrue(all(not r["parity"]["pass"] and r["parity"]["rel_fro"] > pl.PARITY_REL_FRO_MAX for r in res))
        nan = lambda W: (lambda x: torch.full((x.shape[0], 32), float("nan")).half())  # noqa: E731
        self.assertTrue(all(not r["pass"] and not r["parity"]["finite"] for r in self.run_parity(nan)))
        counter = {"n": 0}

        def drift(W):
            def f(x):
                counter["n"] += 1
                return ((x.float() @ W) + (1e-3 if counter["n"] % 2 == 0 else 0.0)).half()
            return f
        self.assertTrue(all(not r["repeat_exact"] and not r["pass"] for r in self.run_parity(drift)))        # repeats must be EXACT
        self.assertFalse(any(r["pass"] for r in self.run_parity(good, names=(CUBLAS,))))                      # numerically fine but no packed CUDA event
        self.assertEqual(pl.parity_inputs(64).shape, (64, 64))
        self.assertTrue(torch.equal(pl.parity_inputs(64)[:16], pl.parity_inputs(64)[:16]))


class FakeMD:
    pass


FlashAttentionMetadata = type("FlashAttentionMetadata", (), {"decode_metadata": None})


def make_md(slots, prefill, decode):
    md = FlashAttentionMetadata()
    md.slot_mapping = torch.tensor(slots, dtype=torch.long)
    md.num_prefill_tokens, md.num_decode_tokens = prefill, decode
    return md


def make_caches(layers=2, blocks=4, bs=2, heads=1, dim=3, fill=float("nan"), dtype=None):
    return [torch.full((2, blocks, bs, heads, dim), fill, dtype=dtype or torch.float16) for _ in range(layers)]       # untouched pages hold NaN on purpose


@need
class KVObserverTests(unittest.TestCase):
    def test_scan_reads_only_written_slots_and_ignores_untouched_nan_pages(self):
        caches = make_caches()
        for c in caches:
            for slot in (0, 1, 3):
                c[0, slot // 2, slot % 2] = 1.0
                c[1, slot // 2, slot % 2] = 2.0
        r = pl.scan_written_kv(caches, torch.tensor([0, 1, 3, -1, -1]), 2, 1, 3, expect_device_type="cpu")
        self.assertEqual((r["valid_slots"], r["unique_valid_slots"], r["padding_slots"], r["layers_checked"]), (3, 3, 2, 2))
        self.assertTrue(r["all_written_finite"] and not r["problems"])                  # NaN everywhere else is NOT a model nonfinite
        caches[1][1, 1, 1] = float("nan")                                                # a NaN V value in a WRITTEN slot (slot 3) of layer 1
        r = pl.scan_written_kv(caches, torch.tensor([0, 1, 3]), 2, 1, 3, expect_device_type="cpu")
        self.assertFalse(r["all_written_finite"])
        self.assertTrue(any("layer 1" in p for p in r["problems"]))

    def test_scan_rejects_bad_slots_dtype_layers_and_uses_semantic_strides(self):
        caches = make_caches()
        for c in caches:
            c[:, 0, 0] = 1.0
        self.assertTrue(pl.scan_written_kv(caches, torch.tensor([0]), 2, 1, 3, expect_device_type="cpu")["problems"] == [])
        self.assertTrue(pl.scan_written_kv(caches, torch.tensor([8]), 2, 1, 3, expect_device_type="cpu")["problems"])      # out of bounds (4*2 = 8 slots)
        self.assertTrue(pl.scan_written_kv(caches, torch.tensor([-5]), 2, 1, 3, expect_device_type="cpu")["problems"])     # negative but not PAD_SLOT_ID
        self.assertTrue(pl.scan_written_kv(caches[:1], torch.tensor([0]), 2, 1, 3, expect_device_type="cpu")["problems"])  # wrong layer count
        self.assertTrue(pl.scan_written_kv(make_caches(dtype=torch.float32), torch.tensor([0]), 2, 1, 3, expect_device_type="cpu")["problems"])    # not FP16
        self.assertTrue(pl.scan_written_kv(make_caches(heads=2), torch.tensor([0]), 2, 1, 3, expect_device_type="cpu")["problems"])               # wrong kv heads
        raw = torch.zeros(4, 2, 2, 1, 3, dtype=torch.float16)                                   # blocks-first storage ...
        view = raw.permute(1, 0, 2, 3, 4)                                                       # ... semantic (2, blocks, bs, heads, dim) with non-contiguous strides
        self.assertFalse(view.is_contiguous())
        raw[2, 1, 1] = float("nan")                                                             # K of (block2, offset1) = slot 5
        r = pl.scan_written_kv([view], torch.tensor([5]), 1, 1, 3, expect_device_type="cpu")
        self.assertFalse(r["all_written_finite"])
        r = pl.scan_written_kv([view], torch.tensor([4]), 1, 1, 3, expect_device_type="cpu")      # neighbouring slot is fine
        self.assertTrue(r["all_written_finite"])

    def make_runner(self):
        class Runner:
            attn_backend = SimpleNamespace(get_name=lambda: "FLASH_ATTN")

            def __init__(self):
                self.calls = []
                self.result = ["ORIGINAL-RESULT"]

            def execute_model(self, model_input, kv_caches, intermediate_tensors=None, num_steps=1, **kw):
                self.calls.append((model_input, kv_caches, num_steps))
                return self.result
        return Runner()

    def test_wrapper_calls_original_once_unchanged_and_restores(self):
        runner = self.make_runner()
        caches = make_caches()
        for c in caches:
            c[:, :, :] = 1.0
        obs = pl.KVObserver(runner, 2, 1, 3, lambda: None, device_type="cpu")
        obs.install()
        self.assertFalse(obs.removed())
        with self.assertRaises(AssertionError):
            obs.install()                                                                 # not twice
        mi1 = SimpleNamespace(attn_metadata=make_md([0, 1, 2], 3, 0))
        out = runner.execute_model(model_input=mi1, kv_caches=caches, num_steps=1)         # keyword call, as worker_base does
        self.assertIs(out, runner.result)                                                  # exact original result object
        self.assertEqual(len(runner.calls), 1)
        self.assertIs(runner.calls[0][0], mi1)
        self.assertIs(runner.calls[0][1], caches)
        mi2 = SimpleNamespace(attn_metadata=make_md([3, 4], 0, 2))
        runner.execute_model(mi2, caches)                                                  # positional call too
        s = obs.summary()
        self.assertEqual((s["steps_observed"], s["prefill_steps"], s["decode_steps"], s["unique_written_slots_all_steps"]), (2, 1, 1, 5))
        self.assertTrue(s["coverage_ok"] and s["all_written_fp16_finite"] and not s["problems"], s)
        obs.remove()
        self.assertTrue(obs.removed())
        self.assertNotIn("execute_model", vars(runner))
        runner.execute_model(mi1, caches)
        self.assertEqual(obs.summary()["steps_observed"], 2)                               # nothing observed after removal

    def test_failures_are_recorded_not_raised_and_restore_survives_exceptions(self):
        runner = self.make_runner()
        obs = pl.KVObserver(runner, 2, 1, 3, lambda: None, device_type="cpu")
        obs.install()
        caches = make_caches()
        runner.execute_model(SimpleNamespace(attn_metadata=SimpleNamespace(slot_mapping=torch.tensor([0]))), caches)    # wrong metadata class
        runner.execute_model(SimpleNamespace(attn_metadata=make_md([0], 1, 0)), [torch.empty(0)])                       # profile-style call: no real cache
        self.assertEqual(len(runner.calls), 2)                                                                            # execution untouched
        s = obs.summary()
        self.assertEqual(s["steps_observed"], 0)
        self.assertTrue(any("FlashAttentionMetadata" in p for p in s["problems"]))
        self.assertFalse(s["all_written_fp16_finite"] or s["coverage_ok"])
        obs.remove()

        def boom(*a, **k):
            raise RuntimeError("engine failure")
        runner2 = self.make_runner()
        runner2.execute_model = boom                                                       # instance attribute from someone else: refused
        with self.assertRaises(AssertionError):
            pl.KVObserver(runner2, 2, 1, 3, lambda: None).install()
        runner3 = self.make_runner()
        type(runner3).execute_model = lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("engine failure"))
        try:
            o3 = pl.KVObserver(runner3, 2, 1, 3, lambda: None, device_type="cpu")
            o3.install()
            try:
                with self.assertRaises(RuntimeError):
                    runner3.execute_model(SimpleNamespace(attn_metadata=make_md([0], 1, 0)), make_caches())
            finally:
                o3.remove()
            self.assertTrue(o3.removed())
        finally:
            del type(runner3).execute_model

    def test_other_backend_is_an_integration_prerequisite(self):
        runner = self.make_runner()
        runner.attn_backend = SimpleNamespace(get_name=lambda: "XFORMERS")
        obs = pl.KVObserver(runner, 2, 1, 3, lambda: None, device_type="cpu")
        obs.install()
        runner.execute_model(SimpleNamespace(attn_metadata=make_md([0], 1, 0)), make_caches())
        obs.remove()
        s = obs.summary()
        self.assertEqual(s["steps_observed"], 0)
        self.assertTrue(any("XFORMERS" in p for p in s["problems"]))

    def test_per_step_profiler_attributes_kernels_to_phase(self):
        runner = self.make_runner()
        caches = make_caches()
        for c in caches:
            c[:, :, :] = 1.0
        obs = pl.KVObserver(runner, 2, 1, 3, lambda: None, profiler_factory=lambda: FakeProf([PACKED3]), device_type="cpu")
        obs.install()
        runner.execute_model(SimpleNamespace(attn_metadata=make_md([0, 1], 2, 0)), caches)
        runner.execute_model(SimpleNamespace(attn_metadata=make_md([2], 0, 1)), caches)
        obs.remove()
        self.assertEqual([(s["phase"], s["names"]) for s in obs.step_kernels], [("prefill", [PACKED3]), ("decode", [PACKED3])])


class ToyProj(torch.nn.Module if torch else object):
    def __init__(self, i, o, dtype=None):
        super().__init__()
        self.lin = torch.nn.Linear(i, o, bias=False).to(dtype or torch.float32)

    def forward(self, x):
        return self.lin(x), None                                                        # vLLM linear layers return (output, bias)


def toy_model(layers=2, dtype=None):
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.layers = torch.nn.ModuleList()
    for _ in range(layers):
        L = torch.nn.Module()
        L.self_attn = torch.nn.Module()
        L.self_attn.qkv_proj, L.self_attn.o_proj = ToyProj(4, 6, dtype), ToyProj(6, 4, dtype)
        L.mlp = torch.nn.Module()
        L.mlp.gate_up_proj, L.mlp.down_proj = ToyProj(4, 8, dtype), ToyProj(8, 4, dtype)
        root.model.layers.append(L)
    return root


def toy_forward(root, x):
    for L in root.model.layers:
        a = L.self_attn.qkv_proj(x)[0]
        a = L.self_attn.o_proj(a)[0]
        m = L.mlp.gate_up_proj(a)[0]
        x = L.mlp.down_proj(m)[0]
    return x


@need
class ActivationObserverTests(unittest.TestCase):
    def test_read_only_hooks_dtype_finiteness_and_removal(self):
        model = toy_model()
        x = torch.randn(3, 4)
        baseline = toy_forward(model, x)
        obs = pl.ActivationObserver(model, pl.projection_names(2))
        obs.install()
        with self.assertRaises(AssertionError):
            pl.assert_no_hooks(model)
        self.assertTrue(torch.equal(toy_forward(model, x), baseline))                    # hooks return None: outputs unchanged
        s = obs.summary(expect_dtype="torch.float32")
        self.assertEqual((s["n_modules_expected"], s["n_modules_observed"], s["total_calls"]), (8, 8, 8))
        self.assertTrue(s["all_fp16_finite"], s)                                          # (dtype argument adapted to the toy FP32 model)
        s16 = obs.summary(expect_dtype="torch.float16")
        self.assertFalse(s16["all_fp16_finite"])                                          # FP32 activations are NOT accepted as FP16
        obs.remove()
        pl.assert_no_hooks(model)
        self.assertEqual(obs.handles, [])

    def test_nonfinite_activation_and_unobserved_module_are_reported(self):
        model = toy_model(layers=1)
        obs = pl.ActivationObserver(model, pl.projection_names(1))
        obs.install()
        x = torch.randn(3, 4)
        x[0, 0] = float("nan")
        toy_forward(model, x)
        obs.remove()
        s = obs.summary(expect_dtype="torch.float32")
        self.assertFalse(s["all_fp16_finite"])
        self.assertTrue(any("nonfinite" in p for p in s["problems"]))
        fresh = pl.ActivationObserver(toy_model(layers=1), pl.projection_names(1))
        self.assertTrue(any("not observed" in p for p in fresh.summary()["problems"]))     # never called -> not a pass


class _Named:
    pass


def fake_class(name):
    return type(name, (), {})


@need
class ProfileAndRuntimeTests(unittest.TestCase):
    def good_resolved(self):
        return {"dtype": "torch.float16", "quantization": "gptq", "max_model_len": 2048, "seed": 295, "trust_remote_code": False, "enforce_eager": True, "kv_cache_dtype": "auto",
                "block_size": 16, "enable_prefix_caching": False, "gpu_memory_utilization": 0.85, "num_gpu_blocks": 1000, "max_num_seqs": 16, "max_num_batched_tokens": 4096,
                "enable_chunked_prefill": False, "tensor_parallel_size": 1, "pipeline_parallel_size": 1, "distributed_executor_backend": "uni", "world_size": 1,
                "generation_config_fields": {"eos_token_id": [1]}}

    def test_profile_check_flags_each_deviation(self):
        self.assertEqual(pl.check_profile(self.good_resolved(), pl.COMMON_ENGINE_PROFILE), [])
        for k, v in (("dtype", "torch.bfloat16"), ("kv_cache_dtype", "fp8"), ("enforce_eager", False), ("enable_chunked_prefill", True), ("max_num_seqs", 8), ("tensor_parallel_size", 2),
                     ("distributed_executor_backend", "mp"), ("enable_prefix_caching", True), ("max_model_len", 4096), ("gpu_memory_utilization", 0.9), ("seed", 1)):
            bad = dict(self.good_resolved(), **{k: v})
            self.assertTrue(pl.check_profile(bad, pl.COMMON_ENGINE_PROFILE), k)
        missing = {k: v for k, v in self.good_resolved().items() if k != "kv_cache_dtype"}
        self.assertTrue(pl.check_profile(missing, pl.COMMON_ENGINE_PROFILE))              # absent is NOT inferred from 'auto'
        p = pl.COMMON_ENGINE_PROFILE
        self.assertEqual((p["dtype"], p["kv_cache_dtype"], p["tensor_parallel_size"], p["enforce_eager"], p["max_model_len"], p["max_num_seqs"], p["max_num_batched_tokens"],
                          p["gpu_memory_utilization"], p["enable_prefix_caching"], p["enable_chunked_prefill"], p["seed"], p["trust_remote_code"], p["distributed_executor_backend"]),
                         ("half", "auto", 1, True, 2048, 16, 4096, 0.85, False, False, 295, False, "uni"))

    def test_resolve_profile_and_common_hash_ignores_only_arm_specific_fields(self):
        engine = SimpleNamespace(vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16, quantization="gptq", max_model_len=2048, seed=295, trust_remote_code=False, enforce_eager=True),
            cache_config=SimpleNamespace(cache_dtype="auto", block_size=16, enable_prefix_caching=False, gpu_memory_utilization=0.85, num_gpu_blocks=7),
            scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=4096, chunked_prefill_enabled=False),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, distributed_executor_backend="uni", world_size=1)),
            generation_config_fields={"eos_token_id": [1]})
        r = pl.resolve_profile(engine)
        self.assertEqual(pl.check_profile(r, pl.COMMON_ENGINE_PROFILE), [])
        h = pl.common_profile_sha(r, {"x": 1})
        self.assertEqual(h, pl.common_profile_sha(dict(r, quantization=None, num_gpu_blocks=99), {"x": 1}))        # arm-specific
        self.assertNotEqual(h, pl.common_profile_sha(dict(r, generation_config_fields={"eos_token_id": [2]}), {"x": 1}))   # effective EOS defaults must match across arms
        self.assertNotEqual(h, pl.common_profile_sha(dict(r, max_num_seqs=8), {"x": 1}))
        self.assertEqual(pl.resolve_profile(SimpleNamespace())["dtype"], str(pl.ABSENT))

    def test_locate_runtime_proves_actual_classes(self):
        def llm(names=None, caches=1):
            names = dict({"executor": "UniProcExecutor", "driver_worker": "WorkerWrapperBase", "worker": "Worker", "model_runner": "ModelRunner", "model": "Qwen2ForCausalLM"}, **(names or {}))
            model = fake_class(names["model"])()
            runner = fake_class(names["model_runner"])()
            runner.model = model
            worker = fake_class(names["worker"])()
            worker.model_runner, worker.gpu_cache = runner, [object()] * caches
            dw = fake_class(names["driver_worker"])()
            dw.worker = worker
            ex = fake_class(names["executor"])()
            ex.driver_worker = dw
            return SimpleNamespace(llm_engine=SimpleNamespace(model_executor=ex))
        self.assertTrue(pl.locate_runtime(llm())["ok"])
        self.assertFalse(pl.locate_runtime(llm({"executor": "MultiprocessingDistributedExecutor"}))["ok"])
        self.assertFalse(pl.locate_runtime(llm({"model_runner": "PoolingModelRunner"}))["ok"])
        self.assertFalse(pl.locate_runtime(llm(caches=2))["ok"])                              # one virtual engine only
        with self.assertRaises(AttributeError):
            pl.locate_runtime(SimpleNamespace(llm_engine=SimpleNamespace(model_executor=SimpleNamespace())))

    def test_source_pins_bytes_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.py").write_bytes(b"alpha")
            (root / "sub").mkdir()
            (root / "sub" / "b.so").write_bytes(b"beta")
            pins = {"a.py": pl.sha_bytes(b"alpha"), "sub/b.so": pl.sha_bytes(b"beta")}
            self.assertTrue(pl.verify_source_pins(root, pins)["ok"])
            (root / "a.py").write_bytes(b"alpha2")
            r = pl.verify_source_pins(root, pins)
            self.assertFalse(r["ok"])
            self.assertEqual(r["mismatched"], ["a.py"])
            self.assertFalse(pl.verify_source_pins(root, {**pins, "missing.py": "0" * 64})["ok"])
        self.assertTrue(all(pl.is_hex64(v) for v in pl.VLLM_SOURCE_PINS.values()))
        self.assertEqual(len(pl.VLLM_SOURCE_PINS), 13)
        self.assertIn("_C.abi3.so", pl.VLLM_SOURCE_PINS)

    def test_engine_kwargs_force_explicit_gptq_and_original_tokenizer_and_generation_config(self):
        packed = pl.engine_kwargs("int3", "/m/int3", "/m/orig")
        orig = pl.engine_kwargs("original", "/m/orig", "/m/orig")
        self.assertEqual((packed["quantization"], orig["quantization"]), ("gptq", None))
        for kw in (packed, orig):
            self.assertEqual((kw["tokenizer"], kw["generation_config"], kw["dtype"], kw["distributed_executor_backend"], kw["kv_cache_dtype"]), ("/m/orig", "/m/orig", "half", "uni", "auto"))
            self.assertTrue(all(kw[k] == v for k, v in pl.COMMON_ENGINE_PROFILE.items()))
        self.assertEqual(packed["model"], "/m/int3")


def toy_cfg():
    return {"hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 6, "tie_word_embeddings": True, "num_hidden_layers": 1}


def toy_source(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: (torch.randn(*s, generator=g)).to(torch.bfloat16)  # noqa: E731
    pre = "model.layers.0."
    return {pre + "self_attn.q_proj.weight": r(8, 8), pre + "self_attn.k_proj.weight": r(4, 8), pre + "self_attn.v_proj.weight": r(4, 8),
            pre + "self_attn.q_proj.bias": r(8), pre + "self_attn.k_proj.bias": r(4), pre + "self_attn.v_proj.bias": r(4), pre + "self_attn.o_proj.weight": r(8, 8),
            pre + "mlp.gate_proj.weight": r(6, 8), pre + "mlp.up_proj.weight": r(6, 8), pre + "mlp.down_proj.weight": r(8, 6),
            pre + "input_layernorm.weight": r(8), pre + "post_attention_layernorm.weight": r(8), "model.embed_tokens.weight": r(10, 8), "model.norm.weight": r(8)}


def toy_loaded(src):
    p, f = "model.layers.0.", lambda t: t.to(torch.float16)  # noqa: E731
    cat = torch.cat
    return {p + "self_attn.qkv_proj.weight": cat([f(src[p + "self_attn.q_proj.weight"]), f(src[p + "self_attn.k_proj.weight"]), f(src[p + "self_attn.v_proj.weight"])]),
            p + "self_attn.qkv_proj.bias": cat([f(src[p + "self_attn.q_proj.bias"]), f(src[p + "self_attn.k_proj.bias"]), f(src[p + "self_attn.v_proj.bias"])]),
            p + "self_attn.o_proj.weight": f(src[p + "self_attn.o_proj.weight"]),
            p + "mlp.gate_up_proj.weight": cat([f(src[p + "mlp.gate_proj.weight"]), f(src[p + "mlp.up_proj.weight"])]), p + "mlp.down_proj.weight": f(src[p + "mlp.down_proj.weight"]),
            p + "input_layernorm.weight": f(src[p + "input_layernorm.weight"]), p + "post_attention_layernorm.weight": f(src[p + "post_attention_layernorm.weight"]),
            "model.embed_tokens.weight": f(src["model.embed_tokens.weight"]), "model.norm.weight": f(src["model.norm.weight"])}


@need
class LoadedDenseMappingTests(unittest.TestCase):
    def check(self, src, loaded, **kw):
        inv = {n: {"dtype": "BF16"} for n in src}
        return pl.check_loaded_dense(loaded, lambda n: src[n], inv, toy_cfg(), True, **kw)

    def test_fused_qkv_and_gate_up_slices_equal_the_fp16_cast_in_order(self):
        src = toy_source()
        r = self.check(src, toy_loaded(src))
        self.assertTrue(r["all_equal"], r["mismatches"])
        self.assertEqual(r["compared"], 14)
        self.assertEqual(pl.map_source_to_loaded("model.layers.3.self_attn.v_proj.bias", pl.fused_dims(toy_cfg())), ("model.layers.3.self_attn.qkv_proj.bias", (12, 16)))
        self.assertEqual(pl.map_source_to_loaded("model.layers.3.mlp.up_proj.weight", pl.fused_dims(toy_cfg())), ("model.layers.3.mlp.gate_up_proj.weight", (6, 12)))
        self.assertEqual(pl.map_source_to_loaded("model.embed_tokens.weight", pl.fused_dims(toy_cfg())), ("model.embed_tokens.weight", None))

    def test_order_swap_value_drift_missing_param_and_bf16_are_rejected(self):
        src, p = toy_source(), "model.layers.0."
        loaded = toy_loaded(src)
        swapped = dict(loaded)
        swapped[p + "self_attn.qkv_proj.weight"] = torch.cat([loaded[p + "self_attn.qkv_proj.weight"][:8], loaded[p + "self_attn.qkv_proj.weight"][12:], loaded[p + "self_attn.qkv_proj.weight"][8:12]])
        r = self.check(src, swapped)
        self.assertFalse(r["all_equal"])
        self.assertTrue(any("k_proj" in m or "v_proj" in m for m in r["mismatches"]))      # k,v order swapped inside the fused tensor
        drift = dict(loaded)
        drift["model.embed_tokens.weight"] = loaded["model.embed_tokens.weight"].clone()
        drift["model.embed_tokens.weight"][0, 0] += 1
        self.assertFalse(self.check(src, drift)["all_equal"])
        missing = {k: v for k, v in loaded.items() if k != "model.norm.weight"}
        self.assertTrue(any("missing" in m for m in self.check(src, missing)["mismatches"]))
        bf = dict(loaded)
        bf["model.norm.weight"] = src["model.norm.weight"]                                    # BF16 parameter is NOT the FP16 profile
        self.assertFalse(self.check(src, bf)["all_equal"])
        wrong_hash = self.check(src, loaded, expected_cast_sha={p + "input_layernorm.weight": "0" * 64})
        self.assertFalse(wrong_hash["all_equal"])
        ok_hash = self.check(src, loaded, expected_cast_sha={p + "input_layernorm.weight": pl.tensor_sha(loaded[p + "input_layernorm.weight"])})
        self.assertTrue(ok_hash["all_equal"])

    def test_quantized_tensors_are_not_compared_to_dense_and_tied_head_is_checked(self):
        src = toy_source()
        inv = {n: {"dtype": "BF16"} for n in src}
        inv["model.layers.0.mlp.down_proj.qweight"] = {"dtype": "I32"}
        for k in ("mlp.down_proj.weight",):
            del inv["model.layers.0." + k]
        loaded = toy_loaded(src)
        del loaded["model.layers.0.mlp.down_proj.weight"]

        def read(n):
            if n.endswith("qweight"):
                raise AssertionError("a packed tensor must never be read as a dense source")
            return src[n]
        r = pl.check_loaded_dense(loaded, read, inv, toy_cfg(), True)
        self.assertTrue(r["all_equal"], r["mismatches"])
        src2 = dict(src, **{"lm_head.weight": src["model.embed_tokens.weight"]})
        self.assertTrue(self.check(src2, toy_loaded(src))["all_equal"])
        src3 = dict(src, **{"lm_head.weight": src["model.embed_tokens.weight"] * 2})
        self.assertFalse(self.check(src3, toy_loaded(src))["all_equal"])

    def test_parameter_inventory_is_stable(self):
        a = pl.parameter_inventory({"x": torch.nn.Parameter(torch.zeros(2, dtype=torch.float16)), "y": torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))})
        b = pl.parameter_inventory({"y": torch.nn.Parameter(torch.zeros(1, dtype=torch.float32)), "x": torch.nn.Parameter(torch.zeros(2, dtype=torch.float16))})
        self.assertEqual(a["inventory_sha256"], b["inventory_sha256"])
        self.assertEqual(a["by_dtype"], {"torch.float16": 1, "torch.float32": 1})


class GPTQLinearMethod:
    def __init__(self, bits=3, gs=128, da=True):
        self.quant_config = SimpleNamespace(weight_bits=bits, group_size=gs, desc_act=da)


class GPTQMarlinLinearMethod(GPTQLinearMethod):
    pass


@need
class QuantizedModuleReportTests(unittest.TestCase):
    def model(self, method_cls=GPTQLinearMethod, state="READY", bits=3):
        root = toy_model(layers=1)
        for n in pl.projection_names(1):
            mod = root.get_submodule(n)
            mod.quant_method = method_cls(bits)
            mod.exllama_state = SimpleNamespace(name=state)
            mod.qweight = torch.zeros(3, 4, dtype=torch.int32)
            mod.g_idx = torch.zeros(5, dtype=torch.int32)
        return root

    def test_gptq_ready_accepted_marlin_or_unready_rejected(self):
        self.assertTrue(pl.quantized_module_report(self.model(), 1, 3, 128, True)["all_gptq_ready"])
        self.assertFalse(pl.quantized_module_report(self.model(GPTQMarlinLinearMethod), 1, 3, 128, True)["all_gptq_ready"])        # silent Marlin switch
        self.assertFalse(pl.quantized_module_report(self.model(state="UNINITIALIZED"), 1, 3, 128, True)["all_gptq_ready"])
        self.assertFalse(pl.quantized_module_report(self.model(bits=4), 1, 3, 128, True)["all_gptq_ready"])
        self.assertFalse(pl.quantized_module_report(self.model(), 1, 3, 64, True)["all_gptq_ready"])


@need
class ArtifactAuditTests(unittest.TestCase):
    def tiny(self, root, bits=3, group=32, k=64, n=32, drop=None, bad_qzeros=False):
        pre = "model.layers.0.mlp.down_proj"
        t = {f"{pre}.qweight": torch.zeros(k * bits // 32, n, dtype=torch.int32), f"{pre}.qzeros": torch.zeros(k // group, (n * bits) // 32 + (1 if bad_qzeros else 0), dtype=torch.int32),
             f"{pre}.scales": torch.ones(k // group, n, dtype=torch.float16), f"{pre}.g_idx": (torch.arange(k) // group).to(torch.int32),
             "model.embed_tokens.weight": torch.zeros(10, 4, dtype=torch.float16), "model.layers.0.self_attn.q_proj.bias": torch.zeros(4, dtype=torch.float16)}
        if drop:
            del t[f"{pre}.{drop}"]
        save_file(t, str(Path(root) / "model.safetensors"))
        return pl.tensor_inventory(root, ["model.safetensors"])

    def test_inventory_records_actual_storage_and_exceptions(self):
        with tempfile.TemporaryDirectory() as d:
            inv = self.tiny(d)
            s = pl.summarize_inventory(inv, 3, 32)
            self.assertEqual((s["n_quantized_modules"], s["n_problems"], s["quantized_weight_elements"], s["fp_exception_tensors"]), (1, 0, 64 * 32, 2))
            self.assertEqual(s["bytes_by_quant_suffix"], {"qweight": 6 * 32 * 4, "qzeros": 2 * 3 * 4, "scales": 2 * 32 * 2, "g_idx": 64 * 4})
            self.assertEqual(s["fp_bytes_by_dtype"], {"F16": 10 * 4 * 2 + 4 * 2})
            packed = 6 * 32 * 4 + 2 * 3 * 4 + 2 * 32 * 2 + 64 * 4
            self.assertAlmostEqual(s["effective_bits_per_quantized_weight_packed_only"], 8 * packed / (64 * 32))
            self.assertGreater(s["effective_bits_per_parameter_all_tensors"], 0)
            self.assertEqual(s["fp_exception_names_non_layer"], ["model.embed_tokens.weight"])
        with tempfile.TemporaryDirectory() as d:
            self.assertGreater(pl.summarize_inventory(self.tiny(d, bad_qzeros=True), 3, 32)["n_problems"], 0)         # qzeros shape
        with tempfile.TemporaryDirectory() as d:
            self.assertGreater(pl.summarize_inventory(self.tiny(d, drop="qzeros"), 3, 32)["n_problems"], 0)          # module coverage
        with tempfile.TemporaryDirectory() as d:
            self.assertGreater(pl.summarize_inventory(self.tiny(d), 4, 32)["n_problems"], 0)                          # declared bits inconsistent with the shapes

    def test_inventory_requires_consistent_index_and_unique_tensors(self):
        with tempfile.TemporaryDirectory() as d:
            self.tiny(d)
            (Path(d) / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.embed_tokens.weight": "model.safetensors"}}))
            with self.assertRaises(AssertionError):
                pl.tensor_inventory(d, ["model.safetensors"])
        with tempfile.TemporaryDirectory() as d:
            save_file({"a": torch.zeros(1)}, str(Path(d) / "m1.safetensors"))
            save_file({"a": torch.zeros(1)}, str(Path(d) / "m2.safetensors"))
            with self.assertRaises(AssertionError):
                pl.tensor_inventory(d, ["m1.safetensors", "m2.safetensors"])

    def test_gptq_parameters_conflicts_and_community_requirements(self):
        qc = {"bits": 3, "group_size": 128, "desc_act": True, "sym": True, "checkpoint_format": "gptq", "quant_method": "gptq", "meta": {"v2": False}}
        p = pl.gptq_params({"config_quantization_config": qc, "quantize_config_json": dict(qc)})
        self.assertEqual(pl.community_requirements(p), [])
        self.assertEqual(p["conflicts"], [])
        for k, v in (("bits", 4), ("group_size", 64), ("sym", False), ("desc_act", False), ("checkpoint_format", "gptq_v2")):
            bad = pl.gptq_params({"config_quantization_config": dict(qc, **{k: v}), "quantize_config_json": None})
            self.assertTrue(pl.community_requirements(bad), k)
        v2 = pl.gptq_params({"config_quantization_config": dict(qc, meta={"v2": True}), "quantize_config_json": None})
        self.assertTrue(any("GPTQv1" in m for m in pl.community_requirements(v2)))
        conflict = pl.gptq_params({"config_quantization_config": qc, "quantize_config_json": dict(qc, group_size=64)})
        self.assertTrue(conflict["conflicts"])
        self.assertTrue(pl.community_requirements(conflict))
        self.assertIsNone(pl.gptq_params({"config_quantization_config": None, "quantize_config_json": None}))
        self.assertTrue(pl.community_requirements(None))

    def test_file_tree_verification_is_exact_and_manifest_pins_are_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "m"
            root.mkdir()
            (root / "a.txt").write_bytes(b"alpha")
            files = {"a.txt": {"bytes": 5, "sha256": pl.sha_bytes(b"alpha")}}
            self.assertEqual(pl.verify_tree(root, files), {"a.txt": pl.sha_bytes(b"alpha")})
            (root / "extra.txt").write_bytes(b"x")
            with self.assertRaises(AssertionError):
                pl.verify_tree(root, files)
            self.assertEqual(list(pl.verify_tree(root, files, exact=False)), ["a.txt"])
            (root / "extra.txt").unlink()
            (root / "a.txt").write_bytes(b"alphb")
            with self.assertRaises(AssertionError):
                pl.verify_tree(root, files)
            (root / "a.txt").unlink()
            os.symlink(root / "extra-target", root / "a.txt")
            with self.assertRaises(AssertionError):
                pl.verify_tree(root, files)
            manifest = Path(d) / "manifest.json"
            manifest.write_text(json.dumps({"repo": pl.PINS["int3"]["repo"], "revision": pl.PINS["int3"]["revision"], "files": files}))
            with self.assertRaises(AssertionError):                                                                      # invented manifest != pinned manifest sha
                pl.verify_artifact("int3", manifest, root)
        for arm, pin in pl.PINS.items():
            self.assertTrue(is_hex40(pin["revision"]) and pl.is_hex64(pin["manifest_sha256"]), arm)
        self.assertEqual(pl.PINS["original"]["manifest_sha256"], pl.PINS["int4"]["manifest_sha256"])

    def test_manifest_loading_supports_combined_and_single_forms(self):
        with tempfile.TemporaryDirectory() as d:
            combined = Path(d) / "c.json"
            combined.write_text(json.dumps({"models": {"bf16": {"repo": "r", "revision": "v", "files": {}}}}))
            self.assertEqual(pl.load_manifest(combined, "bf16")["repo"], "r")
            with self.assertRaises(AssertionError):
                pl.load_manifest(combined, None)
            single = Path(d) / "s.json"
            single.write_text(json.dumps({"repo": "r2", "revision": "v2", "files": {}}))
            self.assertEqual(pl.load_manifest(single)["repo"], "r2")


def is_hex40(x):
    return isinstance(x, str) and len(x) == 40 and all(c in "0123456789abcdef" for c in x)


class FakeTok:
    def __init__(self, bos=False, shift=0):
        self.bos, self.shift = bos, shift
        self.bos_token_id, self.eos_token_id, self.pad_token_id, self.vocab_size = None, 9, 9, 100

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False and add_generation_prompt is True and len(messages) == 1 and messages[0]["role"] == "user"
        return "<u>" + messages[0]["content"] + "<a>"

    def encode(self, text, add_special_tokens=True):
        ids = [(ord(c) + self.shift) % 97 for c in text]
        return ([1] + ids) if (add_special_tokens and self.bos) else ids


def evaluate_available():
    try:
        pl.frozen_evaluate()
        return True
    except Exception:                                                                 # noqa: BLE001
        return False


@need
class TokenPlanTests(unittest.TestCase):
    rows = [{"id": f"r{i}", "question": f"What is {i}+1?", "answer": f"work\n#### {i + 1}"} for i in range(20)]

    @unittest.skipUnless(evaluate_available(), "frozen evaluate.py contract not present")
    def test_plan_uses_frozen_user_text_original_template_batches_and_separate_gold(self):
        ev = pl.frozen_evaluate()
        built = pl.build_token_plan(self.rows, FakeTok(), ev)
        plan, gold = built["plan"], built["gold"]
        self.assertEqual((plan["n"], plan["batch_size"], plan["last_batch_size"], len(plan["batches"])), (20, 16, 4, 2))
        self.assertEqual(plan["batches"][1]["ids"], ["r16", "r17", "r18", "r19"])
        r0 = plan["requests"][0]
        text = ev.user_text(self.rows[0]["question"])
        self.assertEqual(r0["rendered_prompt"], "<u>" + text + "<a>")                       # exact original user_text + chat template
        self.assertEqual(r0["prompt_token_ids"], FakeTok().encode(r0["rendered_prompt"], add_special_tokens=False))
        self.assertEqual((r0["batch_index"], plan["requests"][17]["batch_index"], plan["requests"][17]["position_in_batch"]), (0, 1, 1))
        self.assertEqual(plan["token_stream_sha256"], pl.sha_bytes(b"".join(json.dumps(r["prompt_token_ids"], separators=(",", ":")).encode() + b"\n" for r in plan["requests"])))
        self.assertEqual([g["gold"] for g in gold][:3], ["1", "2", "3"])
        blob = json.dumps(plan)
        self.assertNotIn("####", blob.replace(ev.user_text("Q").split("\n", 1)[1], ""))     # gold / reference never inside the request plan
        self.assertTrue(all("gold" not in r and "answer" not in r for r in plan["requests"]))
        self.assertEqual(plan["n_not_fitting_context"], 0)
        self.assertEqual(plan["n_string_encoding_differs"], 0)
        tight = pl.build_token_plan(self.rows[:2], FakeTok(), ev, max_model_len=40)["plan"]
        self.assertEqual(tight["n_not_fitting_context"], 2)                                  # reported, never silently dropped
        self.assertEqual(tight["n"], 2)
        flagged = pl.build_token_plan(self.rows[:2], FakeTok(bos=True), ev)["plan"]
        self.assertEqual(flagged["n_string_encoding_differs"], 2)                           # string-prompt conversion would change tokens -> must be visible
        dup = self.rows[:2] + [dict(self.rows[0])]
        with self.assertRaises(AssertionError):
            pl.build_token_plan(dup, FakeTok(), ev)

    @unittest.skipUnless(evaluate_available(), "frozen evaluate.py contract not present")
    def test_tokenizer_parity_detects_any_difference(self):
        plan = pl.build_token_plan(self.rows, FakeTok(), pl.frozen_evaluate())["plan"]
        same = pl.tokenizer_parity(plan["requests"], FakeTok(), "int8")
        self.assertTrue(same["identical"])
        diff = pl.tokenizer_parity(plan["requests"], FakeTok(shift=1), "int3")
        self.assertFalse(diff["identical"])
        self.assertEqual(diff["n_mismatching"], 20)
        self.assertEqual(same["token_stream_sha256"], plan["token_stream_sha256"])

    def test_dev_rows_are_pinned_and_counted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dev.jsonl"
            p.write_text("\n".join(json.dumps(r) for r in [{"id": f"i{i}", "question": "q", "answer": "a #### 1"} for i in range(300)]) + "\n")
            self.assertEqual(len(pl.read_dev_rows(p, pl.sha_file(p))), 300)
            with self.assertRaises(AssertionError):
                pl.read_dev_rows(p, "0" * 64)
            p2 = Path(d) / "short.jsonl"
            p2.write_text(json.dumps({"id": "x", "question": "q", "answer": "a"}) + "\n")
            with self.assertRaises(AssertionError):
                pl.read_dev_rows(p2, pl.sha_file(p2))

    def test_frozen_parser_contract_is_hash_pinned_and_unmodified(self):
        self.assertTrue(pl.is_hex64(pl.EVALUATE_SHA))
        self.assertEqual(pl.EVALUATE_SHA, "70f66b07e66fffe678a0342060ac66620f94ac6cdf66646fd9805e359c7b9ca0")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "evaluate.py"
            p.write_text("def extract(t):\n    return None, 'changed'\n")
            with self.assertRaises(AssertionError):
                pl.load_frozen("ladder_tmp_eval", str(p), pl.EVALUATE_SHA)
        if evaluate_available():
            ev = pl.frozen_evaluate()
            self.assertEqual(ev.extract("so #### 12"), ("12", "hash-marker"))
            self.assertEqual(ev.extract("answer is 3 then 4")[1], "last-number-fallback")      # the existing fallback is preserved, not replaced


def good_proof(arm, companion="c" * 64, profile="p" * 64, desc_act=False):
    p = {"run_id": pl.RUN_ID, "kind": "engine_proof", "arm": arm, "completed": True, "proof_passed": True, "companion_sha256": companion, "common_profile_sha256": profile,
         "source_pins": {"ok": True}, "versions": {"ok": True}, "artifact_before_after_equal": True, "profile_errors": [], "runtime": {"ok": True}, "no_initial_hooks": True,
         "desc_act": desc_act, "layer_parity": [{"pass": True}] * 3, "smoke": {"prompt_tokens_unchanged": True, "repeat_exact": True, "kernel_evidence_ok": True},
         "activations": {"all_fp16_finite": True}, "kv": {"all_written_fp16_finite": True, "coverage_ok": True}, "observers_removed": True, "loaded_dense": {"all_equal": True}}
    if arm == "original":
        p["cast_audit_binding"] = {"profile_valid": True}
    else:
        p.update(quantized_modules={"all_gptq_ready": True}, canonical_decode={"qweight_repack_exact": True, "qzeros_repack_exact": True})
        if desc_act:
            p["g_idx_relationship"] = {"ok": True}
    return p


@need
class GateTests(unittest.TestCase):
    def test_every_gate_is_necessary(self):
        for arm in pl.ARMS:
            p = good_proof(arm, desc_act=(arm == "int3"))
            g = pl.proof_gates(p)
            self.assertTrue(all(g.values()), (arm, g))
        p = good_proof("int3", desc_act=True)
        flips = [("source_pins", lambda q: q["source_pins"].update(ok=False)), ("versions", lambda q: q["versions"].update(ok=False)),
                 ("artifact", lambda q: q.update(artifact_before_after_equal=False)), ("profile", lambda q: q.update(profile_errors=["x"])), ("runtime", lambda q: q["runtime"].update(ok=False)),
                 ("hooks0", lambda q: q.update(no_initial_hooks=False)), ("packed", lambda q: q["quantized_modules"].update(all_gptq_ready=False)),
                 ("roundtrip", lambda q: q["canonical_decode"].update(qweight_repack_exact=False)), ("gidx", lambda q: q["g_idx_relationship"].update(ok=False)),
                 ("parity", lambda q: q["layer_parity"].append({"pass": False})), ("tokens", lambda q: q["smoke"].update(prompt_tokens_unchanged=False)),
                 ("repeat", lambda q: q["smoke"].update(repeat_exact=False)), ("kernel", lambda q: q["smoke"].update(kernel_evidence_ok=False)),
                 ("act", lambda q: q["activations"].update(all_fp16_finite=False)), ("kv", lambda q: q["kv"].update(all_written_fp16_finite=False)),
                 ("kvcov", lambda q: q["kv"].update(coverage_ok=False)), ("removed", lambda q: q.update(observers_removed=False)), ("dense", lambda q: q["loaded_dense"].update(all_equal=False))]
        for name, f in flips:
            q = copy.deepcopy(p)
            f(q)
            self.assertFalse(all(pl.proof_gates(q).values()), name)
        o = good_proof("original")
        o["cast_audit_binding"]["profile_valid"] = False
        self.assertFalse(all(pl.proof_gates(o).values()))
        self.assertFalse(all(pl.proof_gates({"arm": "int4"}).values()))                      # an empty / aborted proof can never pass

    def make_files(self, d, mutate=None):
        files, shas = {}, {}
        for arm in pl.ARMS:
            p = good_proof(arm, desc_act=(arm == "int3"))
            if mutate:
                mutate(arm, p)
            path = Path(d) / f"{arm}.json"
            shas[arm] = pl.write_json(path, p)
            files[arm] = path
        return files, shas

    def test_ladder_gate_needs_four_passed_proofs_one_companion_one_profile(self):
        with tempfile.TemporaryDirectory() as d:
            files, shas = self.make_files(d)
            gate = pl.verify_proofs(files, shas, "c" * 64)
            self.assertTrue(gate["quality_allowed"], gate["errors"])
            self.assertEqual(gate["common_profile_sha256"], "p" * 64)
            self.assertFalse(pl.verify_proofs({k: v for k, v in files.items() if k != "int8"}, shas, "c" * 64)["quality_allowed"])        # an absent arm
            self.assertFalse(pl.verify_proofs(files, dict(shas, int4="0" * 64), "c" * 64)["quality_allowed"])                                 # altered proof hash
            self.assertFalse(pl.verify_proofs(files, shas, "d" * 64)["quality_allowed"])                                                       # different companion source
        with tempfile.TemporaryDirectory() as d:
            files, shas = self.make_files(d, lambda arm, p: p.update(proof_passed=False) if arm == "int3" else None)
            r = pl.verify_proofs(files, shas, "c" * 64)
            self.assertFalse(r["quality_allowed"])
            self.assertTrue(any("int3" in e for e in r["errors"]))
        with tempfile.TemporaryDirectory() as d:
            files, shas = self.make_files(d, lambda arm, p: p.update(common_profile_sha256=("q" * 64 if arm == "int8" else "p" * 64)))
            self.assertFalse(pl.verify_proofs(files, shas, "c" * 64)["quality_allowed"])                                                       # profiles differ
        with tempfile.TemporaryDirectory() as d:
            files, shas = self.make_files(d, lambda arm, p: p["layer_parity"].append({"pass": False}) if arm == "int4" else None)
            self.assertFalse(pl.verify_proofs(files, shas, "c" * 64)["quality_allowed"])                                                       # gate recomputed from the stored proof

    def test_quality_must_refuse_absent_or_failed_gate(self):
        with tempfile.TemporaryDirectory() as d:
            ok = Path(d) / "ok.json"
            sha = pl.write_json(ok, {"kind": "ladder_gate", "quality_allowed": True, "errors": []})
            self.assertTrue(pl.require_ladder_gate(ok, sha)["quality_allowed"])
            with self.assertRaises(AssertionError):
                pl.require_ladder_gate(ok, "0" * 64)
            with self.assertRaises(AssertionError):
                pl.require_ladder_gate(Path(d) / "absent.json", sha)
            bad = Path(d) / "bad.json"
            bsha = pl.write_json(bad, {"kind": "ladder_gate", "quality_allowed": False, "errors": ["x"]})
            with self.assertRaises(AssertionError):
                pl.require_ladder_gate(bad, bsha)


@need
class StaticContractTests(unittest.TestCase):
    def test_protocol_constants_and_pins(self):
        self.assertEqual((pl.PARITY_MS, pl.PARITY_REL_FRO_MAX, pl.PARITY_LAYER, pl.SEED), ((1, 16, 64), 0.02, 35, 295))
        self.assertEqual((pl.SMOKE_TEXT, pl.SMOKE_N, pl.SMOKE_NEW_TOKENS), ("Compute 2 + 2.", 16, 16))
        self.assertEqual((pl.MAX_NEW_TOKENS, pl.MAX_MODEL_LEN, pl.BATCH), (1024, 2048, 16))
        self.assertEqual(pl.ARM_BITS, {"int8": 8, "int4": 4, "int3": 3})
        self.assertEqual(pl.VLLM_VERSION, "0.8.5.post1")
        self.assertEqual(pl.VLLM_SOURCE_PINS["model_executor/layers/quantization/gptq.py"], "52fbd081c72399ad41597daa884cc40a1012fa892cc9ba42ca5fc88773d12692")
        self.assertEqual(pl.VLLM_SOURCE_PINS["_custom_ops.py"], "9d27e25ef6dcf891c98a18505b83a42c9ab7532ef861a20bccfd9e07746144b2")
        self.assertEqual(pl.VLLM_SOURCE_PINS["_C.abi3.so"], "4a68be9e249f248ace9215b8f59f47ae2d6ad42536bec7f8574b2e32f04892e6")
        self.assertTrue(all(pl.is_hex64(v) for v in pl.VLLM_SOURCE_PINS.values()))

    def test_no_quality_run_no_reserved_bank_no_conf_surface_and_cli_shape(self):
        text = Path(pl.__file__).read_text(encoding="utf-8")
        for forbidden in ("research-sealed", "confirmation_reader", "reserved300", "open_confirmation", "--quality", "sampling_params=SamplingParams(temperature=0, max_tokens=1024"):
            self.assertNotIn(forbidden, text)
        with self.assertRaises(SystemExit):
            pl.main(["quality-run"])
        with self.assertRaises(SystemExit):
            pl.main(["engine-proof", "--arm", "int4", "--original-dir", "x", "--original-manifest", "y", "--out", "z"])     # packed arm needs its own dir + manifest
        with self.assertRaises(SystemExit):
            pl.main(["audit-artifacts", "--arm", "int5", "--manifest", "a=b", "--model-dir", "a=b", "--out", "x"])

    def test_engine_proof_refuses_overwrite_and_forces_v0(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=False):
            out = Path(d) / "proof.json"
            out.write_text("{}")
            a = SimpleNamespace(arm="original", out=str(out))
            with self.assertRaises(FileExistsError):
                pl.run_engine_proof(a)
            self.assertEqual(os.environ["VLLM_USE_V1"], "0")

    def test_write_json_is_new_only_and_strict(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            pl.write_json(p, {"a": 1})
            with self.assertRaises(FileExistsError):
                pl.write_json(p, {"a": 2})
            with self.assertRaises(ValueError):
                pl.write_json(Path(d) / "nan.json", {"a": float("nan")})
        self.assertEqual(pl._jsonable({"s": {2, 1}, "f": float("inf"), "o": object.__class__}), {"s": [1, 2], "f": None, "o": repr(object.__class__)})


if __name__ == "__main__":
    unittest.main()
