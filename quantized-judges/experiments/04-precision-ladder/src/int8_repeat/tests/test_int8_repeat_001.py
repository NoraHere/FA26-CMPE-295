"""Tiny invented CPU tensors/fake CUDA-event names; no model/package/GPU/job calls."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import int8_repeat_001 as d

h = d.load_helper(os.environ.get("INT8_REPEAT_HELPER") or Path(__file__).resolve().parents[2] / "review-src002/precision_ladder_001.py")
PACKED = "_ZN4vllm4gptq33gemm_half_q_half_gptq_8bit_kernelILb1ELi8EEEvPK6__halfPKj"
RECON = "_ZN4vllm4gptq31reconstruct_exllama_8bit_kernelEPKjPKiS2_PK6__halfiiiPS5_"
DENSE = "ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_32x5_nn"


class Fixture:
    def __init__(self, mode="stable", names=None):
        self.x = torch.randn(64, 4, generator=torch.Generator().manual_seed(295)).half()
        self.refs = {m: torch.ones(m, 3, dtype=torch.float32) for m in (1, 16, 64)}
        self.state = {"qweight": torch.arange(4, dtype=torch.int32).reshape(2, 2), "qzeros": torch.ones(1, 3, dtype=torch.int32),
                      "scales": torch.ones(1, 3, dtype=torch.float16), "g_idx": torch.empty(0, dtype=torch.int32)}
        self.buffers = {m: torch.empty(m, 3, dtype=torch.float16) for m in (1, 16, 64)}
        self.calls, self.syncs, self.mode, self.names = [], 0, mode, names
        self.record, self.packet = {"quality_progression": d.NO_PROGRESSION}, {}
    def apply(self, x):
        m = x.shape[0]
        self.calls.append(m)
        out = self.buffers[m]
        out.fill_(1.0)  # reuse/in-place overwrite of previously returned FAKE buffer
        if self.mode == "vary" and m < 64 and len(self.calls) % 2:
            out[0, 0] += 2**-10
        if self.mode == "input": x[0, 0] += 1
        if self.mode == "state": self.state["qweight"][0, 0] += 1
        if self.mode == "clone" and len(self.calls) == 2: self.packet["output_M1_call1"][0, 0] += 1
        if self.mode == "alias": return x
        return out
    def sync(self): self.syncs += 1
    def factory(self):
        outer = self
        class Profiler:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def events(self):
                names = outer.names if outer.names is not None else ([PACKED] if outer.calls[-1] < 64 else [RECON, DENSE])
                return [type("E", (), {"device_type": "CPU", "name": "GPTQLinearMethod.apply"})()] + [type("E", (), {"device_type": "CUDA", "name": n})() for n in names]
        return Profiler()
    def run(self):
        d.collect_calls(h, self.apply, self.x, self.refs, self.state, self.sync, self.factory, lambda: {"native": "fixed fake stream"}, self.record, self.packet)
        self.record["integrity_complete"] = True
        return self.record


class RepeatDiagnosticTests(unittest.TestCase):
    def test_original_alias_is_resolved_to_exact_pin_before_constructor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            canonical, other = root / "canonical-original", root / "other-original"
            canonical.mkdir()
            other.mkdir()
            alias, wrong_alias = root / "home-alias", root / "wrong-home-alias"
            alias.symlink_to(canonical, target_is_directory=True)
            wrong_alias.symlink_to(other, target_is_directory=True)
            prior = {"original_dir": str(canonical.resolve(strict=True))}
            constructor = mock.Mock()
            original_dir = d.canonical_original(alias, prior)
            kwargs = h.engine_kwargs("int8", "invented-int8", original_dir)
            constructor(**kwargs)
            self.assertEqual(kwargs["tokenizer"], prior["original_dir"])
            self.assertEqual(kwargs["generation_config"], prior["original_dir"])
            constructor.assert_called_once()
            constructor.reset_mock()
            for path, pin in ((wrong_alias, prior), (alias, {"original_dir": str(alias)})):
                with self.subTest(path=path, pin=pin), self.assertRaisesRegex(AssertionError, "exactly equal"):
                    original_dir = d.canonical_original(path, pin)
                    constructor(**h.engine_kwargs("int8", "invented-int8", original_dir))
                constructor.assert_not_called()
            source = Path(d.__file__).read_text()
            self.assertLess(source.index("original_dir = canonical_original(a.original_dir, prior)"), source.index("tok = AutoTokenizer.from_pretrained(original_dir"))
            self.assertIn('LLM(**h.engine_kwargs("int8", a.model_dir, original_dir))', source)

    def test_fixed24_schedule_syncs_and_all28_pairs_with_independent_clones(self):
        f = Fixture()
        rec = f.run()
        self.assertEqual(f.calls, [1] * 8 + [16] * 8 + [64] * 8)
        self.assertEqual(f.syncs, 48)
        self.assertEqual([r["profiled"] for r in rec["calls"]], list(d.MODES) * 3)
        self.assertEqual(len(f.packet), 24)
        before = {n: h.tensor_sha(t) for n, t in f.packet.items()}
        for buffer in f.buffers.values(): buffer.fill_(27)
        self.assertEqual(before, {n: h.tensor_sha(t) for n, t in f.packet.items()})
        for row in rec["calls"]:
            self.assertEqual(row["input_before"], row["input_after"])
            self.assertEqual(row["output_aliases_live_input_or_state"], [])
            self.assertTrue(all(row["saved_clone_hash_checks"].values()))
            if not row["profiled"]:
                self.assertEqual(row["kernel_events"], "NOT_COLLECTED")
                self.assertIsNone(row["kernel_names"])
                self.assertIsNone(row["kernel_gate"])
        for block in rec["blocks"]:
            self.assertTrue(block["persistent_unchanged"])
            self.assertEqual(block["pairwise"]["n_pairs"], 28)
            self.assertEqual({n: x["pairs"] for n, x in block["pairwise"]["by_category"].items()}, {"within_profiled": 6, "within_unprofiled": 6, "cross_mode": 16})
        self.assertIn("NOT_REPRODUCED", d.interpretation(rec))
        self.assertEqual(rec["quality_progression"], "NO_QUALITY_PROGRESSION")

    def test_input_state_clone_and_live_alias_changes_stop_with_partial_evidence(self):
        for mode, message, calls in (("input", "input/stream", 1), ("state", "persistent", 8), ("clone", "saved-clone", 2), ("alias", "alias", 1)):
            with self.subTest(mode=mode):
                f = Fixture(mode)
                with self.assertRaisesRegex(AssertionError, message): f.run()
                self.assertEqual(len(f.calls), calls)
                self.assertEqual(len(f.packet), calls)
                self.assertTrue(f.record["blocks"])
                if mode == "state": self.assertFalse(f.record["blocks"][0]["persistent_unchanged"])

    def test_changed_exact_outputs_with_valid_parity_do_not_pass_exact_repeat(self):
        f = Fixture("vary")
        rec = f.run()
        self.assertTrue(rec["all_output_reference_parity"])
        self.assertFalse(rec["all_exact_within_each_M"])
        self.assertFalse(rec["blocks"][0]["pairwise"]["all_raw_exact"])
        self.assertTrue(rec["blocks"][2]["pairwise"]["all_raw_exact"])
        # This fixture varies only profiled vs unprofiled values, so it cannot
        # establish intrinsic unprofiled nondeterminism.
        self.assertIn("PROFILER_SENSITIVE", d.interpretation(rec))
        self.assertEqual(rec["quality_progression"], "NO_QUALITY_PROGRESSION")
        rec["blocks"][0]["pairwise"]["by_category"]["within_unprofiled"]["all_raw_exact"] = False
        self.assertIn("SUPPORTS_ROUTE_DEPENDENT", d.interpretation(rec))

    def test_missing_and_other_bit_profiled_events_fail_unprofiled_stays_absent(self):
        for names in ([], [PACKED.replace("8bit", "4bit")], [RECON.replace("8bit", "3bit"), DENSE], [DENSE]):
            with self.subTest(names=names):
                f = Fixture(names=names)
                with self.assertRaisesRegex(AssertionError, "kernel route"): f.run()
                self.assertEqual(len(f.calls), 2)
                self.assertEqual(f.record["calls"][0]["kernel_events"], "NOT_COLLECTED")
                self.assertIsNone(f.record["calls"][0]["kernel_names"])
                self.assertFalse(f.record["calls"][1]["kernel_gate"]["ok"])

    def test_raw_signed_zero_is_distinct_from_numerical_zero_no_ulp_claim(self):
        tensors = {"a": torch.tensor([[0.0, 1.0]], dtype=torch.float16), "b": torch.tensor([[-0.0, 1.0]], dtype=torch.float16)}
        rows = [{"packet_key": "a", "call_index": 1, "profiled": False}, {"packet_key": "b", "call_index": 2, "profiled": True}]
        pair = d.pairwise(h, rows, tensors)["pairs"][0]
        self.assertFalse(pair["raw_exact"])
        self.assertTrue(pair["numerically_equal"])
        self.assertEqual((pair["changed_values"], pair["changed_raw_fp16_values"], pair["max_abs"], pair["relative_frobenius"]), (0, 1, 0, 0))

    def test_exact_frozen_helper_lineage_and_no_generation_or_state_patch_surface(self):
        self.assertEqual(h.sha_file(h.__file__), d.HELPER_SHA)
        text = Path(d.__file__).read_text()
        for forbidden in (".generate(", "mod.qweight =", "mod.scales =", "torch.use_deterministic_algorithms(", "torch.set_float32_matmul_precision("):
            self.assertNotIn(forbidden, text)
        with self.assertRaisesRegex(AssertionError, "preserved108393"):
            d.failed_binding(h, "not-read", "0" * 64)
        self.assertEqual(d.RUN_ID, "precision-ladder-int8-repeat-001")


if __name__ == "__main__":
    unittest.main()
