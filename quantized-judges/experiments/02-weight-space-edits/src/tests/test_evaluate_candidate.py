"""CPU fixtures for evaluate_candidate.compare_arms and delta_check (synthetic records/tensors).

Run:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import canonical_gptq as cg  # noqa: E402
import evaluate_candidate as ec  # noqa: E402


def rec(i, ok, resp="r", pred="1"):
    return {"id": f"gsm8k-main-train-{i}", "correct": ok, "response": resp, "prediction": pred,
            "parse_method": "hash-marker", "finish_reason": "stop", "gold": "1"}


class CompareTests(unittest.TestCase):
    def setUp(self):
        # ids 1,2: regressions; 3,4: preserved; 5: int4 gain; 6,7: both wrong. 3217 is a fidelity target regression.
        spec = {1: (True, False), 2: (True, False), 3217: (True, False), 3: (True, True), 4: (True, True),
                5: (False, True), 6: (False, False), 7: (False, False)}
        self.bf16 = {f"gsm8k-main-train-{i}": rec(i, b, "bf") for i, (b, q) in spec.items()}
        self.int4 = {f"gsm8k-main-train-{i}": rec(i, q, "q4") for i, (b, q) in spec.items()}

    def test_counts_and_negative_cases(self):
        cand = {k: dict(v) for k, v in self.int4.items()}
        cand["gsm8k-main-train-1"].update(correct=True, response="fixed")        # rescued regression
        cand["gsm8k-main-train-3217"].update(correct=True, response="fixed2")    # rescued fidelity target
        cand["gsm8k-main-train-3"].update(correct=False, response="broke")       # broken preserved
        cand["gsm8k-main-train-5"].update(correct=False, response="broke2")      # broken gain
        cand["gsm8k-main-train-6"].update(correct=True, response="lucky")        # both-wrong now correct
        rep = ec.compare_arms(self.bf16, self.int4, cand)
        self.assertTrue(rep["scope"].startswith("FULL"))
        self.assertEqual((rep["rescued_original_regressions"], rep["of_regressions"]), (2, 3))
        self.assertEqual(rep["broken_original_preserved_correct"], 1)
        self.assertEqual(rep["broken_original_int4_gains"], 1)
        self.assertEqual(rep["new_errors_among_int4_correct"], 2)
        self.assertEqual(rep["both_wrong_now_correct"], 1)
        self.assertEqual(rep["both_wrong_response_changed"], 1)
        self.assertEqual(rep["candidate_correct"] - rep["original_int4_correct"], rep["net_paired_difference_vs_int4"])
        self.assertEqual(rep["net_paired_difference_vs_int4"], 2 - 1 - 1 + 1)
        self.assertEqual(rep["response_exact_match_to_int4"], 8 - 5)
        self.assertEqual(sorted(c["id"] for c in rep["negative_cases_candidate_wrong_where_int4_correct"]),
                         ["gsm8k-main-train-3", "gsm8k-main-train-5"])
        self.assertEqual([c["id"] for c in rep["answer_fidelity_targets"]], ["gsm8k-main-train-3217"])
        self.assertEqual(rep["answer_fidelity_targets_correct"], 1)

    def test_caveats_and_bf16_vulnerable_gain_accounting(self):
        spec = {5449: (False, True), 1657: (False, True), 6708: (False, True)}
        bf16 = {f"gsm8k-main-train-{i}": rec(i, b, "bf") for i, (b, q) in spec.items()}
        int4 = {f"gsm8k-main-train-{i}": rec(i, q, "q4") for i, (b, q) in spec.items()}
        cand = {k: dict(v) for k, v in int4.items()}
        cand["gsm8k-main-train-1657"].update(correct=False, response="broke")
        rep = ec.compare_arms(bf16, int4, cand)
        g = rep["bf16_final_number_corruption_gains"]
        self.assertEqual(len(g["ids_present"]), 3)
        self.assertEqual(g["still_correct"], 2)
        self.assertEqual(g["broken"], ["gsm8k-main-train-1657"])
        self.assertEqual(rep["broken_original_int4_gains"], 1)  # gain accounting unchanged
        self.assertEqual(len(ec.BF16_FINAL_NUMBER_CORRUPTION_GAINS), 13)
        self.assertTrue(any("agent" in c for c in rep["caveats"]))

    def test_partial_scope_is_labeled(self):
        cand = {k: v for k, v in self.int4.items() if k.endswith(("-1", "-2"))}
        rep = ec.compare_arms(self.bf16, self.int4, cand)
        self.assertTrue(rep["scope"].startswith("PARTIAL"))
        self.assertEqual(rep["n"], 2)

    def test_unchanged_reload_is_all_exact_matches(self):
        rep = ec.compare_arms(self.bf16, self.int4, {k: dict(v) for k, v in self.int4.items()})
        self.assertEqual(rep["response_exact_match_to_int4"], rep["n"])
        self.assertEqual(rep["net_paired_difference_vs_int4"], 0)
        self.assertEqual(rep["negative_cases_candidate_wrong_where_int4_correct"], [])


def synthetic_patch(seed=2):
    g = torch.Generator().manual_seed(seed)
    k, n, groups, rows = 64, 16, 4, 20
    codes = torch.randint(2, 14, (k, n), dtype=torch.uint8, generator=g)
    scales = (torch.rand(groups, n, generator=g) * 0.02 + 0.01).to(torch.float16)
    g_idx = (torch.arange(k) // (k // groups)).to(torch.int32)
    zeros = torch.full((groups, n), 8, dtype=torch.int16)
    sc = cg.scales_as_float32(scales, cg.SCALE_BF16)   # runtime-equivalent scales
    edits = [cg.CodeEdit(output=o, input=3 * o + 1, old_code=int(codes[3 * o + 1, o]),
                         new_code=int(codes[3 * o + 1, o]) + 1) for o in (0, 4, 9)]
    c2 = codes.clone()
    for e in edits:
        c2[e.input, e.output] = e.new_code
    x = (torch.randn(rows, k, generator=g) * 4).to(torch.bfloat16)
    db, dc = ec.dense_outputs(x, codes, sc, zeros, g_idx), ec.dense_outputs(x, c2, sc, zeros, g_idx)
    lin = cg.predicted_output_delta(x, edits, sc, g_idx, n)
    return dict(x=x, db=db, dc=dc, yb=db.to(torch.bfloat16), yc=dc.to(torch.bfloat16), edits=edits, lin=lin,
                num=torch.arange(rows) % 5 != 4, rows=rows, n=n)


class DeltaCheckTests(unittest.TestCase):
    def test_empirical_residual_report_without_acceptance_rule(self):
        s = synthetic_patch()
        rep, tens = ec.delta_check(s["x"], s["yb"], s["x"], s["yc"], s["db"], s["dc"], s["edits"], s["num"],
                                   linear_delta=s["lin"])
        self.assertTrue(rep["inputs_identical_exact"])
        for forbidden in ("native_matches_prediction_within_envelope", "ENVELOPE_DEFINITION", "limited_detectability",
                          "bf16_rounding_envelope_rms", "predicted_over_envelope"):
            self.assertNotIn(forbidden, rep)
        self.assertIn("NO_ACCEPTANCE_RULE", rep)
        self.assertTrue(len(rep["PENDING_MEASURED_CHECKS"]) >= 3)
        for region in ("numeric_rows", "all_rows"):
            r = rep["regions"][region]
            self.assertTrue(r["unedited_columns"]["clean_local_delta"])
            self.assertEqual(r["unedited_columns"]["nonzero_count"], 0)
            e = r["edited_columns"]
            for key in ("dense_delta", "native_delta", "elementwise_error_native_minus_dense_delta",
                        "baseline_residual_native_minus_dense", "candidate_residual_native_minus_dense",
                        "residual_difference_candidate_minus_baseline"):
                self.assertIn("rms", e[key])
            self.assertEqual(e["elementwise_error_native_minus_dense_delta"], e["residual_difference_candidate_minus_baseline"])
            self.assertEqual(sorted(e["per_column"]), ["0", "4", "9"])
            self.assertLess(r["linear_s_times_dq_vs_full_dequant_delta"]["max_abs"], 1e-4)
            self.assertIn("NOT a probabilistic guarantee", e["bound_note"])
        # identity: native_delta - dense_delta == candidate_residual - baseline_residual (elementwise, edited columns)
        lhs = tens["native_delta"] - tens["dense_delta"]
        rhs = tens["candidate_residual"] - tens["baseline_residual"]
        self.assertTrue(torch.allclose(lhs, rhs, atol=1e-5))
        self.assertEqual(tens["edited_columns"].tolist(), [0, 4, 9])
        self.assertEqual(tens["native_delta"].shape, (s["rows"], 3))

    def test_differing_inputs_abort(self):
        s = synthetic_patch()
        x2 = s["x"].clone()
        x2[3, 5] = x2[3, 5] + 1
        with self.assertRaises(ec.InputMismatch):
            ec.delta_check(s["x"], s["yb"], x2, s["yc"], s["db"], s["dc"], s["edits"], s["num"])
        with self.assertRaises(ec.InputMismatch):   # dtype differs even if values are equal
            ec.delta_check(s["x"], s["yb"], s["x"].float(), s["yc"], s["db"], s["dc"], s["edits"], s["num"])

    def test_unedited_column_change_blocks_clean_delta_flag(self):
        s = synthetic_patch()
        yc = s["yc"].clone()
        yc[2, 1] = yc[2, 1] + 1.0   # column 1 was never edited
        rep, _ = ec.delta_check(s["x"], s["yb"], s["x"], yc, s["db"], s["dc"], s["edits"], s["num"])
        r = rep["regions"]["all_rows"]["unedited_columns"]
        self.assertFalse(r["clean_local_delta"])
        self.assertGreaterEqual(r["nonzero_count"], 1)

    def test_baseline_repeat_determinism_is_measured_when_supplied(self):
        s = synthetic_patch()
        rep, _ = ec.delta_check(s["x"], s["yb"], s["x"], s["yc"], s["db"], s["dc"], s["edits"], s["num"])
        self.assertNotIn("baseline_repeat_determinism", rep)
        rep2 = s["yb"].clone()
        rep2[0, 0] = rep2[0, 0] + 1.0
        rep, _ = ec.delta_check(s["x"], s["yb"], s["x"], s["yc"], s["db"], s["dc"], s["edits"], s["num"], y_base_repeat=rep2)
        self.assertEqual(rep["baseline_repeat_determinism"]["nonzero_count"], 1)

    def test_bf16_ulp(self):
        y = torch.tensor([1.0, 1.5, 2.0, 0.75, 255.0])
        self.assertEqual(ec.bf16_ulp(y).tolist(), [2 ** -7, 2 ** -7, 2 ** -6, 2 ** -8, 2 ** 0])


PROTO = {"max_model_len": 2048}
ENGINE_OK = {"max_model_len": 2048, "dtype": "torch.bfloat16", "enforce_eager": True, "seed": 295,
             "enable_prefix_caching": False, "gpu_memory_utilization": 0.85, "max_num_seqs": 16,
             "max_num_batched_tokens": 4096, "chunked_prefill_enabled": False}


class ProtocolTests(unittest.TestCase):
    def test_scored_runs_pin_1024_and_groups_of_16(self):
        self.assertEqual(ec.resolve_protocol("full300", 1024, None),
                         {"batch": 16, "scored_protocol": True, "secondary_diagnostic": False})
        self.assertFalse(ec.resolve_protocol("first16", 1024, 16)["scored_protocol"])
        for subset in ("full300", "first16"):
            with self.assertRaisesRegex(ValueError, "1024"):
                ec.resolve_protocol(subset, 512, None)
            with self.assertRaisesRegex(ValueError, "groups of 16"):
                ec.resolve_protocol(subset, 1024, 8)
        sec = ec.resolve_protocol("ids", 256, None)
        self.assertEqual((sec["batch"], sec["scored_protocol"], sec["secondary_diagnostic"]), (1, False, True))

    def test_engine_flag_check(self):
        self.assertEqual(ec.check_engine_flags(dict(ENGINE_OK), PROTO, 0.85), [])
        unreadable = dict(ENGINE_OK, enable_prefix_caching=None, max_num_seqs=None)
        self.assertEqual(ec.check_engine_flags(unreadable, PROTO, 0.85), ["enable_prefix_caching", "max_num_seqs"])
        for key, bad in (("max_model_len", 4096), ("enforce_eager", False), ("enable_prefix_caching", True),
                         ("dtype", "torch.float16"), ("gpu_memory_utilization", 0.5), ("seed", 1)):
            with self.assertRaises(AssertionError, msg=key):
                ec.check_engine_flags(dict(ENGINE_OK, **{key: bad}), PROTO, 0.85)


class AssetTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from common import sha256_file
        self._t = tempfile.TemporaryDirectory()
        self.root = Path(self._t.name)
        self.cand, self.bf16 = self.root / "cand", self.root / "bf16"
        self.cand.mkdir()
        self.bf16.mkdir()
        names = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                 "merges.txt"]
        for n in names:
            (self.cand / n).write_text(f"int4:{n}")
            (self.bf16 / n).write_text(f"bf16:{n}")
        (self.cand / "model.safetensors").write_bytes(b"weights")
        (self.cand / "patch_record.json").write_text("{}")
        files = {n: {"sha256": sha256_file(self.cand / n)} for n in names + ["model.safetensors"]}
        self.manifest = {"models": {"int4": {"files": files},
                                    "bf16": {"files": {n: {"sha256": sha256_file(self.bf16 / n)} for n in ec.TOKENIZER_FILES}}}}
        self.rec = {"output_model_safetensors_sha256": files["model.safetensors"]["sha256"],
                    "copied_non_weight_files": {n: files[n]["sha256"] for n in names}}

    def tearDown(self):
        self._t.cleanup()

    def test_assets_verified_and_sidecars_ignored(self):
        rep = ec.verify_candidate_assets(self.cand, self.rec, self.manifest)
        self.assertEqual(set(rep["assets"]), set(self.rec["copied_non_weight_files"]))
        self.assertEqual(rep["extra_files_ignored"], [])          # patch_record.json is a known sidecar
        (self.cand / "NOTES.txt").write_text("harmless")
        self.assertEqual(ec.verify_candidate_assets(self.cand, self.rec, self.manifest)["extra_files_ignored"], ["NOTES.txt"])
        self.assertEqual(len(ec.verify_bf16_tokenizer(self.manifest, self.bf16)), 4)

    def test_tampered_config_weights_or_extra_weight_file_rejected(self):
        (self.cand / "config.json").write_text("tampered")
        with self.assertRaisesRegex(AssertionError, "config.json"):
            ec.verify_candidate_assets(self.cand, self.rec, self.manifest)
        (self.cand / "config.json").write_text("int4:config.json")
        (self.cand / "model.safetensors").write_bytes(b"other")
        with self.assertRaisesRegex(AssertionError, "patch record hash"):
            ec.verify_candidate_assets(self.cand, self.rec, self.manifest)
        (self.cand / "model.safetensors").write_bytes(b"weights")
        (self.cand / "pytorch_model.bin").write_bytes(b"x")
        with self.assertRaisesRegex(AssertionError, "weight-like"):
            ec.verify_candidate_assets(self.cand, self.rec, self.manifest)

    def test_record_vs_manifest_asset_disagreement_and_bf16_tokenizer_tamper(self):
        rec = dict(self.rec, copied_non_weight_files=dict(self.rec["copied_non_weight_files"], **{"vocab.json": "0" * 64}))
        with self.assertRaisesRegex(AssertionError, "vocab.json"):
            ec.verify_candidate_assets(self.cand, rec, self.manifest)
        (self.bf16 / "merges.txt").write_text("tampered")
        with self.assertRaisesRegex(AssertionError, "merges.txt"):
            ec.verify_bf16_tokenizer(self.manifest, self.bf16)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        env = {"torch": "2.6.0", "vllm": "0.8.5.post1", "transformers": "4.51.3", "VLLM_USE_V1": "0"}
        self.src, self.cand = "/data/int4", "/data/cand"
        self.base = {"role": "int4", "plan_sha256": "P", "layers": [28], "quantization_methods": ["GPTQMarlinLinearMethod"],
                     "native_linear_kernels": ["MarlinLinearKernel"], "request_batch_size": 1, "model_dir": self.src,
                     "verification_report": {"model_dir": self.src, "report_sha256": "r"}, "evaluate_py_sha256": "e",
                     "runtime_scale_dtype": "torch.bfloat16", "tensor_dtypes": ["torch.bfloat16"], "env": env}
        self.candsum = dict(self.base, model_dir=self.cand, verification_report=None)
        self.rec = {"run_id": "R", "output_dir": self.cand}

    def check(self, base=None, cand=None, plan="P", layer=28, cand_dir=None):
        return ec.check_capture_provenance(base or self.base, cand or self.candsum, self.rec, plan, self.src,
                                           cand_dir or self.cand, layer)

    def test_valid_provenance(self):
        out = self.check()
        self.assertEqual(out["baseline_verification_report_sha256"], "r")

    def test_each_violation_is_rejected(self):
        cases = {
            "plan": dict(plan="Q"),
            "layer": dict(layer=29),
            "cand_dir": dict(cand_dir="/data/elsewhere"),
            "cand_role": dict(cand=dict(self.candsum, role="bf16")),
            "batch": dict(cand=dict(self.candsum, request_batch_size=16)),
            "no_marlin": dict(cand=dict(self.candsum, native_linear_kernels=[])),
            "base_not_source": dict(base=dict(self.base, model_dir="/data/other")),
            "no_verification": dict(base=dict(self.base, verification_report=None)),
            "env": dict(cand=dict(self.candsum, env=dict(self.candsum["env"], vllm="0.9"))),
            "scale_dtype": dict(cand=dict(self.candsum, runtime_scale_dtype="torch.float16")),
            "evaluate_py": dict(cand=dict(self.candsum, evaluate_py_sha256="z")),
        }
        for label, kw in cases.items():
            with self.subTest(label), self.assertRaises(AssertionError):
                self.check(**kw)

    def test_capture_files_recomputed(self):
        import tempfile
        from common import sha256_file
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p / "capture.safetensors").write_bytes(b"c")
            (p / "logprobs.json").write_text("{}")
            summ = {"capture_sha256": sha256_file(p / "capture.safetensors"), "logprobs_sha256": sha256_file(p / "logprobs.json")}
            self.assertEqual(ec.verify_capture_files_local(p, summ), summ)
            (p / "capture.safetensors").write_bytes(b"changed")
            with self.assertRaises(AssertionError):
                ec.verify_capture_files_local(p, summ)


if __name__ == "__main__":
    unittest.main()
