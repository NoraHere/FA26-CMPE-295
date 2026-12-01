"""CPU fixtures for diagnostic_001's pure numerics and plan logic (synthetic data only).

Run:  python -m unittest discover -s tests -v
Plan-logic tests need the preserved evaluate.py: set REPAIR_EVALUATE_SRC=<dir containing evaluate.py>
(otherwise those tests are skipped; they never touch model or reserved files).
"""
import math
import os
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import canonical_gptq as cg  # noqa: E402
import diagnostic_001 as d1  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False


def tiny_problem(seed=0, n_out=6, k_in=16, groups=4, per_ex_numeric=2):
    g = torch.Generator().manual_seed(seed)
    n_ex = 16
    ex_group = ["T"] * 8 + ["G"] * 6 + ["S"] * 2
    ex_index, is_num = [], []
    for i in range(n_ex):
        ex_index += [i] * (per_ex_numeric + 1)
        is_num += [True] * per_ex_numeric + [False]  # last row of each example = marker probe
    ex_index, is_num = torch.tensor(ex_index), torch.tensor(is_num)
    n_rows = len(ex_index)
    codes_oj = torch.randint(0, 16, (n_out, k_in), generator=g, dtype=torch.uint8)
    codes_oj[0, 0], codes_oj[1, 1] = 0, 15
    scales = (torch.rand(groups, n_out, generator=g) * 0.05 + 0.01).to(torch.float16)
    g_idx = (torch.arange(k_in) % groups)[torch.randperm(k_in, generator=g)].to(torch.int32)
    zeros = torch.full((groups, n_out), 8, dtype=torch.int16)
    s_oj, z_oj = cg.expand_group_params(cg.scales_as_float32(scales, cg.SCALE_RAW), zeros, g_idx)
    wq = s_oj * (codes_oj.float() - z_oj)
    wb = wq + (torch.randn(n_out, k_in, generator=g) * 0.7) * s_oj  # noise ~ 0.7 quantization steps
    x = torch.randn(n_rows, k_in, generator=g)
    yb = x @ wb.t()
    yq = x @ wq.t()
    return dict(x=x, r=yb - yq, yb=yb, yq=yq, codes=codes_oj, s=s_oj, z=z_oj, wq=wq, wb=wb, g_idx=g_idx,
                ex_group=ex_group, ex_index=ex_index, is_num=is_num)


class RankingMath(unittest.TestCase):
    def setUp(self):
        self.p = tiny_problem()
        p = self.p
        self.elig = d1.eligibility(p["codes"], p["s"], p["z"], p["wb"])
        self.wts = d1.objective_weights(p["yb"], p["yq"], p["ex_index"], p["is_num"], p["ex_group"])

    def test_weights_have_specified_mass_and_exclude_marker_and_sentinel(self):
        p, w = self.p, self.wts
        e = [x["e_i_mean_Yb_same_sq"] for x in w["per_example"]]
        f = [x["f_i_mean_Yq_dense_sq"] for x in w["per_example"]]
        for i, grp in enumerate(p["ex_group"]):
            m = (p["ex_index"] == i) & p["is_num"]
            n_i = int(m.sum())
            self.assertGreater(n_i, 0)
            self.assertAlmostEqual(float(w["w_target"][m].sum()) * e[i], (1 / 8 if grp == "T" else 0.0), places=12)
            self.assertAlmostEqual(float(w["w_guard"][m].sum()) * f[i], (1 / 6 if grp == "G" else 0.0), places=12)
            self.assertAlmostEqual(float(w["w_uniform"][m].sum()) * e[i], 1 / 16, places=12)
        marker = ~p["is_num"]
        for k in ("w_target", "w_guard", "w_uniform"):
            self.assertTrue(bool((w[k][marker] == 0).all()))

    def test_eligibility_is_strict_and_in_range(self):
        p = self.p
        (em, _), (ep, _) = self.elig
        self.assertFalse(bool(em[0, 0]))   # code 0 cannot move down
        self.assertFalse(bool(ep[1, 1]))   # code 15 cannot move up
        q = p["codes"].float()
        for k, dq in enumerate((-1, 1)):
            e_old = (p["wb"] - p["s"] * (q - p["z"])).square()
            e_new = (p["wb"] - p["s"] * (q + dq - p["z"])).square()
            ok = (q + dq >= 0) & (q + dq <= 15) & (e_new < e_old)
            self.assertTrue(torch.equal(self.elig[k][0], ok))

    def test_equal_distance_is_not_eligible(self):
        codes = torch.tensor([[2]], dtype=torch.uint8)
        s, z = torch.ones(1, 1), torch.zeros(1, 1)
        wb = torch.tensor([[2.5]])  # exactly halfway between codes 2 and 3
        (em, _), (ep, _) = d1.eligibility(codes, s, z, wb)
        self.assertFalse(bool(ep[0, 0]) or bool(em[0, 0]))
        (em, _), (ep, _) = d1.eligibility(codes, s, z, torch.tensor([[2.6]]))
        self.assertTrue(bool(ep[0, 0]))

    def test_gain_formula_matches_bruteforce_for_every_candidate(self):
        p, w, lam = self.p, self.wts, d1.GUARD_LAMBDA
        mom = d1.compute_moments(p["x"], p["r"], w["w_target"], w["w_guard"])
        gains = d1.gain_tensor(mom, lam, p["s"], self.elig)
        n_checked = 0
        for o in range(p["s"].shape[0]):
            for j in range(p["s"].shape[1]):
                for k, dq in enumerate((-1, 1)):
                    g = float(gains[o, j, k])
                    if not bool(self.elig[k][0][o, j]):
                        self.assertEqual(g, -math.inf)
                        continue
                    d = dq * float(p["s"][o, j])
                    brute = d1.edit_objective_change(p["x"], p["r"], w["w_target"], w["w_guard"], lam, [(o, j, d)])
                    self.assertAlmostEqual(g, brute["objective_gain"], delta=1e-9 * max(1.0, abs(g)))
                    n_checked += 1
        self.assertGreater(n_checked, 20)

    def test_uniform_gain_matches_bruteforce_and_multi_edit_is_additive(self):
        p, w = self.p, self.wts
        zero_g = torch.zeros_like(w["w_guard"])
        mom = d1.compute_moments(p["x"], p["r"], w["w_uniform"], zero_g)
        gains = d1.gain_tensor(mom, 0.0, p["s"], self.elig)
        best = d1.best_per_row(gains, p["codes"])
        edits = []
        for o in range(p["s"].shape[0]):
            if bool(best["valid"][o]):
                j, k = int(best["best_j"][o]), int(best["best_k"][o])
                edits.append((o, j, (2 * k - 1) * float(p["s"][o, j])))
        self.assertGreater(len(edits), 1)
        total = d1.edit_objective_change(p["x"], p["r"], w["w_uniform"], zero_g, 0.0, edits)["objective_gain"]
        parts = sum(d1.edit_objective_change(p["x"], p["r"], w["w_uniform"], zero_g, 0.0, [e])["objective_gain"] for e in edits)
        self.assertAlmostEqual(total, parts, delta=1e-9 * max(1.0, abs(total)))  # distinct rows => no interaction
        self.assertAlmostEqual(total, float(best["best_gain"][best["valid"]].sum()), delta=1e-9 * max(1.0, abs(total)))

    def test_best_per_row_tie_break_input_then_new_code(self):
        gain = torch.full((2, 5, 2), -math.inf, dtype=torch.float64)
        gain[0, 3, 1] = 2.0
        gain[0, 1, 1] = 2.0
        gain[0, 1, 0] = 2.0   # lowest j=1, then k=0 (code q-1)
        gain[1, 2, 0] = -0.5  # best is non-positive => invalid
        codes = torch.full((2, 5), 7, dtype=torch.uint8)
        b = d1.best_per_row(gain, codes)
        self.assertEqual((int(b["best_j"][0]), int(b["best_k"][0]), int(b["best_new_code"][0])), (1, 0, 6))
        self.assertTrue(bool(b["valid"][0]))
        self.assertFalse(bool(b["valid"][1]))

    def test_order_rows_is_deterministic_on_ties(self):
        best = {"valid": torch.tensor([True, True, False, True]),
                "best_gain": torch.tensor([1.0, 3.0, 9.0, 3.0], dtype=torch.float64),
                "best_j": torch.tensor([4, 2, 0, 2]), "best_new_code": torch.tensor([5, 5, 5, 5])}
        self.assertEqual(d1.order_rows(best), [1, 3, 0])

    def test_empty_ranking_is_reported_not_crashed(self):
        gain = torch.full((3, 4, 2), -math.inf, dtype=torch.float64)
        b = d1.best_per_row(gain, torch.zeros(3, 4, dtype=torch.uint8))
        self.assertFalse(bool(b["valid"].any()))
        self.assertEqual(d1.order_rows(b), [])

    def test_export_rows_fields_and_guard_energy(self):
        p, w, lam = self.p, self.wts, d1.GUARD_LAMBDA
        n_ex = len(p["ex_group"])
        ma = d1.compute_moments(p["x"], p["r"], w["w_target"], w["w_guard"])
        mc = d1.compute_moments(p["x"], p["r"], w["w_uniform"], torch.zeros_like(w["w_guard"]))
        best = d1.best_per_row(d1.gain_tensor(ma, lam, p["s"], self.elig), p["codes"])
        x2 = torch.stack([(p["x"].double().square() * (((p["ex_index"] == i) & p["is_num"]).double()[:, None])).sum(0)
                          for i in range(n_ex)])
        n_by = torch.tensor([float(((p["ex_index"] == i) & p["is_num"]).sum()) for i in range(n_ex)], dtype=torch.float64)
        den = torch.tensor([x["mean_Yq_dense_sq_raw"] for x in w["per_example"]], dtype=torch.float64)
        ids = [f"ex{i}" for i in range(n_ex)]
        hashes = {k: "h" for k in ("qweight", "scales", "qzeros", "g_idx")}
        rows = d1.export_rows(layer=1, module="m", variant=cg.SCALE_RAW, method=d1.METHOD_A, best=best, mom_a=ma,
                              mom_c=mc, lam=lam, s_oj=p["s"], z_oj=p["z"], wb_oj=p["wb"], wq_oj=p["wq"],
                              codes_oj=p["codes"], g_idx=p["g_idx"], x2_by_ex=x2, n_by_ex=n_by, den_by_ex=den,
                              ex_ids=ids, source_hashes=hashes, topk=512)
        self.assertGreater(len(rows), 0)
        gains = [r["gain"] for r in rows]
        self.assertEqual(gains, sorted(gains, reverse=True))
        n_out = p["s"].shape[0]
        for r in rows:
            o, j = r["output"], r["input"]
            self.assertEqual(r["packed_word_index"], (j // 8) * n_out + o)
            self.assertEqual(r["nibble_shift"], 4 * (j % 8))
            self.assertEqual(abs(r["new_code"] - r["old_code"]), 1)
            self.assertLess(r["scalar_weight_sq_error_change"], 0.0)  # strictly reduces distance to BF16 weight
            self.assertAlmostEqual(r["gain"], r["gain_A_objective_matched"], delta=1e-9 * max(1.0, abs(r["gain"])))
            self.assertAlmostEqual(r["gain_A_objective_matched"], r["target_improvement_A"] - r["guard_perturbation_penalty_A"],
                                   delta=1e-12 + 1e-9 * abs(r["gain"]))
            d = r["d"]
            self.assertAlmostEqual(abs(d), r["scale"], places=12)
            for i, name in enumerate(ids):
                m = (p["ex_index"] == i) & p["is_num"]
                brute = float((d * p["x"][m][:, j].double()).square().sum())
                self.assertAlmostEqual(r["perturbation_energy_by_example"][name], brute, delta=1e-9 * max(1.0, brute))


class AddendumFixtures(unittest.TestCase):
    def test_panel_guards_replaced_and_composition_unchanged(self):
        self.assertEqual(d1.GUARD_PRESERVED + d1.GUARD_GAINS, [3307, 1945, 926, 3628, 1657, 4315])
        self.assertEqual(d1.TARGETS, [3217, 3613, 5006, 556, 5183, 6211, 2987, 4289])
        self.assertEqual(d1.SENTINELS, [488, 6995])
        groups = [g for g, _ in d1.PANEL]
        self.assertEqual((groups.count("T"), groups.count("G"), groups.count("S")), (8, 6, 2))
        self.assertEqual(len({n for _, n in d1.PANEL}), 16)
        self.assertFalse({6673, 5449} & {n for _, n in d1.PANEL})
        self.assertEqual(d1.EXPECTED_CATEGORY[1657], "int4_gain")
        self.assertEqual(d1.EXPECTED_CATEGORY[4315], "int4_gain")
        self.assertEqual(len(d1.BF16_FINAL_NUMBER_CORRUPTION_GAINS), 13)
        self.assertTrue({1657, 4315} <= set(d1.BF16_FINAL_NUMBER_CORRUPTION_GAINS))
        self.assertTrue(any("quantization-specific" in c for c in d1.SCIENTIFIC_CAVEATS))

    def test_export_reports_canonical_gate_and_runtime_equivalent_fields(self):
        p = tiny_problem(seed=4)
        w = d1.objective_weights(p["yb"], p["yq"], p["ex_index"], p["is_num"], p["ex_group"])
        s_rt = p["s"].to(torch.bfloat16).to(torch.float32)   # runtime-precision scales (fp16 values -> bf16)
        self.assertFalse(torch.equal(s_rt, p["s"]))
        elig_can = d1.eligibility(p["codes"], p["s"], p["z"], p["wb"])
        elig_rt = d1.eligibility(p["codes"], s_rt, p["z"], p["wb"])
        n_ex = len(p["ex_group"])
        ma = d1.compute_moments(p["x"], p["r"], w["w_target"], w["w_guard"])
        mc = d1.compute_moments(p["x"], p["r"], w["w_uniform"], torch.zeros_like(w["w_guard"]))
        # runtime variant: step uses runtime scale, gating stays canonical
        best = d1.best_per_row(d1.gain_tensor(ma, d1.GUARD_LAMBDA, s_rt, elig_can), p["codes"])
        x2 = torch.stack([(p["x"].double().square() * (((p["ex_index"] == i) & p["is_num"]).double()[:, None])).sum(0)
                          for i in range(n_ex)])
        n_by = torch.tensor([float(((p["ex_index"] == i) & p["is_num"]).sum()) for i in range(n_ex)], dtype=torch.float64)
        den = torch.tensor([x["mean_Yq_dense_sq_raw"] for x in w["per_example"]], dtype=torch.float64)
        ids = [f"ex{i}" for i in range(n_ex)]
        wq_rt = s_rt * (p["codes"].float() - p["z"])
        rows = d1.export_rows(layer=1, module="m", variant=cg.SCALE_BF16, method=d1.METHOD_A, best=best, mom_a=ma,
                              mom_c=mc, lam=d1.GUARD_LAMBDA, s_oj=s_rt, z_oj=p["z"], wb_oj=p["wb"], wq_oj=wq_rt,
                              codes_oj=p["codes"], g_idx=p["g_idx"], x2_by_ex=x2, n_by_ex=n_by, den_by_ex=den,
                              ex_ids=ids, source_hashes={k: "h" for k in ("qweight", "scales", "qzeros", "g_idx")},
                              elig_canonical=elig_can, elig_runtime=elig_rt, s_canonical_oj=p["s"], s_runtime_oj=s_rt)
        self.assertGreater(len(rows), 0)
        for r in rows:
            o, j = r["output"], r["input"]
            self.assertTrue(r["eligible_canonical"])            # gate is canonical
            self.assertLess(r["weight_sq_error_change_canonical"], 0.0)
            self.assertEqual(r["scale_canonical_stored"], float(p["s"][o, j]))
            self.assertEqual(r["scale_runtime_precision"], float(s_rt[o, j]))
            self.assertAlmostEqual(abs(r["d"]), r["scale_runtime_precision"], places=12)  # runtime step
            k = 1 if r["new_code"] > r["old_code"] else 0
            self.assertEqual(r["eligible_runtime_equivalent"], bool(elig_rt[k][0][o, j]))
            self.assertAlmostEqual(r["weight_sq_error_change_runtime_equivalent"], float(elig_rt[k][1][o, j]), places=12)


class _LP:
    def __init__(self, logprob, rank, tok):
        self.logprob, self.rank, self.decoded_token = logprob, rank, tok


class _Tok:
    def convert_ids_to_tokens(self, t):
        return f"<{t}>"


class ReviewFixtures(unittest.TestCase):
    # ---- D2: eligibility pool fixed to canonical scales even when rounded scales disagree ------------------
    def test_raw_and_rounded_scales_disagree_but_pool_stays_canonical(self):
        codes = torch.tensor([[2]], dtype=torch.uint8)
        z = torch.zeros(1, 1)
        wb = torch.tensor([[2.52]])
        s_can, s_rt = torch.tensor([[1.0]]), torch.tensor([[1.05]])   # stand-ins for raw vs runtime-rounded scale
        el_can, el_rt = d1.eligibility(codes, s_can, z, wb), d1.eligibility(codes, s_rt, z, wb)
        self.assertTrue(bool(el_can[1][0][0, 0]))          # canonical: 2.52 is closer to 3.0 than to 2.0
        self.assertFalse(bool(el_rt[1][0][0, 0]))          # runtime-equivalent: 3.15 is farther than 2.1
        self.assertGreater(float(el_rt[1][1][0, 0]), 0.0)  # runtime scalar error change is POSITIVE
        x = torch.tensor([[1.0], [2.0], [1.5]])
        r = 0.8 * x
        w_t, w_g = torch.ones(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
        mom = d1.compute_moments(x, r, w_t, w_g)
        # runtime-variant gain: step uses the runtime scale, gating stays canonical => the candidate exists
        g = d1.gain_tensor(mom, d1.GUARD_LAMBDA, s_rt, el_can)
        self.assertTrue(math.isfinite(float(g[0, 0, 1])) and float(g[0, 0, 1]) > 0)
        # gating with the runtime mask would have DROPPED it (pool drift) -- the thing the pipeline must not do
        self.assertEqual(float(d1.gain_tensor(mom, d1.GUARD_LAMBDA, s_rt, el_rt)[0, 0, 1]), -math.inf)
        best = d1.best_per_row(g, codes)
        self.assertTrue(bool(best["valid"][0]))
        rows = d1.export_rows(layer=0, module="m", variant=cg.SCALE_BF16, method=d1.METHOD_A, best=best,
                              mom_a=mom, mom_c=mom, lam=d1.GUARD_LAMBDA, s_oj=s_rt, z_oj=z, wb_oj=wb,
                              wq_oj=s_rt * (codes.float() - z), codes_oj=codes, g_idx=torch.zeros(1, dtype=torch.int32),
                              x2_by_ex=(x.double() ** 2).sum(0, keepdim=True), n_by_ex=torch.tensor([3.0], dtype=torch.float64),
                              den_by_ex=torch.tensor([1.0], dtype=torch.float64), ex_ids=["e"],
                              source_hashes={k: "h" for k in ("qweight", "scales", "qzeros", "g_idx")},
                              elig_canonical=el_can, elig_runtime=el_rt, s_canonical_oj=s_can, s_runtime_oj=s_rt)
        r0 = rows[0]
        self.assertTrue(r0["eligible_canonical"])
        self.assertLess(r0["weight_sq_error_change_canonical"], 0.0)
        self.assertFalse(r0["eligible_runtime_equivalent"])
        self.assertGreater(r0["weight_sq_error_change_runtime_equivalent"], 0.0)
        self.assertEqual((r0["scale_canonical_stored"], r0["scale_runtime_precision"]), (1.0, float(s_rt[0, 0])))

    # ---- D4: vocabulary rank vs local rank ------------------------------------------------------------------
    ROW = {"row": 0, "example_id": "e", "kind": "numeric", "predictor_position": 4, "target_position": 5,
           "teacher_token_id": 10,
           "wrong_token": {"status": "aligned_comparator", "wrong_token_id": 77, "original_token_text": " "}}

    def test_native_ranks_recorded_and_absent_comparator_not_measured(self):
        entry = {10: _LP(-0.5, 1, "3"), 11: _LP(-1.2, 2, "4"), 12: _LP(-3.0, 3, "5")}
        rec = d1.extract_logprob_record(entry, self.ROW, _Tok())
        self.assertEqual((rec["teacher_rank_vocab"], rec["rank_source"]), (1, "vllm_native_vocab_rank"))
        self.assertTrue(rec["top1_is_teacher"])
        self.assertTrue(rec["wrong_token"]["absent_from_returned_top10"])
        self.assertIsNone(rec["wrong_token"]["logprob"])
        entry[77] = _LP(-4.0, 9, " ")
        rec = d1.extract_logprob_record(entry, self.ROW, _Tok())
        self.assertFalse(rec["wrong_token"]["absent_from_returned_top10"])
        self.assertEqual(rec["wrong_token"]["rank_vocab"], 9)

    def test_missing_native_rank_fails_or_stores_null_vocab_rank_with_local_rank(self):
        entry = {10: _LP(-2.0, None, "3"), 11: _LP(-0.1, None, "4"), 12: _LP(-3.0, None, "5")}
        with self.assertRaises(AssertionError):
            d1.extract_logprob_record(entry, self.ROW, _Tok())
        rec = d1.extract_logprob_record(entry, self.ROW, _Tok(), allow_missing_rank=True)
        self.assertIsNone(rec["teacher_rank_vocab"])
        self.assertEqual(rec["rank_source"], "native_rank_unavailable")
        self.assertEqual(rec["teacher_rank_within_returned_set"], 2)       # local rank, exact field name
        self.assertEqual(rec["top1_token_id"], 11)
        self.assertFalse(rec["top1_is_teacher"])
        self.assertTrue(all(c["rank_vocab"] is None and "rank_within_returned_set" in c for c in rec["top10"]))
        self.assertNotIn("rank", rec["top10"][0])                          # no ambiguous 'rank' field

    def test_compare_logprobs_does_not_treat_null_rank_as_vocab_rank(self):
        plan = {"examples": [{"id": "e", "group": "T"}],
                "rows": [{**self.ROW, "wrong_token": {"status": "aligned_comparator"}}]}
        a = d1.extract_logprob_record({10: _LP(-2.0, None, "3"), 11: _LP(-0.1, None, "4")}, self.ROW, _Tok(), allow_missing_rank=True)
        b = d1.extract_logprob_record({10: _LP(-0.2, None, "3"), 11: _LP(-1.0, None, "4")}, self.ROW, _Tok(), allow_missing_rank=True)
        out = d1.compare_logprobs(plan, {"records": [a]}, {"records": [b]})
        row = out["rows"][0]
        self.assertIsNone(row["int4_rank_vocab"])
        self.assertEqual(row["int4_rank_source"], "native_rank_unavailable")
        self.assertEqual((row["int4_teacher_is_top1"], row["bf16_teacher_is_top1"]), (False, True))
        self.assertTrue(row["wrong_token_absent_int4"])
        self.assertNotIn("int4_teacher_minus_wrong_logprob", row)      # absent comparator => no margin claimed
        self.assertEqual(out["aggregate"]["T"]["bf16_teacher_top1"], 1)

    # ---- D5: capture digests, resource preflight ----------------------------------------------------------
    def test_verify_capture_files_detects_mixing(self):
        import tempfile
        from common import sha256_file
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p / "capture.safetensors").write_bytes(b"abc")
            (p / "logprobs.json").write_text("{}")
            good = {"capture_sha256": sha256_file(p / "capture.safetensors"), "logprobs_sha256": sha256_file(p / "logprobs.json")}
            self.assertEqual(d1.verify_capture_files(p, good), good)
            (p / "logprobs.json").write_text('{"x":1}')
            with self.assertRaises(AssertionError):
                d1.verify_capture_files(p, good)

    def test_preflight_fails_cleanly_when_memory_short(self):
        dev = torch.device("cpu")
        with self.assertRaises(RuntimeError):
            d1.preflight_resources(dev, min_host_gib=16.0, host_avail=4 * 2 ** 30)
        ok =d1.preflight_resources(dev, min_host_gib=16.0, host_avail=32 * 2 ** 30)
        self.assertEqual(ok["host_available_bytes"], 32 * 2 ** 30)

    def test_sequence_token_bound_constant(self):
        self.assertEqual(d1.MAX_SEQUENCE_TOKENS, 2047)


class PlanLogic(unittest.TestCase):
    def test_overlapping_and_align_wrong_tokens(self):
        offs = [(0, 3), (3, 4), (4, 5), (5, 6), (6, 7)]
        self.assertEqual(d1.overlapping(offs, 4, 6), [2, 3])
        self.assertEqual(d1.overlapping(offs, 3, 4), [1])
        self.assertEqual(d1.overlapping([(0, 0), (0, 2)], 0, 2), [1])  # empty tokens never count
        diag, orig = [9, 1, 2, 1, 7], [9, 1, 2, 7, 1]
        res = d1.align_wrong_tokens(diag, [1, 2, 3, 4], orig)
        self.assertEqual([r["status"] for r in res],
                         ["same_token", "same_token", "aligned_comparator", "divergent_prefix"])
        self.assertEqual(res[2]["wrong_token_id"], 7)
        self.assertEqual(res[2]["common_prefix_tokens"], 3)

    def test_align_original_ended_and_genuinely_divergent_tokenization(self):
        # original ends right after the shared prefix: no comparator token exists at p
        res = d1.align_wrong_tokens([9, 1, 2, 3, 4], [3], [9, 1, 2])
        self.assertEqual(res[0]["status"], "original_ended")
        # tokenization differs earlier (e.g. merged token): prefix mismatch => divergent, no comparator claimed,
        # even though the original has the same NUMBER of tokens
        res = d1.align_wrong_tokens([9, 1, 2, 3, 4], [2, 3, 4], [9, 5, 2, 3, 4])
        self.assertTrue(all(r["status"] == "divergent_prefix" and r["wrong_token_id"] is None for r in res))
        # different numeric-token COUNT is no longer disqualifying when the prefix agrees
        res = d1.align_wrong_tokens([9, 1, 2, 3, 4, 5], [3, 4, 5], [9, 1, 2, 3, 8, 8, 8, 8])
        self.assertEqual([r["status"] for r in res], ["same_token", "aligned_comparator", "divergent_prefix"])
        self.assertEqual(res[1]["wrong_token_id"], 8)


class FakeTok:
    """Digit-per-token whitespace-per-char tokenizer with offsets; stands in for the BF16 tokenizer."""
    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        toks = list(re.finditer(r"\d|\s|[^\d\s]+", text))
        ids = [self.vocab.setdefault(m.group(0), len(self.vocab)) for m in toks]
        return {"input_ids": ids, "offset_mapping": [m.span() for m in toks]}

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return [inv[i] for i in ids]


@unittest.skipUnless(os.environ.get("REPAIR_EVALUATE_SRC"), "set REPAIR_EVALUATE_SRC to the dir with evaluate.py")
class BuildExample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from common import load_preserved_evaluate
        cls.ev, _ = load_preserved_evaluate(os.environ["REPAIR_EVALUATE_SRC"])

    def rec(self, number, response, gold, pred, int4_ok, bf16_ok):
        return {"id": d1.eid(number), "rendered_prompt": "PROMPT:\n", "response": response, "gold": gold,
                "prediction": pred, "correct": int4_ok, "prompt_sha256": "x"}, \
               {"id": d1.eid(number), "rendered_prompt": "PROMPT:\n", "response": "", "correct": bf16_ok}

    def test_target_replaces_only_numeric_span_and_aligns_wrong_token(self):
        resp = "Step one.\nSo the total is $3,217 dollars.\n\n#### 3271\n\nTrailing words"
        i4, b16 = self.rec(3217, resp, "3217", "3271", False, True)
        ex = d1.build_example(self.ev, FakeTok(), "T", 3217, i4, b16)
        s, e = ex["original_numeric_span_response_chars"]
        self.assertEqual(resp[s:e], "3271")
        self.assertTrue(ex["completion_text"].endswith("#### 3217"))
        self.assertEqual(ex["completion_text"][:s], resp[:s])           # prefix preserved exactly
        self.assertNotIn("Trailing", ex["completion_text"])               # truncated before suffix
        self.assertEqual(len(ex["numeric_token_positions"]), 4)
        self.assertEqual(ex["numeric_token_strings"], ["3", "2", "1", "7"])
        self.assertEqual([r["predictor_position"] for r in ex["rows_local"][:4]], [p - 1 for p in ex["numeric_token_positions"]])
        self.assertEqual(ex["rows_local"][-1]["kind"], "marker_probe")
        self.assertEqual(ex["tokens"][ex["rows_local"][-1]["target_position"]], "####")
        self.assertEqual([r["wrong_token"]["status"] for r in ex["rows_local"][:4]],
                         ["same_token", "same_token", "aligned_comparator", "divergent_prefix"])
        self.assertTrue(ex["prose_conclusion"]["gold_in_last_paragraph"])
        self.assertEqual(ex["original_full_tokenization"]["common_prefix_tokens_with_teacher_forced"],
                         ex["numeric_token_positions"][2])

    def _target_case(self, resp, gold, pred):
        tok = FakeTok()
        i4, b16 = self.rec(3217, resp, gold, pred, False, True)
        return tok, d1.build_example(self.ev, tok, "T", 3217, i4, b16)

    def test_premature_termination_33_vs_3_marker(self):
        tok, ex = self._target_case("The answer is 33.\n\n#### 3 ####", "33", "3")
        w = [r["wrong_token"] for r in ex["rows_local"][:2]]
        self.assertEqual([x["status"] for x in w], ["same_token", "aligned_comparator"])
        self.assertEqual(w[1]["wrong_token_id"], tok.vocab[" "])        # original continues with whitespace
        self.assertEqual(w[1]["original_token_text"], " ")
        self.assertIsNotNone(w[1]["original_token_char_span_response"])

    def test_premature_termination_134400_vs_1_marker(self):
        tok, ex = self._target_case("Total is 134400.\n\n#### 1 ####", "134400", "1")
        st = [r["wrong_token"]["status"] for r in ex["rows_local"][:6]]
        self.assertEqual(st, ["same_token", "aligned_comparator"] + ["divergent_prefix"] * 4)

    def test_guard_keeps_original_numeric_span_and_target_requires_gold_in_prose(self):
        resp = "Total 36.\n\n#### 36\n\nbye"
        i4, b16 = self.rec(3307, resp, "36", "36", True, True)
        ex = d1.build_example(self.ev, FakeTok(), "G", 3307, i4, b16)
        self.assertTrue(ex["completion_text"].endswith("#### 36"))
        self.assertEqual(ex["diagnostic_numeric_text"], "36")
        bad = "The total is 99.\n\n#### 3271"
        i4, b16 = self.rec(3217, bad, "3217", "3271", False, True)
        with self.assertRaises(AssertionError):
            d1.build_example(self.ev, FakeTok(), "T", 3217, i4, b16)

    def test_category_mismatch_is_rejected(self):
        resp = "Total 36.\n\n#### 36"
        i4, b16 = self.rec(3307, resp, "36", "36", True, False)  # not 'preserved_correct'
        with self.assertRaises(AssertionError):
            d1.build_example(self.ev, FakeTok(), "G", 3307, i4, b16)


if __name__ == "__main__":
    unittest.main()
