"""Focused CPU fixtures for judge_control_001. SMALL synthetic tensors only: no real activations, no model, no GPU, no full training. Nothing here has been executed by the author."""
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import judge_baseline_001 as jb  # noqa: E402
import judge_control_001 as k  # noqa: E402

try:
    import torch
except ImportError:   # pragma: no cover
    torch = None
try:
    import safetensors.torch as st
except ImportError:   # pragma: no cover
    st = None

needs_torch = unittest.skipIf(torch is None, "torch not available")
needs_st = unittest.skipIf(torch is None or st is None, "torch/safetensors not available")


def synth_inputs(n_groups=8):
    pids = [f"p{i:02d}" for i in range(n_groups)]
    folds = k.compute_folds(pids)
    rows = []
    for pid in pids:
        for v in k.VARIANTS:
            n = 100 + len(rows)
            rows.append({"row": len(rows), "problem_id": pid, "item_id": f"{pid}::v{v}", "variant_index": v, "label_correct": v in k.CORRECT_VARIANTS, "fold": folds[pid],
                         "capture_position": n - 1, "n_prompt_tokens": n, "prompt_sha256": "p" + str(len(rows)), "token_sha256": "t" + str(len(rows))})
    return {"run_id": k.RUN_ID, "fit_only": True, "rows": len(rows), "groups": n_groups, "layer": 35, "parameter": k.PARAM, "group_order": list(reversed(pids)), "row_manifest": rows}


def synth_data(n_groups=8, hid=6, inter=10, seed=3):
    inp = synth_inputs(n_groups)
    struct = k.validate_inputs(inp, n_groups)
    g = torch.Generator().manual_seed(seed)
    n = len(inp["row_manifest"])
    X = torch.randn(n, inter, generator=g, dtype=torch.float64)
    H = torch.randn(n, hid, generator=g, dtype=torch.float64)
    c = torch.randn(hid, generator=g, dtype=torch.float64)
    labels = torch.tensor([r["label_correct"] for r in inp["row_manifest"]])
    m0 = k.margin(H, c)
    t = k.frozen_targets(m0, labels)
    u0 = (c / torch.linalg.vector_norm(c)).clone()
    return {"inputs": inp, "struct": struct, "X": X, "H": H, "c": c, "labels": labels, "m0": m0, "t": t, "u0": u0, "n": n}


class FoldAndManifestTests(unittest.TestCase):
    def test_fold_rule_is_sha256_rank_mod_4_with_problem_id_tie_break(self):
        pids = [f"q{i}" for i in range(12)]
        f = k.compute_folds(pids)
        order = sorted(pids, key=lambda p: (hashlib.sha256(("ridge-fit-001|" + p).encode()).hexdigest(), p))
        self.assertEqual(f, {p: i % 4 for i, p in enumerate(order)})
        tie = k.compute_folds(pids, hasher=lambda p: "same")                      # identical hashes: order falls back to the problem id
        self.assertEqual(tie, {p: i % 4 for i, p in enumerate(sorted(pids))})
        self.assertEqual(k.compute_folds(list(reversed(pids)) + pids), f)         # input order / duplicates do not matter

    def test_valid_manifest_gives_grouped_balanced_folds(self):
        inp = synth_inputs()
        fr = k.validate_inputs(inp, 8)["fold_rows"]
        self.assertEqual(sorted(i for v in fr.values() for i in v), list(range(32)))
        rows = inp["row_manifest"]
        for fold, idx in fr.items():
            self.assertEqual(len(idx), 8)
            groups = {rows[i]["problem_id"] for i in idx}
            self.assertEqual(len(groups), 2)
            for pid in groups:                                                     # all four variants of a question stay together
                self.assertEqual(sum(1 for i in idx if rows[i]["problem_id"] == pid), 4)

    def test_tampered_manifest_is_rejected(self):
        for mutate in (lambda r: r[0].__setitem__("fold", (r[0]["fold"] + 1) % 4), lambda r: r[1].__setitem__("label_correct", False),
                       lambda r: r[2].__setitem__("variant_index", 1), lambda r: r[3].__setitem__("capture_position", 5), lambda r: r.pop(),
                       lambda r: r[4].__setitem__("row", 99), lambda r: r[5].__setitem__("problem_id", "p00")):
            inp = synth_inputs()
            mutate(inp["row_manifest"])
            with self.assertRaises((ValueError, AssertionError, KeyError)):
                k.validate_inputs(inp, 8)
        inp = synth_inputs()
        inp["fit_only"] = False
        with self.assertRaises(ValueError):
            k.validate_inputs(inp, 8)

    def test_pinned_bindings(self):
        inp = synth_inputs()
        for field, pin in k.INPUTS_JSON_BINDINGS.items():
            inp[field] = k.PINNED[pin]
        inp["source_parameter_raw_sha256"] = k.SOURCE_PARAM_SHA
        k.validate_inputs(inp, 8, k.PINNED)
        inp["split_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            k.validate_inputs(inp, 8, k.PINNED)

    def test_capture_meta_rows_must_match_manifest(self):
        rows = synth_inputs()["row_manifest"]
        meta = [{**{kk: r[kk] for kk in ("row", "item_id", "problem_id", "variant_index", "capture_position", "n_prompt_tokens", "prompt_sha256", "token_sha256")},
                 "first_tokens": {"CORRECT": 52320, "INCORRECT": 38439}} for r in rows]
        k.check_meta_rows(rows, meta)
        meta[3] = {**meta[3], "token_sha256": "other"}
        with self.assertRaises(ValueError):
            k.check_meta_rows(rows, meta)
        meta[3] = {**meta[3], "token_sha256": rows[3]["token_sha256"], "first_tokens": {"CORRECT": 1, "INCORRECT": 2}}
        with self.assertRaises(ValueError):
            k.check_meta_rows(rows, meta)

    def test_frozen_constants_and_budget(self):
        self.assertEqual(k.RATES, (0.001, 0.003, 0.01, 0.03))
        self.assertEqual((k.STEPS, k.N_FOLDS, k.SEED, k.THREADS), (200, 4, 295, 4))
        self.assertEqual((len(k.RATES) * k.N_FOLDS + 1) * k.STEPS, 3400)
        self.assertEqual(k.ADAM_KWARGS, {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False, "maximize": False, "foreach": False, "fused": False})
        self.assertEqual(k.CAP_B, 1.4464123900485397)
        self.assertAlmostEqual(k.CAP_B / k.SOURCE_NORM, k.CAP_RATIO, places=12)
        self.assertEqual(k.BISECT_ITERS, 64)
        self.assertEqual(set(k.PINNED), {"inputs_json", "activations", "activations_meta", "split", "base_manifest", "numeric_manifest", "factors_file"})

    def test_contains_float_finds_the_cap_exactly(self):
        self.assertTrue(k.contains_float({"a": [{"b": 1.4464123900485397}]}, k.CAP_B))
        self.assertFalse(k.contains_float({"a": 1.446412390048539}, k.CAP_B))
        self.assertFalse(k.contains_float({"a": "1.4464123900485397"}, k.CAP_B))


@needs_torch
class SurrogateTests(unittest.TestCase):
    def test_margin_matches_the_formula(self):
        Z = torch.tensor([[1.0, 2.0, -3.0], [0.5, 0.0, 4.0]], dtype=torch.float64)
        c = torch.tensor([0.3, -1.0, 2.0], dtype=torch.float64)
        got = k.margin(Z, c).tolist()
        for row, g in zip(Z.tolist(), got):
            num = sum(a * b for a, b in zip(row, c.tolist()))
            self.assertAlmostEqual(g, num / math.sqrt(sum(a * a for a in row) / 3 + 1e-6), places=14)

    def test_targets_are_exact_and_keep_safe_rows(self):
        m0 = torch.tensor([-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, -2.5, 2.5, 0.5], dtype=torch.float64)
        correct = torch.tensor([True, True, True, True, True, True, True, False, False, False])
        want = [max(a, 2.0) if lab else min(a, -2.0) for a, lab in zip(m0.tolist(), correct.tolist())]
        t = k.frozen_targets(m0, correct)
        self.assertEqual(t.tolist(), want)
        self.assertEqual(t.tolist()[6], 5.0)                                        # already safe correct row keeps m0
        self.assertEqual(t.tolist()[7], -2.5)                                       # already safe incorrect row keeps m0
        self.assertEqual(t.tolist()[8], -2.0)                                       # wrong side of the margin -> pushed to -2 (min(2.5, -2))
        self.assertEqual(t.tolist()[1], 2.0)                                        # correct row at -2 -> 2
        self.assertEqual(t.tolist()[5], 2.0)                                        # exact boundary stays 2

    def test_head_direction_uses_separate_fp32_ops(self):
        emb = torch.tensor([[1.0, 2.0, 3.0, -1.0], [0.5, 0.25, 4.0, 1.0]], dtype=torch.bfloat16)
        gamma = torch.tensor([1.5, 2.0, 0.5, 3.0], dtype=torch.bfloat16)
        c32, c = k.head_direction(emb, gamma)
        want = (emb[0].float() - emb[1].float()) * gamma.float()
        self.assertTrue(torch.equal(c32, want))
        self.assertEqual(c.dtype, torch.float64)
        self.assertTrue(torch.equal(c, c32.double()))


@needs_torch
class FitTests(unittest.TestCase):
    def setUp(self):
        self.d = synth_data()

    def fit(self, steps=40, rate=0.01, B=50.0, train=None, val=None, **over):
        d = self.d
        X, H = over.get("X", d["X"]), over.get("H", d["H"])
        u0 = over.get("u0", d["u0"])
        train = list(range(d["n"])) if train is None else train
        return k.fit_one(X, H, d["c"], d["t"], train, [] if val is None else val, rate, u0, B, steps)

    def test_zero_v_initialisation_has_a_learning_signal_through_v_only(self):
        rec, u, v = self.fit(steps=1)
        g = rec["step1_grad_norms"]
        self.assertEqual(g["u"], 0.0)                                              # Z does not depend on u while v == 0 ...
        self.assertGreater(g["v"], 0.0)                                            # ... but the gradient w.r.t. v is nonzero
        self.assertTrue(torch.equal(u, self.d["u0"]))                              # Adam with a zero gradient leaves u untouched
        self.assertGreater(float(torch.linalg.vector_norm(v)), 0.0)
        self.assertEqual(rec["init"]["v0_fp64_sha256"], k.raw_sha(torch.zeros(10, dtype=torch.float64)))
        rec, u, v = self.fit(steps=60)
        self.assertFalse(torch.equal(u, self.d["u0"]))                              # u moves once v is nonzero
        losses = [s["train_loss"] for s in rec["steps"]]
        self.assertLess(min(losses[1:]), losses[0])                                 # the optimiser actually learns from the zero start
        self.assertEqual(len(rec["steps"]), 60)                                     # exactly the scheduled steps: no early stopping

    def test_every_fit_starts_from_the_same_independent_initialisation(self):
        r1, _, _ = self.fit(steps=5, rate=0.003)
        r2, _, _ = self.fit(steps=5, rate=0.03, train=list(range(16)))
        self.assertEqual(r1["init"], r2["init"])
        u0 = self.d["u0"].clone()
        self.fit(steps=5)
        self.assertTrue(torch.equal(u0, self.d["u0"]))                              # u0 is copied, never trained in place

    def test_projection_after_every_step(self):
        B = 0.05
        rec, u, v = self.fit(steps=30, rate=0.03, B=B)
        self.assertTrue(all(s["proj_norm"] <= B * (1 + 1e-14) for s in rec["steps"]))
        self.assertTrue(any(s["projected"] for s in rec["steps"]))
        self.assertLessEqual(float(torch.linalg.vector_norm(u)) * float(torch.linalg.vector_norm(v)), B * (1 + 1e-14))
        for s in rec["steps"]:
            if s["projected"]:
                self.assertGreaterEqual(s["proj_norm"], B * (1 - 1e-12))              # a projected step lands on the sphere ||u||*||v|| = B
        big, _, _ = self.fit(steps=10, B=1e9)
        self.assertTrue(all(s["projected"] == 0 for s in big["steps"]))              # a slack cap never touches the factors

    def test_project_ball_scales_delta_by_B_over_s_and_leaves_adam_moments(self):
        g = torch.Generator().manual_seed(1)
        u = torch.randn(7, generator=g, dtype=torch.float64)
        v = torch.randn(9, generator=g, dtype=torch.float64)
        B = 0.5
        s0 = float(torch.linalg.vector_norm(u)) * float(torch.linalg.vector_norm(v))
        d0 = torch.outer(u, v)
        s, n = k.project_ball(u, v, B)
        self.assertIn(n, (1, 2))
        self.assertLessEqual(s, B * (1 + 1e-14))
        torch.testing.assert_close(torch.outer(u, v), d0 * (B / s0), rtol=1e-12, atol=0)
        u2, v2 = u.clone(), v.clone()
        self.assertEqual(k.project_ball(u2, v2, 10.0), (float(torch.linalg.vector_norm(u2)) * float(torch.linalg.vector_norm(v2)), 0))   # inside the ball: untouched
        self.assertTrue(torch.equal(u2, u) and torch.equal(v2, v))
        p = torch.nn.Parameter(torch.randn(5, dtype=torch.float64))
        opt = torch.optim.Adam([p], lr=0.1)
        (p ** 2).sum().backward()
        opt.step()
        before = {kk: vv.clone() for kk, vv in opt.state[p].items() if torch.is_tensor(vv)}
        k.project_ball(p.data, torch.ones(3, dtype=torch.float64) * 100, 0.1)
        for kk, vv in before.items():
            self.assertTrue(torch.equal(opt.state[p][kk], vv), kk)

    def test_fit_is_bitwise_deterministic(self):
        a, ua, va = self.fit(steps=25, rate=0.01, B=0.3)
        b, ub, vb = self.fit(steps=25, rate=0.01, B=0.3)
        self.assertTrue(torch.equal(ua, ub) and torch.equal(va, vb))
        self.assertEqual([s["train_loss"] for s in a["steps"]], [s["train_loss"] for s in b["steps"]])
        self.assertEqual(a["final_u_fp64_sha256"], b["final_u_fp64_sha256"])
        self.assertEqual(a["final_v_fp64_sha256"], b["final_v_fp64_sha256"])

    def test_nonfinite_fit_stops_without_retry_and_is_recorded(self):
        X = self.d["X"].clone()
        X[0, 0] = float("nan")
        rec, u, v = self.fit(steps=20, X=X)
        self.assertEqual(rec["status"], "nonfinite")
        self.assertIn("step 1", rec["error"])
        self.assertIsNone(u)
        self.assertIsNone(v)
        self.assertEqual(rec["steps"], [])                                           # stopped at once; nothing was 'repaired'
        u0 = self.d["u0"].clone()
        u0[0] = float("inf")
        rec, u, v = self.fit(steps=5, u0=u0)
        self.assertEqual(rec["status"], "nonfinite")

    def test_run_cv_marks_a_rate_ineligible_on_any_nonfinite_fold_and_selection_stops(self):
        d = self.d
        X = d["X"].clone()
        X[3, 2] = float("inf")                                                       # poisons the fold that trains on / validates row 3
        cv = k.run_cv(X, d["H"], d["c"], d["t"], d["labels"], d["u0"], d["struct"]["fold_rows"], (0.003, 0.03), 50.0, 10)
        for r in (0.003, 0.03):
            self.assertFalse(cv[r]["eligible"])
            self.assertTrue(cv[r]["errors"])
            self.assertIsNone(cv[r]["pooled_mse"])
            self.assertIsNone(cv[r]["preds"])
            self.assertEqual(len(cv[r]["fits"]), 4)                                   # every fold was still attempted exactly once (no retry, no changed setting)
        with self.assertRaises(k.ControlStop):
            k.select_rate([0.003, 0.03], {r: cv[r]["pooled_mse"] for r in cv})

    def test_cv_is_grouped_pooled_over_all_rows_and_uses_only_step_final_state(self):
        d = self.d
        cv = k.run_cv(d["X"], d["H"], d["c"], d["t"], d["labels"], d["u0"], d["struct"]["fold_rows"], (0.01,), 50.0, 12)
        res = cv[0.01]
        self.assertTrue(res["eligible"])
        rows = d["inputs"]["row_manifest"]
        seen = []
        for f in res["fits"]:
            tr_groups = {rows[i]["problem_id"] for i in f["train_rows"]}
            va_groups = {rows[i]["problem_id"] for i in f["val_rows"]}
            self.assertFalse(tr_groups & va_groups)                                   # a question never straddles train / validation
            self.assertEqual(f["n_train"] + f["n_val"], 32)
            self.assertEqual(len(f["steps"]), 12)
            self.assertEqual(f["val_rows"], d["struct"]["fold_rows"][f["fold"]])
            seen += f["val_rows"]
        self.assertEqual(sorted(seen), list(range(32)))                               # pooled out-of-fold predictions cover every row exactly once
        want = float(((res["preds"] - d["t"]) ** 2).mean())
        self.assertEqual(res["pooled_mse"], want)
        by_fold = [f["val_mse"] for f in res["fits"]]
        self.assertAlmostEqual(res["pooled_mse"], sum(by_fold) / 4, places=12)       # equal-size folds: pooled MSE == mean of fold MSEs
        # validation targets are pointwise from the frozen baseline: changing only validation rows' labels cannot change that fold's TRAIN fit
        f0 = res["fits"][0]
        self.assertTrue(set(f0["val_rows"]).isdisjoint(f0["train_rows"]))

    def test_validation_information_does_not_enter_training(self):
        d = self.d
        fr = d["struct"]["fold_rows"]
        train = [i for kk in (1, 2, 3) for i in fr[kk]]
        base, ub, vb = k.fit_one(d["X"], d["H"], d["c"], d["t"], train, fr[0], 0.01, d["u0"], 50.0, 15)
        X2, H2, t2 = d["X"].clone(), d["H"].clone(), d["t"].clone()
        X2[fr[0]] += 100.0                                                           # scramble the held-out fold's inputs and targets
        H2[fr[0]] -= 7.0
        t2[fr[0]] = 123.0
        alt, ua, va = k.fit_one(X2, H2, d["c"], t2, train, fr[0], 0.01, d["u0"], 50.0, 15)
        self.assertEqual(base["final_u_fp64_sha256"], alt["final_u_fp64_sha256"])    # identical optimisation: held-out rows never touch the updates
        self.assertEqual(base["final_v_fp64_sha256"], alt["final_v_fp64_sha256"])
        self.assertNotEqual(base["val_mse"], alt["val_mse"])


class SelectionTests(unittest.TestCase):
    def test_exact_ties_go_to_the_smaller_rate_regardless_of_order(self):
        pooled = {0.03: 0.5, 0.001: 0.5, 0.01: 0.5, 0.003: 0.7}
        self.assertEqual(k.select_rate([0.03, 0.01, 0.003, 0.001], pooled)["selected_rate"], 0.001)
        self.assertEqual(k.select_rate([0.001, 0.003, 0.01, 0.03], dict(reversed(list(pooled.items()))))["selected_rate"], 0.001)

    def test_minimum_wins_and_no_tolerance_is_applied(self):
        pooled = {0.001: 0.5, 0.003: 0.5 - 1e-15, 0.01: 0.9, 0.03: 0.8}
        self.assertEqual(k.select_rate(list(pooled), pooled)["selected_rate"], 0.003)       # a 1e-15 difference is a real difference
        self.assertEqual(k.select_rate(list(pooled), {**pooled, 0.003: None})["selected_rate"], 0.001)   # ineligible rates are skipped

    def test_nonfinite_and_all_ineligible(self):
        self.assertEqual(k.select_rate([0.001, 0.003], {0.001: float("nan"), 0.003: 1.0})["selected_rate"], 0.003)
        with self.assertRaises(k.ControlStop):
            k.select_rate([0.001, 0.003], {0.001: None, 0.003: float("inf")})


@needs_torch
class DescriptiveTests(unittest.TestCase):
    def test_counts_are_descriptive_and_sign_convention_is_margin_gt_zero(self):
        m0 = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
        pr = torch.tensor([-1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
        lab = torch.tensor([True, True, False, False])
        d = k.descriptives(m0, pr, lab)
        # row0 correct-label: right before, wrong after (loss); row1 correct-label: wrong before, right after (rescue);
        # row2 incorrect-label: wrong before and after (wrong accept); row3 incorrect-label: right before, wrong after (loss + wrong accept)
        self.assertEqual((d["rescues"], d["losses"], d["wrong_accepts"], d["right_before"], d["right_after"]), (1, 2, 2, 2, 1))


@needs_torch
class CapTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(7)
        self.W = torch.randn(6, 10, generator=g).to(torch.bfloat16)
        self.u = (torch.rand(6, generator=g) + 0.5).to(torch.float32)
        self.v = (torch.rand(10, generator=g) + 0.5).to(torch.float32)          # delta entries ~0.25..2.25: far above BF16 spacing, rounding is tiny

    def measure(self, alpha):
        return k.rounded_stats(self.W, k.reconstruct(self.W, self.u, k.scale_v(self.v, alpha)))["actual_norm"]

    def test_reconstruct_is_separate_fp32_multiply_add_then_one_bf16_rounding(self):
        w = k.reconstruct(self.W, self.u, self.v)
        delta32 = self.u[:, None] * self.v[None, :]
        want = (self.W.to(torch.float32) + delta32).to(torch.bfloat16)
        self.assertEqual(w.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(w, want))

    def test_actual_delta_norm_is_measured_after_rounding(self):
        w = k.reconstruct(self.W, self.u, self.v)
        s = k.rounded_stats(self.W, w)
        D = w.to(torch.float32) - self.W.to(torch.float32)
        self.assertEqual(s["actual_norm"], float(torch.linalg.vector_norm(D.double())))
        self.assertEqual(s["max_abs_delta"], float(D.abs().max()))
        self.assertEqual(s["changed_bf16_values"], int((w != self.W).sum()))
        self.assertEqual(s["total_values"], 60)
        self.assertAlmostEqual(s["relative_norm"], s["actual_norm"] / s["source_norm"], places=15)
        unrounded = float(torch.linalg.vector_norm((self.u[:, None] * self.v[None, :]).double()))
        self.assertNotEqual(s["actual_norm"], unrounded)                              # the cap is about the ROUNDED delta, not the factor product

    def test_scale_v_is_float64_product_cast_to_float32(self):
        self.assertTrue(torch.equal(k.scale_v(self.v, 1.0), self.v))
        self.assertTrue(torch.equal(k.scale_v(self.v, 0.3), (self.v.double() * 0.3).float()))
        self.assertEqual(k.scale_v(self.v, 0.3).dtype, torch.float32)

    def test_alpha_one_is_accepted_when_within_the_cap(self):
        n1 = self.measure(1.0)
        res = k.bisect_alpha(self.measure, n1)                                       # norm == B is feasible (<=)
        self.assertEqual((res["alpha"], res["accepted_at_one"], len(res["trace"])), (1.0, True, 1))
        res = k.bisect_alpha(self.measure, n1 * 2)
        self.assertTrue(res["accepted_at_one"])

    def test_bisection_runs_exactly_64_steps_and_final_norm_obeys_cap_without_tolerance(self):
        n1 = self.measure(1.0)
        B = 0.5 * n1
        res = k.bisect_alpha(self.measure, B)
        self.assertFalse(res["accepted_at_one"])
        self.assertEqual(len(res["trace"]), 1 + 64)
        self.assertEqual([t["phase"] for t in res["trace"]], ["alpha1"] + ["bisection"] * 64)
        self.assertEqual(res["trace"][1]["alpha"], 0.5)
        self.assertTrue(0.3 < res["alpha"] < 0.7)
        final = self.measure(res["alpha"])
        self.assertLessEqual(final, B)                                                # strict cap on the ROUNDED norm
        self.assertEqual(res["alpha"], res["final_low"])
        w = k.reconstruct(self.W, self.u, k.scale_v(self.v, res["alpha"]))
        k.require_not_noop(res["alpha"], k.rounded_stats(self.W, w))

    def test_nonmonotone_norm_still_yields_a_feasible_endpoint(self):
        feasible = lambda a: a < 0.3 or 0.6 < a < 0.65                                 # 0.62 is feasible too: the endpoint is NOT the globally largest feasible alpha
        res = k.bisect_alpha(lambda a: 1.0 if feasible(a) else 9.0, 1.0)
        self.assertTrue(feasible(res["alpha"]))
        self.assertTrue(0.29 < res["alpha"] < 0.3)
        self.assertEqual(len(res["trace"]), 65)
        with self.assertRaises(k.NonFinite):
            k.bisect_alpha(lambda a: float("nan"), 1.0)

    def test_degenerate_noop_stops(self):
        with self.assertRaises(k.ControlStop):
            k.require_not_noop(0.0, {"changed_bf16_values": 5})
        with self.assertRaises(k.ControlStop):
            k.require_not_noop(0.5, {"changed_bf16_values": 0})
        k.require_not_noop(0.5, {"changed_bf16_values": 1})
        res = k.bisect_alpha(lambda a: 9.0, 1.0)                                       # nothing but the (unmeasured) original is feasible
        self.assertEqual(res["alpha"], 0.0)
        with self.assertRaises(k.ControlStop):
            k.require_not_noop(res["alpha"], {"changed_bf16_values": 0})


@needs_st
class MaterializationTests(unittest.TestCase):
    PARAM = "model.layers.1.mlp.down_proj.weight"

    def make_source(self, root: Path):
        g = torch.Generator().manual_seed(11)
        rnd = lambda *s: torch.randn(*s, generator=g).to(torch.bfloat16)
        sa = {self.PARAM: rnd(4, 6), "model.layers.0.mlp.down_proj.weight": rnd(4, 6), "model.norm.weight": rnd(4)}
        sb = {"model.embed_tokens.weight": rnd(8, 4)}
        st.save_file(sa, str(root / "model-00001.safetensors"), metadata={"format": "pt"})
        st.save_file(sb, str(root / "model-00002.safetensors"), metadata={"format": "pt"})
        idx = {"weight_map": {**{n: "model-00001.safetensors" for n in sa}, **{n: "model-00002.safetensors" for n in sb}}}
        (root / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
        (root / "config.json").write_text('{"fake": true}', encoding="utf-8")
        (root / "tokenizer.json").write_text('{"tok": 1}', encoding="utf-8")
        entry = {"files": {p.name: {"bytes": p.stat().st_size, "sha256": jb.sha256_file(p)} for p in sorted(root.iterdir())}}
        return sa, entry

    def test_one_tensor_changes_everything_else_is_identical(self):
        with tempfile.TemporaryDirectory() as t:
            src, out = Path(t) / "src", Path(t) / "ctl"
            src.mkdir()
            sa, entry = self.make_source(src)
            W = sa[self.PARAM]
            u, v = torch.full((4,), 0.5), torch.full((6,), 0.75)
            w_new = k.reconstruct(W, u, v)
            sha = k.je.tensor_sha(w_new)
            info = k.write_control_checkpoint(src, out, entry, "model-00001.safetensors", self.PARAM, w_new, sha)
            self.assertEqual(info["changed_tensors"], [self.PARAM])
            self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(entry["files"]))
            for name, want in entry["files"].items():
                if name != "model-00001.safetensors":
                    self.assertEqual(jb.sha256_file(out / name), want["sha256"], name)       # every other file byte-identical
            self.assertNotEqual(jb.sha256_file(out / "model-00001.safetensors"), entry["files"]["model-00001.safetensors"]["sha256"])
            reread = st.load_file(str(out / "model-00001.safetensors"))
            for n, x in sa.items():
                if n != self.PARAM:
                    self.assertTrue(torch.equal(reread[n], x), n)                          # unchanged tensors in the modified shard
            self.assertEqual(k.je.tensor_sha(reread[self.PARAM]), sha)
            self.assertEqual(k.rounded_stats(W, reread[self.PARAM]), k.rounded_stats(W, w_new))
            self.assertEqual(info["safetensors_metadata"], {"format": "pt"})
            self.assertEqual(jb.verify_model_dir(src, entry)["config.json"], entry["files"]["config.json"]["sha256"])   # source untouched
            self.assertFalse(any((out / n).samefile(src / n) for n in entry["files"]))      # copies, never links

    def test_refuses_existing_dir_wrong_hash_and_noop(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "src"
            src.mkdir()
            sa, entry = self.make_source(src)
            W = sa[self.PARAM]
            w_new = k.reconstruct(W, torch.full((4,), 0.5), torch.full((6,), 0.75))
            sha = k.je.tensor_sha(w_new)
            (Path(t) / "exists").mkdir()
            with self.assertRaises(FileExistsError):
                k.write_control_checkpoint(src, Path(t) / "exists", entry, "model-00001.safetensors", self.PARAM, w_new, sha)
            with self.assertRaises(AssertionError):
                k.write_control_checkpoint(src, Path(t) / "o1", entry, "model-00001.safetensors", self.PARAM, w_new, "0" * 64)
            with self.assertRaises(AssertionError):                                          # unchanged tensor == no-op
                k.write_control_checkpoint(src, Path(t) / "o2", entry, "model-00001.safetensors", self.PARAM, W.clone(), k.je.tensor_sha(W))
            self.assertFalse((Path(t) / "o1").exists() or (Path(t) / "o2").exists())         # nothing accepted / written on error
            tampered = {"files": {**entry["files"], "config.json": {**entry["files"]["config.json"], "sha256": "0" * 64}}}
            with self.assertRaises(AssertionError):
                k.write_control_checkpoint(src, Path(t) / "o3", tampered, "model-00001.safetensors", self.PARAM, w_new, sha)

    def test_only_output_direction_is_read_from_the_candidate_factor_file(self):
        with tempfile.TemporaryDirectory() as t:
            u = torch.randn(2048)
            st.save_file({"output_direction": u, "input_gate": torch.full((11008,), float("nan"))}, str(Path(t) / "both.safetensors"))
            self.assertTrue(torch.equal(k.read_direction(Path(t) / "both.safetensors"), u))      # the (NaN) learned gate is never touched
            st.save_file({"output_direction": u}, str(Path(t) / "only.safetensors"))
            self.assertTrue(torch.equal(k.read_direction(Path(t) / "only.safetensors"), u))      # works without any input_gate at all
            st.save_file({"output_direction": u.to(torch.bfloat16)}, str(Path(t) / "bad.safetensors"))
            with self.assertRaises(AssertionError):
                k.read_direction(Path(t) / "bad.safetensors")

    def test_read_slice_returns_only_the_requested_layer(self):
        with tempfile.TemporaryDirectory() as t:
            full = torch.arange(3 * 4 * 5, dtype=torch.float32).reshape(3, 4, 5).to(torch.bfloat16)
            st.save_file({"down_input": full}, str(Path(t) / "a.safetensors"))
            x, shape = k.read_slice(Path(t) / "a.safetensors", "down_input", 2)
            self.assertEqual(shape, [3, 4, 5])
            self.assertTrue(torch.equal(x, full[:, 2, :]))
            st.save_file({"down_input": full.float()}, str(Path(t) / "f.safetensors"))
            with self.assertRaises(AssertionError):
                k.read_slice(Path(t) / "f.safetensors", "down_input", 2)


class ProvenanceTests(unittest.TestCase):
    def test_seals_and_failure_markers(self):
        k.check_seal("abc", None, "x")
        k.check_seal("abc", "abc", "x")
        with self.assertRaises(AssertionError):
            k.check_seal("abc", "abd", "x")
        with tempfile.TemporaryDirectory() as t:
            run = Path(t)

            def boom():
                raise ValueError("synthetic failure")
            with self.assertRaises(ValueError):
                k.guarded(run, "fit", boom)
            failed = json.loads((run / "fit_failed.json").read_text(encoding="utf-8"))
            self.assertFalse(failed["accepted_artifact"])
            self.assertFalse((run / "control_fit.json").exists())                             # no accepted record on error
            with self.assertRaises(FileExistsError):
                k.write_record(run / "fit_failed.json", {})                                  # records are never overwritten
            self.assertEqual(k.write_record(run / "r.json", {"a": 1}), jb.sha256_file(run / "r.json"))

    def test_load_record_checks_seal_and_run_id(self):
        with tempfile.TemporaryDirectory() as t:
            run = Path(t)
            (run / "control_freeze.json").write_text(json.dumps({"run_id": k.RUN_ID}), encoding="utf-8")
            rec, sha = k.load_record(run, "control_freeze.json")
            self.assertEqual(rec["run_id"], k.RUN_ID)
            with self.assertRaises(AssertionError):
                k.load_record(run, "control_freeze.json", "0" * 64)
            (run / "other.json").write_text(json.dumps({"run_id": "someone-else"}), encoding="utf-8")
            with self.assertRaises(AssertionError):
                k.load_record(run, "other.json")

    def test_freeze_refuses_an_existing_run_dir(self):
        with tempfile.TemporaryDirectory() as t:
            a = type("A", (), {"run_dir": t})()
            with self.assertRaises(FileExistsError):
                k.do_freeze(a)

    def test_cli_requires_phase_arguments(self):
        for argv in (["fit"], ["cap"], ["materialize", "--run-dir", "r"], ["freeze", "--run-dir", "r"], []):
            with self.assertRaises(SystemExit):
                k.main(argv)


if __name__ == "__main__":
    unittest.main()
