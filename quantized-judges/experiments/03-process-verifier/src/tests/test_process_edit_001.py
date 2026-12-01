"""CPU fixtures for process_edit_001 (invented numbers only; no model, GPU, question text or CONF data).
Run:  python -m unittest discover -s work/process-edit-001/code/tests -p test_process_edit_001.py -v
Requires torch (CPU) + safetensors; the whole module is skipped (visibly) if torch is missing."""
import hashlib
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import process_edit_001 as pe  # noqa: E402

torch = pe.torch
SUBSETS = ("olympiadbench", "omnimath")
SMALL = {"rows": 96, "known_positive": 80, "known_negative": 16, "groups": 16, "trajectories": 32}


def make_rows(g_per=8, seed=0):
    """16 groups x 2 trajectories x 3 steps: trajectory 0 has its first error at the last step, trajectory 1 is wholly correct."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for subset in SUBSETS:
        for gi in range(g_per):
            group = hashlib.sha256(f"{subset}|{gi}".encode()).hexdigest()
            for ti, wrong_last in enumerate((True, False)):
                tid = f"{subset}:{gi}:{ti}"
                for j in range(3):
                    minus, plus = [float(v) for v in torch.randn(2, generator=g) * 3]
                    margin = float(torch.tensor(plus, dtype=torch.float32) - torch.tensor(minus, dtype=torch.float32))
                    rows.append({"row_id": f"{tid}#{j}", "subset": subset, "group_hash": group, "trajectory_id": tid, "step_index": j,
                                 "known_positive": not (wrong_last and j == 2), "source_label": 2 if wrong_last else -1,
                                 "input_sha256": hashlib.sha256(tid.encode()).hexdigest(), "tag_position": 10 + 7 * j,
                                 "step_text_sha256": hashlib.sha256(f"{tid}{j}".encode()).hexdigest(),
                                 "logit_minus": float(torch.tensor(minus, dtype=torch.float32)), "logit_plus": float(torch.tensor(plus, dtype=torch.float32)), "margin": margin})
    return rows


def make_tensors(n, d=8, p=12, seed=1):
    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    return {"x": torch.randn(n, p, generator=g).to(bf), "h": (3 * torch.randn(n, d, generator=g)).to(bf), "gamma": (1 + 0.1 * torch.randn(d, generator=g)).to(bf),
            "head_minus": torch.randn(d, generator=g).to(bf), "head_plus": torch.randn(d, generator=g).to(bf), "w": (0.02 * torch.randn(d, p, generator=g)).to(bf)}


def make_capture(run, rows=None, tensors=None, primary_equal=True):
    rows = make_rows() if rows is None else rows
    t = make_tensors(len(rows)) if tensors is None else tensors
    written = pe.write_capture(run, rows, t["x"], t["h"], t["gamma"], torch.stack([t["head_minus"], t["head_plus"]]), t["w"], {})
    rec = {"run_id": pe.RUN_ID, "kind": "capture_run", "completed": True, "spec_sha256": pe.SPEC_SHA, "script_sha256": pe.file_sha(pe.__file__),
           "baseline": {"script_sha256": pe.BASELINE_SCRIPT_SHA, "plan_sha256": pe.BASELINE_PLAN_SHA, "run_sha256": pe.BASELINE_RUN_SHA,
                        "preflight_sha256": pe.BASELINE_PREFLIGHT_SHA, "files": pe.BASELINE_FILE_SHA},
           "gate": {"primary_equal": primary_equal, "repeat_equal": True}, "source_unchanged": True, "hooks_absent_after": True,
           "files": {"capture_rows.jsonl": written["capture_rows.jsonl"], "capture.safetensors": written["capture.safetensors"]}, "tensor_sha256": written["tensor_sha256"],
           "model": {"w_sha256": pe.tensor_sha(t["w"]), "w_fro_norm": float(torch.linalg.vector_norm(t["w"].double())), "norm_eps": 1e-6},
           "placement": {"runtime_sha256": "0" * 64}}
    return pe.write_json(Path(run) / "capture_run.json", rec)


def fit_data(rows=None, tensors=None):
    rows = make_rows() if rows is None else rows
    return pe.build_fit_data(rows, make_tensors(len(rows)) if tensors is None else tensors, 1e-6)


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class FoldTests(unittest.TestCase):
    def test_fold_rule_matches_independent_hash_ranking(self):
        keys = [(s, hashlib.sha256(f"{s}{i}".encode()).hexdigest()) for s in SUBSETS for i in range(9)]
        mapping, _ = pe.fold_assignment(keys)
        for s in SUBSETS:
            ranked = sorted([g for ss, g in keys if ss == s], key=lambda g: (hashlib.sha256(f"process-edit-001|cv|{s}|{g}".encode()).hexdigest(), g))
            self.assertEqual({g: mapping[(s, g)] for g in ranked}, {g: i % 4 for i, g in enumerate(ranked)})

    def test_groups_never_split_and_assignment_ignores_labels_and_row_order(self):
        rows = make_rows()
        m1, _ = pe.fold_assignment([(r["subset"], r["group_hash"]) for r in rows])
        flipped = [dict(r, known_positive=not r["known_positive"]) for r in reversed(rows)]
        m2, _ = pe.fold_assignment([(r["subset"], r["group_hash"]) for r in flipped])
        self.assertEqual(m1, m2)
        fold_of_traj = {}
        for r in rows:                                     # every trajectory/step of a group lives in exactly one fold
            fold_of_traj.setdefault((r["subset"], r["group_hash"]), set()).add(m1[(r["subset"], r["group_hash"])])
        self.assertTrue(all(len(v) == 1 for v in fold_of_traj.values()))
        self.assertEqual(sorted(set(m1.values())), [0, 1, 2, 3])

    def test_fold_without_both_classes_stops_instead_of_reassigning(self):
        fold_idx = torch.arange(8) % 4
        pos = torch.tensor([True, True, True, True, True, True, False, False])      # fold 2's validation rows (idx 2, 6) -> one negative only; fold 0 has none
        with self.assertRaises(AssertionError):
            pe.check_fold_classes(fold_idx, pos)
        ok = torch.tensor([True] * 4 + [False] * 4)        # fold k validation = rows k (positive) and k+4 (negative)
        self.assertEqual(len(pe.check_fold_classes(fold_idx, ok)), 4)


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class WeightAndTargetTests(unittest.TestCase):
    def test_class_balanced_not_frequency_weighted(self):
        pos = torch.tensor([True] * 9 + [False])
        w = pe.class_weights(pos)
        self.assertAlmostEqual(float(w[pos].sum()), 0.5, places=15)
        self.assertAlmostEqual(float(w[~pos].sum()), 0.5, places=15)
        self.assertAlmostEqual(float(w[~pos][0]), 0.5, places=15)           # the lone negative carries half the loss
        with self.assertRaises(ValueError):
            pe.class_weights(torch.ones(4, dtype=torch.bool))

    def test_targets_push_past_unit_margin_without_reversing_confident_rows(self):
        m = torch.tensor([0.2, 3.0, -0.5, -4.0, 0.2, -4.0], dtype=torch.float64)
        pos = torch.tensor([True, True, True, False, False, False])
        self.assertEqual(pe.make_targets(m, pos).tolist(), [1.0, 3.0, 1.0, -4.0, -1.0, -4.0])

    def test_ridge_is_class_balanced_under_negative_duplication(self):
        g = torch.Generator().manual_seed(5)
        B = torch.randn(10, 12, dtype=torch.float64, generator=g)
        shift = torch.randn(10, dtype=torch.float64, generator=g)
        pos = torch.tensor([True] * 8 + [False] * 2)
        v1, _ = pe.ridge_fit(B, shift, pe.class_weights(pos), 0.01)
        idx = list(range(10)) + [8, 9] * 3                # each negative now appears 4 times; class weights keep the class total fixed
        v2, _ = pe.ridge_fit(B[idx], shift[idx], pe.class_weights(pos[idx]), 0.01)
        self.assertTrue(torch.allclose(v1, v2, atol=1e-10, rtol=1e-9))


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class SurrogateMathTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(3)
        self.H = torch.randn(6, 8, dtype=torch.float64, generator=g) * 2
        self.a = torch.randn(8, dtype=torch.float64, generator=g)
        self.X = torch.randn(6, 10, dtype=torch.float64, generator=g)
        self.u = torch.randn(8, dtype=torch.float64, generator=g)
        self.u = self.u / torch.linalg.vector_norm(self.u)
        self.v = torch.randn(10, dtype=torch.float64, generator=g)

    def test_analytic_gradient_matches_finite_difference(self):
        G, h = pe.f_gradient(self.H, self.a, 1e-6), 1e-6
        for j in range(8):
            e = torch.zeros(8, dtype=torch.float64)
            e[j] = h
            fd = (pe.f_smooth(self.H + e, self.a, 1e-6) - pe.f_smooth(self.H - e, self.a, 1e-6)) / (2 * h)
            self.assertTrue(torch.allclose(fd, G[:, j], rtol=1e-6, atol=1e-8))

    def test_ridge_feature_is_the_directional_derivative_of_the_surrogate(self):
        B = (pe.f_gradient(self.H, self.a, 1e-6) @ self.u)[:, None] * self.X
        delta, e = pe.rank_one_delta(self.X, self.u, self.v), 1e-6
        fd = (pe.f_smooth(self.H + e * delta, self.a, 1e-6) - pe.f_smooth(self.H - e * delta, self.a, 1e-6)) / (2 * e)
        self.assertTrue(torch.allclose(fd, B @ self.v, rtol=1e-6, atol=1e-8))

    def test_nonlinear_surrogate_is_not_the_linearisation(self):
        m = torch.zeros(6, dtype=torch.float64)
        B = (pe.f_gradient(self.H, self.a, 1e-6) @ self.u)[:, None] * self.X
        errs = []
        for scale in (1.0, 0.1):
            M = pe.surrogate_margin(m, self.H, self.a, 1e-6, pe.rank_one_delta(self.X, self.u, scale * self.v))
            errs.append(float((M - (m + B @ (scale * self.v))).abs().max()))
        self.assertGreater(errs[0], 1e-3)                  # a large update is visibly nonlinear
        self.assertLess(errs[1], errs[0] / 20)             # and the gap closes roughly quadratically for small updates

    def test_rank_one_delta_equals_dense_product(self):
        self.assertTrue(torch.allclose(pe.rank_one_delta(self.X, self.u, self.v), self.X @ torch.outer(self.u, self.v).T))

    def test_zero_update_identity_is_exact_but_raw_smooth_formula_is_not(self):
        d = fit_data()
        self.assertTrue(pe.zero_offset_identity(d))
        self.assertTrue(torch.equal(pe.surrogate_margin(d.m, d.H, d.a, d.eps, torch.zeros_like(d.H)), d.m))
        self.assertGreater(float((d.f0 - d.m).abs().max()), 1e-3)         # without the offset the surrogate would NOT reproduce the baseline margins

    def test_reconstruction_report_measures_rather_than_hides_mismatch(self):
        rep = pe.reconstruction_report(fit_data())
        self.assertTrue(rep["zero_update_identity_exact"])
        for key in ("bf16_route_cpu", "smooth_fp64_raw"):
            self.assertIsInstance(rep[key]["decision_flips_vs_native"], int)
            self.assertGreaterEqual(rep[key]["margin_error"]["max_abs"], 0.0)
        self.assertEqual(rep["n"], 96)
        json.dumps(rep, allow_nan=False)
        self.assertEqual(rep["threshold_comparator_for_display"]["fn"], 405)


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class FitProgramTests(unittest.TestCase):
    def test_ridge_dual_solution_satisfies_primal_normal_equations(self):
        g = torch.Generator().manual_seed(7)
        B = torch.randn(20, 12, dtype=torch.float64, generator=g)
        shift = torch.randn(20, dtype=torch.float64, generator=g)
        pos = torch.tensor([True] * 15 + [False] * 5)
        w = pe.class_weights(pos)
        v, rec = pe.ridge_fit(B, shift, w, 0.1)
        Z, c = torch.sqrt(w)[:, None] * B, torch.sqrt(w) * shift
        lam = 0.1 * float((Z * Z).sum()) / 12
        self.assertAlmostEqual(rec["lambda"], lam, places=15)
        primal = torch.linalg.solve(Z.T @ Z + lam * torch.eye(12, dtype=torch.float64), Z.T @ c)
        self.assertTrue(torch.allclose(v, primal, atol=1e-10, rtol=1e-9))

    def test_degenerate_ridge_system_is_a_recorded_failure(self):
        pos = torch.tensor([True, True, False, False])
        v, rec = pe.ridge_fit(torch.zeros(4, 6, dtype=torch.float64), torch.ones(4, dtype=torch.float64), pe.class_weights(pos), 0.01)
        self.assertIsNone(v)
        self.assertFalse(rec["ok"])
        self.assertIn("failure", rec)

    def test_hyper_selection_tie_rules_and_invalid_points(self):
        cv = [{"hyper": 0.001, "valid": True, "oof_balanced_mse": 2.0}, {"hyper": 0.01, "valid": True, "oof_balanced_mse": 1.0},
              {"hyper": 0.1, "valid": True, "oof_balanced_mse": 1.0}]
        self.assertEqual(pe.select_hyper(cv, "agent")["hyper"], 0.1)       # exact tie -> larger rho
        self.assertEqual(pe.select_hyper(cv, "control")["hyper"], 0.01)    # exact tie -> smaller learning rate
        cv[1]["valid"] = cv[2]["valid"] = False
        self.assertEqual(pe.select_hyper(cv, "agent")["hyper"], 0.001)
        for e in cv:
            e["valid"] = False
        self.assertIsNone(pe.select_hyper(cv, "agent"))                    # inconclusive, never a zero comparator

    def test_adam_starts_from_unit_a_and_zero_v_and_enforces_nominal_projection(self):
        d = fit_data()
        w = pe.class_weights(d.pos)
        u, v, rec = pe.adam_fit(d.X, d.H, d.m, d.t, w, d.a, d.eps, d.f0, d.u0, 0.01, 1e-3)
        self.assertAlmostEqual(rec["loss_before_each_step"][0], pe.weighted_sse(d.m - d.t, w), places=12)    # v = 0 -> surrogate == native margins
        self.assertEqual(len(rec["loss_before_each_step"]), 200)
        self.assertGreater(rec["projections"], 0)
        self.assertLessEqual(rec["max_product_after_projection"], 1e-3 * (1 + 1e-9))
        u2, v2, _ = pe.adam_fit(d.X, d.H, d.m, d.t, w, d.a, d.eps, d.f0, d.u0, 0.01, 1e-3)
        self.assertTrue(torch.equal(v, v2) and torch.equal(u, u2))         # deterministic given seed 295

    def test_ridge_fitter_never_moves_the_head_direction(self):
        d = fit_data()
        fitter = pe.make_ridge_fitter(d, pe.build_ridge_features(d))
        u, v, rec = fitter(0.01, torch.ones(d.m.shape, dtype=torch.bool))
        self.assertTrue(torch.equal(u, d.u0))
        self.assertAlmostEqual(float(torch.linalg.vector_norm(u)), 1.0, places=12)


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class RoundedCapAndMergeTests(unittest.TestCase):
    def test_nominal_cap_is_not_enough_bf16_rounding_forces_a_smaller_scale(self):
        W = torch.zeros(4, 16, dtype=torch.bfloat16)
        W[0, :] = 0.75                                     # ||W|| = 3  ->  C = 0.03 ; BF16 spacing near 0.75 is 2^-8
        u = torch.zeros(4, dtype=torch.float64)
        u[0] = 1.0
        v = torch.ones(16, dtype=torch.float64)            # ||outer|| = 4 -> nominal bound s0 = 0.0075 (norm exactly C before rounding)
        res = pe.propose_candidates(W, u, v, (1.0,))
        r = res[1.0]
        self.assertTrue(r["ok"])
        self.assertTrue(r["bisected"])
        W64, D32 = W.double(), torch.outer(u.float(), v.float())
        nominal_ok = pe.evaluate_scale(W, W64, D32, pe.f32(0.0075), res["common"]["cap_C"])[2]
        self.assertFalse(nominal_ok)                       # rounding to 2 ulps overshoots the cap at the nominal bound
        chk = pe.independent_cap_check(W, r["Wn"])
        self.assertTrue(chk["within_cap"])
        self.assertLessEqual(chk["actual_norm"], chk["cap_C"])
        self.assertAlmostEqual(chk["actual_norm"], 0.015625, places=12)     # 16 changed entries x 1 ulp (2^-8): sqrt(16) * 2^-8
        self.assertTrue(0.00585 < r["scale"] <= 0.0058594)                  # largest tested feasible scale sits at the 1-ulp/2-ulp boundary
        self.assertEqual(pe.f32(r["scale"]), r["scale"])                    # exactly an FP32 number

    def test_cap_check_has_no_tolerance(self):
        W = torch.tensor([100.0], dtype=torch.bfloat16)
        self.assertTrue(pe.independent_cap_check(W, torch.tensor([101.0], dtype=torch.bfloat16))["within_cap"])          # |delta| == C exactly
        self.assertFalse(pe.independent_cap_check(W, torch.tensor([101.5], dtype=torch.bfloat16))["within_cap"])
        W1 = torch.tensor([1.0], dtype=torch.bfloat16)
        self.assertTrue(pe.independent_cap_check(W1, torch.tensor([1.0078125], dtype=torch.bfloat16))["within_cap"])
        self.assertFalse(pe.independent_cap_check(W1, torch.tensor([1.015625], dtype=torch.bfloat16))["within_cap"])

    def test_each_amplitude_is_independently_capped_and_scales_never_exceed_the_amplitude1_bound(self):
        g = torch.Generator().manual_seed(11)
        W = (0.02 * torch.randn(8, 12, generator=g)).to(torch.bfloat16)
        u = torch.randn(8, dtype=torch.float64, generator=g)
        v = torch.randn(12, dtype=torch.float64, generator=g)
        res = pe.propose_candidates(W, u, v)
        self.assertTrue(res[1.0]["ok"])
        for amp in pe.AMPLITUDES:
            r = res[amp]
            if r["ok"]:
                self.assertTrue(pe.independent_cap_check(W, r["Wn"])["within_cap"])
                self.assertLessEqual(r["scale"], pe.f32(amp * res[1.0]["scale"]))
                self.assertGreater(r["changed"], 0)

    def test_zero_or_nonfinite_updates_are_failed_proposals(self):
        W = (0.02 * torch.randn(4, 6, generator=torch.Generator().manual_seed(2))).to(torch.bfloat16)
        zero = pe.propose_candidates(W, torch.ones(4, dtype=torch.float64), torch.zeros(6, dtype=torch.float64))
        bad = pe.propose_candidates(W, torch.ones(4, dtype=torch.float64), torch.full((6,), float("inf"), dtype=torch.float64))
        for res in (zero, bad):
            self.assertTrue(all(not res[a]["ok"] for a in pe.AMPLITUDES))
            json.dumps(res, allow_nan=False)                      # failed proposals stay strict-JSON evidence (no NaN/Infinity tokens)
        self.assertIsNone(bad["common"]["d_fro_norm_fp32_outer"])
        self.assertEqual(bad["common"]["nonfinite_fields"][0]["value"], "inf")
        self.assertIn("nonfinite_count", bad["common"])
        self.assertNotIn("nonfinite_count", zero["common"])         # a finite failure record is unchanged (no extra keys)
        W2 = torch.full((4, 6), 1000.0, dtype=torch.bfloat16)       # an update far below half an ulp rounds to nothing
        tiny = pe.propose_candidates(W2, torch.ones(4, dtype=torch.float64) * 1e-6, torch.ones(6, dtype=torch.float64) * 1e-6)
        self.assertFalse(tiny[1.0]["ok"])
        self.assertIn("zero update", tiny[1.0]["failure"])

    def test_merge_never_mutates_the_source_and_changes_exactly_one_tensor(self):
        g = torch.Generator().manual_seed(4)
        state = {"a": torch.randn(3, 3, generator=g).to(torch.bfloat16), "w": (0.02 * torch.randn(8, 12, generator=g)).to(torch.bfloat16), "b": torch.randn(5, generator=g).to(torch.bfloat16)}
        before = {k: pe.tensor_sha(v) for k, v in state.items()}
        D32 = torch.outer(torch.ones(8), torch.ones(12) * 0.01)
        w_new = pe.apply_scale(state["w"], D32, 1.0)
        self.assertEqual(pe.tensor_sha(state["w"]), before["w"])
        merged = pe.merge_state(state, "w", w_new)
        self.assertEqual({k: pe.tensor_sha(v) for k, v in state.items()}, before)
        self.assertEqual(pe.verify_single_tensor_change(state, merged, "w")["changed"], ["w"])
        tampered = dict(merged)
        tampered["b"] = state["b"] + 1
        with self.assertRaises(AssertionError):
            pe.verify_single_tensor_change(state, tampered, "w")
        with self.assertRaises(AssertionError):
            pe.verify_single_tensor_change(state, state, "w")                 # a no-op is not an edit
        with self.assertRaises(AssertionError):
            pe.verify_single_tensor_change(state, {k: v for k, v in merged.items() if k != "a"}, "w")
        with self.assertRaises(ValueError):
            pe.merge_state(state, "w", w_new.float())


class EligibilityTests(unittest.TestCase):
    def test_exact_rational_ba_and_strict_floor(self):
        self.assertEqual(pe.exact_ba(81, 405), Fraction(941, 1463))              # the frozen threshold comparator
        e = pe.dev_eligible(81, 405)
        self.assertFalse(e["criteria"]["ba_strictly_above_941_over_1463"])        # equality is NOT enough
        self.assertFalse(e["eligible"])

    def test_class_guards_have_no_plus_one_tolerance(self):
        self.assertFalse(pe.dev_eligible(0, 86)["eligible"])                      # FN 86 fails although BA is high
        self.assertFalse(pe.dev_eligible(0, 86)["criteria"]["fn_at_most_85"])
        self.assertFalse(pe.dev_eligible(144, 0)["criteria"]["fp_at_most_143"])
        e = pe.dev_eligible(143, 0)                                               # guards pass, BA 253/396 < 941/1463
        self.assertTrue(e["criteria"]["fp_at_most_143"] and e["criteria"]["fn_at_most_85"])
        self.assertFalse(e["eligible"])
        self.assertTrue(pe.dev_eligible(130, 0)["eligible"])
        self.assertTrue(pe.dev_eligible(60, 60)["eligible"])

    def test_selection_order_and_closed_family(self):
        ba = lambda c: (Fraction(1330 - c["fn"], 1330) + Fraction(198 - c["fp"], 198)) / 2  # noqa: E731
        cands = [{"id": "hi-ba-but-fn86", "fp": 0, "fn": 86, "actual_norm": 1.0, "amplitude": 1.0},
                 {"id": "c1", "fp": 50, "fn": 60, "actual_norm": 1.0, "amplitude": 1.0},
                 {"id": "c2a", "fp": 40, "fn": 70, "actual_norm": 1.5, "amplitude": 0.5},
                 {"id": "c2b", "fp": 40, "fn": 70, "actual_norm": 1.2, "amplitude": 1.0},
                 {"id": "c2c", "fp": 40, "fn": 70, "actual_norm": 1.2, "amplitude": 0.25}]
        self.assertGreater(ba(cands[2]), ba(cands[1]))
        self.assertEqual(pe.select_candidate(cands)["id"], "c2c")                 # best eligible BA, then smaller norm, then smaller amplitude
        self.assertIsNone(pe.select_candidate([cands[0], {"id": "x", "fp": 143, "fn": 85, "actual_norm": 1.0, "amplitude": 1.0}]))


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class ObserverTests(unittest.TestCase):
    @staticmethod
    def toy(seed=0, V=20, d=6, p=10):
        nn = torch.nn
        torch.manual_seed(seed)

        class Mlp(nn.Module):
            def __init__(self):
                super().__init__()
                self.down_proj = nn.Linear(p, d, bias=False)

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = Mlp()

        class Norm(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.full((d,), 1.5))
                self.variance_epsilon = 1e-6

            def forward(self, x):
                return x * self.weight

        class Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([Layer(), Layer()])
                self.norm = Norm()
                self.emb_p, self.pos_p, self.emb_d = nn.Embedding(V, p), nn.Embedding(64, p), nn.Embedding(V, d)

        class LM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()
                self.lm_head = nn.Linear(d, V, bias=False)

            def forward(self, ids, logits_to_keep=None):
                x = self.model.emb_p(ids) + self.model.pos_p(torch.arange(ids.shape[1]))[None]
                h = self.model.emb_d(ids)
                for layer in self.model.layers:
                    h = h + layer.mlp.down_proj(x)
                hn = self.model.norm(h)
                return SimpleNamespace(logits=self.lm_head(hn if logits_to_keep is None else hn[:, logits_to_keep, :]))

        return LM().eval()

    def setUp(self):
        self.model = self.toy()
        self.ids = [3, 4, 5, 7, 2, 6, 7, 8, 9, 1, 2, 3]            # delimiter id 7 at positions 3 and 6
        self.t = {"trajectory_id": "t0", "input_ids": self.ids, "tag_positions": [3, 6], "known_labels": [True, False]}

    def score(self, t):
        with torch.inference_mode():
            out = self.model(torch.tensor([t["input_ids"]]), logits_to_keep=torch.tensor(t["tag_positions"]))
        return out.logits[0][:, [3, 1]].tolist()

    @staticmethod
    def row_fn(t, lg, phase):
        return [{"trajectory_id": t["trajectory_id"], "step_index": j, "logit_minus": lg[j][0], "logit_plus": lg[j][1], "phase": phase} for j in range(len(lg))]

    def independent_states(self):
        ids = torch.tensor([self.ids])
        with torch.no_grad():
            x = self.model.model.emb_p(ids) + self.model.model.pos_p(torch.arange(ids.shape[1]))[None]
            h = self.model.model.emb_d(ids)
            for layer in self.model.model.layers:
                h = h + layer.mlp.down_proj(x)
        return x[0], h[0]

    def test_capture_is_aligned_to_the_delimiter_positions_not_p_minus_1(self):
        ob = pe.Observer(layer=1)
        ob.install(self.model)
        self.addCleanup(ob.remove)                                  # idempotent safety net if an assertion above the explicit removal fails
        try:
            rows, x, h = pe.capture_pass([self.t], self.score, self.row_fn, ob, "primary")
        finally:
            ob.remove()                                             # the independent forward below must run UNHOOKED (the production guard stays strict)
        pe.assert_no_hooks(self.model)
        xf, hf = self.independent_states()
        self.assertTrue(torch.equal(x, xf[[3, 6]]) and torch.equal(h, hf[[3, 6]]))
        self.assertFalse(torch.equal(x, xf[[2, 5]]))
        self.assertEqual([r["row_id"] for r in rows], ["t0#0", "t0#1"])

    def test_forward_with_stale_hooks_after_a_finished_capture_is_still_rejected(self):
        ob = pe.Observer(layer=1)
        ob.install(self.model)
        self.addCleanup(ob.remove)
        pe.capture_pass([self.t], self.score, self.row_fn, ob, "primary")
        with self.assertRaises(RuntimeError):                       # begin/end finished: a later hooked forward trips the production guard
            self.independent_states()
        ob.remove()
        pe.assert_no_hooks(self.model)
        self.independent_states()

    def test_hooks_observe_only_and_are_fully_removed(self):
        with torch.inference_mode():
            plain = self.model(torch.tensor([self.ids]), logits_to_keep=torch.tensor([3, 6])).logits.clone()
        ob = pe.Observer(layer=1)
        ob.install(self.model)
        self.addCleanup(ob.remove)
        with self.assertRaises(AssertionError):
            pe.assert_no_hooks(self.model)
        ob.begin([3, 6])
        mod = self.model.get_submodule("model.norm")
        hook = list(mod._forward_pre_hooks.values())[0]
        self.assertIsNone(hook(mod, (torch.zeros(1, 12, 6),)))                    # returns None: cannot replace the input
        ob.begin([3, 6])
        with torch.inference_mode():
            hooked = self.model(torch.tensor([self.ids]), logits_to_keep=torch.tensor([3, 6])).logits.clone()
        ob.end()
        self.assertTrue(torch.equal(plain, hooked))                                # bitwise unchanged native output
        ob.remove()
        pe.assert_no_hooks(self.model)

    def test_each_hook_must_fire_exactly_once_per_forward(self):
        ob = pe.Observer(layer=1)
        ob.install(self.model)
        self.addCleanup(ob.remove)
        ob.begin([3, 6])
        for _ in range(2):
            self.score(self.t)
        with self.assertRaises(AssertionError):
            ob.end()
        ob.remove()

    def test_labels_do_not_enter_the_forward(self):
        ob = pe.Observer(layer=1)
        ob.install(self.model)
        self.addCleanup(ob.remove)
        a = pe.capture_pass([self.t], self.score, self.row_fn, ob, "primary")
        b = pe.capture_pass([dict(self.t, known_labels=[False, True])], self.score, self.row_fn, ob, "primary")
        self.assertTrue(torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
        self.assertEqual([r["logit_plus"] for r in a[0]], [r["logit_plus"] for r in b[0]])
        ob.remove()


class ExactGateTests(unittest.TestCase):
    @staticmethod
    def base():
        return [{"trajectory_id": f"t{i // 3}", "step_index": i % 3, "logit_minus": float(i), "logit_plus": i + 0.5, "margin": 0.5, "positive": True, "phase": "primary"} for i in range(9)]

    def test_identical_rows_pass_and_row_id_is_ignored(self):
        rows = [dict(r, row_id=f"{r['trajectory_id']}#{r['step_index']}") for r in self.base()]
        self.assertTrue(pe.compare_exact(rows, self.base())["equal"])

    @unittest.skipIf(torch is None, "torch unavailable")
    def test_one_fp32_ulp_difference_fails_the_gate(self):
        rows = self.base()
        rows[4]["logit_plus"] = float(torch.nextafter(torch.tensor(rows[4]["logit_plus"], dtype=torch.float32), torch.tensor(float("inf"))))
        res = pe.compare_exact(rows, self.base())
        self.assertFalse(res["equal"])
        self.assertEqual(res["first_mismatches"][0]["fields"], ["logit_plus"])

    def test_missing_extra_and_duplicate_rows_fail(self):
        self.assertFalse(pe.compare_exact(self.base()[:-1], self.base())["equal"])
        self.assertFalse(pe.compare_exact(self.base() + [dict(self.base()[0])], self.base())["equal"])
        extra = self.base() + [dict(self.base()[0], trajectory_id="zz")]
        self.assertFalse(pe.compare_exact(extra, self.base())["equal"])

    def test_placement_rules(self):
        rt = {"attention": "sdpa", "batch_size": 1, "dtype": "bfloat16", "forward": "f", "max_context": 8192, "model_class": "Qwen2ForCausalLM", "model_files_sha256": {"a": "1"},
              "qwen_source_sha256": pe.QWEN_SOURCE_SHA, "seed": 295, "tokenizer": {"tag_id": 1802}, "versions": {"torch": "2.14.1"}, "gpu": [{"name": "RTX"}]}
        self.assertEqual(pe.check_placement("local-baseline", dict(rt), rt)["differs_from_baseline_in"], [])
        other = dict(rt, versions={"torch": "2.6.0"}, gpu=[{"name": "A100"}])
        with self.assertRaises(AssertionError):
            pe.check_placement("local-baseline", other, rt)
        res = pe.check_placement("hpc-alternate", other, rt)
        self.assertEqual(res["differs_from_baseline_in"], ["gpu", "versions"])
        for key, value in (("qwen_source_sha256", "x"), ("seed", 1), ("dtype", "float16")):
            with self.assertRaises(AssertionError):
                pe.check_placement("hpc-alternate", dict(rt, **{key: value}), rt)
        with self.assertRaises(ValueError):
            pe.check_placement("elsewhere", rt, rt)

    def test_hpc_alternate_pins_the_numerical_flags_and_allows_only_hardware_or_version_changes(self):
        rt = {"attention": "sdpa", "batch_size": 1, "dtype": "bfloat16", "forward": "f", "max_context": 8192, "model_class": "Qwen2ForCausalLM",
              "model_files_sha256": {"a": "1"}, "qwen_source_sha256": pe.QWEN_SOURCE_SHA, "seed": 295, "tokenizer": {"tag_id": 1802},
              "sdpa": {"flash_sdp_enabled": True, "mem_efficient_sdp_enabled": True, "math_sdp_enabled": True, "cudnn_sdp_enabled": True},
              "tf32": {"matmul": False, "cudnn": True, "float32_matmul_precision": "highest"}, "deterministic_algorithms": False,
              "python": "3.12.15", "versions": {"torch": "2.14.1+cu130"}, "cuda": "13.0", "cudnn": 92400, "gpu": [{"name": "RTX 5070"}], "nvidia_smi": "610.88"}
        for key in ("sdpa", "tf32", "deterministic_algorithms"):
            self.assertIn(key, pe.RUNTIME_INVARIANT)
        moved = dict(rt, python="3.11.9", versions={"torch": "2.6.0"}, cuda="12.4", cudnn=90100, gpu=[{"name": "A100"}], nvidia_smi="550.1")
        res = pe.check_placement("hpc-alternate", moved, rt)                                # hardware/version change with unchanged flags: allowed and recorded
        self.assertEqual(res["differs_from_baseline_in"], ["cuda", "cudnn", "gpu", "nvidia_smi", "python", "versions"])
        changes = {"sdpa backend": ("sdpa", dict(rt["sdpa"], flash_sdp_enabled=False)), "sdpa extra backend": ("sdpa", dict(rt["sdpa"], new_backend=True)),
                   "tf32 matmul": ("tf32", dict(rt["tf32"], matmul=True)), "tf32 cudnn": ("tf32", dict(rt["tf32"], cudnn=False)),
                   "tf32 precision": ("tf32", dict(rt["tf32"], float32_matmul_precision="high")), "deterministic": ("deterministic_algorithms", True)}
        for name, (key, value) in changes.items():
            with self.assertRaises(AssertionError, msg=name):
                pe.check_placement("hpc-alternate", dict(moved, **{key: value}), rt)
            with self.assertRaises(AssertionError, msg=name):                               # local-baseline keeps exact whole-runtime equality
                pe.check_placement("local-baseline", dict(rt, **{key: value}), rt)
        for key in ("sdpa", "tf32", "deterministic_algorithms"):                           # a flag the alternate fails to record is not silently equal
            absent = {k: v for k, v in moved.items() if k != key}
            with self.assertRaises(AssertionError, msg=key):
                pe.check_placement("hpc-alternate", absent, rt)
        with self.assertRaises(AssertionError):
            pe.check_placement("local-baseline", moved, rt)

    def test_frozen_scorer_copy_is_sha_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "process_verifier_001.py").write_text("# not the frozen scorer\n")
            saved, pe._PV = pe._PV, None
            try:
                with self.assertRaises(AssertionError):
                    pe.baseline_module(tmp)
            finally:
                pe._PV = saved


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class CaptureFileTests(unittest.TestCase):
    def test_valid_capture_loads_and_every_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "ok"
            sha = make_capture(run)
            cap = pe.load_capture(run, sha, SMALL)
            self.assertEqual(cap["counts"]["known_negative"], 16)
            (run / "capture_rows.jsonl").write_text((run / "capture_rows.jsonl").read_text() + "\n")      # byte change after the record
            with self.assertRaises(AssertionError):
                pe.load_capture(run, sha, SMALL)
            with self.assertRaises(AssertionError):
                pe.load_capture(run, "0" * 64, SMALL)

    def test_failed_gate_nonfinite_duplicates_and_wrong_counts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = make_capture(Path(tmp) / "gate", primary_equal=False)
            with self.assertRaises(AssertionError):
                pe.load_capture(Path(tmp) / "gate", sha, SMALL)
            t = make_tensors(96)
            t["x"][0, 0] = float("nan")
            sha = make_capture(Path(tmp) / "nan", tensors=t)
            with self.assertRaises(AssertionError):
                pe.load_capture(Path(tmp) / "nan", sha, SMALL)
            rows = make_rows()
            rows[1]["row_id"] = rows[0]["row_id"]
            sha = make_capture(Path(tmp) / "dup", rows=rows)
            with self.assertRaises(AssertionError):
                pe.load_capture(Path(tmp) / "dup", sha, SMALL)
            sha = make_capture(Path(tmp) / "cnt")
            with self.assertRaises(AssertionError):
                pe.load_capture(Path(tmp) / "cnt", sha, dict(SMALL, known_negative=17, known_positive=79))
            rows = make_rows()
            rows[2]["tag_position"] = rows[1]["tag_position"]                      # positions must strictly increase inside a trajectory
            with self.assertRaises(AssertionError):
                pe.validate_rows(rows, SMALL)


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class NonfiniteDiagnosticTests(unittest.TestCase):
    """Failed fits / proposals must stay strict-JSON evidence (write_json uses allow_nan=False) without changing any successful arithmetic or selection."""

    def test_scrub_encodes_only_nonfinite_values_and_leaves_the_input_alone(self):
        rec = {"a": 1.5, "b": float("nan"), "c": [1.0, float("inf"), -float("inf")], "d": {"e": float("inf"), "f": "text", "g": 3}, "ok": True}
        out = pe.scrub_failed(rec)
        self.assertEqual((out["a"], out["b"], out["c"], out["d"]["e"], out["d"]["f"], out["d"]["g"]), (1.5, None, [1.0, None, None], None, "text", 3))
        self.assertIs(out["ok"], False)
        self.assertEqual([(n["path"], n["value"]) for n in out["nonfinite_fields"]], [("b", "nan"), ("c[1]", "inf"), ("c[2]", "-inf"), ("d.e", "inf")])
        self.assertEqual(out["nonfinite_count"], 4)
        json.dumps(out, allow_nan=False)
        self.assertTrue(rec["b"] != rec["b"] and rec["ok"] is True)                 # the original is not mutated or imputed
        finite = pe.scrub_failed({"x": 1.0, "y": [2.0]})
        self.assertNotIn("nonfinite_count", finite)                                  # nothing nonfinite -> no extra evidence keys, values identical
        self.assertEqual((finite["x"], finite["y"]), (1.0, [2.0]))

    def test_nonfinite_ridge_diagnostic_is_an_explicit_serialisable_failure(self):
        B = torch.ones(4, 3, dtype=torch.float64)
        B[0, 0] = float("inf")
        pos = torch.tensor([True, True, False, False])
        v, rec = pe.ridge_fit(B, torch.ones(4, dtype=torch.float64), pe.class_weights(pos), 0.01)
        self.assertIsNone(v)
        self.assertFalse(rec["ok"])
        self.assertIn("failure", rec)
        json.dumps(rec, allow_nan=False)
        self.assertTrue({"z_fro_sq", "lambda"} <= {n["path"] for n in rec["nonfinite_fields"]})
        self.assertIsNone(rec["lambda"])

    def test_deterministic_nonfinite_adam_failure_records_completed_steps_and_serialises(self):
        g = torch.Generator().manual_seed(1)
        X = torch.randn(4, 3, dtype=torch.float64, generator=g)
        X[0, 0] = float("inf")                                                       # inf * (v = 0) -> NaN loss from the first step
        H = torch.randn(4, 2, dtype=torch.float64, generator=g)
        a = torch.randn(2, dtype=torch.float64, generator=g)
        u0 = a / torch.linalg.vector_norm(a)
        m = torch.zeros(4, dtype=torch.float64)
        pos = torch.tensor([True, True, False, False])
        args = (X, H, m, pe.make_targets(m, pos), pe.class_weights(pos), a, 1e-6, pe.f_smooth(H, a, 1e-6), u0, 0.01, 1.0)
        u, v, rec = pe.adam_fit(*args, steps=5)
        self.assertIsNone(u)
        self.assertIsNone(v)
        self.assertFalse(rec["ok"])
        self.assertIn("failure", rec)
        self.assertEqual((rec["steps"], rec["completed_steps"], len(rec["loss_before_each_step"])), (5, 5, 5))      # the fixed budget still ran and is recorded
        json.dumps(rec, allow_nan=False)
        paths = {n["path"] for n in rec["nonfinite_fields"]}
        self.assertTrue({"final_training_loss", "loss_before_each_step[0]"} <= paths)
        self.assertEqual(pe.adam_fit(*args, steps=5)[2]["nonfinite_fields"], rec["nonfinite_fields"])               # deterministic

    def test_successful_fits_carry_no_nonfinite_evidence_and_are_unchanged_in_kind(self):
        d = fit_data()
        u, v, rec = pe.adam_fit(d.X, d.H, d.m, d.t, pe.class_weights(d.pos), d.a, d.eps, d.f0, d.u0, 0.01, d.cap_C, steps=3)
        self.assertTrue(rec["ok"] and u is not None and v is not None)
        self.assertEqual((rec["steps"], rec["completed_steps"]), (3, 3))
        self.assertNotIn("nonfinite_count", rec)
        json.dumps(rec, allow_nan=False)
        v2, rec2 = pe.ridge_fit(pe.build_ridge_features(d), d.t - d.m, pe.class_weights(d.pos), 0.01)
        self.assertTrue(rec2["ok"] and v2 is not None)
        self.assertNotIn("nonfinite_count", rec2)

    def test_overflowing_trial_scales_keep_the_search_trace_strict_json(self):
        W = torch.tensor([[3.38e38]], dtype=torch.bfloat16)
        res = pe.find_scale(W, W.double(), torch.tensor([[1e37]], dtype=torch.float32), 1e38, 1.0)
        res.pop("Wn", None)
        json.dumps(res, allow_nan=False)
        first = res["trace"][0]
        self.assertFalse(first["feasible"])
        self.assertIsNone(first["actual_norm"])
        self.assertEqual(first["nonfinite"]["actual_norm"], "inf")
        self.assertTrue(all(e["actual_norm"] is None for e in res["trace"] if "nonfinite" in e))
        finite_entries = [e for e in res["trace"] if "nonfinite" not in e]
        self.assertTrue(all(isinstance(e["actual_norm"], float) for e in finite_entries))                             # finite trials keep their normal shape

    def test_invalid_cv_point_keeps_the_enclosing_record_and_the_other_points_in_order(self):
        d = fit_data()
        mapping, _ = pe.fold_assignment([(r["subset"], r["group_hash"]) for r in d.rows])
        fold_idx = torch.tensor([mapping[(r["subset"], r["group_hash"])] for r in d.rows], dtype=torch.long)
        real = pe.make_ridge_fitter(d, pe.build_ridge_features(d))

        def mocked(hyper, mask):
            if hyper == 0.01:
                return None, None, pe.scrub_failed({"rho": hyper, "lambda": float("nan"), "z_fro_sq": float("inf"), "ok": False, "failure": "mock nonfinite system"})
            return real(hyper, mask)

        cv = pe.run_cv(d, fold_idx, pe.RHOS, mocked, "agent")
        ref = pe.run_cv(d, fold_idx, pe.RHOS, real, "agent")
        json.dumps({"kind": "agent_cv", "points": cv}, allow_nan=False)             # the enclosing record can be written
        self.assertEqual([p["hyper"] for p in cv], list(pe.RHOS))
        self.assertFalse(cv[1]["valid"])
        self.assertIsNone(cv[1]["oof_balanced_mse"])
        self.assertTrue(all("failure" in f["fit"] for f in cv[1]["folds"]))
        for i in (0, 2):                                                             # the other frozen points are numerically identical to the unmocked run
            self.assertEqual((cv[i]["valid"], cv[i]["oof_balanced_mse"]), (ref[i]["valid"], ref[i]["oof_balanced_mse"]))
        sel = pe.select_hyper(cv, "agent")
        expected = pe.select_hyper([ref[0], ref[2]], "agent")
        self.assertEqual(None if sel is None else sel["hyper"], None if expected is None else expected["hyper"])
        self.assertTrue(sel is None or sel["hyper"] != 0.01)


@unittest.skipIf(torch is None, "torch unavailable: CPU fixtures skipped")
class EndToEndFitTests(unittest.TestCase):
    def test_tiny_fit_budget_freeze_and_materialize_contract(self):
        from safetensors.torch import load_file
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            sha = make_capture(run)
            code = pe.run_fit(run, sha, SMALL)
            self.assertIn(code, (0, 2))
            fit = run / "fit"
            freeze = json.loads((fit / "fit_freeze.json").read_text())
            self.assertEqual(sorted(freeze["proposal_manifests"]), sorted(f"{m}-{a}" for m in ("agent", "control") for a in ("a025", "a050", "a100")))
            for name, file_sha in freeze["files"].items():
                self.assertEqual(pe.file_sha(fit / name), file_sha)
            agent = json.loads((fit / "agent_cv.json").read_text())
            control = json.loads((fit / "control_cv.json").read_text())
            self.assertEqual([len(p["folds"]) for p in agent["points"]], [4, 4, 4])
            self.assertEqual([len(p["folds"]) for p in control["points"]], [4, 4, 4])
            self.assertEqual(sum(1 for p in agent["points"] for f in p["folds"] if "rho" in f["fit"]), 12)       # 12 CV solves ...
            steps = sum(f["fit"]["steps"] for p in control["points"] for f in p["folds"])
            if "final_fit" in agent:
                self.assertIn("lambda", agent["final_fit"])                                                       # ... + 1 final solve
            if "final_fit" in control:
                self.assertEqual(steps + control["final_fit"]["steps"], 2600)                                    # 13 fits x 200 Adam steps
            W = load_capture_w(run)
            for cid, msha in freeze["proposal_manifests"].items():
                man = json.loads((fit / "proposals" / f"{cid}.json").read_text())
                self.assertEqual(pe.file_sha(fit / "proposals" / f"{cid}.json"), msha)
                if man["status"] != "ok":
                    continue
                f = load_file(str(fit / man["factors_file"]))
                self.assertTrue(torch.equal(f["u32"], f["u64"].float()) and torch.equal(f["v32"], f["v64"].float()))
                Wn = pe.apply_scale(W, torch.outer(f["u32"], f["v32"]), man["scale"]["value"])
                self.assertEqual(pe.tensor_sha(Wn), man["expected_param_sha256"])                                # a later materialize recomputes exactly this
                chk = pe.independent_cap_check(W, Wn)
                self.assertTrue(chk["within_cap"])
                self.assertLessEqual(chk["actual_ratio"], 0.01 * (1 + 1e-12))       # float division slack only; the strict check is within_cap
            with self.assertRaises(FileExistsError):
                pe.run_fit(run, sha, SMALL)                                                                       # a fit is never overwritten


def load_capture_w(run):
    from safetensors.torch import load_file
    return load_file(str(Path(run) / "capture.safetensors"))["w"]


if __name__ == "__main__":
    unittest.main()
