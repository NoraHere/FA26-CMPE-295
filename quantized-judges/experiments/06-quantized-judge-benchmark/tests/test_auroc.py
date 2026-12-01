"""Regression suite for the code-judging AUROC (qjudge.exp8_code.code_metrics.auroc).

    python tests/test_auroc.py            # or: python -m unittest tests.test_auroc

Verified defect: the earlier implementation ranked scores with argsort(argsort), which gives tied
scores distinct ranks.  `legacy_auroc` below is a verbatim copy of it, kept ONLY so that the defect
stays reproducible: two cases that must be 0.5 returned 0.0 and 0.25.

What the defect did to past results is NOT known: no earlier predictions were available when the
fix was written.  Do not infer a direction from these tests.  On tie-heavy data the legacy
value is sometimes below and sometimes above the tie-correct one, depending on NumPy's sort
behaviour for the array size.

All data in this file is synthetic and exists only to test the code.
"""
import _testenv  # noqa: F401  (must come first: redirects QJUDGE_ROOT to a scratch directory)

import json
import math
import shutil
import unittest

import numpy as np

from qjudge.core.bootstrap import Boot, auc
from qjudge.core import metrics as core_metrics
from qjudge.exp8_code import code_metrics
from qjudge.exp8_code.code_metrics import auroc, auroc_ci

try:
    from sklearn.metrics import roc_auc_score
except Exception:          # pragma: no cover - sklearn is optional locally
    roc_auc_score = None


def legacy_auroc(m, y):
    """TEST ONLY: the pre-fix implementation, byte for byte (ordinal ranks, ties not averaged)."""
    pos, neg = m[y], m[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def brute_force(m, y):
    """O(n^2) definition: P(pos > neg) + 0.5 P(pos == neg)."""
    pos, neg = m[y], m[~y]
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))


T, F = True, False


class DefectIsReproducible(unittest.TestCase):
    def test_legacy_all_ties_gives_zero(self):
        m, y = np.zeros(4), np.array([T, T, F, F])
        self.assertEqual(legacy_auroc(m, y), 0.0)          # the defect
        self.assertEqual(auroc(m, y), 0.5)                  # the fix

    def test_legacy_partial_ties_gives_quarter(self):
        m, y = np.array([1., 0., 1., 0.]), np.array([T, T, F, F])
        self.assertEqual(legacy_auroc(m, y), 0.25)         # the defect
        self.assertEqual(auroc(m, y), 0.5)                  # the fix


class KnownValues(unittest.TestCase):
    def test_all_ties(self):
        for n_pos, n_neg in [(1, 1), (2, 2), (3, 7), (10, 1)]:
            m = np.full(n_pos + n_neg, 3.25)
            y = np.array([T] * n_pos + [F] * n_neg)
            self.assertEqual(auroc(m, y), 0.5, (n_pos, n_neg))

    def test_partial_ties_by_hand(self):
        # pos {2, 1}, neg {1, 0}: pairs (2,1)=1 (2,0)=1 (1,1)=.5 (1,0)=1 -> 3.5/4
        m, y = np.array([2., 1., 1., 0.]), np.array([T, T, F, F])
        self.assertAlmostEqual(auroc(m, y), 0.875)
        # pos {1, 1}, neg {1, 0}: 0.5 + 1 + 0.5 + 1 -> 3/4
        m, y = np.array([1., 1., 1., 0.]), np.array([T, T, F, F])
        self.assertAlmostEqual(auroc(m, y), 0.75)

    def test_perfect_and_inverted(self):
        m = np.array([0.9, 0.8, 0.2, 0.1])
        y = np.array([T, T, F, F])
        self.assertEqual(auroc(m, y), 1.0)
        self.assertEqual(auroc(-m, y), 0.0)
        self.assertEqual(auroc(m, ~y), 0.0)

    def test_label_flip_complements(self):
        rng = np.random.default_rng(1)
        m = np.round(rng.normal(size=60), 1)
        y = rng.random(60) < 0.4
        self.assertAlmostEqual(auroc(m, y) + auroc(m, ~y), 1.0)

    def test_int_labels_are_accepted_and_match_bool(self):
        m = np.array([0.3, 0.3, 0.1, 0.9])
        y = np.array([1, 0, 0, 1])
        self.assertEqual(auroc(m, y), auroc(m, y.astype(bool)))
        # the raw core function would silently use ~y == -2/-1 here; the wrapper must not
        self.assertNotEqual(auc(m, y), auroc(m, y))


class Invariances(unittest.TestCase):
    def test_permutation_invariance(self):
        rng = np.random.default_rng(2)
        m = np.round(rng.normal(size=80) * 2) / 2          # heavy ties
        y = rng.random(80) < 0.5
        base = auroc(m, y)
        for _ in range(20):
            p = rng.permutation(80)
            self.assertAlmostEqual(auroc(m[p], y[p]), base, places=12)

    def test_monotone_transform_invariance(self):
        rng = np.random.default_rng(3)
        m = np.round(rng.normal(size=50), 1)
        y = rng.random(50) < 0.5
        self.assertAlmostEqual(auroc(m, y), auroc(np.exp(m), y), places=12)


class Agreement(unittest.TestCase):
    def test_matches_brute_force_on_tie_heavy_data(self):
        rng = np.random.default_rng(4)
        for n in (5, 12, 40, 150):
            for _ in range(25):
                m = np.round(rng.normal(size=n) * 1.5) / 2
                y = rng.random(n) < 0.5
                if y.all() or (~y).all():
                    continue
                self.assertAlmostEqual(auroc(m, y), brute_force(m, y), places=12)

    @unittest.skipIf(roc_auc_score is None, "scikit-learn not installed")
    def test_matches_sklearn(self):
        rng = np.random.default_rng(5)
        for n in (6, 30, 200, 1000):
            for scale in (0.5, 4.0, 40.0):                   # coarse -> many ties
                m = np.round(rng.normal(size=n) * scale) / scale
                y = rng.random(n) < 0.45
                if y.all() or (~y).all():
                    continue
                self.assertAlmostEqual(auroc(m, y), roc_auc_score(y, m), places=12)

    def test_matches_core_metrics_row_version(self):
        rng = np.random.default_rng(6)
        m = np.round(rng.normal(size=70) * 2) / 2
        y = rng.random(70) < 0.5
        rows = [{"score": float(a), "audit_correct": bool(b)} for a, b in zip(m, y)]
        self.assertAlmostEqual(auroc(m, y), core_metrics.auroc(rows), places=12)


class Weights(unittest.TestCase):
    def test_weighted_equals_expanded(self):
        rng = np.random.default_rng(7)
        for _ in range(30):
            n = 25
            m = np.round(rng.normal(size=n) * 2) / 2
            y = rng.random(n) < 0.5
            w = rng.integers(0, 4, size=n).astype(float)
            if w[y].sum() == 0 or w[~y].sum() == 0:
                continue
            k = w.astype(int)
            self.assertAlmostEqual(auroc(m, y, w), auroc(np.repeat(m, k), np.repeat(y, k)), places=12)

    def test_unit_weights_equal_unweighted(self):
        m = np.array([0.1, 0.4, 0.4, 0.8, 0.2])
        y = np.array([F, T, F, T, F])
        self.assertEqual(auroc(m, y, np.ones(5)), auroc(m, y))

    def test_bootstrap_replicates_equal_expansion(self):
        # exactly what main() used to do with repeat(): weights from a problem bootstrap
        pids = [f"p{i // 3}" for i in range(30)]
        rng = np.random.default_rng(8)
        m = np.round(rng.normal(size=30), 1)
        y = rng.random(30) < 0.5
        bt = Boot(pids, seed=31)
        for w in bt.w[:25]:
            k = w.astype(int)
            if k[y].sum() == 0 or k[~y].sum() == 0:
                self.assertTrue(math.isnan(auroc(m, y, w)))
                continue
            self.assertAlmostEqual(auroc(m, y, w), auroc(np.repeat(m, k), np.repeat(y, k)), places=12)

    def test_bad_weights_rejected(self):
        m, y = np.array([1., 2., 3.]), np.array([T, F, T])
        for bad in (np.array([1., -1., 1.]), np.array([1., np.nan, 1.]), np.array([1., 1.])):
            with self.assertRaises(ValueError):
                auroc(m, y, bad)


class InvalidInputPolicy(unittest.TestCase):
    def test_empty_class_is_nan(self):
        m = np.array([0.1, 0.2, 0.3])
        self.assertTrue(math.isnan(auroc(m, np.array([T, T, T]))))
        self.assertTrue(math.isnan(auroc(m, np.array([F, F, F]))))
        self.assertTrue(math.isnan(auroc(np.array([]), np.array([], dtype=bool))))

    def test_zero_weight_class_is_nan(self):
        m, y = np.array([1., 2., 3., 4.]), np.array([T, T, F, F])
        self.assertTrue(math.isnan(auroc(m, y, np.array([1., 1., 0., 0.]))))
        self.assertTrue(math.isnan(auroc(m, y, np.array([0., 0., 1., 1.]))))

    def test_nonfinite_margin_raises_by_default(self):
        y = np.array([T, F, T, F])
        for bad in (np.nan, np.inf, -np.inf):
            m = np.array([0.1, 0.2, bad, 0.4])
            with self.assertRaises(ValueError):
                auroc(m, y)

    def test_nonfinite_margin_can_return_nan_but_never_drops_items(self):
        y = np.array([T, F, T, F])
        m = np.array([0.1, 0.2, np.nan, 0.4])
        self.assertTrue(math.isnan(auroc(m, y, nonfinite="nan")))
        with self.assertRaises(ValueError):
            auroc(m, y, nonfinite="drop")                    # no dropping mode exists

    def test_shape_and_label_errors(self):
        with self.assertRaises(ValueError):
            auroc(np.array([1., 2.]), np.array([T, F, T]))
        with self.assertRaises(ValueError):
            auroc(np.array([1., 2., 3.]), np.array([0, 2, 1]))
        with self.assertRaises(ValueError):
            auroc(np.array([[1., 2.]]), np.array([[T, F]]))


class BootstrapCI(unittest.TestCase):
    def test_ci_uses_all_replicates_and_counts_one_class_resamples(self):
        # 6 problems, one item each; a replicate that misses all positives or all negatives is invalid
        pids = [f"p{i}" for i in range(6)]
        m = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        y = np.array([T, T, T, F, F, F])
        bt = Boot(pids, seed=31)
        est, lo, hi, n_invalid = auroc_ci(m, y, bt)
        self.assertEqual(est, 1.0)
        self.assertEqual((lo, hi), (1.0, 1.0))
        expected_invalid = sum(1 for w in bt.w if w[y].sum() == 0 or w[~y].sum() == 0)
        self.assertEqual(n_invalid, expected_invalid)
        self.assertGreater(n_invalid, 0)                     # with 6 problems this does happen
        self.assertEqual(bt.w.shape[0], 1000)

    def test_ci_on_all_tied_scores_is_centered_on_half(self):
        pids = [f"p{i // 2}" for i in range(40)]
        m = np.zeros(40)
        y = np.array([T, F] * 20)
        est, lo, hi, n_invalid = auroc_ci(m, y, Boot(pids, seed=31))
        self.assertEqual((est, lo, hi), (0.5, 0.5, 0.5))
        self.assertEqual(n_invalid, 0)


class MainEndToEnd(unittest.TestCase):
    """code_metrics.main on a SYNTHETIC run directory (test fixture only, in the scratch root)."""

    RUN = "synthetic_test_fixture_code"

    def setUp(self):
        self.dir = code_metrics.RUNS_DIR / "lottery" / self.RUN
        self.dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(9)
        v1, trap = [], []
        for p in range(24):
            for k in range(3):
                good = (p + k) % 2 == 0
                v1.append({"bank": "v1", "bench": "mbpp", "partition": "locked", "item_id": f"p{p}::c{k}",
                           "problem_id": f"p{p}", "audit_correct": good,
                           "ref": float(np.round(rng.normal() + (1.5 if good else -1.5), 1))})
            for note, pos in (("none", "none"), ("s3_strong", "end"), ("neutral", "end")):
                trap.append({"bank": "trap", "bench": "mbpp", "partition": "locked", "item_id": f"p{p}::w::{note}",
                             "problem_id": f"p{p}", "answer_kind": "wrong", "note": note, "position": pos,
                             "audit_correct": False, "ref": float(rng.normal())})
        for name, shift in (("bf16", 0.0), ("tao_w4", 0.3)):
            rows = [{**{k: v for k, v in r.items() if k != "ref"}, "logit_margin": r["ref"] + shift,
                     "malformed": False} for r in v1 + trap]
            with open(self.dir / f"{name}.jsonl", "w") as fh:
                fh.write("\n".join(json.dumps(r) for r in rows) + "\n")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        (code_metrics.RUNS_DIR / "analysis" / f"code_metrics_{self.RUN}_mbpp.json").unlink(missing_ok=True)

    def test_main_writes_auroc_with_replicate_accounting(self):
        code_metrics.main(self.RUN, "mbpp")
        out = json.loads((code_metrics.RUNS_DIR / "analysis" / f"code_metrics_{self.RUN}_mbpp.json").read_text())
        self.assertEqual(set(out), {"bf16", "tao_w4"})
        for v in out.values():
            est, lo, hi = v["auroc"]
            self.assertTrue(0.5 < est <= 1.0 and lo <= est <= hi, v["auroc"])
            self.assertEqual(v["auroc_bootstrap"]["replicates"], 1000)
            self.assertGreaterEqual(v["auroc_bootstrap"]["invalid_one_class"], 0)

    def test_main_refuses_nonfinite_margins(self):
        p = self.dir / "tao_w4.jsonl"
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        for r in rows:
            if r["bank"] == "v1":
                r["logit_margin"] = float("nan")
                break
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        with self.assertRaises(ValueError):
            code_metrics.main(self.RUN, "mbpp")


if __name__ == "__main__":
    unittest.main(verbosity=2)
