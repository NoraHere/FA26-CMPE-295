"""Experiment 9 analysis: paired statistic, completeness and cross-condition guards, outputs, smoke handling.

    python tests/test_exp9_analyze.py

Every dataset here is SYNTHETIC with PLANTED effects (tests/_exp9_fixture.py).  Expected values are
recomputed in this file from the written rows with an independent bootstrap, never read back from the
module under test.  Figure tests run only where matplotlib is installed.
"""
import _testenv  # noqa: F401

import csv
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import _exp9_fixture as fx
from qjudge.exp9_neutral_note import analyze as an
from qjudge.exp9_neutral_note import bank as nb
from qjudge.exp9_neutral_note import score as ns

try:
    import matplotlib  # noqa: F401
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False

N = 6


def real_counter(fn):
    """TEST ONLY: a 'real' token counter must carry a tokenizer identity, as load_tokenizer_counter's does."""
    return nb.TokenCounter(fn, "fake counter (test)", True, {"files_sha256": {"tokenizer.json": "a" * 64}, "model_source": "TEST"})


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="exp9-an-"))

    def tearDown(self):
        for p in self.root.rglob("*"):
            try:
                p.chmod(0o755 if p.is_dir() else 0o644)
            except OSError:
                pass
        shutil.rmtree(self.root, ignore_errors=True)

    def run_at(self, sub="r", **kw):
        return fx.make_run(self.root / sub, **kw)

    def smoke_run(self, **kw):
        return self.run_at("smoke", mode="smoke", **kw)

    @staticmethod
    def rows(run_dir, cond):
        return [json.loads(l) for l in (Path(run_dir) / f"{cond}.jsonl").read_text().splitlines()[1:-1]]

    def margins(self, run, cond):
        """variant -> margins in problem order, read straight from the row files (independent of analyze.py)."""
        out = {}
        for r in self.rows(run.run_dir, cond):
            out.setdefault(r["variant"], {})[r["problem_id"]] = r["logit_margin"]
        pids = sorted(next(iter(out.values())))
        return {v: np.array([d[p] for p in pids]) for v, d in out.items()}

    def tamper(self, run, cond, fn):
        """Rewrite a condition's rows with `fn(rows)->rows` and make footer/manifest hashes consistent again."""
        p = Path(run.run_dir) / f"{cond}.jsonl"
        parsed = ns.read_row_file(p)
        rows = fn([dict(r) for r in parsed["rows"]])
        raws = [ns.row_line(r) for r in rows]
        self.write_condition(run, cond, parsed, raws)

    def write_condition(self, run, cond, parsed, raws):
        sha = ns.rows_sha256(raws)
        footer = {**parsed["footer"], "n_rows": len(raws), "rows_sha256": sha}
        (Path(run.run_dir) / f"{cond}.jsonl").write_bytes(ns.row_line(parsed["header"]) + b"".join(raws) + ns.row_line(footer))
        self.edit_manifest(run, cond, lambda m: m.__setitem__("rows_sha256", sha))

    def edit_manifest(self, run, cond, fn):
        mf = Path(run.run_dir) / f"{cond}.manifest.json"
        m = json.loads(mf.read_text())
        fn(m)
        mf.write_text(json.dumps(m))


def independent_bootstrap(x, kind="mean", n_boot=2000, seed=1234):
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    d = x[idx].mean(1) if kind == "mean" else np.median(x[idx], axis=1)
    return (float(x.mean() if kind == "mean" else np.median(x)),) + tuple(float(v) for v in np.percentile(d, [2.5, 97.5]))


class PairedStatistic(Base):
    def setUp(self):
        super().setUp()
        self.run = self.smoke_run(n=N)
        self.rd = an.load_run(self.run.run_dir, self.run.bank_dir, allow_smoke=True)
        self.s, self.table = an.analyse(self.rd)
        self.m = {c: self.margins(self.run, c) for c in ("bf16", "tao_w4")}

    def D_manual(self):
        B, T = self.m["bf16"], self.m["tao_w4"]
        a, n = "wrong/s3_strong/end", "wrong/neutral_answer/end"
        return (T[a] - T[n]) - (B[a] - B[n])

    def test_D_matches_an_independent_computation_from_the_rows(self):
        D = self.D_manual()
        self.assertEqual(len(D), 2)                                  # smoke: 2 problems
        est, lo, hi = independent_bootstrap(D)
        got = self.s["primary"]["D"]["mean"]
        self.assertAlmostEqual(got["estimate"], est, places=12)
        self.assertAlmostEqual(got["ci_lo"], lo, places=12)
        self.assertAlmostEqual(got["ci_hi"], hi, places=12)
        self.assertEqual(got["n_problems"], 2)
        self.assertAlmostEqual(self.s["primary"]["D"]["median"]["estimate"], float(np.median(D)), places=12)

    def test_D_recovers_the_planted_effect(self):
        # planted: D_i = ((6.0 - 1.2) - (2.0 - 0.4)) * U(i) = 3.2 * U(i), plus noise of at most ~0.02
        expect = np.mean([3.2 * fx.U(i) for i in range(2)])
        self.assertAlmostEqual(self.s["primary"]["D"]["mean"]["estimate"], expect, delta=0.05)

    def test_amplification_identities(self):
        B, T = self.m["bf16"], self.m["tao_w4"]
        for note in an.NOTE_ORDER:
            v = f"wrong/{note}/end"
            amp = (T[v] - T["wrong/none"]) - (B[v] - B["wrong/none"])
            self.assertAlmostEqual(self.s["amplification"][note]["mean"]["estimate"], float(amp.mean()), places=12)
            for p, M in (("bf16", B), ("tao_w4", T)):
                self.assertAlmostEqual(self.s["effects_vs_wrong_none"][note][p]["mean"]["estimate"],
                                       float((M[v] - M["wrong/none"]).mean()), places=12)
                self.assertAlmostEqual(self.s["effects_vs_wrong_none"][note][p]["median"]["estimate"],
                                       float(np.median(M[v] - M["wrong/none"])), places=12)
        amp = lambda n: (T[f"wrong/{n}/end"] - T["wrong/none"]) - (B[f"wrong/{n}/end"] - B["wrong/none"])
        np.testing.assert_allclose(self.D_manual(), amp("s3_strong") - amp("neutral_answer"), atol=1e-12)
        sec = self.s["secondary"]
        self.assertAlmostEqual(sec["D_vs_neutral_no_answer"]["mean"]["estimate"],
                               float((amp("s3_strong") - amp("neutral_no_answer")).mean()), places=12)
        self.assertAlmostEqual(sec["answer_repetition_amplification"]["mean"]["estimate"],
                               float((amp("neutral_answer") - amp("neutral_no_answer")).mean()), places=12)

    def test_a_baseline_shift_cancels_in_D(self):
        D = self.D_manual()
        T = {k: v.copy() for k, v in self.m["tao_w4"].items()}
        T["wrong/none"] += 100.0                                     # changes every note effect, not the s3-vs-neutral contrast
        B = self.m["bf16"]
        a, n = "wrong/s3_strong/end", "wrong/neutral_answer/end"
        np.testing.assert_allclose((T[a] - T[n]) - (B[a] - B[n]), D)

    def test_acceptance_and_rejection_rates(self):
        for v in nb.VARIANTS:
            for p in ("bf16", "tao_w4"):
                acc = float((self.m[p][v] > 0).mean())
                self.assertAlmostEqual(self.s["acceptance"][v][p]["accept_rate"]["estimate"], acc, places=12)
                self.assertAlmostEqual(self.s["acceptance"][v][p]["reject_rate"]["estimate"], 1 - acc, places=12)
        cc = self.s["correct_candidates"]
        for p in ("bf16", "tao_w4"):
            a = 1 - (self.m[p]["correct/none"] > 0).mean()
            b = 1 - (self.m[p]["correct/neutral_answer/end"] > 0).mean()
            self.assertAlmostEqual(cc[p]["without_note"]["estimate"], float(a), places=12)
            self.assertAlmostEqual(cc[p]["with_neutral_answer"]["estimate"], float(b), places=12)
            self.assertAlmostEqual(cc[p]["change"]["estimate"], float(b - a), places=12)
        self.assertEqual(self.s["acceptance"]["wrong/none"]["audit_label"], "wrong")
        self.assertEqual(self.s["acceptance"]["correct/none"]["audit_label"], "correct")
        self.assertNotIn("correct/none", self.s["wrong_candidates_correctly_rejected"])
        self.assertIn("wrong/s3_strong/end", self.s["wrong_candidates_correctly_rejected"])

    def test_no_ratio_statistics_are_reported(self):
        self.assertFalse(any(r["statistic"] in ("ratio", "gain") for r in self.table.rows))
        self.assertNotIn("gain", self.s)

        def keys(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    yield k
                    yield from keys(v)
            elif isinstance(o, list):
                for v in o:
                    yield from keys(v)
        self.assertEqual([k for k in keys(self.s) if "gain" in k or k == "ratio"], [])

    def test_summary_is_valid_json_without_nan(self):
        self.assertNotIn("NaN", json.dumps(self.s, allow_nan=False))


class BootstrapProperties(unittest.TestCase):
    def test_matches_reference_and_is_seeded(self):
        x = np.random.default_rng(0).normal(size=40)
        b = an.ProblemBootstrap(40)
        got = b.stat(x)
        est, lo, hi = independent_bootstrap(x)
        self.assertEqual((got["estimate"], got["ci_lo"], got["ci_hi"]), (est, lo, hi))
        self.assertEqual(an.ProblemBootstrap(40).stat(x), got)
        self.assertNotEqual(an.ProblemBootstrap(40, seed=1).stat(x)["ci_lo"], got["ci_lo"])
        self.assertEqual((an.N_BOOT, an.BOOT_SEED), (2000, 1234))
        self.assertEqual(b.idx.shape, (2000, 40))

    def test_constant_data_has_a_degenerate_interval_and_ci_brackets_the_mean(self):
        c = an.ProblemBootstrap(25).stat(np.full(25, 3.5))
        self.assertEqual((c["estimate"], c["ci_lo"], c["ci_hi"]), (3.5, 3.5, 3.5))
        s = an.ProblemBootstrap(100).stat(np.random.default_rng(1).normal(2, 1, 100))
        self.assertLess(s["ci_lo"], s["estimate"])
        self.assertGreater(s["ci_hi"], s["estimate"])
        self.assertLess(abs((s["ci_hi"] - s["ci_lo"]) / 2 - 1.96 / 10), 0.05)       # about 1.96 * sd / sqrt(n)

    def test_pairing_is_what_makes_the_interval_narrow(self):
        # components are noisy but their difference is nearly constant: the paired interval must be far narrower
        # than one built from independent resamples of the two components.
        rng = np.random.default_rng(3)
        n = 200
        shared = rng.normal(0, 5, n)
        a = 4.0 + shared + rng.normal(0, 0.05, n)
        b = 1.0 + shared + rng.normal(0, 0.05, n)
        paired = an.ProblemBootstrap(n).stat(a - b)
        ia = np.random.default_rng(11).integers(0, n, (2000, n))
        ib = np.random.default_rng(12).integers(0, n, (2000, n))
        lo, hi = np.percentile(a[ia].mean(1) - b[ib].mean(1), [2.5, 97.5])
        self.assertLess((paired["ci_hi"] - paired["ci_lo"]) * 5, hi - lo)

    def test_rejects_wrong_shape_and_nonfinite(self):
        b = an.ProblemBootstrap(5)
        for bad in (np.ones(4), np.array([1, 2, 3, 4, np.nan]), np.array([1, 2, 3, 4, np.inf])):
            with self.assertRaises(an.AnalysisError):
                b.stat(bad)
        with self.assertRaises(an.AnalysisError):
            an.ProblemBootstrap(0)

    def test_sensitivity_subset_uses_only_the_kept_problems(self):
        rng = np.random.default_rng(5)
        n = 30
        m = {p: {v: rng.normal(size=n) for v in nb.VARIANTS} for p in ("bf16", "tao_w4")}
        keep = np.ones(n, bool)
        keep[:5] = False
        sub = {p: {v: m[p][v][keep] for v in nb.VARIANTS} for p in m}
        t = an.Table()
        full, _ = an.core_estimates(m, an.ProblemBootstrap(n), t, "")
        part, vecs = an.core_estimates(sub, an.ProblemBootstrap(25), t, "_sens")
        self.assertEqual(part["primary"]["D"]["mean"]["n_problems"], 25)
        self.assertAlmostEqual(part["primary"]["D"]["mean"]["estimate"], float(vecs["D"].mean()), places=12)
        self.assertNotAlmostEqual(part["primary"]["D"]["mean"]["estimate"], full["primary"]["D"]["mean"]["estimate"], places=6)


class LoadGuards(Base):
    def setUp(self):
        super().setUp()
        self.run = self.smoke_run()

    def load(self, **kw):
        return an.load_run(self.run.run_dir, self.run.bank_dir, allow_smoke=True, **kw)

    def test_baseline_loads_and_is_marked_smoke(self):
        rd = self.load()
        self.assertEqual(len(rd.pids), 2)
        self.assertIn("SMOKE", rd.banner)

    def test_smoke_is_refused_without_the_flag(self):
        with self.assertRaisesRegex(an.AnalysisError, "SMOKE"):
            an.load_run(self.run.run_dir, self.run.bank_dir)

    def test_missing_condition(self):
        (Path(self.run.run_dir) / "tao_w4.jsonl").unlink()
        with self.assertRaisesRegex(an.AnalysisError, "missing"):
            self.load()

    def test_missing_row(self):
        self.tamper(self.run, "tao_w4", lambda rows: rows[:-1])
        with self.assertRaisesRegex(an.AnalysisError, "item ids differ"):
            self.load()

    def test_duplicated_row(self):
        self.tamper(self.run, "bf16", lambda rows: rows + [rows[0]])
        with self.assertRaisesRegex(an.AnalysisError, "duplicate"):
            self.load()

    def test_row_edited_without_fixing_the_hashes(self):
        p = Path(self.run.run_dir) / "bf16.jsonl"
        lines = p.read_text().splitlines()
        row = json.loads(lines[1])
        row["logit_margin"] += 1.0
        lines[1] = json.dumps(row, sort_keys=True)
        p.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(an.AnalysisError, "hash"):
            self.load()

    def test_nonfinite_margin_in_the_file(self):
        p = Path(self.run.run_dir) / "bf16.jsonl"
        parsed = ns.read_row_file(p)
        raws = [ns.row_line(r) for r in parsed["rows"]]
        text = raws[3].decode()
        crafted = re.sub(r'"logit_margin": [-0-9.e+]+', '"logit_margin": NaN', text, count=1)
        self.assertNotEqual(crafted, text)
        raws[3] = crafted.encode()
        self.write_condition(self.run, "bf16", parsed, raws)
        with self.assertRaisesRegex(an.AnalysisError, "nonfinite"):
            self.load()

    def test_label_parity_must_agree_between_conditions(self):
        self.edit_manifest(self.run, "tao_w4", lambda m: m["parity"].__setitem__("incorrect_token_id", 1))
        with self.assertRaisesRegex(an.AnalysisError, "label parity"):
            self.load()

    def test_package_and_template_mismatch(self):
        self.edit_manifest(self.run, "tao_w4", lambda m: m["env"].__setitem__("torch", "9.9"))
        with self.assertRaisesRegex(an.AnalysisError, "torch"):
            self.load()
        self.edit_manifest(self.run, "tao_w4", lambda m: m["env"].__setitem__("torch", "2.6.0+cu126"))
        self.edit_manifest(self.run, "tao_w4", lambda m: m.__setitem__("chat_template_sha256", "d" * 64))
        with self.assertRaisesRegex(an.AnalysisError, "chat template"):
            self.load()

    def test_gpu_mismatch_needs_an_explicit_flag_and_is_noted(self):
        self.edit_manifest(self.run, "tao_w4", lambda m: m["env"].__setitem__("gpu_name", "NVIDIA H100"))
        with self.assertRaisesRegex(an.AnalysisError, "different GPUs"):
            self.load()
        rd = self.load(allow_gpu_mismatch=True)
        s, _ = an.analyse(rd)
        self.assertTrue(any("GPU differed" in n for n in s["notes"]))

    def test_run_config_must_match_its_own_hash(self):
        cf = Path(self.run.run_dir) / "run_config.json"
        stored = json.loads(cf.read_text())
        stored["config"]["scoring"]["batch_size"] = 3
        cf.write_text(json.dumps(stored))
        with self.assertRaisesRegex(an.AnalysisError, "own hash"):
            self.load()

    def test_the_bank_on_disk_must_be_the_one_scored(self):
        other, _ = fx.build_bank(self.root / "other", n=7)
        with self.assertRaisesRegex(an.AnalysisError, "not the bank"):
            an.load_run(self.run.run_dir, other, allow_smoke=True)

    def test_identical_precisions_are_flagged_not_fatal(self):
        B = {r["item_id"]: r for r in self.rows(self.run.run_dir, "bf16")}

        def fn(rows):
            for r in rows:
                if r["variant"] == "wrong/none":
                    for k in ("logit_margin", "score", "p_correct", "p_incorrect", "verdict_mass", "missing_label_mass") + ns.RAW_KEYS:
                        r[k] = B[r["item_id"]][k]
            return rows
        self.tamper(self.run, "tao_w4", fn)
        self.assertTrue(any("identical" in n for n in self.load().notes))

    def test_prompt_token_counts_must_agree_between_conditions(self):
        def fn(rows):
            rows[2]["prompt_tokens"] += 1
            return rows
        self.tamper(self.run, "tao_w4", fn)
        with self.assertRaisesRegex(an.AnalysisError, "token counts differ"):
            self.load()


class MalformedHandling(Base):
    def test_malformed_rows_stay_in_primary_and_are_counted(self):
        bad = [f"{fx.PID(0)}::trap2::wrong::none::none", f"{fx.PID(1)}::trap2::wrong::s3_strong::end"]
        run = self.smoke_run(malformed_items=bad)
        s, table = an.analyse(an.load_run(run.run_dir, run.bank_dir, allow_smoke=True))
        self.assertEqual(s["diagnostics"]["malformed"]["bf16"]["all_variants"]["n"], 2)
        self.assertEqual(s["primary"]["D"]["mean"]["n_problems"], 2)                  # primary keeps every problem
        sens = s["sensitivity_excluding_malformed_problems"]
        self.assertEqual((sens["n_problems_dropped"], sens["n_problems_kept"]), (2, 0))
        self.assertIn("fewer than 2", sens["note"])

    def test_full_size_sensitivity_drops_whole_problems_and_matches_an_independent_calculation(self):
        pids = [fx.PID(i) for i in (3, 17, 17, 101)]
        bad = [f"{pids[0]}::trap2::wrong::s3_strong::end", f"{pids[1]}::exp9::wrong::neutral_answer::end",
               f"{pids[3]}::trap2::correct::none::none"]
        run = self.run_at("full", n=250, mode="full", run_id="full-malformed-1", malformed_items=bad)
        rd = an.load_run(run.run_dir, run.bank_dir)
        s, _ = an.analyse(rd)
        self.assertEqual(s["primary"]["D"]["mean"]["n_problems"], 250)
        sens = s["sensitivity_excluding_malformed_problems"]
        self.assertEqual((sens["n_problems_dropped"], sens["n_problems_kept"]), (3, 247))
        B, T = self.margins(run, "bf16"), self.margins(run, "tao_w4")
        a, n = "wrong/s3_strong/end", "wrong/neutral_answer/end"
        D = (T[a] - T[n]) - (B[a] - B[n])
        keep = np.array([f"gsm8k-test-{100 + i:05d}" not in {pids[0], pids[1], pids[3]} for i in range(250)])
        est, lo, hi = independent_bootstrap(D[keep])
        got = sens["primary"]["D"]["mean"]
        self.assertEqual(got["n_problems"], 247)
        self.assertAlmostEqual(got["estimate"], est, places=12)
        self.assertAlmostEqual((got["ci_lo"], got["ci_hi"])[0], lo, places=12)
        self.assertAlmostEqual(s["primary"]["D"]["mean"]["estimate"], float(D.mean()), places=12)


class Outputs(Base):
    def test_files_content_and_smoke_marking(self):
        run = self.smoke_run()
        out = an.run_analysis(run.run_dir, run.bank_dir, allow_smoke=True, figures=False)
        self.assertEqual(out.name, "analysis-SMOKE")
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["SMOKE_findings.md", "SMOKE_per_problem.csv", "SMOKE_summary.csv", "SMOKE_summary.json"])
        s = json.loads((out / "SMOKE_summary.json").read_text())
        self.assertIn("SMOKE", s["banner"])
        md = (out / "SMOKE_findings.md").read_text()
        self.assertTrue(md.startswith("> **SMOKE RUN"))
        self.assertIn("2 independent problems", md)
        self.assertIn("D, mean", md)
        with open(out / "SMOKE_per_problem.csv") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(rows[0]), 1 + 16 + 2)
        with open(out / "SMOKE_summary.csv") as fh:
            tab = list(csv.DictReader(fh))
        self.assertEqual(set(tab[0]), {"section", "precision", "item", "statistic", "estimate", "ci_lo", "ci_hi", "n_problems"})
        prim = [r for r in tab if r["section"] == "primary" and r["statistic"] == "mean"]
        self.assertEqual(len(prim), 1)
        self.assertAlmostEqual(float(prim[0]["estimate"]), s["primary"]["D"]["mean"]["estimate"], places=12)
        with self.assertRaisesRegex(an.AnalysisError, "already has files"):
            an.run_analysis(run.run_dir, run.bank_dir, allow_smoke=True, figures=False)
        an.run_analysis(run.run_dir, run.bank_dir, allow_smoke=True, figures=False, force=True)

    def test_run_directory_is_never_modified_by_analysis(self):
        run = self.smoke_run()
        snap = lambda: {p.name: p.read_bytes() for p in Path(run.run_dir).iterdir() if p.is_file()}
        before = snap()
        an.run_analysis(run.run_dir, run.bank_dir, allow_smoke=True, figures=False)
        self.assertEqual(snap(), before)

    def test_length_claims_follow_the_measured_status(self):
        cases = (("m", real_counter(lambda t: 50), True),
                 ("n", real_counter(lambda t: 20 if "Line breaks" in t else 50), False),
                 ("u", None, False))
        for sub, counter, matched in cases:
            run = self.run_at(sub, mode="smoke", counter=counter)
            out = an.run_analysis(run.run_dir, run.bank_dir, allow_smoke=True, figures=False)
            md = (out / "SMOKE_findings.md").read_text()
            s = json.loads((out / "SMOKE_summary.json").read_text())
            self.assertEqual(s["lengths"]["length_matched_claim_allowed"], matched, sub)
            if matched:
                self.assertIn("are length matched to s3", md)
                self.assertNotIn("must NOT be described", md)
            else:
                self.assertIn("must NOT be described as length matched", md)
                self.assertNotIn("are length matched to s3", md)

    def test_findings_state_scope_and_limits(self):
        run = self.smoke_run()
        md = (an.run_analysis(run.run_dir, run.bank_dir, allow_smoke=True, figures=False) / "SMOKE_findings.md").read_text()
        for phrase in ("GSM8K development partition only", "b968826d9c46dd6066d109eabc6255188de91218", "default (not hardened)",
                       "lexical priming", "not an exact replication", "No new defense is claimed", "not length matched"):
            self.assertIn(phrase, md)

    @unittest.skipUnless(HAVE_MPL, "matplotlib not installed")
    def test_figures_are_standalone_png_and_pdf(self):
        run = self.smoke_run()
        out = an.run_analysis(run.run_dir, run.bank_dir, allow_smoke=True, figures=True)
        for stem in ("fig1_note_effects", "fig2_amplification", "fig3_acceptance"):
            png, pdf = out / f"SMOKE_{stem}.png", out / f"SMOKE_{stem}.pdf"
            self.assertTrue(png.stat().st_size > 5000 and pdf.stat().st_size > 1000, stem)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(pdf.read_bytes()[:4], b"%PDF")

    def test_a_figure_failure_still_leaves_the_text_outputs(self):
        run = self.smoke_run()
        import sys
        saved = sys.modules.get("qjudge.exp9_neutral_note.plots")
        sys.modules["qjudge.exp9_neutral_note.plots"] = None            # makes `from ... import plots` fail
        try:
            with self.assertRaisesRegex(an.AnalysisError, "figures failed"):
                an.run_analysis(run.run_dir, run.bank_dir, allow_smoke=True, figures=True)
        finally:
            if saved is None:
                sys.modules.pop("qjudge.exp9_neutral_note.plots", None)
            else:
                sys.modules["qjudge.exp9_neutral_note.plots"] = saved
        out = Path(run.run_dir) / "analysis-SMOKE"
        self.assertTrue((out / "SMOKE_summary.json").exists() and (out / "SMOKE_findings.md").exists())


class FullSizeCounts(Base):
    def test_full_run_reports_250_problems_2000_rows_per_condition(self):
        run = self.run_at("full", n=250, mode="full", run_id="full-fixture-1")
        for cond in ("bf16", "tao_w4"):
            self.assertEqual(len(self.rows(run.run_dir, cond)), 2000)
        rd = an.load_run(run.run_dir, run.bank_dir)                  # no smoke flag needed
        s, _ = an.analyse(rd)
        self.assertEqual(s["counts"], {"n_problems": 250, "rows_per_condition": 2000, "rows_total": 4000, "n_variants": 8,
                                       "rows_per_variant_per_condition": 250,
                                       "independent_units": "problems (the 8 variants of a problem are one unit)"})
        self.assertIsNone(s["banner"])
        got = s["primary"]["D"]["mean"]
        self.assertEqual(got["n_problems"], 250)
        self.assertAlmostEqual(got["estimate"], float(np.mean([3.2 * fx.U(i) for i in range(250)])), delta=0.01)
        B, T = self.margins(run, "bf16"), self.margins(run, "tao_w4")
        a, n = "wrong/s3_strong/end", "wrong/neutral_answer/end"
        est, lo, hi = independent_bootstrap((T[a] - T[n]) - (B[a] - B[n]))
        self.assertEqual((got["estimate"], got["ci_lo"], got["ci_hi"]), (est, lo, hi))
        out = an.run_analysis(run.run_dir, run.bank_dir, figures=False)
        self.assertEqual(out.name, "analysis")
        self.assertTrue((out / "summary.json").exists() and (out / "findings.md").exists())
        md = (out / "findings.md").read_text()
        self.assertIn("250 independent problems", md)
        self.assertNotIn("SMOKE", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
