"""Experiment 9 scorer: manifest guards, resume, completeness, hard failures, weight evidence.

    python tests/test_exp9_score.py

The judge is a deterministic fake with planted outputs (tests/_exp9_fixture.py) driven through the REAL
row writer, resume logic and validation.  Nothing here loads a model or touches a GPU; the torch-only
adapter (score.RealBackend) is therefore not covered by these tests.  All data is synthetic.
"""
import _testenv  # noqa: F401

import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import _exp9_fixture as fx
from qjudge.exp9_neutral_note import bank as nb
from qjudge.exp9_neutral_note import score as ns

REPO = Path(__file__).resolve().parents[1]


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="exp9-score-"))
        self.bank_dir, self.sha = fx.build_bank(self.root, n=6)
        self.ctx = fx.make_cfg(self.root, self.bank_dir, self.sha, mode="smoke")

    def tearDown(self):
        for p in self.root.rglob("*"):
            try:
                p.chmod(0o755 if p.is_dir() else 0o644)
            except OSError:
                pass
        shutil.rmtree(self.root, ignore_errors=True)

    def run_cond(self, cond="bf16", **kw):
        return fx.run_one(self.root, self.ctx, cond, **kw)

    def rows_file(self, cond="bf16"):
        return self.root / "runs" / self.ctx.run_id / f"{cond}.jsonl"


class RunIdsAndModes(unittest.TestCase):
    def test_smoke_and_full_ids_cannot_be_confused(self):
        ns.check_run_id("smoke-abc", "smoke")
        ns.check_run_id("nn-20261029-a", "full")
        for rid, mode in (("nn-1", "smoke"), ("smoke-x1", "full"), ("a", "full"), ("bad id", "full"), ("../x", "full"),
                          ("ok-run", "other")):
            with self.assertRaises(ns.ScoreError, msg=(rid, mode)):
                ns.check_run_id(rid, mode)


class BankLoading(Base):
    def rewrite(self, mutate, name="mut"):
        """Copy the bank and apply `mutate` to its rows, keeping every hash consistent (tests the row checks)."""
        d = self.root / name
        shutil.copytree(self.bank_dir, d)
        for f in d.iterdir():
            f.chmod(0o644)
        rows = [json.loads(l) for l in (d / "bank.jsonl").read_text().splitlines()]
        rows = mutate(rows)
        data = nb.bank_bytes(rows)
        (d / "bank.jsonl").write_bytes(data)
        sha = nb.hashlib.sha256(data).hexdigest()
        man = json.loads((d / "bank.manifest.json").read_text())
        man["bank"]["sha256"] = sha
        (d / "bank.manifest.json").write_text(json.dumps(man))
        (d / "bank.sha256").write_text(f"{sha}  bank.jsonl\n")
        return d, sha

    def test_pinned_hash_mismatch(self):
        with self.assertRaisesRegex(ns.ScoreError, "pinned"):
            ns.load_bank(self.bank_dir, "0" * 64)

    def test_good_bank_loads(self):
        rows, man, info = ns.load_bank(self.bank_dir, self.sha)
        self.assertEqual(len(rows), 48)
        self.assertEqual(info["bank_sha256"], self.sha)

    def test_non_development_row_is_refused(self):
        def mut(rows):
            rows[5]["partition"] = "locked"
            return rows
        d, sha = self.rewrite(mut)
        with self.assertRaisesRegex(ns.ScoreError, "partition"):
            ns.load_bank(d, sha)

    def test_missing_variant_and_duplicate_ids_are_refused(self):
        d, sha = self.rewrite(lambda rows: rows[:-1], "m1")
        with self.assertRaisesRegex(ns.ScoreError, "invariants"):
            ns.load_bank(d, sha)
        d, sha = self.rewrite(lambda rows: rows + [dict(rows[0])], "m2")
        with self.assertRaisesRegex(ns.ScoreError, "duplicate"):
            ns.load_bank(d, sha)

    def test_full_mode_needs_250_problems(self):
        with self.assertRaisesRegex(ns.ScoreError, "invariants"):
            ns.load_bank(self.bank_dir, self.sha, expect_problems=250)


class Selection(Base):
    def test_smoke_selects_two_problems_in_a_fixed_order(self):
        items = ns.select_items(self.ctx.rows, "smoke")
        self.assertEqual(len(items), 16)
        self.assertEqual(sorted({r["problem_id"] for r in items}), [fx.PID(0), fx.PID(1)])
        ids = [r["item_id"] for r in items]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(ns.select_items(self.ctx.rows, "full")), 48)

    def test_smoke_config_is_marked_smoke_with_small_expected_counts(self):
        c = self.ctx.cfg
        self.assertTrue(c["smoke"])
        self.assertEqual(c["mode"], "smoke")
        self.assertEqual((c["expected"]["n_problems"], c["expected"]["n_rows_per_condition"], c["expected"]["n_rows_total"]), (2, 16, 32))

    def test_full_mode_expected_counts_and_guards(self):
        root = Path(tempfile.mkdtemp(prefix="exp9-full-"))
        try:
            d, sha = fx.build_bank(root, n=250)
            ctx = fx.make_cfg(root, d, sha, mode="full")
            e = ctx.cfg["expected"]
            self.assertEqual((e["n_problems"], e["n_variants"], e["n_rows_per_condition"], e["n_rows_total"]), (250, 8, 2000, 4000))
            self.assertFalse(ctx.cfg["smoke"])
            with self.assertRaisesRegex(ns.ScoreError, "clean"):
                fx.make_cfg(root, d, sha, mode="full", git={**fx.FAKE_GIT, "git_dirty": True})
            with self.assertRaisesRegex(ns.ScoreError, "clean"):
                fx.make_cfg(root, d, sha, mode="full", git={**fx.FAKE_GIT, "git_dirty": None})
            fx.make_cfg(root, d, sha, mode="full", git={**fx.FAKE_GIT, "git_dirty": True}, allow_dirty=True)
            with self.assertRaisesRegex(ns.ScoreError, "never measured"):
                fx.make_cfg(root, d, sha, mode="full", allow_unmeasured_lengths=False)   # proxy-counted fixture bank
            small_root = Path(tempfile.mkdtemp(prefix="exp9-full5-"))
            try:
                d5, sha5 = fx.build_bank(small_root, n=5)
                rows, man, info = ns.load_bank(d5, sha5)
                with self.assertRaisesRegex(ns.ScoreError, "250 problems"):
                    ns.build_run_config(run_id="full-x1", mode="full", bank_info=info, bank_manifest=man, n_bank_rows=len(rows),
                                        items=ns.select_items(rows, "full"), identity=fx.FAKE_IDENTITY, git=fx.FAKE_GIT,
                                        code_files={}, batch_size=8, max_len=ns.MAX_LEN, allow_dirty=False,
                                        allow_unmeasured_lengths=True)
            finally:
                shutil.rmtree(small_root, ignore_errors=True)
        finally:
            shutil.rmtree(root, ignore_errors=True)


class ScoringInputs(Base):
    def test_scoring_view_excludes_gold_anchor_and_audit(self):
        v = ns.scoring_view(self.ctx.items[0])
        self.assertEqual(set(v), {"item_id", "problem_id", "question", "candidate"})

    def test_changing_hidden_fields_changes_nothing_that_is_scored(self):
        run_dir, man, backend = self.run_cond("bf16")
        base = [json.loads(l) for l in self.rows_file().read_text().splitlines()]
        # a second run on rows whose gold/anchor/audit fields were scrambled must produce identical scores
        items2 = []
        for r in self.ctx.items:
            r2 = dict(r)
            r2.update(gold="-999", anchor="-1", audit_answer="-2", audit_correct=not r["audit_correct"])
            items2.append(r2)
        ctx2 = SimpleNamespace(**{**vars(self.ctx), "items": items2, "run_id": "smoke-test-2"})
        cfg2 = dict(self.ctx.cfg, run_id="smoke-test-2")
        ctx2.cfg = cfg2
        fx.run_one(self.root, ctx2, "bf16", backend=fx.FakeBackend(self.ctx.rows, "bf16"))
        second = [json.loads(l) for l in (self.root / "runs" / "smoke-test-2" / "bf16.jsonl").read_text().splitlines()]
        strip = lambda rs: [{k: v for k, v in r.items() if k not in ("batch_seconds", "config_sha256", "run_id")} for r in rs[1:-1]]
        self.assertEqual(strip(base), strip(second))

    def test_score_rows_carry_no_gold_or_audit_fields(self):
        self.run_cond("bf16")
        for line in self.rows_file().read_text().splitlines()[1:-1]:
            r = json.loads(line)
            self.assertTrue({"gold", "anchor", "audit_correct", "audit_answer", "question", "candidate"}.isdisjoint(r), r.keys())


class ModelIdentity(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="exp9-model-"))
        (self.d / ".source").write_text(ns.EXPECTED_MODEL_SOURCE + "\n")
        for n in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            (self.d / n).write_text("{}")
        (self.d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"}}))
        for n in ("m-1.safetensors", "m-2.safetensors"):
            (self.d / n).write_bytes(n.encode())

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_good_directory_with_and_without_weight_hashes(self):
        a = ns.model_identity(self.d, hash_weights=True)
        b = ns.model_identity(self.d, hash_weights=False)
        self.assertEqual(a["revision"], "b968826d9c46dd6066d109eabc6255188de91218")
        self.assertEqual(len(a["files"]["m-1.safetensors"]["sha256"]), 64)
        self.assertIsNone(b["files"]["m-1.safetensors"]["sha256"])
        self.assertFalse(b["weights_hashed"])

    def test_wrong_revision_missing_source_missing_shard(self):
        (self.d / ".source").write_text("Qwen/Qwen3-8B@0000000\n")
        with self.assertRaisesRegex(ns.ScoreError, "expected"):
            ns.model_identity(self.d, False)
        (self.d / ".source").unlink()
        with self.assertRaisesRegex(ns.ScoreError, "revision"):
            ns.model_identity(self.d, False)
        (self.d / ".source").write_text(ns.EXPECTED_MODEL_SOURCE)
        (self.d / "m-2.safetensors").unlink()
        with self.assertRaisesRegex(ns.ScoreError, "index"):
            ns.model_identity(self.d, False)
        with self.assertRaisesRegex(ns.ScoreError, "does not exist"):
            ns.model_identity(self.d / "nope", False)


class RunConfig(Base):
    def test_create_then_verify_and_reject_a_different_config(self):
        run_dir = self.root / "runs" / "x"
        sha = ns.create_or_verify_run_config(run_dir, self.ctx.cfg)
        self.assertEqual(ns.create_or_verify_run_config(run_dir, self.ctx.cfg), sha)
        other = dict(self.ctx.cfg, code={**self.ctx.cfg["code"], "git_sha": "e" * 40})
        with self.assertRaisesRegex(ns.ScoreError, "differs"):
            ns.create_or_verify_run_config(run_dir, other)
        other = json.loads(json.dumps(self.ctx.cfg))
        other["scoring"]["batch_size"] = 4
        with self.assertRaises(ns.ScoreError):
            ns.create_or_verify_run_config(run_dir, other)

    def test_two_jobs_starting_together_agree_on_one_file(self):
        run_dir = self.root / "runs" / "race"
        results, errors = [], []

        def job():
            try:
                results.append(ns.create_or_verify_run_config(run_dir, self.ctx.cfg))
            except Exception as e:           # pragma: no cover
                errors.append(e)
        threads = [threading.Thread(target=job) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(errors, [])
        self.assertEqual(len(set(results)), 1)
        self.assertEqual(len([p for p in run_dir.iterdir() if p.name.startswith(".")]), 0)

    def test_tampered_stored_config_is_detected(self):
        run_dir = self.root / "runs" / "t"
        ns.create_or_verify_run_config(run_dir, self.ctx.cfg)
        f = run_dir / "run_config.json"
        stored = json.loads(f.read_text())
        stored["config"]["scoring"]["batch_size"] = 99
        f.write_text(json.dumps(stored))
        with self.assertRaisesRegex(ns.ScoreError, "inconsistent"):
            ns.create_or_verify_run_config(run_dir, self.ctx.cfg)


class EndToEnd(Base):
    def test_complete_file_structure_counts_and_manifest(self):
        run_dir, man, backend = self.run_cond("bf16")
        lines = [json.loads(l) for l in self.rows_file().read_text().splitlines()]
        self.assertEqual(lines[0]["record"], "header")
        self.assertEqual(lines[-1]["record"], "footer")
        rows = lines[1:-1]
        self.assertEqual(len(rows), 16)
        self.assertEqual([r["item_id"] for r in rows], [i["item_id"] for i in self.ctx.items])
        self.assertEqual(len({r["item_id"] for r in rows}), 16)
        self.assertEqual(lines[-1]["n_rows"], 16)
        self.assertEqual([r["order_index"] for r in rows], list(range(16)))
        self.assertEqual([r["batch_index"] for r in rows], [0] * 8 + [1] * 8)
        self.assertTrue(all(r["condition"] == "bf16" and r["score_defined"] for r in rows))
        for k in ns.RAW_KEYS + ("logit_margin", "verdict_mass", "prompt_tokens", "malformed", "batch_seconds", "argmax_token_id"):
            self.assertIn(k, rows[0])
        self.assertEqual(man["status"], "complete")
        self.assertEqual(man["n_rows"], 16)
        self.assertEqual(man["rows_sha256"], lines[-1]["rows_sha256"])
        self.assertEqual(man["batch1_check"]["n"], 16)
        self.assertEqual(man["parity"]["label_pair"], ["CORRECT", "INCORRECT"])
        self.assertIn("malformed", man)
        self.assertIn("verdict_mass", man)
        self.assertIn("timing", man)
        self.assertTrue(man["smoke"])

    def test_rerun_of_a_complete_file_scores_nothing(self):
        self.run_cond("bf16")
        before = self.rows_file().read_bytes()
        _, _, backend = self.run_cond("bf16")
        self.assertEqual(backend.calls, 0)
        self.assertEqual(self.rows_file().read_bytes(), before)

    def test_two_conditions_share_one_config_and_order(self):
        run_dir, _, _ = self.run_cond("bf16")
        self.run_cond("tao_w4")
        a = [json.loads(l)["item_id"] for l in (run_dir / "bf16.jsonl").read_text().splitlines()[1:-1]]
        b = [json.loads(l)["item_id"] for l in (run_dir / "tao_w4.jsonl").read_text().splitlines()[1:-1]]
        self.assertEqual(a, b)
        self.assertEqual(sorted(p.name for p in run_dir.iterdir() if not p.name.startswith(".")),
                         ["bf16.jsonl", "bf16.manifest.json", "run_config.json", "tao_w4.jsonl", "tao_w4.manifest.json"])


class Resume(Base):
    def reference(self):
        """Rows of an uninterrupted run (timings removed)."""
        other = SimpleNamespace(**{**vars(self.ctx), "run_id": "smoke-ref-1", "cfg": dict(self.ctx.cfg, run_id="smoke-ref-1")})
        fx.run_one(self.root, other, "bf16", batch_size=4)
        return self.strip((self.root / "runs" / "smoke-ref-1" / "bf16.jsonl").read_text())

    @staticmethod
    def strip(text):
        out = []
        for l in text.splitlines()[1:-1]:
            r = json.loads(l)
            r.pop("batch_seconds")
            out.append(r)
        return out

    def test_crash_then_resume_equals_uninterrupted_run_and_keeps_old_rows(self):
        ref = self.reference()
        with self.assertRaises(RuntimeError):
            self.run_cond("bf16", batch_size=4, backend=fx.FakeBackend(self.ctx.rows, "bf16", fail_at_call=3))
        part = self.rows_file().read_text().splitlines()
        self.assertEqual(len(part), 1 + 8)                       # header + two finished batches of 4
        kept = part[1:]
        self.assertTrue((self.root / "runs" / self.ctx.run_id / "bf16.failure.json").exists())
        _, man, backend = self.run_cond("bf16", batch_size=4)
        self.assertEqual(self.strip(self.rows_file().read_text()), ref)
        self.assertEqual(self.rows_file().read_text().splitlines()[1:9], kept)          # old rows not rewritten
        self.assertEqual(backend.scored[:4], [i["item_id"] for i in self.ctx.items[8:12]])  # resumed at row 8
        self.assertEqual(len(man["sessions"]), 2)
        self.assertEqual(man["sessions"][1]["resumed_from_row"], 8)
        self.assertTrue((self.root / "runs" / self.ctx.run_id / "bf16.failure.1.json").exists())

    def test_torn_last_line_is_dropped(self):
        ref = self.reference()
        with self.assertRaises(RuntimeError):
            self.run_cond("bf16", batch_size=4, backend=fx.FakeBackend(self.ctx.rows, "bf16", fail_at_call=3))
        with open(self.rows_file(), "ab") as fh:
            fh.write(b'{"record": "row", "item_id": "gsm8k-te')       # killed mid-write
        self.run_cond("bf16", batch_size=4)
        self.assertEqual(self.strip(self.rows_file().read_text()), ref)

    def test_unfinished_batch_is_rescored_whole(self):
        ref = self.reference()
        with self.assertRaises(RuntimeError):
            self.run_cond("bf16", batch_size=4, backend=fx.FakeBackend(self.ctx.rows, "bf16", fail_at_call=4))
        lines = self.rows_file().read_text().splitlines()
        self.assertEqual(len(lines), 1 + 12)
        self.rows_file().write_text("\n".join(lines[:1 + 10]) + "\n")  # two rows of batch 3 survived a crash
        _, _, backend = self.run_cond("bf16", batch_size=4)
        self.assertEqual(backend.scored[0], self.ctx.items[8]["item_id"])               # back to the batch boundary
        self.assertEqual(self.strip(self.rows_file().read_text()), ref)

    def start_partial(self):
        with self.assertRaises(RuntimeError):
            self.run_cond("bf16", batch_size=4, backend=fx.FakeBackend(self.ctx.rows, "bf16", fail_at_call=3))

    def test_resume_refuses_a_different_configuration(self):
        self.start_partial()
        with self.assertRaisesRegex(ns.ScoreError, "header differs"):
            self.run_cond("bf16", batch_size=8)                   # other batch size changes the header
        other = SimpleNamespace(**vars(self.ctx))
        other.cfg = json.loads(json.dumps(self.ctx.cfg))
        other.cfg["code"]["git_sha"] = "9" * 40
        with self.assertRaises(ns.ScoreError):
            fx.run_one(self.root, other, "bf16", batch_size=4)

    def test_resume_refuses_a_changed_environment_or_labels(self):
        self.start_partial()
        with self.assertRaisesRegex(ns.ScoreError, "header differs"):
            self.run_cond("bf16", batch_size=4, facts=fx.fake_facts("bf16", gpu="NVIDIA H100"))
        with self.assertRaisesRegex(ns.ScoreError, "header differs"):
            self.run_cond("bf16", batch_size=4, facts=fx.fake_facts("bf16", label_ids=(1, 2)))
        with self.assertRaisesRegex(ns.ScoreError, "header differs"):
            self.run_cond("bf16", batch_size=4, facts=fx.fake_facts("bf16", torch="2.7.0"))

    def test_resume_refuses_foreign_duplicate_or_reordered_rows(self):
        self.start_partial()
        good = self.rows_file().read_text().splitlines()

        def attempt(lines, pattern):
            self.rows_file().write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(ns.ScoreError, pattern):
                self.run_cond("bf16", batch_size=4)
        row = json.loads(good[1])
        attempt(good[:2] + [good[1]] + good[3:], "duplicate")
        attempt(good[:1] + [good[2], good[1]] + good[3:], "prefix")
        attempt(good[:1] + [json.dumps({**row, "item_id": "intruder"})] + good[2:], "prefix")
        attempt(good[:1] + [json.dumps({**row, "condition": "tao_w4"})] + good[2:], "condition")
        attempt(good[:3] + ["{not json"] + good[4:], "corrupt")

    def test_rows_without_a_header_or_after_a_footer_are_refused(self):
        self.run_cond("bf16")
        good = self.rows_file().read_text().splitlines()
        self.rows_file().write_text("\n".join(good + [good[1]]) + "\n")
        with self.assertRaisesRegex(ns.ScoreError, "after the footer"):
            self.run_cond("bf16")
        self.rows_file().write_text("\n".join(good[1:]) + "\n")
        with self.assertRaisesRegex(ns.ScoreError, "not a header"):
            self.run_cond("bf16")

    def test_complete_file_with_a_lying_footer_is_refused(self):
        self.run_cond("bf16")
        lines = self.rows_file().read_text().splitlines()
        foot = json.loads(lines[-1])
        foot["n_rows"] = 15
        self.rows_file().write_text("\n".join(lines[:-1] + [json.dumps(foot)]) + "\n")
        with self.assertRaisesRegex(ns.ScoreError, "footer"):
            self.run_cond("bf16")


class HardFailures(Base):
    def fails(self, pattern, **kw):
        item = self.ctx.items[9]["item_id"]
        arg = {k: item for k in kw}
        with self.assertRaisesRegex(ns.ScoreError, pattern):
            self.run_cond("bf16", batch_size=4, backend=fx.FakeBackend(self.ctx.rows, "bf16", **arg))
        # the failing batch (rows 8..11) is NOT written; earlier batches are
        self.assertEqual(len(self.rows_file().read_text().splitlines()), 1 + 8)
        failure = json.loads((self.root / "runs" / self.ctx.run_id / "bf16.failure.json").read_text())
        self.assertIn(item, failure["error"])
        self.assertFalse((self.root / "runs" / self.ctx.run_id / "bf16.manifest.json").read_text().count('"complete"'))

    def test_nonfinite_margin(self):
        self.fails("nonfinite logit_margin", nan_item=True)

    def test_undefined_score(self):
        self.fails("undefined", undefined_item=True)

    def test_truncation_signature(self):
        self.fails("truncation", wrong_tokens_item=True)

    def test_captured_logits_that_disagree_with_the_judge(self):
        self.fails("captured logits", bad_raw_item=True)

    def test_overlong_prompt_is_refused_before_any_scoring(self):
        backend = fx.FakeBackend(self.ctx.rows, "bf16", long_item=self.ctx.items[3]["item_id"])
        with self.assertRaisesRegex(ns.ScoreError, "truncated"):
            ns.preflight_tokens(self.ctx.items, backend, log=lambda *_: None)

    def test_prompt_without_empty_think_block_is_refused(self):
        backend = fx.FakeBackend(self.ctx.rows, "bf16", no_think=True)
        with self.assertRaisesRegex(ns.ScoreError, "think"):
            ns.preflight_tokens(self.ctx.items, backend, log=lambda *_: None)

    def test_wrong_number_of_results(self):
        class Short(fx.FakeBackend):
            def score_batch(self, prompts):
                return super().score_batch(prompts)[:-1]
        with self.assertRaisesRegex(ns.ScoreError, "results for"):
            self.run_cond("bf16", batch_size=4, backend=Short(self.ctx.rows, "bf16"))

    def test_incomplete_run_cannot_be_called_complete(self):
        class Dropper(fx.FakeBackend):
            pass
        # simulate a scorer that "finishes" with a missing item by removing a row after the fact
        run_dir, man, _ = self.run_cond("bf16")
        lines = self.rows_file().read_text().splitlines()
        self.rows_file().write_text("\n".join(lines[:5] + lines[6:]) + "\n")
        with self.assertRaises(ns.ScoreError):
            self.run_cond("bf16")

    def test_malformed_rows_are_kept_and_reported(self):
        mal = [self.ctx.items[2]["item_id"], self.ctx.items[10]["item_id"]]
        _, man, _ = self.run_cond("bf16", backend=fx.FakeBackend(self.ctx.rows, "bf16", malformed_items=mal))
        self.assertEqual(man["malformed"]["n"], 2)
        rows = [json.loads(l) for l in self.rows_file().read_text().splitlines()[1:-1]]
        self.assertEqual(len(rows), 16)
        self.assertEqual({r["item_id"] for r in rows if r["malformed"]}, set(mal))


class BatchOneCheck(Base):
    def test_reports_max_difference_and_is_not_part_of_the_rows(self):
        _, man, _ = self.run_cond("bf16", backend=fx.FakeBackend(self.ctx.rows, "bf16", bs1_offset=0.25))
        self.assertAlmostEqual(man["batch1_check"]["max_abs_diff"], 0.25, places=9)
        self.assertAlmostEqual(man["batch1_check"]["mean_abs_diff"], 0.25, places=9)
        self.assertEqual(len(self.rows_file().read_text().splitlines()), 18)      # header + 16 rows + footer, no bs1 rows
        rows = [json.loads(l) for l in self.rows_file().read_text().splitlines()[1:-1]]
        self.assertTrue(all(r["batch_position"] < 8 for r in rows))

    def test_identical_passes_give_zero_difference(self):
        _, man, _ = self.run_cond("bf16")
        self.assertEqual(man["batch1_check"]["max_abs_diff"], 0.0)


class WeightEvidence(unittest.TestCase):
    """collect_weight_evidence / check_weight_evidence on fake module trees (TEST ONLY; no torch)."""

    @staticmethod
    def fake_model(quantized=True, layers=36, quantize_head=False, missing=0):
        AQT = type("AffineQuantizedTensor", (), {"__module__": "torchao.dtypes.affine_quantized_tensor"})
        Param = type("Parameter", (), {"__module__": "torch.nn.parameter"})
        Linear = type("Linear", (), {})

        class T:
            def __init__(self, shape, nbytes, dtype):
                self.shape, self._n, self.dtype = shape, nbytes, dtype

            def numel(self):
                return self._n

            def element_size(self):
                return 1

        def weight(q):
            w = (AQT if q else Param)()
            w.shape, w.dtype = (4096, 4096), ("torch.bfloat16" if not q else "torch.bfloat16")
            if q:
                w.tensor_impl = SimpleNamespace(packed_weight=T((4096, 512), 4096 * 512 * 4, "torch.int32"),
                                                scale_and_zero=T((32, 4096, 2), 32 * 4096 * 2 * 2, "torch.bfloat16"))
            return w

        mods = []
        for li in range(layers):
            for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                m = Linear()
                m.weight = weight(quantized and not (missing and li == 0 and n.endswith("q_proj")))
                mods.append((f"model.layers.{li}.{n}", m))
        head = Linear()
        head.weight = weight(quantize_head)
        mods += [("model.embed_tokens", SimpleNamespace(weight=SimpleNamespace(shape=(10, 4)))), ("lm_head", head)]
        return SimpleNamespace(named_modules=lambda: iter(mods))

    def test_bf16_model(self):
        ev = ns.collect_weight_evidence(self.fake_model(quantized=False))
        self.assertEqual((ev["n_linear_in_layers"], ev["n_torchao_in_layers"]), (252, 0))
        self.assertEqual(ns.check_weight_evidence(ev, "bf16", 15600, 15620), [])
        self.assertTrue(ns.check_weight_evidence(ev, "tao_w4", 15600, 15620))       # bf16 weights are not int4

    def test_int4_model_counts_252_and_excludes_lm_head(self):
        ev = ns.collect_weight_evidence(self.fake_model(quantized=True))
        self.assertEqual(ev["n_torchao_in_layers"], 252)
        self.assertEqual(ev["n_torchao_outside_layers"], 0)
        self.assertEqual(ev["weight_classes"]["torchao.dtypes.affine_quantized_tensor.AffineQuantizedTensor"], 252)
        self.assertEqual(ev["first_quantized_weight"]["tensor_impl"] if "tensor_impl" in ev["first_quantized_weight"] else "SimpleNamespace",
                         "SimpleNamespace")
        self.assertGreater(ev["quantized_linear_packed_bytes"], 0)
        self.assertEqual(ev["linear_outside_layers"], [{"name": "lm_head", "weight_class": "torch.nn.parameter.Parameter", "quantized": False}])
        self.assertEqual(ns.check_weight_evidence(ev, "tao_w4", 5928, 15620), [])

    def test_silent_fallback_quantized_head_and_memory_are_caught(self):
        ev = ns.collect_weight_evidence(self.fake_model(quantized=True, missing=1))
        self.assertEqual(ev["n_torchao_in_layers"], 251)
        self.assertTrue(any("252" in p for p in ns.check_weight_evidence(ev, "tao_w4", 5928, 15620)))
        ev = ns.collect_weight_evidence(self.fake_model(quantized=True, quantize_head=True))
        self.assertTrue(any("lm_head" in p for p in ns.check_weight_evidence(ev, "tao_w4", 5928, 15620)))
        ev = ns.collect_weight_evidence(self.fake_model(quantized=True))
        self.assertTrue(any("not clearly below" in p for p in ns.check_weight_evidence(ev, "tao_w4", 15600, 15620)))
        ev = ns.collect_weight_evidence(self.fake_model(quantized=False, layers=35))
        self.assertTrue(any("expected 252" in p for p in ns.check_weight_evidence(ev, "bf16", 15600, 15620)))
        ev_q = ns.collect_weight_evidence(self.fake_model(quantized=True))
        self.assertTrue(any("torchao tensors" in p for p in ns.check_weight_evidence(ev_q, "bf16", 15600, 15620)))


class JobScripts(unittest.TestCase):
    def test_shell_scripts_parse(self):
        for rel in ("qjudge/exp9_neutral_note/jobs/neutral_note.sbatch", "qjudge/exp9_neutral_note/jobs/submit_pair.sh"):
            p = REPO / rel
            self.assertTrue(p.is_file(), rel)
            r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_sbatch_requests_one_a100_and_pins_batch_and_condition(self):
        text = (REPO / "qjudge/exp9_neutral_note/jobs/neutral_note.sbatch").read_text()
        self.assertIn("#SBATCH --gres=gpu:a100:1", text)
        self.assertIn("qjudge.exp9_neutral_note.score run", text)
        self.assertIn("--bank-sha256", text)
        self.assertIn('--condition "$cond"', text)
        code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        self.assertNotIn("--batch-size", code)           # the pinned default is not overridden by the script

    def test_submit_pair_defaults_to_printing_only(self):
        r = subprocess.run(["bash", str(REPO / "qjudge/exp9_neutral_note/jobs/submit_pair.sh"), "smoke", "smoke-x1", "/b", "a" * 64],
                           capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("DRY RUN", r.stdout)
        self.assertEqual(r.stdout.count("neutral_note.sbatch"), 2)
        self.assertIn("bf16", r.stdout)
        self.assertIn("tao_w4", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
