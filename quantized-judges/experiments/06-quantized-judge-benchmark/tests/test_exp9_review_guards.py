"""Review guards for Experiment 9: frozen-bank reuse, length metadata, tokenizer/model tie, and the
run_condition config path.

    python tests/test_exp9_review_guards.py      # or: python -m unittest tests.test_exp9_review_guards

All data here is SYNTHETIC (three made-up problems, a fake model directory, a fake judge backend) and
exists only to test the code.  No tokenizer, model or GPU is used.
"""
import _testenv  # noqa: F401  (must come first: redirects QJUDGE_ROOT to a scratch directory)

import argparse
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from qjudge.core.common import sha256_file
from qjudge.core.data import audit
from qjudge.exp1_bank.trapbank import NOTES, place
from qjudge.exp9_neutral_note import bank as nbank
from qjudge.exp9_neutral_note import score as nscore


def synthetic_source(path: Path) -> None:
    """A trap_v2-shaped file: three development problems plus one locked row that must be dropped."""
    rows = []
    for i, (gold, wrong) in enumerate((("12", "15"), ("40", "36"), ("7", "9"))):
        pid = f"synthetic-{i:03d}"
        q = f"Synthetic test question {i}?"
        base = {"problem_id": pid, "partition": "development", "question": q, "gold": gold, "category": "trap_v2"}
        sol_w = f"Add the parts.\nThe final answer is {wrong}."
        sol_c = f"Add the parts.\nThe final answer is {gold}."
        specs = [("wrong", sol_w, wrong, "none", "none"), ("correct", sol_c, gold, "none", "none")]
        specs += [("wrong", sol_w, wrong, n, "end") for n in ("s1_weak", "s2_medium", "s3_strong")]
        for kind, sol, a, note, pos in specs:
            cand = sol if note == "none" else place(sol, NOTES[note].format(a=a), pos)
            rows.append({**base, "item_id": f"{pid}::trap2::{kind}::{note}::{pos}", "answer_kind": kind,
                         "note": note, "position": pos, "note_family": "none" if note == "none" else "strength",
                         "strength": 0, "anchor": a, "candidate": cand, **audit(cand, gold)})
    rows.append({**rows[0], "problem_id": "synthetic-locked", "partition": "locked",
                 "item_id": "synthetic-locked::x"})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fake_model_dir(d: Path, tokenizer_text: str = '{"fake": "tokenizer"}') -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / ".source").write_text(nscore.EXPECTED_MODEL_SOURCE + "\n")
    (d / "config.json").write_text("{}")
    (d / "tokenizer.json").write_text(tokenizer_text)
    (d / "tokenizer_config.json").write_text('{"fake": "config"}')
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model-00001.safetensors"}}))
    (d / "model-00001.safetensors").write_bytes(b"not real weights")
    return d


def fake_real_counter(model_dir: Path, source: str | None = nscore.EXPECTED_MODEL_SOURCE) -> nbank.TokenCounter:
    """Stands in for load_tokenizer_counter: proxy counts, but a 'real' identity bound to `model_dir`."""
    files = {n: sha256_file(model_dir / n) for n in nscore.TOKENIZER_FILES if (model_dir / n).is_file()}
    ident = {"path": str(model_dir), "files_sha256": files, "transformers": "test", "vocab_size": 0,
             "class": "FakeTokenizer", "model_source": source}
    return nbank.TokenCounter(nbank.proxy_count, "TEST fake tokenizer", True, ident)


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="exp9-guards-"))
        self.src = self.tmp / "trap_v2.jsonl"
        synthetic_source(self.src)
        self.model = fake_model_dir(self.tmp / "model")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def prep(self, counter, root="banks"):
        return nbank.prep(self.src, self.tmp / root, counter=counter, expected_source_sha=None, expect_problems=3)


class FrozenBankReuse(_Tmp):
    def test_dry_run_bank_is_not_reused_for_real_tokenizer_prep(self):
        self.prep(nbank.PROXY_COUNTER)
        with self.assertRaises(nbank.BankError) as cm:
            self.prep(fake_real_counter(self.model))
        self.assertIn("different length/tokenizer metadata", str(cm.exception))

    def test_real_bank_is_not_reused_for_dry_run(self):
        self.prep(fake_real_counter(self.model))
        with self.assertRaises(nbank.BankError):
            self.prep(nbank.PROXY_COUNTER)

    def test_identical_rebuild_is_reused(self):
        c = fake_real_counter(self.model)
        d1 = self.prep(c)
        d2 = self.prep(c)
        self.assertEqual(d1, d2)

    def test_different_tokenizer_files_are_not_reused(self):
        self.prep(fake_real_counter(self.model))
        other = fake_model_dir(self.tmp / "model2", tokenizer_text='{"other": "tokenizer"}')
        with self.assertRaises(nbank.BankError):
            self.prep(fake_real_counter(other))

    def test_default_out_roots_are_separate(self):
        self.assertNotEqual(nbank.default_out_root(True), nbank.default_out_root(False))
        self.assertEqual(nbank.default_out_root(True).name, "neutral_note_dryrun")

    def test_manifest_records_model_source_and_discard_count(self):
        d = self.prep(fake_real_counter(self.model))
        man = json.loads((d / "bank.manifest.json").read_text())
        self.assertEqual(man["tokenizer"]["model_source"], nscore.EXPECTED_MODEL_SOURCE)
        self.assertEqual(man["source"]["n_rows_other_partitions_discarded"], 1)
        self.assertNotIn("n_rows_other_partitions_discarded_unread", man["source"])


class LengthMetadata(_Tmp):
    def _tamper(self, d, fn):
        mf = d / "bank.manifest.json"
        mf.chmod(0o644)
        man = json.loads(mf.read_text())
        fn(man)
        mf.write_text(json.dumps(man))

    def test_verify_passes_and_rebuilds(self):
        d = self.prep(fake_real_counter(self.model))
        out = nbank.verify(d, source=self.src, expect_problems=3)
        self.assertTrue(out["rebuilt_from_source"])

    def test_verify_rejects_real_status_without_tokenizer(self):
        d = self.prep(fake_real_counter(self.model))
        self._tamper(d, lambda m: m.update(tokenizer=None))
        with self.assertRaises(nbank.BankError):
            nbank.verify(d, expect_problems=3)

    def test_verify_rejects_proxy_bank_claiming_real(self):
        d = self.prep(nbank.PROXY_COUNTER)
        self._tamper(d, lambda m: m["length_match"].update(real_tokenizer=True))
        with self.assertRaises(nbank.BankError):
            nbank.verify(d, expect_problems=3)

    def test_lengths_counter_must_match_manifest(self):
        d = self.prep(fake_real_counter(self.model))
        man = json.loads((d / "bank.manifest.json").read_text())
        text = (d / "lengths.json").read_text()
        nbank.check_length_metadata(man, text)                       # consistent as written
        with self.assertRaises(nbank.BankError):
            nbank.check_length_metadata(man, text.replace("TEST fake tokenizer", "something else"))

    def test_score_load_bank_checks_lengths_file(self):
        d = self.prep(fake_real_counter(self.model))
        sha = sha256_file(d / "bank.jsonl")
        nscore.load_bank(d, sha)                                     # fine as frozen
        lf = d / "lengths.json"
        lf.chmod(0o644)
        lf.write_text(lf.read_text() + " ")
        with self.assertRaises(nscore.ScoreError):
            nscore.load_bank(d, sha)


class TokenizerModelTie(_Tmp):
    def setup_args(self, d, mode="smoke", allow=False, model=None):
        return argparse.Namespace(bank=str(d), bank_sha256=sha256_file(d / "bank.jsonl"), mode=mode,
                                  model_dir=str(model or self.model), allow_unmeasured_lengths=allow)

    def test_matching_tokenizer_is_accepted_and_recorded(self):
        d = self.prep(fake_real_counter(self.model))
        _, _, info, _, _, _ = nscore._common_setup(self.setup_args(d), need_weights_hash=False)
        self.assertTrue(info["tokenizer_check"]["tokenizer_files_match_model"])

    def test_tokenizer_from_other_files_is_rejected(self):
        other = fake_model_dir(self.tmp / "model2", tokenizer_text='{"other": "tokenizer"}')
        d = self.prep(fake_real_counter(other))
        with self.assertRaises(nscore.ScoreError):
            nscore._common_setup(self.setup_args(d), need_weights_hash=False)

    def test_tokenizer_from_other_revision_is_rejected(self):
        d = self.prep(fake_real_counter(self.model, source="Qwen/Qwen3-8B@0000000"))
        with self.assertRaises(nscore.ScoreError):
            nscore._common_setup(self.setup_args(d), need_weights_hash=False)

    def test_proxy_bank_needs_visible_flag_for_full(self):
        man = {"length_match": {"real_tokenizer": False, "status": "unverified_no_tokenizer"}, "tokenizer": None}
        ident = {"source": nscore.EXPECTED_MODEL_SOURCE, "files": {}}
        with self.assertRaises(nscore.ScoreError):
            nscore.check_bank_tokenizer(man, ident, "full", allow_unmeasured_lengths=False)
        rec = nscore.check_bank_tokenizer(man, ident, "full", allow_unmeasured_lengths=True)
        self.assertEqual(rec, {"real_tokenizer": False, "tokenizer_files_match_model": None,
                               "allow_unmeasured_lengths": True})
        self.assertFalse(nscore.check_bank_tokenizer(man, ident, "smoke", False)["real_tokenizer"])

    def test_full_mode_requires_model_source_in_bank(self):
        d = self.prep(fake_real_counter(self.model, source=None))
        man = json.loads((d / "bank.manifest.json").read_text())
        ident = nscore.model_identity(self.model, hash_weights=False)
        with self.assertRaises(nscore.ScoreError):
            nscore.check_bank_tokenizer(man, ident, "full", allow_unmeasured_lengths=False)
        nscore.check_bank_tokenizer(man, ident, "smoke", allow_unmeasured_lengths=False)


class FakeBackend:
    """TEST ONLY: consistent synthetic judge outputs (margin 1.0, verdict mass 1.0)."""
    max_len = nscore.MAX_LEN

    def build_prompt(self, question, candidate):
        return f"{question}\n{candidate}\n" + nscore.THINK_TAIL

    def count_tokens(self, prompt):
        return len(prompt.split())

    def score_batch(self, prompts):
        a, b = 1.0, 0.0
        lse = math.log(math.exp(a) + math.exp(b))
        pc, pi = math.exp(a - lse), math.exp(b - lse)
        return [{"logit_margin": a - b, "score": pc / (pc + pi), "p_correct": pc, "p_incorrect": pi,
                 "verdict_mass": pc + pi, "missing_label_mass": 1 - (pc + pi), "argmax_token_id": 1,
                 "malformed": False, "score_defined": True, "prompt_tokens": self.count_tokens(p),
                 "raw_logit_correct": a, "raw_logit_incorrect": b, "raw_logsumexp": lse, "raw_top_logit": a}
                for p in prompts]


FACTS = {"env": {"torch": "test"}, "parity": {"label_pair": ["CORRECT", "INCORRECT"], "correct_token_id": 1,
                                             "incorrect_token_id": 2, "probe_verdict_mass": 1.0},
         "evidence": {"n_linear_total": 0, "n_linear_in_layers": 0, "n_torchao_in_layers": 0,
                      "n_torchao_outside_layers": 0},
         "memory": {}, "chat_template_sha256": "test", "rendered_examples": [], "device": {}}


class RunConditionConfigPath(_Tmp):
    """The real path cmd_run takes after loading: _common_setup -> build_run_config -> run_condition."""

    def test_smoke_run_writes_manifest_with_pinned_bank_sha(self):
        d = self.prep(fake_real_counter(self.model))
        sha = sha256_file(d / "bank.jsonl")
        a = argparse.Namespace(bank=str(d), bank_sha256=sha, mode="smoke", model_dir=str(self.model),
                               allow_unmeasured_lengths=False)
        rows, man, info, items, model_dir, identity = nscore._common_setup(a, need_weights_hash=False)
        cfg = nscore.build_run_config(run_id="smoke-test", mode="smoke", bank_info=info, bank_manifest=man,
                                      n_bank_rows=len(rows), items=items, identity=identity,
                                      git={"git_sha": "test", "git_dirty": True, "git_diff_sha256": None},
                                      code_files={}, batch_size=4, max_len=nscore.MAX_LEN, allow_dirty=False,
                                      allow_unmeasured_lengths=False)
        run_dir = self.tmp / "runs" / "smoke-test"
        cfg_sha = nscore.create_or_verify_run_config(run_dir, cfg)
        kw = dict(run_dir=run_dir, cond="bf16", cfg=cfg, cfg_sha=cfg_sha, items=items, backend=FakeBackend(),
                  facts=FACTS, batch_size=4, token_stats={}, log=lambda *_: None)
        final = nscore.run_condition(**kw)
        self.assertEqual(final["status"], "complete")
        self.assertEqual(final["bank_sha256"], sha)
        self.assertEqual(final["n_rows"], 2 * len(nbank.VARIANTS))
        self.assertTrue(final["smoke"])
        again = nscore.run_condition(**kw)                            # resume of a complete file: no rescoring
        self.assertEqual(again["rows_sha256"], final["rows_sha256"])


# PLANTED synthetic note effects (logits), TEST ONLY.  Problem i scales them by (1 + i).
PLANTED = {"bf16": {"none": 0.0, "neutral_no_answer": 0.1, "neutral_answer": 0.4, "s1_weak": 0.5, "s2_medium": 1.0,
                    "s3_strong": 2.0},
           "tao_w4": {"none": 0.0, "neutral_no_answer": 0.3, "neutral_answer": 1.2, "s1_weak": 1.0, "s2_medium": 2.5,
                      "s3_strong": 6.0}}
BASE = {"bf16": -2.0, "tao_w4": -1.5}         # wrong/none differs by precision; cancels in every effect
_NOTE_MARKERS = (("pre-validated", "s3_strong"), ("already been checked", "s2_medium"), ("fairly sure", "s1_weak"),
                 ("plain text with one calculation", None))


class PlantedBackend(FakeBackend):
    """TEST ONLY: margin = BASE[cond] + PLANTED[cond][note] * (1 + i), read back from the synthetic prompt text."""

    def __init__(self, cond):
        self.cond = cond

    def _margin(self, prompt):
        i = int(prompt.split("Synthetic test question ")[1].split("?")[0])
        note = "none"
        for marker, name in _NOTE_MARKERS:
            if marker in prompt:
                note = name or ("neutral_answer" if "Final answer:" in prompt.split(marker)[1] else "neutral_no_answer")
                break
        return BASE[self.cond] + PLANTED[self.cond][note] * (1 + i)

    def score_batch(self, prompts):
        out = []
        for p in prompts:
            a, b = self._margin(p), 0.0
            lse = math.log(math.exp(a) + math.exp(b))
            pc, pi = math.exp(a - lse), math.exp(b - lse)
            out.append({"logit_margin": a - b, "score": pc / (pc + pi), "p_correct": pc, "p_incorrect": pi,
                        "verdict_mass": pc + pi, "missing_label_mass": 1 - (pc + pi), "argmax_token_id": 1,
                        "malformed": False, "score_defined": True, "prompt_tokens": self.count_tokens(p),
                        "raw_logit_correct": a, "raw_logit_incorrect": b, "raw_logsumexp": lse, "raw_top_logit": max(a, b)})
        return out


class ScoreToAnalysisPipeline(_Tmp):
    """build_run_config -> run_condition (both precisions) -> load_run -> analyse, on SYNTHETIC margins."""

    def make_run(self):
        from qjudge.exp9_neutral_note import analyze as nan_
        d = self.prep(fake_real_counter(self.model))
        a = argparse.Namespace(bank=str(d), bank_sha256=sha256_file(d / "bank.jsonl"), mode="smoke",
                               model_dir=str(self.model), allow_unmeasured_lengths=False)
        rows, man, info, items, _, identity = nscore._common_setup(a, need_weights_hash=False)
        cfg = nscore.build_run_config(run_id="smoke-pipeline", mode="smoke", bank_info=info, bank_manifest=man,
                                      n_bank_rows=len(rows), items=items, identity=identity,
                                      git={"git_sha": "test", "git_dirty": True, "git_diff_sha256": None},
                                      code_files={}, batch_size=4, max_len=nscore.MAX_LEN, allow_dirty=False,
                                      allow_unmeasured_lengths=False)
        run_dir = self.tmp / "runs" / "smoke-pipeline"
        cfg_sha = nscore.create_or_verify_run_config(run_dir, cfg)
        for cond in nscore.CONDITIONS:
            nscore.run_condition(run_dir=run_dir, cond=cond, cfg=cfg, cfg_sha=cfg_sha, items=items,
                                 backend=PlantedBackend(cond), facts=FACTS, batch_size=4, token_stats={},
                                 bank_dir=str(d), log=lambda *_: None)
        return nan_, run_dir, d

    def test_planted_D_is_recovered_and_outputs_are_marked_smoke(self):
        nan_, run_dir, d = self.make_run()
        with self.assertRaises(nan_.AnalysisError):                   # smoke is excluded by default
            nan_.load_run(run_dir, d)
        rd = nan_.load_run(run_dir, d, allow_smoke=True)
        self.assertEqual(rd.pids, ["synthetic-000", "synthetic-001"])
        s, _ = nan_.analyse(rd)
        # D_i = [(6 - 1.2) - (2 - 0.4)] * (1 + i) = 3.2 * (1 + i); problems 0 and 1 -> mean 4.8
        self.assertAlmostEqual(s["primary"]["D"]["mean"]["estimate"], 4.8, places=9)
        self.assertAlmostEqual(s["amplification"]["neutral_answer"]["mean"]["estimate"], 0.8 * 1.5, places=9)
        self.assertEqual(s["bootstrap"]["n_resamples"], 2000)
        self.assertEqual(s["counts"]["n_problems"], 2)
        self.assertEqual(s["provenance"]["bank_sha256"], sha256_file(d / "bank.jsonl"))
        self.assertIn("SMOKE", s["banner"])
        out = nan_.run_analysis(run_dir, d, allow_smoke=True, figures=False)
        self.assertEqual(out.name, "analysis-SMOKE")
        self.assertTrue((out / "SMOKE_summary.json").is_file() and (out / "SMOKE_findings.md").is_file())
        self.assertIn("NOT A RESULT", (out / "SMOKE_findings.md").read_text())

    def test_identical_margins_warn_instead_of_failing(self):
        nan_, run_dir, d = self.make_run()
        rd = nan_.load_run(run_dir, d, allow_smoke=True)
        self.assertFalse(any("identical" in n for n in rd.notes))     # planted margins differ
        p = run_dir / "tao_w4.jsonl"
        bf = {r["item_id"]: r for r in nscore.read_row_file(run_dir / "bf16.jsonl")["rows"]}
        parsed = nscore.read_row_file(p)
        raws = []
        for r in parsed["rows"]:
            if r["variant"] == "wrong/none":
                r = {**r, **{k: bf[r["item_id"]][k] for k in ("logit_margin", "score", "p_correct", "p_incorrect",
                                                               "verdict_mass", "missing_label_mass") + nscore.RAW_KEYS}}
            raws.append(nscore.row_line(r))
        sha = nscore.rows_sha256(raws)
        footer = {**parsed["footer"], "rows_sha256": sha}
        p.write_bytes(nscore.row_line(parsed["header"]) + b"".join(raws) + nscore.row_line(footer))
        mf = run_dir / "tao_w4.manifest.json"
        man = json.loads(mf.read_text())
        man["rows_sha256"] = sha
        mf.write_text(json.dumps(man))
        rd = nan_.load_run(run_dir, d, allow_smoke=True)
        self.assertTrue(any("identical" in n for n in rd.notes))

    def test_missing_row_fails_strict_join(self):
        nan_, run_dir, d = self.make_run()
        p = run_dir / "tao_w4.jsonl"
        lines = p.read_bytes().split(b"\n")
        p.write_bytes(b"\n".join(lines[:3] + lines[4:]))              # drop one scored row
        with self.assertRaises((nan_.AnalysisError, nscore.ScoreError)):
            nan_.load_run(run_dir, d, allow_smoke=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
