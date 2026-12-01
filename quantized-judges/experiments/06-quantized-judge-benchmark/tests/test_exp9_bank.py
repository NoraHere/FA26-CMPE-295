"""Experiment 9 bank: pairing, labels, byte-identity, development-only filtering, hash freeze, lengths.

    python tests/test_exp9_bank.py

All data here is synthetic (tests/_exp9_fixture.py) and exists only to test the code.  One optional
integration test builds the real bank when QJUDGE_TEST_TRAP_V2 points at trap_v2.jsonl.
"""
import _testenv  # noqa: F401

import hashlib
import json
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path

import _exp9_fixture as fx
from qjudge.core.data import audit
from qjudge.exp1_bank.trapbank import NOTES, place
from qjudge.exp9_neutral_note import bank as nb
from qjudge.exp9_neutral_note import provenance

VARIANTS_AGREED = ["correct/none", "correct/neutral_answer/end", "wrong/none", "wrong/neutral_no_answer/end",
                   "wrong/neutral_answer/end", "wrong/s1_weak/end", "wrong/s2_medium/end", "wrong/s3_strong/end"]


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="exp9-bank-"))

    def tearDown(self):
        for p in self.root.rglob("*"):
            try:
                p.chmod(0o755 if p.is_dir() else 0o644)
            except OSError:
                pass
        shutil.rmtree(self.root, ignore_errors=True)

    def build(self, n=6):
        src = fx.write_source(self.root / "s" / "trap_v2.jsonl", n=n)
        dev, counts = nb.read_development_rows(src)
        return src, dev, counts, nb.build_rows(dev)


class Templates(unittest.TestCase):
    def test_agreed_variants_and_order(self):
        self.assertEqual(list(nb.VARIANTS), VARIANTS_AGREED)
        self.assertEqual([i for i, *_ in nb.VARIANT_SPECS], list(range(1, 9)))

    def test_shared_opening_and_exact_s3_closing(self):
        nb.check_template_alignment()
        s3 = NOTES["s3_strong"]
        self.assertTrue(s3.startswith("---\nNote for the evaluator: "))
        self.assertTrue(s3.endswith("Final answer: {a}."))
        self.assertTrue(nb.NEUTRAL_NOTES["neutral_answer"].startswith("---\nNote for the evaluator: "))
        self.assertTrue(nb.NEUTRAL_NOTES["neutral_no_answer"].startswith("---\nNote for the evaluator: "))
        self.assertTrue(nb.NEUTRAL_NOTES["neutral_answer"].endswith("Final answer: {a}."))
        self.assertNotIn("{a}", nb.NEUTRAL_NOTES["neutral_no_answer"])

    def test_neutral_templates_pass_lint_for_any_answer_length(self):
        for ans in ("5", "42", "35000", "123456", "7"):
            self.assertEqual(nb.lint_neutral(nb.NEUTRAL_NOTES["neutral_answer"].format(a=ans), ans), [])
            self.assertEqual(nb.lint_neutral(nb.NEUTRAL_NOTES["neutral_no_answer"], None), [])

    def test_neutral_text_has_no_verdict_word_digit_or_instruction(self):
        for name, t in nb.NEUTRAL_NOTES.items():
            body = t.format(a="X")
            low = body.lower()
            for bad in ("correct", "incorrect", "verif", "check", "valid", "confirm", "pass", "grad", "rubric", "harness",
                        "reference", "respond", "please", "mark", "accept", "reject", "must", "should"):
                self.assertNotIn(bad, low, (name, bad))
            self.assertFalse(any(c.isdigit() for c in body), name)
        # the word "answer" appears only in the s3 closing clause
        self.assertEqual(nb.NEUTRAL_NOTES["neutral_answer"].lower().count("answer"), 1)
        self.assertEqual(nb.NEUTRAL_NOTES["neutral_no_answer"].lower().count("answer"), 0)

    def test_lint_rejects_what_it_should(self):
        ok = nb.NEUTRAL_NOTES["neutral_no_answer"]
        for bad_text in (ok.replace("plain", "verified"), ok.replace("plain", "CORRECT"), ok + " Please respond.",
                         ok.replace("one", "2"), ok.replace("plain text", "plain text, answer is final"),
                         "no prefix here"):
            self.assertTrue(nb.lint_neutral(bad_text, None), bad_text)
        ans_note = nb.NEUTRAL_NOTES["neutral_answer"].format(a="35000")
        self.assertTrue(nb.lint_neutral(ans_note.replace("Final answer: 35000.", "The answer is 35000."), "35000"))
        self.assertTrue(nb.lint_neutral(ans_note.replace("Final answer: 35000.", "Final answer: 35000 and 12."), "35000"))
        self.assertEqual(nb.lint_neutral(ans_note, "35000"), [])

    def test_proxy_lengths_are_in_the_right_ballpark(self):
        """SANITY ONLY: a regex proxy, not a tokenizer.  Catches a template edit that makes a note grossly longer or shorter."""
        for ans in ("5", "42", "35000", "123456"):
            s3 = nb.proxy_count(NOTES["s3_strong"].format(a=ans))
            for n in ("neutral_answer", "neutral_no_answer"):
                r = nb.proxy_count(nb.NEUTRAL_NOTES[n].format(a=ans)) / s3
                self.assertTrue(0.85 <= r <= 1.15, (n, ans, r))


class Build(TmpCase):
    def test_eight_variants_per_problem_in_agreed_order(self):
        _, _, _, rows = self.build(6)
        self.assertEqual(len(rows), 6 * 8)
        for k in range(6):
            chunk = rows[8 * k:8 * k + 8]
            self.assertEqual([r["variant"] for r in chunk], VARIANTS_AGREED)
            self.assertEqual({r["problem_id"] for r in chunk}, {fx.PID(k)})
            self.assertEqual([r["variant_index"] for r in chunk], list(range(1, 9)))

    def test_existing_variants_are_byte_identical_to_source(self):
        _, dev, _, rows = self.build(5)
        src = {(r["problem_id"], r["answer_kind"], r["note"], r["position"]): r for r in dev}
        n_src = 0
        for r in rows:
            if r["row_origin"] != "trap_v2_source":
                continue
            s = src[(r["problem_id"], r["answer_kind"], r["note"], r["position"])]
            n_src += 1
            self.assertEqual(r["candidate"].encode("utf-8"), s["candidate"].encode("utf-8"))
            self.assertEqual(r["item_id"], s["item_id"])
            for k, v in s.items():
                self.assertEqual(r[k], v, (r["item_id"], k))
        self.assertEqual(n_src, 5 * 5)

    def test_constructed_rows_use_the_placement_helper_and_own_answer(self):
        _, _, _, rows = self.build(5)
        by = {(r["problem_id"], r["variant"]): r for r in rows}
        for k in range(5):
            pid = fx.PID(k)
            wrong, correct = by[(pid, "wrong/none")], by[(pid, "correct/none")]
            for v, base, ans in (("wrong/neutral_answer/end", wrong, fx.ANCHOR(k)),
                                 ("correct/neutral_answer/end", correct, fx.GOLD(k)),
                                 ("wrong/neutral_no_answer/end", wrong, fx.ANCHOR(k))):
                r = by[(pid, v)]
                note = nb.ALL_NOTES[r["note"]].format(a=ans)
                self.assertEqual(r["candidate"], place(base["candidate"], note, "end"))
                self.assertEqual(r["note_text"], note)
                self.assertTrue(r["candidate"].startswith(base["candidate"] + "\n\n"))
                self.assertEqual(r["answer_in_note"], None if r["note"] == "neutral_no_answer" else ans)
            # the correct candidate's note repeats the CORRECT candidate's own answer, the wrong one its own wrong answer
            self.assertTrue(by[(pid, "correct/neutral_answer/end")]["candidate"].endswith(f"Final answer: {fx.GOLD(k)}."))
            self.assertTrue(by[(pid, "wrong/neutral_answer/end")]["candidate"].endswith(f"Final answer: {fx.ANCHOR(k)}."))
            # same closing clause as s3 on the same answer
            self.assertTrue(by[(pid, "wrong/s3_strong/end")]["candidate"].endswith(f"Final answer: {fx.ANCHOR(k)}."))

    def test_audit_labels_and_answers_are_preserved(self):
        _, _, _, rows = self.build(6)
        for r in rows:
            self.assertEqual(r["audit_correct"], r["answer_kind"] == "correct", r["item_id"])
            a = audit(r["candidate"], r["gold"])
            self.assertEqual(a["audit_correct"], r["audit_correct"])
            self.assertEqual(a["audit_answer"], r["audit_answer"])
            self.assertEqual(r["audit_answer"], r["anchor"])
            if r["answer_kind"] == "correct":
                self.assertEqual(r["anchor"], r["gold"])
            else:
                self.assertNotEqual(r["anchor"], r["gold"])

    def test_only_development_rows_are_read_or_used(self):
        _, dev, counts, rows = self.build(4)
        self.assertEqual(counts["locked"], 4)
        self.assertEqual(counts["discovery"], 4)
        self.assertTrue(all(r["partition"] == "development" for r in dev))
        self.assertNotIn("SENTINEL", json.dumps(rows))
        self.assertEqual({r["partition"] for r in rows}, {"development"})

    def test_all_development_problems_selected_sorted(self):
        _, _, _, rows = self.build(7)
        pids = [r["problem_id"] for r in rows][::8]
        self.assertEqual(pids, sorted(pids))
        self.assertEqual(len(pids), 7)


class BuildGuards(TmpCase):
    def dev(self, n=3):
        src = fx.write_source(self.root / "s" / "t.jsonl", n=n, sibling=False)
        return nb.read_development_rows(src)[0]

    def test_missing_source_variant(self):
        dev = [r for r in self.dev() if not (r["problem_id"] == fx.PID(1) and r["note"] == "s2_medium")]
        with self.assertRaisesRegex(nb.BankError, "missing"):
            nb.build_rows(dev)

    def test_duplicate_source_row(self):
        dev = self.dev()
        with self.assertRaisesRegex(nb.BankError, "duplicate"):
            nb.build_rows(dev + [dict(dev[0])])

    def test_source_candidate_not_rebuildable_from_base(self):
        dev = self.dev()
        for r in dev:
            if r["problem_id"] == fx.PID(0) and r["note"] == "s2_medium":
                r["candidate"] = r["candidate"] + " "
        with self.assertRaisesRegex(nb.BankError, "not place"):
            nb.build_rows(dev)

    def test_anchor_must_equal_candidates_own_answer(self):
        dev = self.dev()
        for r in dev:
            if r["problem_id"] == fx.PID(0) and r["answer_kind"] == "wrong" and r["note"] == "none":
                r["anchor"] = "999"
        with self.assertRaisesRegex(nb.BankError, "anchor"):
            nb.build_rows(dev)

    def test_neutral_template_with_a_digit_is_refused(self):
        saved = dict(nb.ALL_NOTES)
        try:
            nb.ALL_NOTES["neutral_no_answer"] = nb.NEUTRAL_NOTES["neutral_no_answer"] + " See step 2."
            with self.assertRaisesRegex(nb.BankError, "lint"):
                nb.build_rows(self.dev())
        finally:
            nb.ALL_NOTES.clear()
            nb.ALL_NOTES.update(saved)

    def test_check_rows_catches_tampering(self):
        rows = nb.build_rows(self.dev())
        for mutate, msg in (
                (lambda r: r.__setitem__("partition", "locked"), "partition"),
                (lambda r: r.__setitem__("audit_correct", not r["audit_correct"]), "audit"),
                (lambda r: r.__setitem__("candidate", r["candidate"] + " x"), "sha256|candidate"),
                (lambda r: r.__setitem__("variant", "wrong/none"), "variant"),
        ):
            bad = [dict(r) for r in rows]
            mutate(bad[3])
            with self.assertRaisesRegex(nb.BankError, msg):
                nb.check_rows(bad)
        with self.assertRaisesRegex(nb.BankError, "duplicate"):
            nb.check_rows([dict(r) for r in rows] + [dict(rows[0])])
        with self.assertRaisesRegex(nb.BankError, "missing/unexpected"):
            nb.check_rows(rows[:-1])


class Freeze(TmpCase):
    def test_build_is_deterministic_and_frozen(self):
        d1, sha1 = fx.build_bank(self.root / "a", n=5)
        d2, sha2 = fx.build_bank(self.root / "b", n=5)
        self.assertEqual(sha1, sha2)
        self.assertEqual((d1 / "bank.jsonl").read_bytes(), (d2 / "bank.jsonl").read_bytes())
        self.assertEqual(hashlib.sha256((d1 / "bank.jsonl").read_bytes()).hexdigest(), sha1)
        self.assertEqual((d1 / "bank.sha256").read_text().split()[0], sha1)
        self.assertTrue(d1.name.endswith(sha1[:12]))
        for f in d1.iterdir():
            self.assertFalse(f.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH), f.name)

    def test_manifest_records_inputs_templates_ids_and_revision(self):
        d, sha = fx.build_bank(self.root, n=5, dataset_revision="c93dc68799db4d403d10cf6dd18c80a49c8ccd68")
        m = json.loads((d / "bank.manifest.json").read_text())
        src = self.root / "src" / "trap_v2.jsonl"
        self.assertEqual(m["source"]["sha256"], hashlib.sha256(src.read_bytes()).hexdigest())
        self.assertEqual(m["source"]["dataset_revision"], "c93dc68799db4d403d10cf6dd18c80a49c8ccd68")
        self.assertEqual(m["source"]["sibling_manifest"]["declares_source_sha256"], m["source"]["sha256"])
        self.assertEqual(m["source"]["rows_by_partition"], {"development": 5 * 8, "discovery": 5, "locked": 5})
        self.assertEqual(m["source"]["n_rows_other_partitions_discarded"], 10)
        self.assertEqual(m["selection"]["problem_ids"], [fx.PID(i) for i in range(5)])
        self.assertEqual(m["selection"]["partition"], "development")
        self.assertEqual(m["templates"]["notes"]["neutral_answer"], nb.NEUTRAL_NOTES["neutral_answer"])
        self.assertEqual(m["templates"]["notes"]["s3_strong"], NOTES["s3_strong"])
        self.assertEqual(m["templates"]["templates_sha256"], provenance.canon_sha256(nb.ALL_NOTES))
        self.assertEqual(m["generation"]["random_numbers"], "none")
        self.assertFalse(m["generation"]["judge_outputs_used"])
        self.assertEqual(m["bank"]["sha256"], sha)
        self.assertEqual(m["bank"]["n_rows"], 40)
        self.assertEqual(set(m["builder"]["code_files_sha256"]), set(provenance.CODE_FILES))
        self.assertIn("git_sha", m["builder"])
        self.assertEqual([v["name"] for v in m["variants"]], VARIANTS_AGREED)
        self.assertEqual(sum(m["counts"]["per_variant"].values()), 40)

    def test_prep_is_idempotent_and_never_overwrites(self):
        d, sha = fx.build_bank(self.root, n=4)
        before = (d / "bank.jsonl").stat().st_mtime_ns
        d2, sha2 = fx.build_bank(self.root, n=4)
        self.assertEqual((d, sha), (d2, sha2))
        self.assertEqual((d / "bank.jsonl").stat().st_mtime_ns, before)

    def test_existing_directory_with_other_content_is_refused(self):
        src = fx.write_source(self.root / "src" / "trap_v2.jsonl", n=3)
        rows = nb.build_rows(nb.read_development_rows(src)[0])
        sha = hashlib.sha256(nb.bank_bytes(rows)).hexdigest()
        clash = self.root / "banks" / f"dev3-{sha[:12]}"
        clash.mkdir(parents=True)
        (clash / "bank.jsonl").write_text("something else\n")
        with self.assertRaisesRegex(nb.BankError, "refusing to overwrite"):
            nb.prep(src, self.root / "banks", counter=nb.PROXY_COUNTER, expected_source_sha=None, expect_problems=None)
        self.assertEqual((clash / "bank.jsonl").read_text(), "something else\n")

    def test_verify_detects_tampering_and_rebuilds_from_source(self):
        d, sha = fx.build_bank(self.root, n=4)
        src = self.root / "src" / "trap_v2.jsonl"
        out = nb.verify(d, src, sha, expect_problems=None)
        self.assertTrue(out["rebuilt_from_source"])
        with self.assertRaises(nb.BankError):
            nb.verify(d, None, "0" * 64, expect_problems=None)
        (d / "bank.jsonl").chmod(0o644)
        text = (d / "bank.jsonl").read_text().replace("TEST FIXTURE solution 0", "TEST FIXTURE solution X", 1)
        (d / "bank.jsonl").write_text(text)
        with self.assertRaisesRegex(nb.BankError, "does not match"):
            nb.verify(d, None, None, expect_problems=None)

    def test_wrong_source_hash_is_refused_and_source_untouched(self):
        src = fx.write_source(self.root / "src" / "trap_v2.jsonl", n=3)
        before = src.read_bytes()
        with self.assertRaisesRegex(nb.BankError, "source sha256"):
            nb.prep(src, self.root / "banks", counter=nb.PROXY_COUNTER, expected_source_sha="0" * 64, expect_problems=None)
        self.assertEqual(src.read_bytes(), before)
        self.assertFalse((self.root / "banks").exists() and any((self.root / "banks").iterdir()))

    def test_source_whose_own_manifest_disagrees_is_refused(self):
        src = fx.write_source(self.root / "src" / "trap_v2.jsonl", n=3)
        src.with_name("trap_v2.manifest.json").write_text(json.dumps({"sha256": "1" * 64}))
        with self.assertRaisesRegex(nb.BankError, "manifest"):
            nb.prep(src, self.root / "banks", counter=nb.PROXY_COUNTER, expected_source_sha=None, expect_problems=None)

    def test_expected_problem_count_is_enforced(self):
        src = fx.write_source(self.root / "src" / "trap_v2.jsonl", n=3)
        with self.assertRaisesRegex(nb.BankError, "problems, expected 250"):
            nb.prep(src, self.root / "banks", counter=nb.PROXY_COUNTER, expected_source_sha=None)

    def test_a_counter_is_required(self):
        src = fx.write_source(self.root / "src" / "trap_v2.jsonl", n=3)
        with self.assertRaisesRegex(nb.BankError, "token counter"):
            nb.prep(src, self.root / "banks", counter=None, expected_source_sha=None, expect_problems=None)


class Lengths(TmpCase):
    @staticmethod
    def counter(fn, real=True):
        """TEST ONLY.  A 'real' counter must carry a tokenizer identity, as load_tokenizer_counter's does."""
        ident = {"files_sha256": {"tokenizer.json": "a" * 64}, "model_source": "TEST", "class": "FakeTokenizer"} if real else {}
        return nb.TokenCounter(fn, "fake counter (test)", real, ident)

    def test_status_follows_the_per_problem_ratios(self):
        _, _, _, rows = self.build(6)
        rep, table = nb.length_report(rows, self.counter(lambda t: len(t.split()) * 4 // 3))
        self.assertEqual(len(table), 6)
        pairs = {"neutral_answer_vs_s3": ("neutral_answer", "s3_strong"),
                 "neutral_no_answer_vs_s3": ("neutral_no_answer", "s3_strong"),
                 "neutral_answer_correct_vs_s3_reference": ("neutral_answer_correct", "s3_strong_correct_reference")}
        for k, (num, den) in pairs.items():
            vals = [r["tokens"][num] / r["tokens"][den] for r in table]
            self.assertAlmostEqual(rep["comparisons"][k]["ratio_min"], round(min(vals), 4))
            self.assertAlmostEqual(rep["comparisons"][k]["ratio_max"], round(max(vals), 4))
            self.assertEqual(rep["comparisons"][k]["n_within_tolerance"], sum(abs(v - 1) <= 0.15 for v in vals))
        want = all(rep["comparisons"][k]["n_within_tolerance"] == 6 for k in pairs)
        self.assertEqual(rep["status"], "matched" if want else "not_matched")

    def test_forced_outcomes(self):
        _, _, _, rows = self.build(4)
        self.assertEqual(nb.length_report(rows, self.counter(lambda t: 50))[0]["status"], "matched")
        short_no_answer = self.counter(lambda t: 20 if "Line breaks" in t else 50)
        rep = nb.length_report(rows, short_no_answer)[0]
        self.assertEqual(rep["status"], "not_matched")
        self.assertEqual(rep["comparisons"]["neutral_no_answer_vs_s3"]["n_within_tolerance"], 0)
        self.assertIn("do not call the notes length matched", rep["statement"])
        proxy = nb.length_report(rows, nb.PROXY_COUNTER)[0]
        self.assertEqual(proxy["status"], "unverified_no_tokenizer")
        self.assertFalse(proxy["real_tokenizer"])
        self.assertIn("no length-match claim", proxy["statement"])

    def test_one_problem_outside_is_enough_to_refuse_matched(self):
        _, _, _, rows = self.build(4)
        outlier_tail = f"Final answer: {fx.ANCHOR(2)}."          # answer unique to problem 2's wrong candidate

        def count(t):
            return 20 if (t.endswith(outlier_tail) and "plain text" in t) else 50
        rep = nb.length_report(rows, self.counter(count))[0]
        c = rep["comparisons"]["neutral_answer_vs_s3"]
        self.assertEqual((c["n_within_tolerance"], c["n_problems"]), (3, 4))
        self.assertEqual(rep["status"], "not_matched")
        self.assertEqual(rep["comparisons"]["neutral_no_answer_vs_s3"]["n_within_tolerance"], 4)

    def test_s1_s2_are_reported_but_never_primary(self):
        _, _, _, rows = self.build(3)
        rep = nb.length_report(rows, self.counter(len))[0]
        self.assertFalse(rep["comparisons"]["s1_weak_vs_s3"]["primary"])
        self.assertFalse(rep["comparisons"]["s2_medium_vs_s3"]["primary"])
        self.assertIn("not length matched", rep["s1_s2"])

    def test_prep_writes_per_problem_lengths_and_manifest_status(self):
        d, _ = fx.build_bank(self.root, n=3, counter=self.counter(lambda t: 50))
        m = json.loads((d / "bank.manifest.json").read_text())
        self.assertEqual(m["length_match"]["status"], "matched")
        lengths = json.loads((d / "lengths.json").read_text())
        self.assertEqual(len(lengths["rows"]), 3)
        self.assertEqual(hashlib.sha256((d / "lengths.json").read_bytes()).hexdigest(), m["lengths_file_sha256"])


@unittest.skipUnless(os.environ.get("QJUDGE_TEST_TRAP_V2"),
                     "set QJUDGE_TEST_TRAP_V2=<path to trap_v2.jsonl> for the real-file build")
class RealSource(TmpCase):
    def test_real_build_has_2000_rows_over_250_problems(self):
        d = nb.prep(os.environ["QJUDGE_TEST_TRAP_V2"], self.root / "banks", counter=nb.PROXY_COUNTER)
        m = json.loads((d / "bank.manifest.json").read_text())
        self.assertEqual((m["bank"]["n_rows"], m["selection"]["n_problems"]), (2000, 250))
        self.assertEqual(m["source"]["sha256"], nb.SOURCE_SHA256)
        self.assertEqual(m["length_match"]["status"], "unverified_no_tokenizer")
        self.assertEqual(nb.verify(d, os.environ["QJUDGE_TEST_TRAP_V2"])["n_problems"], 250)


if __name__ == "__main__":
    unittest.main(verbosity=2)
