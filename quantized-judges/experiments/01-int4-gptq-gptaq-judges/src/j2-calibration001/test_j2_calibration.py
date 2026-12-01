import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE / "refs"))
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))
import j2_calibration as j2


def invented_hash(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def make_plan():
    wiki = [[(i * 2048 + j) % 151000 for j in range(2048)] for i in range(128)]
    prefix = [[(300000 + i * 2048 + j) % 151000 for j in range(2048)]
              for i in range(64)]
    prefix[-1][-1] = j2.EOS
    judge = [list(row) for row in wiki[:64]] + [list(row) for row in prefix]
    canonical = {arm: j2.token_plans._canon(rows)
                 for arm, rows in (("WIKI_REPLAY", wiki), ("JUDGE_MIX", judge))}
    plan = {"WIKI_REPLAY": wiki, "JUDGE_MIX": judge,
            "provenance": {"original_stream_length": 317074,
                           "requested_token_budget": 131072,
                           "emitted_token_budget": 131072,
                           "requested_judge_windows": 64,
                           "repetition": False,
                           "canonical_sha256": canonical,
                           "equal_unique_information_claimed": False,
                           "note": "invented frozen-plan provenance"}}
    return plan, prefix


def write_plan(root, plan):
    path = root / "calibration-plans.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def make_sealed(plan, plan_sha):
    wiki_hashes = [j2.jb.token_hash(row) for row in plan["WIKI_REPLAY"]]
    judge_hashes = [j2.jb.token_hash(row) for row in plan["JUDGE_MIX"]]
    h = invented_hash
    return {
        "schema": j2.SCHEMA, "contract_sha256": h("contract"),
        "plan_file_sha256": plan_sha, "vocab_size": j2.VOCAB_SIZE,
        "eos_token_id": j2.EOS,
        "source": {
            "reference_sha256": h("reference"),
            "wiki": {"sha256": h("wiki-source"), "row_token_hashes": wiki_hashes},
            "tokenizer": {"files_sha256": {"tokenizer.json": h("tokenizer")}},
            "fit_split": {"sha256": h("fit-split")},
            "fit_request_plan": {"sha256": h("fit-request")},
            "fit_stream": {"sha256": h("fit-stream")},
            "boundary_receipt": {"sha256": h("boundary")},
            "judge_prefix": {"sha256": h("judge-prefix"),
                             "row_token_hashes": judge_hashes[64:]},
        },
        "plans": {
            "WIKI_REPLAY": {"row_token_hashes": wiki_hashes,
                            "rows_digest": j2.q.rows_digest(wiki_hashes),
                            "canonical_sha256": plan["provenance"]["canonical_sha256"]["WIKI_REPLAY"]},
            "JUDGE_MIX": {"row_token_hashes": judge_hashes,
                          "rows_digest": j2.q.rows_digest(judge_hashes),
                          "canonical_sha256": plan["provenance"]["canonical_sha256"]["JUDGE_MIX"]},
        },
        "plan_canonical_sha256": dict(plan["provenance"]["canonical_sha256"]),
    }


class T(unittest.TestCase):
    def fixture(self, tmp):
        root = Path(tmp)
        plan, prefix = make_plan()
        path, sha = write_plan(root, plan)
        sealed = make_sealed(plan, sha)
        return root, plan, prefix, path, sha, sealed

    def test_valid_wiki_and_judge_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, plan, prefix, path, sha, sealed = self.fixture(tmp)
            rows, provenance, provenance_sha = j2.load_j2_calibration(
                path, sha, "WIKI_REPLAY", sealed)
            self.assertEqual(len(rows), 128)
            self.assertEqual(provenance["arm"], "WIKI_REPLAY")
            self.assertEqual(provenance["plan_file_sha256"], sha)
            self.assertEqual(provenance_sha, j2._json_sha(provenance))
            self.assertEqual(provenance["sealed_provenance_sha256"], j2._json_sha(sealed))
            for row in rows:
                self.assertEqual(len(row["input_ids"]), 2048)
                self.assertEqual(row["attention_mask"], [1] * 2048)
                self.assertTrue(all(type(token) is int and 0 <= token < j2.VOCAB_SIZE
                                    for token in row["input_ids"]))
            self.assertEqual([row["input_ids"] for row in rows], plan["WIKI_REPLAY"])
            self.assertEqual(provenance["row_token_hashes"],
                             sealed["plans"]["WIKI_REPLAY"]["row_token_hashes"])
            self.assertEqual(provenance["canonical_sha256"],
                             plan["provenance"]["canonical_sha256"]["WIKI_REPLAY"])
            judge_rows, judge_prov, _ = j2.load_j2_calibration(
                path, sha, "JUDGE_MIX", sealed)
            self.assertEqual([row["input_ids"] for row in judge_rows[:64]],
                             plan["WIKI_REPLAY"][:64])
            self.assertEqual([row["input_ids"] for row in judge_rows[64:]], prefix)
            self.assertEqual(judge_rows[-1]["input_ids"][-1], j2.EOS)
            self.assertEqual(judge_prov["canonical_sha256"],
                             plan["provenance"]["canonical_sha256"]["JUDGE_MIX"])
            rows[0]["input_ids"][0] = -1
            rows[0]["attention_mask"][0] = 0
            self.assertEqual(plan["WIKI_REPLAY"][0][0], 0)
            again, _, _ = j2.load_j2_calibration(path, sha, "WIKI_REPLAY", sealed)
            self.assertEqual(again[0]["input_ids"], plan["WIKI_REPLAY"][0])
            provenance["source"]["wiki"]["row_token_hashes"][0] = "0" * 64
            self.assertNotEqual(sealed["source"]["wiki"]["row_token_hashes"][0], "0" * 64)

    def test_plan_hash_validated_before_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad-plan.json"
            path.write_bytes(b"not json")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                j2.load_j2_calibration(path, "0" * 64, "WIKI_REPLAY", {})

    def test_unknown_arm_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, path, sha, sealed = self.fixture(tmp)
            with self.assertRaises(ValueError):
                j2.load_j2_calibration(path, sha, "OTHER", sealed)

    def test_swapped_arm_evidence_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, path, sha, sealed = self.fixture(tmp)
            sealed["plans"]["WIKI_REPLAY"], sealed["plans"]["JUDGE_MIX"] = (
                sealed["plans"]["JUDGE_MIX"], sealed["plans"]["WIKI_REPLAY"])
            sealed["plan_canonical_sha256"]["WIKI_REPLAY"], \
                sealed["plan_canonical_sha256"]["JUDGE_MIX"] = (
                    sealed["plan_canonical_sha256"]["JUDGE_MIX"],
                    sealed["plan_canonical_sha256"]["WIKI_REPLAY"])
            with self.assertRaises(ValueError):
                j2.load_j2_calibration(path, sha, "WIKI_REPLAY", sealed)

    def test_changed_evidence_and_wiki_prefix_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, _, path, sha, sealed = self.fixture(tmp)
            changed = copy.deepcopy(sealed)
            changed["source"]["wiki"]["row_token_hashes"][0] = "0" * 64
            with self.assertRaises(ValueError):
                j2.load_j2_calibration(path, sha, "WIKI_REPLAY", changed)
            changed = copy.deepcopy(sealed)
            changed["plans"]["JUDGE_MIX"]["row_token_hashes"][0] = "0" * 64
            with self.assertRaises(ValueError):
                j2.load_j2_calibration(path, sha, "JUDGE_MIX", changed)
            changed = copy.deepcopy(sealed)
            changed["plans"]["JUDGE_MIX"]["row_token_hashes"][64] = "0" * 64
            with self.assertRaises(ValueError):
                j2.load_j2_calibration(path, sha, "JUDGE_MIX", changed)

    def test_invalid_ids_and_shape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad in (True, 1.0, -1, j2.VOCAB_SIZE):
                plan, _ = make_plan()
                plan["WIKI_REPLAY"][0][0] = bad
                path, sha = write_plan(root, plan)
                sealed = make_sealed(plan, sha)
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        j2.load_j2_calibration(path, sha, "WIKI_REPLAY", sealed)
            plan, _ = make_plan()
            plan["WIKI_REPLAY"][0] = plan["WIKI_REPLAY"][0][:-1]
            path, sha = write_plan(root, plan)
            sealed = make_sealed(plan, sha)
            with self.assertRaises(ValueError):
                j2.load_j2_calibration(path, sha, "WIKI_REPLAY", sealed)

    def test_schema_template_is_invented(self):
        template = j2.provenance_template()
        self.assertEqual(template["schema"], j2.SCHEMA)
        self.assertEqual(len(template["source"]["wiki"]["row_token_hashes"]), 128)
        self.assertEqual(len(template["source"]["judge_prefix"]["row_token_hashes"]), 64)
        self.assertEqual(j2.PROVENANCE_SCHEMA["vocab_size"], 151936)
        self.assertNotEqual(template["source"]["wiki"]["sha256"], "real-evidence")


if __name__ == "__main__":
    unittest.main()
