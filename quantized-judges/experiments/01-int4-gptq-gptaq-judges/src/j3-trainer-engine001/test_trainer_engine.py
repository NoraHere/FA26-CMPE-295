import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch

import journal_controller
import state_schema as schema
import trainer_engine as te

ROOT = Path(os.environ["J3_CODE_ROOT"]).resolve()
MODEL = ROOT / "refs" / "j3-trainer-invented-model009b"
INPUTS = ROOT / "refs" / "j3-trainer-invented009"


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.allowed = Path(self.tmp.name) / "allowed"
        self.allowed.mkdir()
        self.root = self.allowed / "trial"
        self.provider = te.ToyProvider(MODEL, INPUTS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_actual_update_committed_and_retained(self):
        tr = te.Trainer(self.provider, self.root, self.allowed)
        ctl = tr.create(MODEL / "parent-scales.safetensors")
        self.assertEqual(ctl.inspect()["committed"], 0)
        before = {n: p.detach().clone() for n, p in self.provider.a.items()}
        out = tr.update(1, "C_ADAM_0003")
        self.assertEqual(out["status"], "COMMITTED")
        self.assertEqual(tr.rows_done, 8)
        self.assertTrue((self.root / "published" / "001.manifest.json").is_file())
        self.assertTrue((self.root / "published" / "000.manifest.json").is_file())
        changed = any(not torch.equal(before[n], self.provider.a[n]) for n in before)
        self.assertTrue(changed)
        state = schema.replay(journal_controller._read_journal(self.root / "journal.frames")[1],
                              ctl.init)
        self.assertEqual(state["committed"], 1)
        self.assertEqual(state["actual_bw_done"], 8)
        self.assertEqual(state["regularizer_done"], 1)
        self.assertEqual(state["step_done"], 1)
        self.assertEqual(ctl.inspect()["committed"], 1)
        self.assertEqual(ctl.inspect()["status"], "INSPECTED")
        receipts = sorted((self.root / "work").glob("*.json"))
        self.assertEqual(len(receipts), 8)
        for path in receipts:
            r = json.loads(path.read_text())
            self.assertEqual(r["phase"], "COMPLETED")
            self.assertEqual(r["suffix_callbacks"], 2)
            self.assertEqual(r["forward_calls"], [2, 2])
            self.assertEqual(r["recompute_calls"], [2, 2])
        with self.assertRaises(ValueError):
            tr.export()
        with self.assertRaises(ValueError) as ctx:
            tr.finalize(self.allowed / "partial.safetensors")
        self.assertIn("finalization requires", str(ctx.exception))
        with self.assertRaises(ValueError):
            tr._verify_work()

    def test_cli_preflight_rejects_before_provider_or_root(self):
        base = ["--program", "C_ADAM_0003", "--allowed", str(self.allowed)]
        with self.assertRaises(ValueError):
            te.main(base + ["--root", str(self.root), "--updates", "256"])
        with self.assertRaises(ValueError):
            te.main(base + ["--root", str(self.root), "--updates", "0"])
        self.root.mkdir()
        with self.assertRaises(ValueError):
            te.main(base + ["--root", str(self.root), "--updates", "1"])

    def test_second_update_uses_same_engine_and_packet_chain(self):
        tr = te.Trainer(self.provider, self.root, self.allowed)
        tr.create(MODEL / "parent-scales.safetensors")
        a = tr.update(1, "C_ADAM_0003")
        b = tr.update(2, "C_ADAM_0003")
        self.assertEqual(tr.rows_done, 16)
        self.assertNotEqual(a["state_digest"], b["state_digest"])
        self.assertTrue((self.root / "published" / "002.manifest.json").is_file())
        self.assertEqual(tr.ctl.inspect()["committed"], 2)
        with self.assertRaises(ValueError):
            tr.update(3, "A_COHERENCE_050")
        with self.assertRaises(ValueError):
            tr.finalize(self.allowed / "forged.safetensors")
        with self.assertRaises(ValueError):
            tr.create(MODEL / "parent-scales.safetensors")


if __name__ == "__main__":
    unittest.main()
