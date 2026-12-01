import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import durable_state as ds


def bindings():
    return {k: ("%064x" % i) for i, k in enumerate(
        ("run", "trial", "program", "parent", "packed", "bounds",
         "schedule", "fit", "code", "runtime", "profile", "numerical"), 1)}


def arrays(value=0.0):
    return {"a": np.full((2, 3), value, dtype=np.float32),
            "m": np.zeros((2, 3), dtype=np.float32),
            "v": np.zeros((2, 3), dtype=np.float32)}


def make(root):
    return ds.create_trial(root, "run1", "trial1", "C_ADAM_0001", bindings(),
                           arrays(), [f"i{i}" for i in range(1200)],
                           job_id="1", pid=2, host="h")


def run_update(w, k, value):
    w.begin_update(k)
    for i in range(8):
        w.forward_start(i)
        w.backward_start(i)
        w.backward_done(i, "0" * 64)
    w.regularizer_start(); w.regularizer_done()
    w.step_start()
    arr = arrays(value)
    w.step_done(ds._state_hash(arr))
    return w.publish_complete(k, arr, "1" * 64, {"ok": True})


class DurableTest(unittest.TestCase):
    def test_complete_commit_inspect_and_second_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "trial"
            w = make(root)
            out = run_update(w, 1, 0.5)
            self.assertEqual(out["status"], "COMMITTED")
            self.assertEqual(ds.inspect(root)["status"], "COMMITTED")
            self.assertEqual(ds.inspect(root)["update"], 1)
            with self.assertRaises(ds.DurableError):
                w._append("FORWARD_START", update=1, microbatch=9)
            claim = json.loads((root / "claim.json").read_text())
            claim["token"] = "f" * 64
            (root / "claim.json").write_text(json.dumps(claim))
            with self.assertRaises(ds.DurableError):
                w.forward_start(0)

    def test_order_and_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "trial"
            w = make(root)
            with self.assertRaises(ds.DurableError):
                w.publish_complete(1, arrays(), "1" * 64, {})
            w.begin_update(1)
            w.forward_start(0); w.backward_start(0)
            with self.assertRaises(ds.DurableError):
                w.publish_complete(1, arrays(), "1" * 64, {})
            with self.assertRaises(ds.DurableError):
                w.begin_update(2)
            self.assertEqual(ds.inspect(root)["status"], "UNCOMMITTED")

    def test_reconcile_requires_proof_and_retire(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "trial"
            w = make(root)
            run_update(w, 1, 0.1)
            run_update(w, 2, 0.2)
            run_update(w, 3, 0.3)
            self.assertEqual(ds.retire_old(root, 3)["status"], "RETIRED")
            self.assertFalse((root / "states/001.safetensors").exists())
            with self.assertRaises(ds.DurableError):
                ds.reconcile(root, False)
            proof = {"old_claim_sha256": "1" * 64,
                     "handoff_record_sha256": "2" * 64}
            self.assertEqual(ds.reconcile(root, proof)["status"],
                             "TECHNICALLY_INCOMPLETE")


if __name__ == "__main__":
    unittest.main()
