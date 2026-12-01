import hashlib
import json
import unittest

import numpy as np

import state_schema as s

CLAIM = "a" * 64
IDS = [f"i{i:04d}" for i in range(1200)]


def schedule_sha(ids):
    expanded = [ids[(8 * t + j) % 1200] for t in range(256) for j in range(8)]
    return hashlib.sha256(json.dumps(expanded, sort_keys=True,
                                     separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def init():
    return {"run_id": "r", "trial_id": "t", "claim": CLAIM,
            "program": "C_ADAM_0001", "initial_state_hash": "1" * 64,
            "schedule_ids": IDS, "schedule_sha256": schedule_sha(IDS)}


def arrays(v=0.0):
    return {"a::toy.scales": np.full((2, 3), v, dtype=np.float32),
            "m::toy.scales": np.zeros((2, 3), dtype=np.float32),
            "v::toy.scales": np.zeros((2, 3), dtype=np.float32)}


class Builder:
    def __init__(self):
        self.records = []
        self.prev = "0" * 64

    def add(self, kind, **payload):
        rec = {"seq": len(self.records) + 1, "prev": self.prev,
               "run_id": "r", "trial_id": "t", "claim": CLAIM,
               "utc": "2026-01-01T00:00:00+00:00", "kind": kind, **payload}
        self.records.append(rec)
        self.prev = s._sha(rec)
        return rec

    def update(self, k, state_hash=None, commit=True):
        state_hash = state_hash or hashlib.sha256(f"s{k}".encode()).hexdigest()
        offset = 8 * (k - 1)
        prev_state = "1" * 64 if k == 1 else hashlib.sha256(f"s{k-1}".encode()).hexdigest()
        ids = [IDS[(offset + j) % 1200] for j in range(8)]
        self.add("BEGIN", update=k, prev_state_hash=prev_state, offset=offset,
                 mod_offset=offset % 1200, positions=list(range(offset, offset + 8)),
                 item_ids=ids)
        for i in range(8):
            self.add("FORWARD_START", update=k, microbatch=i,
                     position=offset + i, item_id=ids[i], recomputes=0)
            self.add("BACKWARD_START", update=k, microbatch=i,
                     position=offset + i, item_id=ids[i])
            self.add("BACKWARD_DONE", update=k, microbatch=i,
                     position=offset + i, item_id=ids[i],
                     both_suffixes_complete=True, finite=True)
        self.add("REGULARIZER_START", update=k)
        self.add("REGULARIZER_DONE", update=k)
        self.add("STEP_START", update=k)
        self.add("STEP_DONE", update=k, state_hash=state_hash, s16_packet_sha256="2" * 64)
        if commit:
            self.add("COMMIT", update=k, manifest_sha256="3" * 64,
                     state_digest=state_hash, completed_examples=8 * k,
                     regularizer_updates=k, optimizer_updates=k,
                     next_offset=8 * k)
        return state_hash


class StateTest(unittest.TestCase):
    def test_state_schema_and_digest(self):
        got = s.validate_state(arrays(), initial=True)
        self.assertEqual(got["initial"], True)
        self.assertEqual(len(got["state_digest"]), 64)
        self.assertEqual(set(got["arrays"]), set(arrays()))
        with self.assertRaises(ValueError):
            s.validate_state(arrays(0.1), initial=True)
        with self.assertRaises(ValueError):
            s.validate_state({**arrays(), "x::toy.scales": np.zeros((2, 3), dtype=np.float32)})
        with self.assertRaises(ValueError):
            s.validate_state({"a::toy.scales": np.zeros((2, 3), dtype=np.float64),
                              "m::toy.scales": np.zeros((2, 3), dtype=np.float32),
                              "v::toy.scales": np.zeros((2, 3), dtype=np.float32)})
        bad = arrays()
        bad["v::toy.scales"][0, 0] = -1
        with self.assertRaises(ValueError):
            s.validate_state(bad)
        negzero = arrays()
        negzero["a::toy.scales"][0, 0] = np.float32(-0.0)
        with self.assertRaises(ValueError):
            s.validate_state(negzero, initial=True)
        exp = {k: list(v.shape) for k, v in arrays().items()}
        with self.assertRaises(ValueError):
            s.validate_state(arrays(), expected_schema={**exp, "a::other": [1, 1]})


class ReplayTest(unittest.TestCase):
    def test_complete_update_and_256_cyclic(self):
        b = Builder()
        b.add("INIT", state_hash="1" * 64, program="C_ADAM_0001")
        b.update(1)
        state = s.replay(b.records, init())
        self.assertEqual(state["phase"], "IDLE")
        self.assertEqual(state["committed"], 1)
        self.assertEqual(state["actual_bw_starts"], 8)
        self.assertEqual(state["actual_bw_done"], 8)
        self.assertIsNone(state["incomplete"])
        self.assertFalse(state["ready_for_fit"])
        b2 = Builder()
        b2.add("INIT", state_hash="1" * 64, program="C_ADAM_0001")
        for k in range(1, 257):
            b2.update(k)
        st = s.replay(b2.records, init())
        self.assertEqual(st["committed"], 256)
        self.assertEqual(st["actual_bw_starts"], 2048)
        self.assertEqual(st["next_offset"], 2048)
        self.assertEqual(len(st["schedule_positions_used"]), 2048)

    def test_partial_classifications_and_invalid_transitions(self):
        b = Builder()
        b.add("INIT", state_hash="1" * 64, program="C_ADAM_0001")
        offset = 0
        ids = IDS[:8]
        b.add("BEGIN", update=1, prev_state_hash="1" * 64, offset=0,
              mod_offset=0, positions=list(range(8)), item_ids=ids)
        self.assertEqual(s.replay(b.records, init())["incomplete"], "BEFORE_FIRST_BW")
        b.add("FORWARD_START", update=1, microbatch=0, position=0,
              item_id=ids[0], recomputes=0)
        b.add("BACKWARD_START", update=1, microbatch=0, position=0, item_id=ids[0])
        self.assertEqual(s.replay(b.records, init())["incomplete"],
                         "POSSIBLY_CONSUMED_STARTED_BW")
        b.add("BACKWARD_DONE", update=1, microbatch=0, position=0, item_id=ids[0],
              both_suffixes_complete=True, finite=True)
        for i in range(1, 8):
            b.add("FORWARD_START", update=1, microbatch=i, position=i,
                  item_id=ids[i], recomputes=0)
            b.add("BACKWARD_START", update=1, microbatch=i, position=i, item_id=ids[i])
            b.add("BACKWARD_DONE", update=1, microbatch=i, position=i, item_id=ids[i],
                  both_suffixes_complete=True, finite=True)
        self.assertEqual(s.replay(b.records, init())["incomplete"],
                         "LOST_GRADIENT_WORK")
        b.add("REGULARIZER_START", update=1)
        b.add("REGULARIZER_DONE", update=1)
        b.add("STEP_START", update=1)
        b.add("STEP_DONE", update=1, state_hash="4" * 64, s16_packet_sha256="5" * 64)
        self.assertEqual(s.replay(b.records, init())["incomplete"],
                         "PUBLISHED_ORPHAN_CHECK_REQUIRED")
        bad = b.records + [dict(b.records[-1])]
        with self.assertRaises(ValueError):
            s.replay(bad, init())

    def test_rechained_adversarial_fields_rejected(self):
        def rechain(records):
            prev = "0" * 64
            for i, rec in enumerate(records):
                rec = dict(rec)
                rec["seq"] = i + 1
                rec["prev"] = prev
                records[i] = rec
                prev = s._sha(rec)
            return records

        b = Builder(); b.add("INIT", state_hash="1" * 64, program="C_ADAM_0001")
        b.update(1)
        # update field on a non-BEGIN event
        bad = [dict(r) for r in b.records]
        idx = next(i for i, r in enumerate(bad) if r["kind"] == "FORWARD_START")
        bad[idx]["update"] = 2
        with self.assertRaises(ValueError):
            s.replay(rechain(bad), init())
        bad = [dict(r) for r in b.records]
        bad[idx]["update"] = True
        with self.assertRaises(ValueError):
            s.replay(rechain(bad), init())
        bad = [dict(r) for r in b.records]
        bad[idx]["update"] = 1.0
        with self.assertRaises(ValueError):
            s.replay(rechain(bad), init())
        bad = [dict(r) for r in b.records]
        beg = next(i for i, r in enumerate(bad) if r["kind"] == "BEGIN")
        bad[beg]["offset"] = False
        with self.assertRaises(ValueError):
            s.replay(rechain(bad), init())
        bad = [dict(r) for r in b.records]
        bad[idx]["position"] = True
        with self.assertRaises(ValueError):
            s.replay(rechain(bad), init())
        bad = [dict(r) for r in b.records]
        bad[0]["utc"] = "2026-01-01T00:00:00+05:00"
        with self.assertRaises(ValueError):
            s.replay(rechain(bad), init())
        with self.assertRaises(ValueError):
            s.validate_state(arrays(), initial=1)
        with self.assertRaises(ValueError):
            s.validate_state(arrays(), expected_schema={
                "a::toy.scales": [True, 3], "m::toy.scales": [2, 3],
                "v::toy.scales": [2, 3]})

    def test_illegal_order_unknown_fields_and_hash(self):
        b = Builder()
        b.add("INIT", state_hash="1" * 64, program="C_ADAM_0001")
        b.update(1)
        bad = [dict(r) for r in b.records]
        bad[2]["kind"] = "UNKNOWN"
        with self.assertRaises(ValueError):
            s.replay(bad, init())
        bad = [dict(r) for r in b.records]
        bad[2]["extra"] = 1
        with self.assertRaises(ValueError):
            s.replay(bad, init())
        bad = [dict(r) for r in b.records]
        bad[2]["prev"] = "f" * 64
        with self.assertRaises(ValueError):
            s.replay(bad, init())
        bad = [dict(r) for r in b.records]
        bad[0]["claim"] = "b" * 64
        with self.assertRaises(ValueError):
            s.replay(bad, init())
        b2 = Builder(); b2.add("INIT", state_hash="1" * 64, program="C_ADAM_0001")
        b2.add("BEGIN", update=1, prev_state_hash="1" * 64, offset=0,
               mod_offset=0, positions=list(range(8)), item_ids=IDS[:8])
        b2.add("BACKWARD_START", update=1, microbatch=0, position=0, item_id=IDS[0])
        with self.assertRaises(ValueError):
            s.replay(b2.records, init())


if __name__ == "__main__":
    unittest.main()
