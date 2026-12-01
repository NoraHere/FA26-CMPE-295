import hashlib
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path

import state_schema as schema
import continuation as c
import recovery_controller as rc
import handoff
import retirement
import composite
import test_journal_controller as normal_fixtures


def _init():
    ids = [f"item-{i}" for i in range(1200)]
    return {"run_id": "run", "trial_id": "trial", "claim": "1" * 64,
            "program": schema.PROGRAMS[0], "initial_state_hash": "0" * 64,
            "schedule_ids": ids, "schedule_sha256": schema._schedule_sha(ids)[0]}


def _base(seq, prev, kind, init, **payload):
    rec = {"seq": seq, "prev": prev, "run_id": init["run_id"],
           "trial_id": init["trial_id"], "claim": init["claim"],
           "utc": "2026-01-01T00:00:00+00:00", "kind": kind}
    rec.update(payload)
    return rec


def _chain(records, init):
    prev = "0" * 64
    for i, rec in enumerate(records, 1):
        rec["seq"] = i
        rec["prev"] = prev
        prev = schema._sha(rec)


def _v1(init, complete=True, orphan=False):
    records = [_base(1, "0" * 64, "INIT", init, state_hash=init["initial_state_hash"],
                     program=init["program"])]
    prev = schema._sha(records[-1])
    records.append(_base(2, prev, "BEGIN", init, update=1, prev_state_hash=init["initial_state_hash"],
                         offset=0, mod_offset=0, positions=list(range(8)),
                         item_ids=init["schedule_ids"][:8]))
    prev = schema._sha(records[-1])
    for micro in range(8):
        records.append(_base(len(records) + 1, prev, "FORWARD_START", init, update=1,
                             microbatch=micro, position=micro, item_id=init["schedule_ids"][micro],
                             recomputes=0))
        prev = schema._sha(records[-1])
        if complete or orphan:
            records.append(_base(len(records) + 1, prev, "BACKWARD_START", init, update=1,
                                 microbatch=micro, position=micro, item_id=init["schedule_ids"][micro]))
            prev = schema._sha(records[-1])
            records.append(_base(len(records) + 1, prev, "BACKWARD_DONE", init, update=1,
                                 microbatch=micro, position=micro, item_id=init["schedule_ids"][micro],
                                 both_suffixes_complete=True, finite=True))
            prev = schema._sha(records[-1])
        else:
            break
    if complete or orphan:
        records.append(_base(len(records) + 1, prev, "REGULARIZER_START", init, update=1)); prev = schema._sha(records[-1])
        records.append(_base(len(records) + 1, prev, "REGULARIZER_DONE", init, update=1)); prev = schema._sha(records[-1])
        records.append(_base(len(records) + 1, prev, "STEP_START", init, update=1)); prev = schema._sha(records[-1])
        records.append(_base(len(records) + 1, prev, "STEP_DONE", init, update=1,
                             state_hash="a" * 64, s16_packet_sha256="b" * 64)); prev = schema._sha(records[-1])
        if complete:
            records.append(_base(len(records) + 1, prev, "COMMIT", init, update=1,
                                 manifest_sha256="c" * 64, state_digest="a" * 64,
                                 completed_examples=8, regularizer_updates=1,
                                 optimizer_updates=1, next_offset=8))
    return records


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.init = _init()

    def tearDown(self):
        self.tmp.cleanup()

    def _segment(self, records, name="seg.frames"):
        path = self.dir / name
        path.write_bytes(b"".join(c._frame(r) for r in records))
        return c.read_segment(path, self.init), path

    def _dead(self):
        return {"job_id": "job", "host": "host", "pid": 123,
                "start_identity": "boot:1", "terminal_sha256": "d" * 64,
                "exit_status": 1}

    def _resume(self, segment, mode, orphan=None):
        if mode == "RESTART_BEFORE_BW":
            prev_state = self.init["initial_state_hash"]
        else:
            prev_state = "a" * 64
        return c.make_resume(segment, self.init, mode=mode, new_claim="2" * 64,
                             new_pid=os.getpid(), new_host=socket.gethostname(),
                             segment_id="v2-a",
                             init_sha256="0" * 64, context_sha256="0" * 64,
                             numerical_spec_sha256="0" * 64,
                             source_bundle_sha256="0" * 64,
                             dead_writer=self._dead(),
                             previous_manifest_sha256="c" * 64,
                             previous_state_hash=prev_state, orphan=orphan)

    def test_continue_and_restart_and_orphan(self):
        seg, _ = self._segment(_v1(self.init))
        self.assertEqual(c.classify_predecessor(seg), "CONTINUE_COMMITTED")
        r = self._resume(seg, "CONTINUE_COMMITTED")
        state = c.replay_v2([r], self.init, r)
        self.assertEqual(state["committed"], 1)
        self.assertEqual(state["actual_bw_done"], 8)
        r7 = dict(r)
        r7["dead_writer_exit_status"] = 7
        c._validate_resume(r7, self.init)

        seg2, _ = self._segment(_v1(self.init, complete=False), "restart.frames")
        self.assertEqual(c.classify_predecessor(seg2), "RESTART_BEFORE_BW")
        r2 = self._resume(seg2, "RESTART_BEFORE_BW")
        s2 = c.replay_v2([r2], self.init, r2)
        self.assertEqual(s2["committed"], 0)
        self.assertEqual(s2["forward_starts"], 1)
        self.assertEqual(s2["actual_bw_starts"], 0)

        seg3, _ = self._segment(_v1(self.init, complete=False, orphan=True), "orphan.frames")
        self.assertEqual(c.classify_predecessor(seg3), "ORPHAN_COMMIT")
        orphan = {"update": 1, "manifest_sha256": "c" * 64, "state_digest": "a" * 64,
                  "step_done_record_sha256": "e" * 64, "journal_prefix_sha256": "f" * 64,
                  "packet_sha256": "b" * 64}
        r3 = self._resume(seg3, "ORPHAN_COMMIT", orphan=orphan)
        s3 = c.replay_v2([r3], self.init, r3)
        self.assertEqual(s3["committed"], 1)
        self.assertEqual(s3["actual_bw_done"], 8)

    def test_mode_mismatch_and_torn_tail_preserved(self):
        seg, _ = self._segment(_v1(self.init, complete=False), "restart.frames")
        with self.assertRaises(ValueError):
            self._resume(seg, "CONTINUE_COMMITTED")
        path = self.dir / "restart.frames"
        path.write_bytes(path.read_bytes() + b"torn")
        seg2 = c.read_segment(path, self.init)
        self.assertGreater(seg2["torn_tail_length"], 0)
        self.assertEqual(seg2["valid_prefix"] + seg2["torn_tail"], path.read_bytes())

    def test_retirement_and_composite(self):
        intent = {"schema": "j3-retirement-v2", "seq": 1, "prev": "0" * 64,
                  "claim": "2" * 64, "utc": "2026-01-01T00:00:00+00:00",
                  "kind": "RETIRE_INTENT", "target_update": 1,
                  "target_state_path": "objects/x/state.safetensors",
                  "target_state_sha256": "a" * 64,
                  "anchor_manifest_sha256": "b" * 64, "anchor_state_digest": "a" * 64,
                  "newest_k_manifest_sha256": "c" * 64,
                  "newest_k1_manifest_sha256": "d" * 64,
                  "target_device": 1, "target_inode": 2, "target_nlink": 1,
                  "target_manifest_path": "published/001.manifest.json",
                  "target_manifest_sha256": "e" * 64,
                  "newest_k_state_path": "objects/k/state.safetensors",
                  "newest_k_state_sha256": "f" * 64,
                  "newest_k_packet_sha256": "1" * 64,
                  "newest_k1_state_path": "objects/k1/state.safetensors",
                  "newest_k1_state_sha256": "2" * 64,
                  "newest_k1_packet_sha256": "3" * 64,
                  "verified_before_retirement": True}
        retired = {**intent, "seq": 2, "prev": schema._sha(intent),
                   "kind": "RETIRED"}
        out = c.retirement_records_validate([intent, retired], "2" * 64)
        self.assertTrue(out["retired"])
        with self.assertRaises(ValueError):
            c.retirement_records_validate([retired], "2" * 64)
        wrong = dict(retired)
        wrong["target_state_sha256"] = "9" * 64
        with self.assertRaises(ValueError):
            c.retirement_records_validate([intent, wrong], "2" * 64)
        with self.assertRaises(NotImplementedError):
            c.composite_final_proof([], [], {}, {}, "a" * 64)

    def test_v2_publish_read_roundtrip(self):
        import numpy as np
        from safetensors.numpy import save_file
        seg, path = self._segment(_v1(self.init))
        resume = self._resume(seg, "CONTINUE_COMMITTED")
        dummy = self.dir / "previous.manifest.json"
        dummy.write_text("{}", encoding="utf-8")
        resume["previous_manifest_sha256"] = hashlib.sha256(dummy.read_bytes()).hexdigest()
        context = {"schema": "j3-state-storage-context-v1", "version": 1,
                   "run_id": "run", "trial_id": "trial", "program": schema.PROGRAMS[0],
                   "state_schema": {"a::x": [1, 1], "m::x": [1, 1], "v::x": [1, 1]},
                   "bindings": {k: "0" * 64 for k in ("parent_model", "model_filemap", "packed_frozen",
                                                       "bounds_packet", "bounds_payload", "endpoint_proof",
                                                       "schedule", "fit_targets", "code_bundle",
                                                       "runtime_profile", "numerical_spec")},
                   "parent_raw_hashes": {}, "bound_raw_hashes": {}}
        parent = {"x": np.full((1, 1), 0.5, dtype="<f2")}
        bounds = {"x": {"L16": np.full((1, 1), 0.48, dtype="<f2"),
                        "U16": np.full((1, 1), 0.52, dtype="<f2"),
                        "alo": np.zeros((1, 1), dtype="<f4"),
                        "ahi": np.full((1, 1), 0.6, dtype="<f4"),
                        "a0": np.zeros((1, 1), dtype="<f4")}}
        for k in context["state_schema"]:
            name = k.split("::", 1)[1]
            context["parent_raw_hashes"][k] = hashlib.sha256(parent[name].tobytes()).hexdigest()
            context["bound_raw_hashes"][k] = {n: hashlib.sha256(v.tobytes()).hexdigest()
                                               for n, v in bounds[name].items()}
        context["bindings"]["schedule"] = self.init["schedule_sha256"]
        resume["context_sha256"] = hashlib.sha256(c._canonical(context)).hexdigest()
        root = path.parent / "recovery" / "v2-a"
        s = rc.Successor.create(root, path, self.init, resume, context=context)
        arrays = {k: np.zeros((1, 1), dtype="<f4") for k in context["state_schema"]}
        digest = schema.validate_state(arrays, expected_schema=context["state_schema"])["state_digest"]
        s.append("BEGIN", {"update": 2, "prev_state_hash": "a" * 64, "offset": 8,
                           "mod_offset": 8, "positions": list(range(8, 16)),
                           "item_ids": self.init["schedule_ids"][8:16]})
        for micro in range(8):
            s.append("FORWARD_START", {"update": 2, "microbatch": micro, "position": 8 + micro,
                                       "item_id": self.init["schedule_ids"][8 + micro], "recomputes": 0})
            s.append("BACKWARD_START", {"update": 2, "microbatch": micro, "position": 8 + micro,
                                        "item_id": self.init["schedule_ids"][8 + micro]})
            s.append("BACKWARD_DONE", {"update": 2, "microbatch": micro, "position": 8 + micro,
                                       "item_id": self.init["schedule_ids"][8 + micro],
                                       "both_suffixes_complete": True, "finite": True})
        s.append("REGULARIZER_START", {"update": 2})
        s.append("REGULARIZER_DONE", {"update": 2})
        s.append("STEP_START", {"update": 2})
        packet = self.dir / "packet.safetensors"
        save_file({"x": np.full((1, 1), 0.5, dtype="<f2")}, str(packet))
        s.append("STEP_DONE", {"update": 2, "state_hash": digest,
                               "s16_packet_sha256": hashlib.sha256(packet.read_bytes()).hexdigest()})
        grad = {"state_digest": digest, "grads": {"a::x": None}}
        rec = rc.publish_snapshot(root, 2, arrays, packet, context, parent, bounds, grad,
                                  previous_manifest_path=dummy)
        self.assertEqual(rec["status"], "PUBLISHED_V2_ONLY")
        got = rc.read_snapshot(root, 2, context, parent, bounds, previous_manifest_path=dummy)
        self.assertEqual(got["state_digest"], digest)
        s.append("COMMIT", {"update": 2, "manifest_sha256": rec["manifest_sha256"],
                            "state_digest": digest, "completed_examples": 16,
                            "regularizer_updates": 2, "optimizer_updates": 2,
                            "next_offset": 16})
        s.append("BEGIN", {"update": 3, "prev_state_hash": digest, "offset": 16,
                           "mod_offset": 16, "positions": list(range(16, 24)),
                           "item_ids": self.init["schedule_ids"][16:24]})
        for micro in range(8):
            s.append("FORWARD_START", {"update": 3, "microbatch": micro, "position": 16 + micro,
                                       "item_id": self.init["schedule_ids"][16 + micro], "recomputes": 0})
            s.append("BACKWARD_START", {"update": 3, "microbatch": micro, "position": 16 + micro,
                                        "item_id": self.init["schedule_ids"][16 + micro]})
            s.append("BACKWARD_DONE", {"update": 3, "microbatch": micro, "position": 16 + micro,
                                       "item_id": self.init["schedule_ids"][16 + micro],
                                       "both_suffixes_complete": True, "finite": True})
        s.append("REGULARIZER_START", {"update": 3}); s.append("REGULARIZER_DONE", {"update": 3})
        s.append("STEP_START", {"update": 3})
        packet3 = self.dir / "packet3.safetensors"
        save_file({"x": np.full((1, 1), 0.5, dtype="<f2")}, str(packet3))
        s.append("STEP_DONE", {"update": 3, "state_hash": digest,
                               "s16_packet_sha256": hashlib.sha256(packet3.read_bytes()).hexdigest()})
        rec3 = rc.publish_snapshot(root, 3, arrays, packet3, context, parent, bounds, grad)
        self.assertEqual(rec3["status"], "PUBLISHED_V2_ONLY")
        got3 = rc.read_snapshot(root, 3, context, parent, bounds)
        self.assertEqual(got3["state_digest"], digest)
        bad_context = dict(context)
        bad_context["run_id"] = "other"
        with self.assertRaises(ValueError):
            rc.read_snapshot(root, 3, bad_context, parent, bounds)
        m3 = json.loads((root / "published" / "003.manifest.json").read_text(encoding="utf-8"))
        (root / m3["paths"]["stored_scales"]).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            rc.read_snapshot(root, 3, context, parent, bounds)

    def test_terminal_handoff_proof(self):
        expected = {"job_id": "job", "host": "host", "pid": 123,
                    "start_identity": "boot:1"}
        raw = {"schema": handoff.LOCAL_SCHEMA, "job_id": "job", "host": "host",
               "pid": 123, "start_identity": "boot:1", "boot_id": "boot",
               "supervisor_pid": os.getpid(), "wait_status": "exited", "exit_code": 1,
               "signal": None, "terminated": True,
               "observed_utc": "2026-01-01T00:00:00+00:00",
               "stdout_sha256": "a" * 64, "stderr_sha256": "b" * 64}
        path = self.dir / "wait.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        parsed = handoff.parse_local_record(path.read_bytes())
        self.assertEqual(parsed["exit_code"], 1)
        with self.assertRaises(ValueError):
            handoff.verify_local_terminal(path, expected, {})
        with self.assertRaises(ValueError):
            handoff.verify_local_terminal(path, expected, {
                "capture_token": "0" * 64})
        raw["terminated"] = False
        path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(ValueError):
            handoff.parse_local_record(path.read_bytes())
        raw["terminated"] = True
        raw["pid"] = 999
        path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(ValueError):
            handoff.verify_local_terminal(path, expected, {
                "method": "os.waitpid", "supervisor_pid": os.getpid(),
                "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    def test_actual_normal_three_four_retirement_pairs(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            c = case._create()
            prev = c.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(c, u, prev)
            ctl = retirement.RetirementController(case.trial)
            i1 = ctl.intent_from_journal(1, c.init, case.context, case.parent, case.bounds)
            target1 = case.trial / i1["target_state_path"]
            ctl.retire()
            self.assertFalse(target1.exists())
            self.assertTrue((case.trial / "published" / "001.manifest.json").is_file())
            prev = case._run_update(c, 4, prev)
            i2 = ctl.intent_from_journal(2, c.init, case.context, case.parent, case.bounds)
            target2 = case.trial / i2["target_state_path"]
            ctl.retire()
            self.assertFalse(target2.exists())
            self.assertTrue((case.trial / "published" / "002.manifest.json").is_file())
            self.assertEqual(len(ctl.reconcile()), 4)
        finally:
            case.tearDown()

    def test_retirement_preunlink_rejects_corrupt_newest_and_objects_symlink(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            c = case._create()
            prev = c.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(c, u, prev)
            ctl = retirement.RetirementController(case.trial)
            i1 = ctl.intent_from_journal(1, c.init, case.context, case.parent, case.bounds)
            target1 = case.trial / i1["target_state_path"]
            m3 = json.loads((case.trial / "published" / "003.manifest.json").read_text())
            newest = case.trial / m3["paths"]["state"]
            backup = newest.read_bytes()
            newest.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                ctl.retire()
            self.assertTrue(target1.exists())
            newest.write_bytes(backup)
            relocated = case.trial / "relocated-objects"
            (case.trial / "objects").rename(relocated)
            (case.trial / "objects").symlink_to(relocated, target_is_directory=True)
            with self.assertRaises(ValueError):
                ctl.retire()
            self.assertTrue(target1.exists())
        finally:
            case.tearDown()

    def test_retirement_preunlink_rejects_nested_object_symlink_and_manifest_edit(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            c = case._create()
            prev = c.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(c, u, prev)
            ctl = retirement.RetirementController(case.trial)
            i1 = ctl.intent_from_journal(1, c.init, case.context, case.parent, case.bounds)
            target1 = case.trial / i1["target_state_path"]
            original_parent = target1.parent
            relocated = case.trial / "relocated-target-object"
            original_parent.rename(relocated)
            original_parent.symlink_to(relocated, target_is_directory=True)
            with self.assertRaises(ValueError):
                ctl.retire()
            self.assertTrue(target1.exists())
        finally:
            case.tearDown()

    def test_retirement_preunlink_rejects_newest_manifest_edit(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            c = case._create()
            prev = c.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(c, u, prev)
            ctl = retirement.RetirementController(case.trial)
            i1 = ctl.intent_from_journal(1, c.init, case.context, case.parent, case.bounds)
            target1 = case.trial / i1["target_state_path"]
            mp = case.trial / "published" / "003.manifest.json"
            mo = json.loads(mp.read_text())
            mo["completed_examples"] = 999
            mp.write_text(json.dumps(mo))
            with self.assertRaises(ValueError):
                ctl.retire()
            self.assertTrue(target1.exists())
        finally:
            case.tearDown()

    def test_composite_actual_three_plus_v2_partial_and_manifest_corruption(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            ctl = case._create()
            prev = ctl.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(ctl, u, prev)
            d3 = prev
            old = case.trial / "journal.frames"
            seg = c.read_segment(old, ctl.init)
            self.assertEqual(seg["segment_id"], "v1")
            m3 = case.trial / "published" / "003.manifest.json"
            resume = c.make_resume(
                seg, ctl.init, mode="CONTINUE_COMMITTED", new_claim="4" * 64,
                new_pid=os.getpid(), new_host=socket.gethostname(), segment_id="v2-a",
                init_sha256=hashlib.sha256(c._canonical(ctl.init)).hexdigest(),
                context_sha256=hashlib.sha256(c._canonical(case.context)).hexdigest(),
                numerical_spec_sha256=case.context["bindings"]["numerical_spec"],
                source_bundle_sha256=case.context["bindings"]["code_bundle"],
                dead_writer={"job_id": "j", "host": "h", "pid": 123,
                             "start_identity": "boot:1", "terminal_sha256": "d" * 64,
                             "exit_status": 7},
                previous_manifest_sha256=hashlib.sha256(m3.read_bytes()).hexdigest(),
                previous_state_hash=d3)
            self.assertEqual(resume["predecessor_segment_id"], "v1")
            succ = rc.Successor.create(case.trial / "recovery" / "v2-a", old,
                                       ctl.init, resume, case.context)
            ids = [ctl.init["schedule_ids"][(24 + j) % 1200] for j in range(8)]
            succ.append("BEGIN", {"update": 4, "prev_state_hash": d3, "offset": 24,
                                  "mod_offset": 24, "positions": list(range(24, 32)),
                                  "item_ids": ids})
            for micro in range(8):
                succ.append("FORWARD_START", {"update": 4, "microbatch": micro,
                                              "position": 24 + micro, "item_id": ids[micro],
                                              "recomputes": 0})
                succ.append("BACKWARD_START", {"update": 4, "microbatch": micro,
                                               "position": 24 + micro, "item_id": ids[micro]})
                succ.append("BACKWARD_DONE", {"update": 4, "microbatch": micro,
                                              "position": 24 + micro, "item_id": ids[micro],
                                              "both_suffixes_complete": True, "finite": True})
            succ.append("REGULARIZER_START", {"update": 4})
            succ.append("REGULARIZER_DONE", {"update": 4})
            succ.append("STEP_START", {"update": 4})
            packet = case.trial / "incoming" / "u004.safetensors"
            normal_fixtures._packet(packet)
            arrays = normal_fixtures._state()
            digest = schema.validate_state(arrays, expected_schema=case.context["state_schema"])["state_digest"]
            succ.append("STEP_DONE", {"update": 4, "state_hash": digest,
                                      "s16_packet_sha256": hashlib.sha256(packet.read_bytes()).hexdigest()})
            receipt = rc.publish_snapshot(succ.root, 4, arrays, packet, case.context,
                                          case.parent, case.bounds,
                                          normal_fixtures._grad(digest), previous_manifest_path=m3)
            succ.append("COMMIT", {"update": 4, "manifest_sha256": receipt["manifest_sha256"],
                                   "state_digest": digest, "completed_examples": 32,
                                   "regularizer_updates": 4, "optimizer_updates": 4,
                                   "next_offset": 32})
            self.assertEqual(c.read_segment(succ.segment_path, ctl.init)["segment_id"], "v2-a")
            proof = composite.read_composite([case.trial, succ.root], ctl.init,
                                             case.context, case.parent, case.bounds,
                                             expected_source_bundle_sha256=case.context["bindings"]["code_bundle"],
                                             expected_numerical_spec_sha256=case.context["bindings"]["numerical_spec"])
            self.assertEqual(proof["status"], "INCOMPLETE")
            self.assertEqual(proof["committed"], 4)
            self.assertEqual(proof["updates"], [1, 2, 3, 4])
            self.assertFalse(proof["complete"])
            mo = json.loads(m3.read_text())
            mo["completed_examples"] = 999
            m3.write_text(json.dumps(mo))
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial, succ.root], ctl.init,
                                         case.context, case.parent, case.bounds)
        finally:
            case.tearDown()

    def test_composite_actual_retired_history_two_pairs(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            ctl = case._create()
            prev = ctl.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(ctl, u, prev)
            m1 = json.loads((case.trial / "published" / "001.manifest.json").read_text())
            target1 = case.trial / m1["paths"]["state"]
            rctl = retirement.RetirementController(case.trial)
            rctl.intent_from_journal(1, ctl.init, case.context, case.parent, case.bounds)
            rctl.retire()
            proof = composite.read_composite([case.trial], ctl.init, case.context,
                                             case.parent, case.bounds)
            self.assertEqual(proof["status"], "INCOMPLETE")
            self.assertEqual(proof["committed"], 3)
            retired = [m for e in proof["epochs"] for m in e["manifests"] if m.get("retired")]
            self.assertEqual([m["update"] for m in retired], [1])
            self.assertEqual(retired[0]["payload_status"], "HISTORICALLY_VERIFIED_RETIRED")
            self.assertFalse(target1.exists())
            prev = case._run_update(ctl, 4, prev)
            rctl.intent_from_journal(2, ctl.init, case.context, case.parent, case.bounds)
            rctl.retire()
            proof = composite.read_composite([case.trial], ctl.init, case.context,
                                             case.parent, case.bounds)
            self.assertEqual(proof["committed"], 4)
            retired = [m for e in proof["epochs"] for m in e["manifests"] if m.get("retired")]
            self.assertEqual([m["update"] for m in retired], [1, 2])
            self.assertEqual(proof["retirement_pairs"], 2)
            for u in (0, 3, 4):
                self.assertTrue((case.trial / "published" / f"{u:03d}.manifest.json").is_file())
        finally:
            case.tearDown()

    def test_composite_retirement_receipt_tamper_rejects(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            ctl = case._create()
            prev = ctl.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(ctl, u, prev)
            m1 = json.loads((case.trial / "published" / "001.manifest.json").read_text())
            m3p = case.trial / "published" / "003.manifest.json"
            rctl = retirement.RetirementController(case.trial)
            rctl.intent_from_journal(1, ctl.init, case.context, case.parent, case.bounds)
            rctl.retire()
            target_manifest = case.trial / "published" / "001.manifest.json"
            packet = case.trial / m1["paths"]["stored_scales"]
            m1_before, m3_before, packet_before = target_manifest.read_bytes(), m3p.read_bytes(), packet.read_bytes()
            target_manifest.write_text("{}")
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial], ctl.init, case.context, case.parent, case.bounds)
            target_manifest.write_bytes(m1_before)
            packet.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial], ctl.init, case.context, case.parent, case.bounds)
            packet.write_bytes(packet_before)
            m3p.write_text("{}")
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial], ctl.init, case.context, case.parent, case.bounds)
            m3p.write_bytes(m3_before)
            rp = case.trial / "retirement.frames"
            before = rp.read_bytes()
            records = retirement._read(rp)
            for rec in records:
                rec["target_state_sha256"] = "9" * 64
            rp.write_bytes(b"".join(c._frame(r) for r in records))
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial], ctl.init, case.context, case.parent, case.bounds)
            rp.write_bytes(before)
            records = retirement._read(rp)
            for rec in records:
                rec["claim"] = "8" * 64
            rp.write_bytes(b"".join(c._frame(r) for r in records))
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial], ctl.init, case.context, case.parent, case.bounds)
            rp.write_bytes(before)
        finally:
            case.tearDown()

    def test_composite_actual_orphan_adopts_one_commit_then_update2(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            ctl = case._create()
            class Stop(Exception):
                pass
            def hook(event):
                if event == "after_publish_before_commit":
                    raise Stop()
            ctl.hooks = hook
            with self.assertRaises(Stop):
                case._run_update(ctl, 1, ctl.init["initial_state_hash"])
            old = case.trial / "journal.frames"
            seg = c.read_segment(old, ctl.init)
            self.assertEqual(c.classify_predecessor(seg), "ORPHAN_COMMIT")
            m1p = case.trial / "published" / "001.manifest.json"
            m1 = json.loads(m1p.read_text())
            step = next(r for r in seg["records"] if r.get("kind") == "STEP_DONE" and r.get("update") == 1)
            prefix = seg["records"][:seg["records"].index(step) + 1]
            orphan = {"update": 1, "manifest_sha256": hashlib.sha256(m1p.read_bytes()).hexdigest(),
                      "state_digest": m1["state_digest"],
                      "step_done_record_sha256": c._sha(step),
                      "journal_prefix_sha256": c._sha(prefix),
                      "packet_sha256": m1["s16_packet_sha256"]}
            resume = c.make_resume(
                seg, ctl.init, mode="ORPHAN_COMMIT", new_claim="5" * 64,
                new_pid=os.getpid(), new_host=socket.gethostname(), segment_id="v2-orphan",
                init_sha256=hashlib.sha256(c._canonical(ctl.init)).hexdigest(),
                context_sha256=hashlib.sha256(c._canonical(case.context)).hexdigest(),
                numerical_spec_sha256=case.context["bindings"]["numerical_spec"],
                source_bundle_sha256=case.context["bindings"]["code_bundle"],
                dead_writer={"job_id": "j", "host": "h", "pid": 123,
                             "start_identity": "fixture-only", "terminal_sha256": "d" * 64,
                             "exit_status": 7},
                previous_manifest_sha256=orphan["manifest_sha256"],
                previous_state_hash=m1["state_digest"], orphan=orphan)
            succ = rc.Successor.create(case.trial / "recovery" / "v2-orphan", old,
                                       ctl.init, resume, case.context)
            proof = composite.read_composite([case.trial, succ.root], ctl.init, case.context,
                                             case.parent, case.bounds)
            self.assertEqual(proof["status"], "INCOMPLETE")
            self.assertEqual(proof["committed"], 1)
            self.assertEqual(proof["updates"], [1])
            ids = [ctl.init["schedule_ids"][(8 + j) % 1200] for j in range(8)]
            succ.append("BEGIN", {"update": 2, "prev_state_hash": m1["state_digest"],
                                  "offset": 8, "mod_offset": 8,
                                  "positions": list(range(8, 16)), "item_ids": ids})
            for micro in range(8):
                succ.append("FORWARD_START", {"update": 2, "microbatch": micro,
                                              "position": 8 + micro, "item_id": ids[micro],
                                              "recomputes": 0})
                succ.append("BACKWARD_START", {"update": 2, "microbatch": micro,
                                               "position": 8 + micro, "item_id": ids[micro]})
                succ.append("BACKWARD_DONE", {"update": 2, "microbatch": micro,
                                              "position": 8 + micro, "item_id": ids[micro],
                                              "both_suffixes_complete": True, "finite": True})
            succ.append("REGULARIZER_START", {"update": 2})
            succ.append("REGULARIZER_DONE", {"update": 2})
            succ.append("STEP_START", {"update": 2})
            packet = case.trial / "incoming" / "u002-orphan.safetensors"
            normal_fixtures._packet(packet)
            arrays = normal_fixtures._state()
            digest = schema.validate_state(arrays, expected_schema=case.context["state_schema"])["state_digest"]
            succ.append("STEP_DONE", {"update": 2, "state_hash": digest,
                                      "s16_packet_sha256": hashlib.sha256(packet.read_bytes()).hexdigest()})
            receipt = rc.publish_snapshot(succ.root, 2, arrays, packet, case.context,
                                          case.parent, case.bounds,
                                          normal_fixtures._grad(digest), previous_manifest_path=m1p)
            succ.append("COMMIT", {"update": 2, "manifest_sha256": receipt["manifest_sha256"],
                                   "state_digest": digest, "completed_examples": 16,
                                   "regularizer_updates": 2, "optimizer_updates": 2,
                                   "next_offset": 16})
            proof = composite.read_composite([case.trial, succ.root], ctl.init, case.context,
                                             case.parent, case.bounds)
            self.assertEqual(proof["committed"], 2)
            self.assertEqual(proof["updates"], [1, 2])
            self.assertEqual(proof["epochs"][1]["mode"], "ORPHAN_COMMIT")
            m2 = json.loads((succ.root / "published" / "002.manifest.json").read_text())
            published_packet = succ.root / m2["paths"]["stored_scales"]
            published_packet.write_bytes(b"corrupt-published-packet")
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial, succ.root], ctl.init, case.context,
                                         case.parent, case.bounds)
        finally:
            case.tearDown()

    def test_composite_rejects_consistently_reframed_commit_hash(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            ctl = case._create()
            prev = ctl.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(ctl, u, prev)
            path = case.trial / "journal.frames"
            records = c.read_segment(path, ctl.init)["records"]
            previous = "0" * 64
            for i, rec in enumerate(records, 1):
                if rec.get("kind") == "COMMIT" and rec.get("update") == 1:
                    rec["manifest_sha256"] = "9" * 64
                rec["seq"] = i
                rec["prev"] = previous
                previous = schema._sha(rec)
            path.write_bytes(b"".join(c._frame(r) for r in records))
            c.read_segment(path, ctl.init)
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial], ctl.init, case.context,
                                         case.parent, case.bounds)
        finally:
            case.tearDown()

    def test_composite_missing_retired_state_without_authority_rejects(self):
        case = normal_fixtures.JournalTests()
        case.setUp()
        try:
            ctl = case._create()
            prev = ctl.init["initial_state_hash"]
            for u in (1, 2, 3):
                prev = case._run_update(ctl, u, prev)
            m1 = json.loads((case.trial / "published" / "001.manifest.json").read_text())
            target = case.trial / m1["paths"]["state"]
            target.unlink()
            with self.assertRaises(ValueError):
                composite.read_composite([case.trial], ctl.init, case.context,
                                         case.parent, case.bounds)
        finally:
            case.tearDown()

    def test_physical_retirement_intent_delete_retired(self):
        root = self.dir / "run"
        obj = root / "objects" / "old"
        obj.mkdir(parents=True)
        state = obj / "state.safetensors"
        state.write_bytes(b"old-optimizer")
        packet = obj / "stored-scales.safetensors"
        packet.write_bytes(b"keep-packet")
        (root / "claim.json").write_text(json.dumps({
            "token": "2" * 64, "pid": os.getpid(), "host": socket.gethostname()}))
        (root / "context.json").write_text("{}")
        manifests = {}
        for update in (1, 2, 3):
            p = root / f"{update:03d}.manifest.json"
            p.write_text(json.dumps({
                "update": update, "state_digest": "a" * 64,
                "state_file_sha256": hashlib.sha256(state.read_bytes()).hexdigest(),
                "paths": {"state": "objects/old/state.safetensors"}}))
            manifests[update] = p
        anchor = root / "anchor.json"
        anchor.write_text(json.dumps({
            "schema": "j3-retire-anchor-v1", "update": 3, "kind": "COMMIT",
            "manifest_sha256": hashlib.sha256(manifests[3].read_bytes()).hexdigest(),
            "state_sha256": "a" * 64}))
        ctl = retirement.RetirementController(root)
        with self.assertRaises(ValueError):
            ctl.intent(1, anchor, manifests[3], manifests[2], manifests[1])
        self.assertTrue(state.exists())
        self.assertTrue(packet.is_file())

    def test_hpc_actual_sacct_parser(self):
        raw = ("JobID|User|State|ExitCode|ElapsedRaw|AllocTRES|NodeList\n"
               "112991|SJSU_ID|COMPLETED|0:0|69|billing=4,cpu=4,gres/gpu=1,mem=8G,node=1|cs003\n")
        accounting = self.dir / "sacct.txt"
        accounting.write_text(raw, encoding="utf-8")
        prov = {"schema": "j3-hpc-root-provenance-v1", "job_id": "112991",
                "host": "cs003", "raw_sha256": hashlib.sha256(accounting.read_bytes()).hexdigest(),
                "captured_by": "root-collector", "observed_utc": "2026-01-01T00:00:00+00:00"}
        provenance = self.dir / "prov.json"
        provenance.write_text(json.dumps(prov), encoding="utf-8")
        pin = hashlib.sha256(provenance.read_bytes()).hexdigest()
        expected = {"job_id": "112991", "host": "cs003", "pid": 123,
                    "start_identity": "sealed-start"}
        proof = handoff.verify_hpc_terminal(accounting, expected, provenance, pin)
        self.assertEqual(proof["exit_status"], "COMPLETED")
        self.assertEqual(proof["exit_code"], 0)
        with self.assertRaises(ValueError):
            handoff.verify_hpc_terminal(accounting, expected, provenance, "0" * 64)
        bad = raw.replace("112991|", "112990|")
        accounting.write_text(bad, encoding="utf-8")
        with self.assertRaises(ValueError):
            handoff.verify_hpc_terminal(accounting, expected, provenance, pin)

    def test_successor_create_append_and_predecessor_growth(self):
        seg, path = self._segment(_v1(self.init))
        resume = self._resume(seg, "CONTINUE_COMMITTED")
        root = path.parent / "recovery" / "v2-a"
        s = rc.Successor.create(root, path, self.init, resume)
        self.assertTrue((root / "claim.json").is_file())
        rec = s.append("BEGIN", {"update": 2, "prev_state_hash": "a" * 64,
                                 "offset": 8, "mod_offset": 8,
                                 "positions": list(range(8, 16)),
                                 "item_ids": self.init["schedule_ids"][8:16]})
        self.assertEqual(rec["kind"], "BEGIN")
        with self.assertRaises(FileExistsError):
            rc.Successor.create(root, path, self.init, resume)
        alt = dict(resume)
        alt["segment_id"] = "v2-b"
        alt["new_claim"] = "3" * 64
        with self.assertRaises(FileExistsError):
            rc.Successor.create(path.parent / "recovery" / "v2-b", path, self.init, alt)
        path.write_bytes(path.read_bytes() + b"growth")
        with self.assertRaises(ValueError):
            s.append("FORWARD_START", {"update": 2, "microbatch": 0,
                                       "position": 8, "item_id": self.init["schedule_ids"][8],
                                       "recomputes": 0})


if __name__ == "__main__":
    unittest.main()
