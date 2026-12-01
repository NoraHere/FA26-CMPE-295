import hashlib
import json
import os
import socket
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

import state_schema as schema
import state_storage as storage
import journal_controller as jc

SHAPE = (1, 1)
NAME = "layer0"
KEYS = (f"a::{NAME}", f"m::{NAME}", f"v::{NAME}")


def _zeros():
    return {k: np.zeros(SHAPE, dtype="<f4") for k in KEYS}


def _state():
    return {f"a::{NAME}": np.full(SHAPE, 0.5, dtype="<f4"),
            f"m::{NAME}": np.full(SHAPE, 0.1, dtype="<f4"),
            f"v::{NAME}": np.zeros(SHAPE, dtype="<f4")}


def _fixture(tmp):
    allowed = Path(tmp) / "allowed"
    allowed.mkdir()
    trial = allowed / "trial"
    schedule = [f"item-{i}" for i in range(1200)]
    schedule_sha = schema._schedule_sha(schedule)[0]
    parent = {NAME: np.full(SHAPE, 0.5, dtype="<f2")}
    bounds = {NAME: {"L16": np.full(SHAPE, 0.48, dtype="<f2"),
                     "U16": np.full(SHAPE, 0.52, dtype="<f2"),
                     "alo": np.zeros(SHAPE, dtype="<f4"),
                     "ahi": np.full(SHAPE, 0.6, dtype="<f4"),
                     "a0": np.zeros(SHAPE, dtype="<f4")}}
    keys = KEYS
    context = {
        "schema": "j3-state-storage-context-v1", "version": 1,
        "run_id": "run-invented", "trial_id": "trial-invented",
        "program": schema.PROGRAMS[0],
        "state_schema": {k: list(SHAPE) for k in keys},
        "bindings": {k: hashlib.sha256(k.encode()).hexdigest()
                     for k in storage.BINDING_KEYS},
        "parent_raw_hashes": {k: hashlib.sha256(parent[NAME].tobytes()).hexdigest() for k in keys},
        "bound_raw_hashes": {k: {n: hashlib.sha256(v.tobytes()).hexdigest()
                                 for n, v in bounds[NAME].items()} for k in keys},
    }
    context["bindings"]["schedule"] = schedule_sha
    init_state = schema.validate_state(_zeros(), expected_schema=context["state_schema"],
                                       initial=True)
    init = {"run_id": context["run_id"], "trial_id": context["trial_id"],
            "claim": "0" * 64, "program": context["program"],
            "initial_state_hash": init_state["state_digest"],
            "schedule_ids": schedule, "schedule_sha256": schedule_sha}
    source_packet = allowed / "parent.safetensors"
    save_file({NAME: parent[NAME]}, str(source_packet))
    return allowed, trial, context, init, parent, bounds, source_packet


def _packet(path):
    save_file({NAME: np.full(SHAPE, 0.505, dtype="<f2")}, str(path))


def _grad(digest):
    return {"state_digest": digest, "grads": {f"a::{NAME}": None}}


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        (self.allowed, self.trial, self.context, self.init,
         self.parent, self.bounds, self.source_packet) = _fixture(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _create(self):
        c, receipt = jc.JournalController.create(
            self.trial, self.allowed, self.context, self.init, self.parent,
            self.bounds, self.source_packet, _grad(self.init["initial_state_hash"]))
        self.assertEqual(receipt["status"], "INITIALIZED")
        self.assertFalse(receipt["ready_for_fit"])
        return c

    def _run_update(self, c, update, prev_state):
        offset = 8 * (update - 1)
        positions = list(range(offset, offset + 8))
        ids = [c.init["schedule_ids"][(offset + j) % 1200] for j in range(8)]
        c.begin(update, prev_state, offset, offset % 1200, positions, ids)
        for micro in range(8):
            c.forward_start(update, micro, positions[micro], ids[micro], 0)
            c.backward_start(update, micro, positions[micro], ids[micro])
            c.backward_done(update, micro, positions[micro], ids[micro], True, True)
        c.regularizer_start(update)
        c.regularizer_done(update)
        c.step_start(update)
        packet = self.trial / "incoming" / f"u{update:03d}.safetensors"
        _packet(packet)
        arrays = _state()
        digest = schema.validate_state(arrays, expected_schema=self.context["state_schema"])["state_digest"]
        c.step_done(update, digest, storage._sha_file(packet))
        receipt = c.publish_and_commit(update, arrays, packet, _grad(digest))
        self.assertEqual(receipt["status"], "COMMITTED")
        return digest

    def test_normal_init_two_updates_inspect(self):
        c = self._create()
        self.assertTrue((self.trial / "published" / "000.manifest.json").is_file())
        d1 = self._run_update(c, 1, self.init["initial_state_hash"])
        d2 = self._run_update(c, 2, d1)
        self.assertEqual(d2, d1)
        info = c.inspect()
        self.assertEqual(info["committed"], 2)
        self.assertEqual(info["status"], "INSPECTED")
        self.assertFalse(info["ready_for_fit"])
        self.assertIsNone(info["orphan"])
        self.assertTrue((self.trial / "published" / "001.manifest.json").is_file())
        self.assertTrue((self.trial / "published" / "002.manifest.json").is_file())
        self.assertFalse((self.trial / "published" / "002.commit.json").exists())

    def test_invalid_mutations_leave_journal_unchanged(self):
        c = self._create()
        before = c.journal_bytes
        with self.assertRaises(jc.JournalError):
            c.begin(2, self.init["initial_state_hash"], 8, 8,
                    list(range(8, 16)), c.init["schedule_ids"][8:16])
        self.assertEqual(c.journal_bytes, before)
        with self.assertRaises(jc.JournalError):
            c.forward_start(1, True, 0, c.init["schedule_ids"][0], 0)
        self.assertEqual(c.journal_bytes, before)
        c.begin(1, self.init["initial_state_hash"], 0, 0,
                list(range(8)), c.init["schedule_ids"][:8])
        after_begin = c.journal_bytes
        c.forward_start(1, 0, 0, c.init["schedule_ids"][0], 0)
        after_forward = c.journal_bytes
        with self.assertRaises(jc.JournalError):
            c.forward_start(1, 0, 0, c.init["schedule_ids"][0], 0)
        self.assertEqual(c.journal_bytes, after_forward)
        with self.assertRaises(jc.JournalError):
            c._append("UNKNOWN", {})
        self.assertEqual(c.journal_bytes, after_forward)
        self.assertGreater(len(after_begin), len(before))

    def test_stale_second_handle_and_claim_tamper(self):
        c1 = self._create()
        c2 = jc.JournalController.open(self.trial, self.allowed, self.parent, self.bounds)
        c1.begin(1, self.init["initial_state_hash"], 0, 0,
                 list(range(8)), c1.init["schedule_ids"][:8])
        with self.assertRaises(jc.StaleHandle):
            c2.begin(1, self.init["initial_state_hash"], 0, 0,
                     list(range(8)), c2.init["schedule_ids"][:8])
        claim = json.loads((self.trial / "claim.json").read_text())
        claim["pid"] = os.getpid() + 1
        (self.trial / "claim.json").write_text(json.dumps(claim))
        with self.assertRaises(jc.JournalError):
            c1.forward_start(1, 0, 0, c1.init["schedule_ids"][0], 0)

    def test_framing_rejects_torn_hash_noncanonical_duplicate_oversize(self):
        raw = b'{"a":1}'
        good = struct.pack("<Q", len(raw)) + hashlib.sha256(raw).digest() + raw
        with tempfile.NamedTemporaryFile(delete=False) as f:
            p = Path(f.name)
        try:
            p.write_bytes(good[:-1])
            with self.assertRaises(jc.JournalError):
                jc._read_journal(p)
            bad_hash = struct.pack("<Q", len(raw)) + b"\x00" * 32 + raw
            p.write_bytes(bad_hash)
            with self.assertRaises(jc.JournalError):
                jc._read_journal(p)
            noncanonical = b'{"a": 1}'
            p.write_bytes(struct.pack("<Q", len(noncanonical)) +
                          hashlib.sha256(noncanonical).digest() + noncanonical)
            with self.assertRaises(jc.JournalError):
                jc._read_journal(p)
            duplicate = b'{"a":1,"a":2}'
            p.write_bytes(struct.pack("<Q", len(duplicate)) +
                          hashlib.sha256(duplicate).digest() + duplicate)
            with self.assertRaises(jc.JournalError):
                jc._read_journal(p)
            p.write_bytes(struct.pack("<Q", jc.FRAME_CAP + 1) + b"\x00" * 32)
            with self.assertRaises(jc.JournalError):
                jc._read_journal(p)
        finally:
            p.unlink(missing_ok=True)

    def test_fake_commit_rejected_by_manifest_join(self):
        c = self._create()
        offset = 0
        c.begin(1, self.init["initial_state_hash"], 0, 0,
                list(range(8)), c.init["schedule_ids"][:8])
        for micro in range(8):
            c.forward_start(1, micro, micro, c.init["schedule_ids"][micro], 0)
            c.backward_start(1, micro, micro, c.init["schedule_ids"][micro])
            c.backward_done(1, micro, micro, c.init["schedule_ids"][micro], True, True)
        c.regularizer_start(1); c.regularizer_done(1); c.step_start(1)
        arrays = _state()
        digest = schema.validate_state(arrays, expected_schema=self.context["state_schema"])["state_digest"]
        c.step_done(1, digest, "1" * 64)
        before = c.journal_bytes
        with self.assertRaises(jc.JournalError):
            c._append("COMMIT", {
                "update": 1, "manifest_sha256": "2" * 64, "state_digest": digest,
                "completed_examples": 8, "regularizer_updates": 1,
                "optimizer_updates": 1, "next_offset": 8})
        self.assertEqual(c.journal_bytes, before)

    def test_publish_without_commit_is_orphan_hold(self):
        c = self._create()
        c.begin(1, self.init["initial_state_hash"], 0, 0,
                list(range(8)), c.init["schedule_ids"][:8])
        for micro in range(8):
            c.forward_start(1, micro, micro, c.init["schedule_ids"][micro], 0)
            c.backward_start(1, micro, micro, c.init["schedule_ids"][micro])
            c.backward_done(1, micro, micro, c.init["schedule_ids"][micro], True, True)
        c.regularizer_start(1); c.regularizer_done(1); c.step_start(1)
        packet = self.trial / "incoming" / "orphan.safetensors"
        _packet(packet)
        arrays = _state()
        digest = schema.validate_state(arrays, expected_schema=self.context["state_schema"])["state_digest"]
        c.step_done(1, digest, storage._sha_file(packet))
        def crash(stage):
            if stage == "after_publish_before_commit":
                raise RuntimeError("injected after publish")
        c.hooks = crash
        with self.assertRaises(RuntimeError):
            c.publish_and_commit(1, arrays, packet, _grad(digest))
        self.assertTrue((self.trial / "published" / "001.manifest.json").is_file())
        self.assertFalse(any(r["kind"] == "COMMIT" for r in c.records))
        c.hooks = None
        info = c.inspect()
        self.assertEqual(info["orphan"]["update"], 1)
        self.assertFalse(info["ready_for_fit"])

    def test_corrupt_latest_no_older_fallback(self):
        c = self._create()
        d1 = self._run_update(c, 1, self.init["initial_state_hash"])
        self._run_update(c, 2, d1)
        (self.trial / "published" / "002.manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(jc.JournalError):
            c.inspect()
        self.assertTrue((self.trial / "published" / "001.manifest.json").is_file())

    def test_poison_on_uncertain_frame(self):
        c = self._create()
        before = c.journal_bytes
        def crash(stage):
            if stage == "after_frame_write_before_fsync":
                raise RuntimeError("injected crash")
        c.hooks = crash
        with self.assertRaises(RuntimeError):
            c.begin(1, self.init["initial_state_hash"], 0, 0,
                    list(range(8)), c.init["schedule_ids"][:8])
        self.assertTrue((self.trial / "journal.POISON").is_file())
        self.assertEqual(c.journal_bytes, before)
        with self.assertRaises(jc.JournalPoisoned):
            jc.JournalController.open(self.trial, self.allowed, self.parent, self.bounds)

    def test_normal_256_final_proof_write_once(self):
        c = self._create()
        prev = self.init["initial_state_hash"]
        for update in range(1, 257):
            prev = self._run_update(c, update, prev)
        info = c.inspect()
        self.assertEqual(info["committed"], 256)
        proof = c.final_proof()
        self.assertEqual(proof["status"], "FINAL_256_PROVEN")
        self.assertFalse(proof["ready_for_fit"])
        self.assertEqual(len(proof["manifest_sha256"]), 257)
        self.assertTrue((self.trial / "final_proof.json").is_file())
        with self.assertRaises(FileExistsError):
            c.final_proof()


if __name__ == "__main__":
    unittest.main()
