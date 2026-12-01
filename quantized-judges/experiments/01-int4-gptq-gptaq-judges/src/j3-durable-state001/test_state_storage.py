import hashlib
import json
import os
import socket
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
from safetensors.numpy import load_file, save_file

import state_schema as schema
import state_storage as storage

SHAPE = (2, 2)
NAME = "layer0"
KEYS = (f"a::{NAME}", f"m::{NAME}", f"v::{NAME}")


def _sha_bytes(v):
    return hashlib.sha256(v.tobytes()).hexdigest()


def _zeros():
    return {k: np.zeros(SHAPE, dtype="<f4") for k in KEYS}


def _state(a_value=0.5, m_value=0.1, v_value=0.0):
    return {f"a::{NAME}": np.full(SHAPE, a_value, dtype="<f4"),
            f"m::{NAME}": np.full(SHAPE, m_value, dtype="<f4"),
            f"v::{NAME}": np.full(SHAPE, v_value, dtype="<f4")}


def _fixture(root):
    root = Path(root)
    allowed = root / "allowed"
    allowed.mkdir()
    trial = allowed / "trial"
    schedule = [f"item-{i}" for i in range(1200)]
    schedule_sha = schema._schedule_sha(schedule)[0]
    parent = np.full(SHAPE, 0.5, dtype="<f2")
    bounds = {NAME: {
        "L16": np.full(SHAPE, 0.48, dtype="<f2"),
        "U16": np.full(SHAPE, 0.52, dtype="<f2"),
        "alo": np.zeros(SHAPE, dtype="<f4"),
        "ahi": np.full(SHAPE, 0.6, dtype="<f4"),
        "a0": np.zeros(SHAPE, dtype="<f4")}}
    parent_hashes = {k: _sha_bytes(parent) for k in KEYS}
    bound_hashes = {k: {n: _sha_bytes(v) for n, v in bounds[NAME].items()} for k in KEYS}
    bindings = {k: hashlib.sha256(k.encode()).hexdigest() for k in storage.BINDING_KEYS}
    bindings["schedule"] = schedule_sha
    context = {"schema": "j3-state-storage-context-v1", "version": 1,
               "run_id": "run-invented", "trial_id": "trial-invented",
               "program": schema.PROGRAMS[0], "state_schema": {k: list(SHAPE) for k in KEYS},
               "bindings": bindings, "parent_raw_hashes": parent_hashes,
               "bound_raw_hashes": bound_hashes}
    claim = hashlib.sha256(b"invented-claim").hexdigest()
    init_state = schema.validate_state(_zeros(), expected_schema=context["state_schema"],
                                       initial=True)
    init = {"run_id": context["run_id"], "trial_id": context["trial_id"],
            "claim": claim, "program": context["program"],
            "initial_state_hash": init_state["state_digest"],
            "schedule_ids": schedule, "schedule_sha256": schedule_sha}
    storage.initialize_store(trial, context, allowed)
    (trial / "incoming").mkdir()
    claim_obj = {"run_id": init["run_id"], "trial_id": init["trial_id"],
                 "program": init["program"], "token": claim,
                 "pid": os.getpid(), "host": socket.gethostname(),
                 "job_id": "invented-job"}
    (trial / "claim.json").write_text(json.dumps(claim_obj), encoding="utf-8")
    return allowed, trial, context, init, parent, bounds


def _packet(path, value):
    save_file({NAME: np.full(SHAPE, value, dtype="<f2")}, str(path))


def _base(seq, prev, kind, init, **payload):
    rec = {"seq": seq, "prev": prev, "run_id": init["run_id"],
           "trial_id": init["trial_id"], "claim": init["claim"],
           "utc": datetime.now(timezone.utc).isoformat(), "kind": kind}
    rec.update(payload)
    return rec


def _append(records, rec):
    records.append(rec)
    return schema._sha(rec)


def _update_records(records, init, update, prev_state, packet_sha, state_hash):
    prev = schema._sha(records[-1])
    offset = 8 * (update - 1)
    ids = [init["schedule_ids"][(offset + j) % 1200] for j in range(8)]
    positions = list(range(offset, offset + 8))
    prev = _append(records, _base(len(records) + 1, prev, "BEGIN", init,
                                  update=update, prev_state_hash=prev_state,
                                  offset=offset, mod_offset=offset % 1200,
                                  positions=positions, item_ids=ids))
    for micro in range(8):
        for kind in ("FORWARD_START", "BACKWARD_START", "BACKWARD_DONE"):
            payload = {"update": update, "microbatch": micro,
                       "position": positions[micro], "item_id": ids[micro]}
            if kind == "FORWARD_START":
                payload["recomputes"] = 0
            if kind == "BACKWARD_DONE":
                payload.update(both_suffixes_complete=True, finite=True)
            prev = _append(records, _base(len(records) + 1, prev, kind, init, **payload))
    prev = _append(records, _base(len(records) + 1, prev, "REGULARIZER_START", init,
                                  update=update))
    prev = _append(records, _base(len(records) + 1, prev, "REGULARIZER_DONE", init,
                                  update=update))
    prev = _append(records, _base(len(records) + 1, prev, "STEP_START", init,
                                  update=update))
    _append(records, _base(len(records) + 1, prev, "STEP_DONE", init,
                           update=update, state_hash=state_hash,
                           s16_packet_sha256=packet_sha))
    return records


def _commit(records, init, update, manifest_sha, state_hash):
    prev = schema._sha(records[-1])
    _append(records, _base(len(records) + 1, prev, "COMMIT", init,
                           update=update, manifest_sha256=manifest_sha,
                           state_digest=state_hash, completed_examples=8 * update,
                           regularizer_updates=update, optimizer_updates=update,
                           next_offset=8 * update))


def _grad_receipt(state_hash):
    return {"state_digest": state_hash,
            "grads": {f"a::{NAME}": None}}


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        (self.allowed, self.trial, self.context, self.init,
         self.parent, self.bounds) = _fixture(self.tmp.name)
        self.incoming = self.trial / "incoming"
        self.records = []
        prev = "0" * 64
        _append(self.records, _base(1, prev, "INIT", self.init,
                                    state_hash=self.init["initial_state_hash"],
                                    program=self.init["program"]))

    def tearDown(self):
        self.tmp.cleanup()

    def _publish0(self):
        packet = self.incoming / "u000.safetensors"
        _packet(packet, 0.5)
        init_state = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"],
                                           initial=True)
        receipt = storage.publish_snapshot(
            self.trial, 0, _zeros(), packet, self.records, self.init,
            {NAME: self.parent}, self.bounds,
            _grad_receipt(init_state["state_digest"]), self.allowed)
        self.assertEqual(receipt["status"], "PUBLISHED_ONLY")
        self.assertFalse(receipt["ready_for_fit"])
        return receipt

    def _publish1(self):
        self._publish0()
        packet = self.incoming / "u001.safetensors"
        _packet(packet, 0.505)
        arrays = _state()
        digest = schema.validate_state(arrays, expected_schema=self.context["state_schema"])["state_digest"]
        _update_records(self.records, self.init, 1,
                        self.init["initial_state_hash"],
                        storage._sha_file(packet), digest)
        receipt = storage.publish_snapshot(
            self.trial, 1, arrays, packet, self.records, self.init,
            {NAME: self.parent}, self.bounds, _grad_receipt(digest), self.allowed)
        self.assertEqual(receipt["status"], "PUBLISHED_ONLY")
        return receipt, packet, arrays, digest

    def _publish2(self):
        receipt1, _, _, digest1 = self._publish1()
        _commit(self.records, self.init, 1, receipt1["manifest_sha256"], digest1)
        packet = self.incoming / "u002.safetensors"
        _packet(packet, 0.51)
        arrays = _state(a_value=0.52, m_value=0.2)
        digest = schema.validate_state(arrays, expected_schema=self.context["state_schema"])["state_digest"]
        _update_records(self.records, self.init, 2, digest1,
                        storage._sha_file(packet), digest)
        receipt = storage.publish_snapshot(
            self.trial, 2, arrays, packet, self.records, self.init,
            {NAME: self.parent}, self.bounds, _grad_receipt(digest), self.allowed)
        self.assertEqual(receipt["status"], "PUBLISHED_ONLY")
        return receipt, packet, arrays, digest

    def test_valid_init_step1_step2_and_readback(self):
        receipt, packet, arrays, digest = self._publish2()
        source_state = {k: v.copy() for k, v in arrays.items()}
        source_packet = packet.read_bytes()
        got = storage.read_snapshot(self.trial, 2, {NAME: self.parent}, self.bounds)
        self.assertEqual(got["state_digest"], digest)
        self.assertEqual(got["status"], "PUBLISHED_ONLY")
        self.assertFalse(got["ready_for_fit"])
        self.assertTrue(got["commit_pending"])
        self.assertEqual(packet.read_bytes(), source_packet)
        for k in arrays:
            self.assertTrue(np.array_equal(arrays[k], source_state[k]))
        self.assertTrue((self.trial / "published" / "000.manifest.json").is_file())
        self.assertTrue((self.trial / "published" / "001.manifest.json").is_file())
        self.assertTrue((self.trial / "published" / "002.manifest.json").is_file())
        self.assertFalse((self.trial / "published" / "002.commit.json").exists())

    def test_duplicate_final_never_overwrites(self):
        self._publish0()
        final = self.trial / "published" / "000.manifest.json"
        before = final.read_bytes()
        packet = self.incoming / "dup.safetensors"
        _packet(packet, 0.5)
        with self.assertRaises(FileExistsError):
            storage.publish_snapshot(
                self.trial, 0, _zeros(), packet, self.records, self.init,
                {NAME: self.parent}, self.bounds,
                _grad_receipt(schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]),
                self.allowed)
        self.assertEqual(final.read_bytes(), before)

    def test_previous_state_mismatch_rejected(self):
        self._publish0()
        packet = self.incoming / "u001.safetensors"
        _packet(packet, 0.505)
        arrays = _state()
        digest = schema.validate_state(arrays, expected_schema=self.context["state_schema"])["state_digest"]
        _update_records(self.records, self.init, 1, "1" * 64,
                        storage._sha_file(packet), digest)
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, 1, arrays, packet, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)

    def test_step_done_state_hash_mismatch_rejected(self):
        self._publish0()
        packet = self.incoming / "u001.safetensors"
        _packet(packet, 0.505)
        arrays = _state()
        digest = schema.validate_state(arrays, expected_schema=self.context["state_schema"])["state_digest"]
        _update_records(self.records, self.init, 1,
                        self.init["initial_state_hash"], storage._sha_file(packet), digest)
        self.records[-1]["state_hash"] = "2" * 64
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, 1, arrays, packet, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)

    def test_wrong_update_type_rejected(self):
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, True, _zeros(), self.incoming / "x",
                                     self.records, self.init, {NAME: self.parent},
                                     self.bounds, _grad_receipt("0" * 64), self.allowed)

    def test_grad_receipt_rejected(self):
        packet = self.incoming / "u000.safetensors"
        _packet(packet, 0.5)
        digest = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]
        bad = {"state_digest": digest, "grads": {f"a::{NAME}": np.zeros(SHAPE, dtype="<f4")}}
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, 0, _zeros(), packet, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     bad, self.allowed)

    def test_step0_packet_modified_rejected(self):
        packet = self.incoming / "u000.safetensors"
        _packet(packet, 0.51)
        digest = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, 0, _zeros(), packet, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)

    def test_wrong_packet_dtype_and_nonowned_incoming_rejected(self):
        digest = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]
        packet = self.incoming / "u000.safetensors"
        save_file({NAME: np.full(SHAPE, 0.5, dtype="<f4")}, str(packet))
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, 0, _zeros(), packet, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)
        outside = Path(self.tmp.name) / "outside.safetensors"
        _packet(outside, 0.5)
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, 0, _zeros(), outside, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)

    def test_incoming_symlink_rejected(self):
        target = Path(self.tmp.name) / "target.safetensors"
        _packet(target, 0.5)
        link = self.incoming / "link.safetensors"
        link.symlink_to(target)
        digest = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, 0, _zeros(), link, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)

    def test_bad_context_and_claim_rejected(self):
        packet = self.incoming / "u000.safetensors"
        _packet(packet, 0.5)
        digest = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]
        claim_path = self.trial / "claim.json"
        claim = json.loads(claim_path.read_text())
        claim["pid"] = os.getpid() + 1
        claim_path.write_text(json.dumps(claim))
        with self.assertRaises(ValueError):
            storage.publish_snapshot(self.trial, 0, _zeros(), packet, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)

    def test_context_schedule_mismatch_rejected(self):
        packet = self.incoming / "u000.safetensors"
        _packet(packet, 0.5)
        ctx = json.loads((self.trial / "context.json").read_text())
        ctx["bindings"]["schedule"] = "0" * 64
        (self.trial / "context.json").write_text(json.dumps(ctx), encoding="utf-8")
        digest = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]
        with self.assertRaisesRegex(ValueError, "source context differs"):
            storage.publish_snapshot(self.trial, 0, _zeros(), packet, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)

    def test_readback_detects_corruption_no_fallback(self):
        _, _, _, digest = self._publish2()
        state_path = None
        manifest = json.loads((self.trial / "published" / "002.manifest.json").read_text())
        state_path = self.trial / manifest["paths"]["state"]
        state_path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            storage.read_snapshot(self.trial, 2, {NAME: self.parent}, self.bounds)
        self.assertFalse((self.trial / "published" / "002.commit.json").exists())

    def test_readback_detects_s16_context_and_manifest_corruption(self):
        self._publish2()
        manifest = json.loads((self.trial / "published" / "002.manifest.json").read_text())
        packet = self.trial / manifest["paths"]["stored_scales"]
        packet.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            storage.read_snapshot(self.trial, 2, {NAME: self.parent}, self.bounds)

    def test_readback_detects_context_corruption(self):
        self._publish2()
        ctx = json.loads((self.trial / "context.json").read_text())
        ctx["bindings"]["schedule"] = "1" * 64
        (self.trial / "context.json").write_text(json.dumps(ctx), encoding="utf-8")
        with self.assertRaises(ValueError):
            storage.read_snapshot(self.trial, 2, {NAME: self.parent}, self.bounds)

    def test_readback_detects_manifest_corruption(self):
        self._publish2()
        (self.trial / "published" / "002.manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            storage.read_snapshot(self.trial, 2, {NAME: self.parent}, self.bounds)

    def test_readback_rejects_self_consistent_bad_counter(self):
        self._publish2()
        final = self.trial / "published" / "002.manifest.json"
        m = json.loads(final.read_text())
        m["completed_examples"] = 15
        final.write_text(json.dumps(m), encoding="utf-8")
        with self.assertRaises(ValueError):
            storage.read_snapshot(self.trial, 2, {NAME: self.parent}, self.bounds)

    def test_crash_hook_preserves_object_no_commit(self):
        packet = self.incoming / "u000.safetensors"
        _packet(packet, 0.5)
        digest = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]
        with self.assertRaises(RuntimeError):
            storage.publish_snapshot(
                self.trial, 0, _zeros(), packet, self.records, self.init,
                {NAME: self.parent}, self.bounds, _grad_receipt(digest),
                self.allowed, hooks=lambda stage: (_ for _ in ()).throw(RuntimeError("crash")))
        self.assertFalse((self.trial / "published" / "000.manifest.json").exists())
        objects = list((self.trial / "objects").iterdir())
        self.assertEqual(len(objects), 1)
        self.assertTrue((objects[0] / "state.safetensors").is_file())

    def test_lost_link_reply_preserves_marker_and_observation(self):
        packet = self.incoming / "u000.safetensors"
        _packet(packet, 0.5)
        digest = schema.validate_state(_zeros(), expected_schema=self.context["state_schema"], initial=True)["state_digest"]
        real_link = os.link
        calls = []
        def link_then_timeout(src, dst, **kwargs):
            calls.append((src, dst))
            real_link(src, dst, **kwargs)
            raise TimeoutError("injected lost reply")
        with mock.patch.object(storage.os, "link", side_effect=link_then_timeout):
            with self.assertRaises(RuntimeError):
                storage.publish_snapshot(
                    self.trial, 0, _zeros(), packet, self.records, self.init,
                    {NAME: self.parent}, self.bounds, _grad_receipt(digest),
                    self.allowed)
        self.assertEqual(len(calls), 1)
        self.assertTrue((self.trial / "published" / "000.manifest.json").is_file())
        objects = list((self.trial / "objects").iterdir())
        self.assertEqual(len(objects), 1)
        self.assertTrue((objects[0] / "failure-observation.json").is_file())
        self.assertFalse((self.trial / "published" / "000.commit.json").exists())

    def test_negative_zero_state_rejected(self):
        packet = self.incoming / "u000.safetensors"
        _packet(packet, 0.5)
        arrays = _zeros()
        arrays[f"a::{NAME}"][0, 0] = np.float32(-0.0)
        # Negative zero is legal for a non-initial raw state, but not for step 0.
        digest = schema.validate_state(arrays, expected_schema=self.context["state_schema"],
                                       initial=False)["state_digest"]
        with self.assertRaisesRegex(ValueError, "initial state must be exact positive zero"):
            storage.publish_snapshot(self.trial, 0, arrays, packet, self.records,
                                     self.init, {NAME: self.parent}, self.bounds,
                                     _grad_receipt(digest), self.allowed)


if __name__ == "__main__":
    unittest.main()
