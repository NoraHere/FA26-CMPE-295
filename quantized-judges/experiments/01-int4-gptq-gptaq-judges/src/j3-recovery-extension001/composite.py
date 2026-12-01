"""Actual-file J3 epoch-chain reader.

The reader starts at an immutable v1 root and follows exactly one authenticated
successor anchor per sealed predecessor.  It deliberately does not require the
original writer PID to be current: historical payloads are checked against the
bytes and hashes recorded at publication time.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

import continuation
import recovery_controller as rc
import retirement
import state_schema as schema
import state_storage as storage

V2_KEYS = rc.V2_MANIFEST_KEYS
V1_KEYS = storage.MANIFEST_KEYS
ZERO = "0" * 64


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha(v):
    return schema._sha(v)


def _safe_file(root, rel):
    return storage._safe_relative(root, rel)


def _no_symlink_ancestors(root, path):
    root = Path(root)
    path = Path(path)
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise ValueError("composite path is not root-relative") from exc
    if any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError("composite path has an invalid component")
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("composite path has a symlink ancestor")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("composite path escapes root")


def _read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing/symlink file: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest(root, update):
    p = Path(root) / "published" / f"{update:03d}.manifest.json"
    _no_symlink_ancestors(root, p)
    return p, _read_json(p)


def _read_v2_snapshot(root, update, context, parent16, bounds, records,
                      previous_manifest_path, first_update, resume):
    root = Path(root)
    mp, manifest = _manifest(root, update)
    if not isinstance(manifest, dict) or set(manifest) != V2_KEYS:
        raise ValueError("v2 manifest fields differ")
    if (manifest["schema"] != "j3-recovery-manifest-v2"
            or manifest["provenance"] != "recovered_v2"
            or manifest["update"] != update
            or manifest["previous_commit"] != update - 1
            or manifest["claim"] != resume["new_claim"]
            or manifest["segment_id"] != resume["segment_id"]
            or manifest["resume_sha256"] != _sha(resume)
            or manifest["predecessor_sha256"] != resume["predecessor_sha256"]):
        raise ValueError("v2 manifest schema/update/claim/segment differs")
    if manifest["context_sha256"] != hashlib.sha256(continuation._canonical(context)).hexdigest():
        raise ValueError("v2 manifest context differs")
    if manifest["source_bundle_sha256"] != resume["source_bundle_sha256"]:
        raise ValueError("v2 manifest source differs")
    if type(manifest["completed_examples"]) is not int or manifest["completed_examples"] != 8 * update:
        raise ValueError("v2 completed examples differ")
    if type(manifest["next_offset"]) is not int or manifest["next_offset"] != 8 * update:
        raise ValueError("v2 next offset differs")
    state_path = _safe_file(root, manifest["paths"]["state"])
    packet_path = _safe_file(root, manifest["paths"]["stored_scales"])
    if state_path.parent != packet_path.parent:
        raise ValueError("v2 payloads are not one object")
    if _sha_file(state_path) != manifest["state_file_sha256"]:
        raise ValueError("v2 state file hash differs")
    if _sha_file(packet_path) != manifest["s16_packet_sha256"]:
        raise ValueError("v2 packet file hash differs")
    arrays = load_file(str(state_path))
    expected = {k: tuple(v) for k, v in context["state_schema"].items()}
    st = schema.validate_state(arrays, expected_schema=expected)
    if st["state_digest"] != manifest["state_digest"]:
        raise ValueError("v2 state digest differs")
    if {k: v["sha256"] for k, v in st["arrays"].items()} != manifest["array_sha256"]:
        raise ValueError("v2 array hashes differ")
    names = storage._parent_bounds(parent16, bounds, context)
    for key in names:
        if key.startswith("a::"):
            name = key.split("::", 1)[1]
            if np.any(arrays[key] < bounds[name]["alo"]) or np.any(arrays[key] > bounds[name]["ahi"]):
                raise ValueError(f"v2 state outside bounds: {name}")
    packet = storage._packet(packet_path, parent16, context, update)
    if {n: hashlib.sha256(v.tobytes()).hexdigest() for n, v in packet.items()} != manifest["s16_raw_sha256"]:
        raise ValueError("v2 S16 raw hashes differ")
    if {n: {"dtype": "<f2", "shape": list(v.shape)} for n, v in packet.items()} != manifest["s16_metadata"]:
        raise ValueError("v2 S16 metadata differs")
    storage._grad_receipt(manifest["grad_clear_receipt"], st["state_digest"], names)
    step = next((r for r in records if r.get("kind") == "STEP_DONE"
                 and r.get("update") == update), None)
    if step is None or manifest["step_done_record_sha256"] != _sha(step):
        raise ValueError("v2 STEP_DONE join differs")
    if manifest["state_digest"] != step["state_hash"]:
        raise ValueError("v2 manifest state differs from STEP_DONE")
    if manifest["s16_packet_sha256"] != step["s16_packet_sha256"]:
        raise ValueError("v2 manifest packet differs from STEP_DONE")
    prefix = records[:records.index(step) + 1]
    if manifest["journal_prefix_sha256"] != _sha(prefix):
        raise ValueError("v2 journal prefix differs")
    commits = [r for r in records if r.get("kind") == "COMMIT"
               and r.get("update") == update]
    if len(commits) != 1:
        raise ValueError("v2 manifest lacks one COMMIT")
    c = commits[0]
    if (c["manifest_sha256"] != _sha_file(mp)
            or c["state_digest"] != manifest["state_digest"]):
        raise ValueError("v2 COMMIT does not join actual manifest/state")
    if (c["completed_examples"] != 8 * update
            or c["regularizer_updates"] != update
            or c["optimizer_updates"] != update
            or c["next_offset"] != 8 * update):
        raise ValueError("v2 COMMIT counters differ")
    if update == first_update:
        prev = Path(previous_manifest_path)
        if prev.is_symlink() or not prev.is_file() or _sha_file(prev) != manifest["previous_manifest_sha256"]:
            raise ValueError("v2 first previous manifest differs")
        if manifest["previous_state_hash"] != _read_json(prev)["state_digest"]:
            raise ValueError("v2 first previous state differs")
    else:
        prev, prev_obj = _manifest(root, update - 1)
        if _sha_file(prev) != manifest["previous_manifest_sha256"]:
            raise ValueError("v2 previous manifest chain differs")
        if prev_obj["state_digest"] != manifest["previous_state_hash"]:
            raise ValueError("v2 previous state chain differs")
    return {"status": "VERIFIED", "update": update, "manifest_sha256": _sha_file(mp),
            "state_digest": st["state_digest"], "arrays": arrays,
            "packet_sha256": manifest["s16_packet_sha256"],
            "record": step, "manifest": manifest}


def _verify_manifest_packet(root, update, context, parent16, bounds):
    mp, manifest = _manifest(root, update)
    if not isinstance(manifest, dict) or set(manifest) != V1_KEYS:
        raise ValueError("v1 manifest fields differ")
    if (manifest["schema"] != "j3-state-storage-manifest-v1"
            or manifest["update"] != update
            or manifest["run_id"] != context["run_id"]
            or manifest["trial_id"] != context["trial_id"]
            or manifest["program"] != context["program"]):
        raise ValueError("v1 manifest identity differs")
    if manifest["context_sha256"] != hashlib.sha256(
            (Path(root) / "context.json").read_bytes()).hexdigest():
        raise ValueError("v1 manifest context differs")
    if manifest["bindings"] != context["bindings"]:
        raise ValueError("v1 manifest bindings differ")
    if manifest["completed_examples"] != 8 * update or manifest["next_offset"] != 8 * update:
        raise ValueError("v1 manifest counters differ")
    packet_path = _safe_file(root, manifest["paths"]["stored_scales"])
    if _sha_file(packet_path) != manifest["s16_packet_sha256"]:
        raise ValueError("v1 retired packet hash differs")
    packet = storage._packet(packet_path, parent16, context, update)
    if {n: hashlib.sha256(v.tobytes()).hexdigest() for n, v in packet.items()} != manifest["s16_raw_sha256"]:
        raise ValueError("v1 retired packet raw hashes differ")
    if {n: {"dtype": "<f2", "shape": list(v.shape)} for n, v in packet.items()} != manifest["s16_metadata"]:
        raise ValueError("v1 retired packet metadata differs")
    return mp, manifest, packet_path


def _verify_orphan(root, resume, segment, context, parent16, bounds):
    state = segment["state"]
    k = state["update"]
    if continuation.classify_predecessor(segment) != "ORPHAN_COMMIT":
        raise ValueError("orphan RESUME predecessor is not unique STEP_DONE")
    if resume["previous_commit"] != k or resume["orphan"]["update"] != k:
        raise ValueError("orphan RESUME update differs")
    mp, manifest = _manifest(root, k)
    if _sha_file(mp) != resume["orphan"]["manifest_sha256"]:
        raise ValueError("orphan manifest hash differs")
    if manifest["state_digest"] != resume["orphan"]["state_digest"]:
        raise ValueError("orphan state digest differs")
    got = storage.read_snapshot(root, k, parent16, bounds)
    if got["state_digest"] != resume["orphan"]["state_digest"]:
        raise ValueError("orphan live snapshot differs")
    step = next((r for r in segment["records"] if r.get("kind") == "STEP_DONE"
                 and r.get("update") == k), None)
    if step is None or _sha(step) != resume["orphan"]["step_done_record_sha256"]:
        raise ValueError("orphan STEP_DONE differs")
    prefix = segment["records"][:segment["records"].index(step) + 1]
    if _sha(prefix) != resume["orphan"]["journal_prefix_sha256"]:
        raise ValueError("orphan journal prefix differs")
    if manifest["s16_packet_sha256"] != resume["orphan"]["packet_sha256"]:
        raise ValueError("orphan packet differs")
    if manifest["state_file_sha256"] != _sha_file(_safe_file(root, manifest["paths"]["state"])):
        raise ValueError("orphan state file differs")
    return k


def _read_retirement(root, committed, context, parent16, bounds, epoch_records):
    path = Path(root) / "retirement.frames"
    if not path.exists():
        return None, set()
    if path.is_symlink() or not path.is_file():
        raise ValueError("retirement journal missing/symlink")
    records = retirement._read(path)
    if not records:
        raise ValueError("empty retirement journal")
    claim = _read_json(Path(root) / "claim.json")["token"]
    out = continuation.retirement_records_validate(records, claim)
    retired_recs = {}
    for rec in records:
        if rec["kind"] != "RETIRED":
            continue
        target = rec["target_update"]
        k = target + 2
        if type(target) is not int or target < 1 or target > 254 or k > committed:
            raise ValueError("retired target is not an old committed state")
        tpath = Path(root) / rec["target_state_path"]
        if tpath.exists() or tpath.is_symlink():
            raise ValueError("retired optimizer target still exists")
        tmp, tmanifest = _manifest(root, target)
        if _sha_file(tmp) != rec["target_manifest_sha256"]:
            raise ValueError("retired target manifest differs")
        if tmanifest["update"] != target or tmanifest["paths"]["state"] != rec["target_state_path"]:
            raise ValueError("retired target manifest/path differs")
        if tmanifest["state_file_sha256"] != rec["target_state_sha256"]:
            raise ValueError("retired target historical hash differs")
        _verify_manifest_packet(root, target, context, parent16, bounds)
        anchor, amanifest = _manifest(root, k)
        if _sha_file(anchor) != rec["anchor_manifest_sha256"]:
            raise ValueError("retirement anchor manifest differs")
        if amanifest["update"] != k or amanifest["state_digest"] != rec["anchor_state_digest"]:
            raise ValueError("retirement anchor state differs")
        commits = [r for r in epoch_records if r.get("kind") == "COMMIT"
                   and r.get("update") == k]
        if len(commits) != 1:
            raise ValueError("retirement anchor lacks one durable COMMIT")
        if (commits[0]["manifest_sha256"] != rec["anchor_manifest_sha256"]
                or commits[0]["state_digest"] != rec["anchor_state_digest"]):
            raise ValueError("retirement anchor differs from durable COMMIT")
        retired_recs[target] = rec
    for target, rec in retired_recs.items():
        k = target + 2
        for update, mkey, pkey, skey in (
                (k, "newest_k_manifest_sha256", "newest_k_packet_sha256", "newest_k_state_sha256"),
                (k - 1, "newest_k1_manifest_sha256", "newest_k1_packet_sha256", "newest_k1_state_sha256")):
            mp, manifest = _manifest(root, update)
            if _sha_file(mp) != rec[mkey]:
                raise ValueError("retirement newest manifest differs")
            _verify_manifest_packet(root, update, context, parent16, bounds)
            if update in retired_recs:
                later = retired_recs[update]
                if (manifest["paths"]["state"] != later["target_state_path"]
                        or manifest["state_file_sha256"] != later["target_state_sha256"]
                        or _sha_file(mp) != later["target_manifest_sha256"]):
                    raise ValueError("newest state's later retirement receipt differs")
                if rec[skey] != later["target_state_sha256"]:
                    raise ValueError("retirement newest historical state differs")
            else:
                sp = _safe_file(root, manifest["paths"]["state"])
                if _sha_file(sp) != rec[skey]:
                    raise ValueError("retirement newest state differs")
            pp = _safe_file(root, manifest["paths"]["stored_scales"])
            if _sha_file(pp) != rec[pkey]:
                raise ValueError("retirement newest packet differs")
    retired = set(retired_recs)
    return {"records": records, "completed": out["completed"],
            "retired_updates": sorted(retired)}, retired


def _verify_v1_manifests(root, committed, context, parent16, bounds, retired,
                         records, orphan_update=None):
    out = []
    for u in range(0, committed + 1):
        if u in retired:
            mp, manifest, packet_path = _verify_manifest_packet(root, u, context, parent16, bounds)
            got = None
            payload_status = "HISTORICALLY_VERIFIED_RETIRED"
        else:
            got = storage.read_snapshot(root, u, parent16, bounds)
            mp, manifest = _manifest(root, u)
            if got["state_digest"] != manifest["state_digest"]:
                raise ValueError("v1 snapshot digest differs")
            payload_status = "REHASHED_CURRENTLY"
        if u > 0:
            commits = [r for r in records if r.get("kind") == "COMMIT"
                       and r.get("update") == u]
            steps = [r for r in records if r.get("kind") == "STEP_DONE"
                     and r.get("update") == u]
            if len(steps) != 1:
                raise ValueError("v1 manifest lacks one STEP_DONE")
            if u == orphan_update:
                if commits:
                    raise ValueError("orphan snapshot has a COMMIT")
            elif len(commits) != 1:
                raise ValueError("v1 manifest lacks one COMMIT")
            else:
                c = commits[0]
                if (c["manifest_sha256"] != _sha_file(mp)
                        or c["state_digest"] != manifest["state_digest"]):
                    raise ValueError("v1 COMMIT does not join actual manifest/state")
                if (c["completed_examples"] != 8 * u
                        or c["regularizer_updates"] != u
                        or c["optimizer_updates"] != u
                        or c["next_offset"] != 8 * u):
                    raise ValueError("v1 COMMIT counters differ")
            step = steps[0]
            if _sha(step) != manifest["step_done_record_sha256"]:
                raise ValueError("v1 STEP_DONE record hash differs")
            if step["state_hash"] != manifest["state_digest"]:
                raise ValueError("v1 STEP_DONE state hash differs")
            if step["s16_packet_sha256"] != manifest["s16_packet_sha256"]:
                raise ValueError("v1 STEP_DONE packet hash differs")
            prefix = records[:records.index(step) + 1]
            if manifest["journal_prefix_sha256"] != _sha(prefix):
                raise ValueError("v1 canonical segment prefix differs")
        out.append({"update": u, "manifest_sha256": _sha_file(mp),
                    "state_digest": manifest["state_digest"],
                    "state_file_sha256": manifest.get("state_file_sha256"),
                    "packet_sha256": manifest["s16_packet_sha256"],
                    "payload_status": payload_status,
                    "retired": u in retired, "schema": "v1"})
    return out


def read_composite(roots, init_pin, context_pin, parent16, bounds,
                   expected_source_bundle_sha256=None,
                   expected_numerical_spec_sha256=None):
    """Read and verify one ordered, non-forking v1/v2 epoch chain.

    Returns an explicit INCOMPLETE result for a valid prefix.  It never returns
    final authority unless all 256 updates and their counters are actually
    present in the verified manifests/segments.
    """
    roots = [Path(r) for r in roots]
    if not roots:
        raise ValueError("composite requires at least one actual root")
    storage._validate_context(context_pin)
    if hashlib.sha256(continuation._canonical(init_pin)).hexdigest() != _sha(init_pin):
        raise ValueError("init pin is not canonical")
    if expected_source_bundle_sha256 is not None:
        if expected_source_bundle_sha256 != context_pin["bindings"]["code_bundle"]:
            raise ValueError("source bundle pin differs")
    if expected_numerical_spec_sha256 is not None:
        if expected_numerical_spec_sha256 != context_pin["bindings"]["numerical_spec"]:
            raise ValueError("numerical spec pin differs")

    epochs = []
    updates = []
    prev_segment = None
    prev_root = None
    prev_manifest_path = None
    prev_committed = None
    final_state = None

    for index, root in enumerate(roots):
        if root.is_symlink() or not root.is_dir():
            raise ValueError("epoch root missing/symlink")
        init = _read_json(root / "init.json")
        context = _read_json(root / "context.json")
        if init != init_pin:
            raise ValueError("epoch init differs from pin")
        if context != context_pin:
            raise ValueError("epoch context differs from pin")
        storage._validate_context(context)
        journal = root / "journal.frames"
        seg_path = root / "segment.v2.frames"
        if index == 0:
            path = journal
            segment = continuation.read_segment(path, init)
            if segment["records"][0].get("schema") == continuation.RESUME_SCHEMA:
                raise ValueError("first epoch is not v1")
            state = segment["state"]
            if segment["torn_tail_length"]:
                raise ValueError("v1 root has torn tail")
            committed = state["committed"]
            if committed != len([r for r in segment["records"] if r.get("kind") == "COMMIT"]):
                raise ValueError("v1 committed count differs")
            predecessor_mode = continuation.classify_predecessor(segment)
            orphan_update = None
            if predecessor_mode == "ORPHAN_COMMIT":
                orphan_update = state["update"]
                if orphan_update != committed + 1:
                    raise ValueError("orphan predecessor update is not committed+1")
            anchor_commit = orphan_update if orphan_update is not None else committed
            retirement_info, retired = _read_retirement(root, anchor_commit, context, parent16, bounds,
                                                        segment["records"])
            manifests = _verify_v1_manifests(root, anchor_commit, context, parent16, bounds, retired,
                                              segment["records"], orphan_update)
            updates.extend(range(1, anchor_commit + 1))
            final_state = state
            final_committed = anchor_commit
            epochs.append({"schema": "v1", "root": str(root), "segment_sha256": _sha_file(path),
                           "committed": anchor_commit, "orphan_adopted": orphan_update,
                           "manifests": manifests})
            prev_segment, prev_root, prev_committed = segment, root, anchor_commit
            prev_manifest_path = root / "published" / f"{anchor_commit:03d}.manifest.json"
            if index != len(roots) - 1 and anchor_commit == 0:
                raise ValueError("empty predecessor cannot anchor a successor")
            continue

        if prev_segment is None:
            raise ValueError("successor without predecessor")
        resume = _read_json(root / "resume.json")
        continuation._validate_resume(resume, init)
        if resume["init_sha256"] != hashlib.sha256(continuation._canonical(init)).hexdigest():
            raise ValueError("resume init hash differs")
        if resume["context_sha256"] != hashlib.sha256(continuation._canonical(context)).hexdigest():
            raise ValueError("resume context hash differs")
        if resume["source_bundle_sha256"] != context["bindings"]["code_bundle"]:
            raise ValueError("resume source binding differs")
        if resume["numerical_spec_sha256"] != context["bindings"]["numerical_spec"]:
            raise ValueError("resume numerical binding differs")
        if resume["predecessor_sha256"] != _sha_file(prev_root / ("journal.frames" if index == 1 else "segment.v2.frames")):
            raise ValueError("resume predecessor bytes differ")
        if resume["predecessor_length"] != prev_segment["length"]:
            raise ValueError("resume predecessor length differs")
        if resume["predecessor_valid_prefix_sha256"] != prev_segment["valid_prefix_sha256"]:
            raise ValueError("resume predecessor prefix differs")
        if resume["predecessor_last_seq"] != prev_segment["last_seq"]:
            raise ValueError("resume predecessor last seq differs")
        if resume["predecessor_last_record_sha"] != prev_segment["last_record_sha256"]:
            raise ValueError("resume predecessor last record differs")
        if resume["predecessor_segment_id"] != prev_segment["segment_id"]:
            raise ValueError("resume predecessor segment id differs")
        expected_mode = continuation.classify_predecessor(prev_segment)
        if resume["mode"] != expected_mode:
            raise ValueError("resume mode differs from predecessor")
        if resume["mode"] == "ORPHAN_COMMIT":
            orphan_k = _verify_orphan(prev_root, resume, prev_segment, context, parent16, bounds)
            if orphan_k != prev_committed:
                raise ValueError("orphan adopted update differs from predecessor")
        if resume["previous_commit"] != prev_committed:
            raise ValueError("resume previous commit differs")
        if resume["previous_manifest_sha256"] != _sha_file(prev_manifest_path):
            raise ValueError("resume previous manifest differs")
        if resume["previous_state_hash"] != _read_json(prev_manifest_path)["state_digest"]:
            raise ValueError("resume previous state differs")
        segment = continuation.read_segment(seg_path, init)
        if segment["torn_tail_length"]:
            raise ValueError("v2 segment has torn tail")
        if not segment["records"] or segment["records"][0] != resume:
            raise ValueError("v2 segment does not begin with actual RESUME")
        if _sha_file(seg_path) != hashlib.sha256(segment["bytes"]).hexdigest():
            raise ValueError("v2 segment readback differs")
        state = continuation.replay_v2(segment["records"], init, resume)
        first_update = resume["previous_commit"] + 1
        committed = state["committed"]
        if committed < resume["previous_commit"]:
            raise ValueError("v2 commit count regressed")
        v2_manifests = []
        for u in range(first_update, committed + 1):
            got = _read_v2_snapshot(root, u, context, parent16, bounds,
                                    segment["records"], prev_manifest_path, first_update, resume)
            v2_manifests.append({"update": u, "manifest_sha256": got["manifest_sha256"],
                                 "state_digest": got["state_digest"],
                                 "packet_sha256": got["packet_sha256"],
                                 "schema": "v2"})
            updates.append(u)
            prev_manifest_path = root / "published" / f"{u:03d}.manifest.json"
        if committed == resume["previous_commit"] and resume["mode"] != "ORPHAN_COMMIT":
            raise ValueError("successor made no committed progress")
        epochs.append({"schema": "v2", "root": str(root), "segment_sha256": _sha_file(seg_path),
                       "resume_sha256": _sha(resume), "mode": resume["mode"],
                       "committed": committed, "manifests": v2_manifests})
        final_state = state
        final_committed = committed
        prev_segment, prev_root, prev_committed = segment, root, committed

    if updates != list(range(1, final_committed + 1)):
        raise ValueError("updates are not contiguous and unique")
    committed = final_committed
    retirement = retirement_info
    complete = (committed == 256
                and final_state["actual_bw_starts"] == 2048
                and final_state["actual_bw_done"] == 2048
                and final_state["regularizer_done"] == 256
                and final_state["step_done"] == 256
                and len(updates) == 256)
    return {"schema": "j3-composite-read-v1",
            "status": "COMPOSITE_VERIFIED" if complete else "INCOMPLETE",
            "complete": complete, "ready_for_fit": False, "full_native_qualified": False,
            "epochs": epochs, "updates": updates, "committed": committed,
            "manifests": sum(len(e["manifests"]) for e in epochs),
            "final_state_digest": final_state.get("last_state_hash"),
            "final_manifest_sha256": _sha_file(roots[-1] / "published" / f"{committed:03d}.manifest.json")
            if (roots[-1] / "published" / f"{committed:03d}.manifest.json").is_file() else None,
            "retirement": retirement, "retirement_pairs": retirement["completed"] if retirement else 0}
