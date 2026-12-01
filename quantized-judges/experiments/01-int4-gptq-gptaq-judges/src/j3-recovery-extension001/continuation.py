"""Versioned J3 recovery continuation replay and pure validation.

V1 journals remain immutable and are validated by frozen state_schema. A V2
segment begins with an authenticated RESUME, then uses the same ordinary event
payload grammar under a new claim. No synthetic INIT or v1 history rewrite.
"""
import hashlib
import json
import re
import struct
from datetime import datetime, timedelta, timezone

import state_schema as schema

FRAME_CAP = 1_048_576
MODES = ("CONTINUE_COMMITTED", "RESTART_BEFORE_BW", "ORPHAN_COMMIT")
RESUME_SCHEMA = "j3-resume-v2"
SEGMENT_SCHEMA = "j3-segment-v2"
V2_BASE = {"seq", "prev", "run_id", "trial_id", "claim", "utc", "kind"}
CUMULATIVE_KEYS = {
    "committed", "actual_bw_starts", "actual_bw_dones", "forward_starts",
    "checkpoint_recomputes", "regularizer_starts", "regularizer_done",
    "step_starts", "step_done", "attempted_forwards", "attempted_backwards",
    "attempted_regularizer", "attempted_steps",
}
RESUME_KEYS = {
    "schema", "mode", "run_id", "trial_id", "program", "segment_id",
    "new_claim", "new_pid", "new_host", "created_utc",
    "init_sha256", "context_sha256", "numerical_spec_sha256",
    "source_bundle_sha256", "schedule_sha256",
    "predecessor_segment_id", "predecessor_sha256", "predecessor_length",
    "predecessor_valid_prefix_sha256", "predecessor_valid_prefix_length",
    "predecessor_torn_sha256", "predecessor_torn_length",
    "predecessor_last_seq", "predecessor_last_record_sha",
    "previous_commit", "previous_state_hash", "previous_manifest_sha256",
    "dead_writer_job_id", "dead_writer_host", "dead_writer_pid",
    "dead_writer_start_identity", "dead_writer_terminal_sha256",
    "dead_writer_exit_status", "cumulative", "next_offset", "mod_offset",
    "retirement_prefix_sha256", "orphan",
}
ORPHAN_KEYS = {"update", "manifest_sha256", "state_digest",
               "step_done_record_sha256", "journal_prefix_sha256",
               "packet_sha256"}


def _canonical(v):
    return schema._canonical(v)


def _sha(v):
    return schema._sha(v)


def _hex(v):
    return schema._hex(v)


def _int(v, minimum=None, maximum=None):
    return schema._int(v, minimum, maximum)


def _frame(payload):
    raw = _canonical(payload)
    return struct.pack("<Q", len(raw)) + hashlib.sha256(raw).digest() + raw


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate segment key")
        out[key] = value
    return out


def _parse(raw):
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                           parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("segment payload is not strict JSON") from exc
    if not isinstance(value, dict) or _canonical(value) != raw:
        raise ValueError("segment payload is not canonical object")
    return value


def read_segment(path, init):
    """Read a v1 or v2 framed segment, preserving a torn tail without repair."""
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    records = []
    last_end = 0
    while pos < len(data):
        if len(data) - pos < 40:
            break
        n = struct.unpack("<Q", data[pos:pos + 8])[0]
        if n == 0 or n > FRAME_CAP or pos + 40 + n > len(data):
            break
        payload = data[pos + 40:pos + 40 + n]
        if hashlib.sha256(payload).digest() != data[pos + 8:pos + 40]:
            break
        try:
            records.append(_parse(payload))
        except ValueError:
            break
        pos += 40 + n
        last_end = pos
    if not records:
        raise ValueError("segment has no valid frames")
    if records[0].get("schema") == RESUME_SCHEMA:
        state = replay_v2(records, init, records[0])
        segment_id = records[0]["segment_id"]
    else:
        state = schema.replay(records, init)
        segment_id = "v1"
    return {"segment_id": segment_id, "bytes": data, "length": len(data), "records": records,
            "state": state, "valid_prefix": data[:last_end],
            "valid_prefix_length": last_end,
            "valid_prefix_sha256": hashlib.sha256(data[:last_end]).hexdigest(),
            "torn_tail": data[last_end:], "torn_tail_length": len(data) - last_end,
            "torn_tail_sha256": hashlib.sha256(data[last_end:]).hexdigest(),
            "last_seq": len(records),
            "last_record_sha256": _sha(records[-1])}


def _validate_resume(resume, init):
    if not isinstance(resume, dict) or set(resume) != RESUME_KEYS:
        raise ValueError("RESUME fields differ")
    if resume["schema"] != RESUME_SCHEMA or resume["mode"] not in MODES:
        raise ValueError("RESUME schema/mode differs")
    if (resume["run_id"] != init["run_id"] or resume["trial_id"] != init["trial_id"]
            or resume["program"] != init["program"]):
        raise ValueError("RESUME identity differs")
    if not _hex(resume["new_claim"]) or type(resume["new_pid"]) is not int or resume["new_pid"] <= 0:
        raise ValueError("RESUME new claim/pid differs")
    if not isinstance(resume["new_host"], str) or not resume["new_host"]:
        raise ValueError("RESUME host differs")
    if (not isinstance(resume["dead_writer_job_id"], str) or not resume["dead_writer_job_id"]
            or not isinstance(resume["dead_writer_host"], str) or not resume["dead_writer_host"]
            or type(resume["dead_writer_pid"]) is not int or resume["dead_writer_pid"] <= 0
            or not isinstance(resume["dead_writer_start_identity"], str)
            or not resume["dead_writer_start_identity"]):
        raise ValueError("RESUME dead writer identity differs")
    status = resume["dead_writer_exit_status"]
    if not (type(status) is int and 0 <= status <= 255) and status not in (
            "SIGNALED", "TERMINATED", "COMPLETED", "FAILED", "CANCELLED",
            "TIMEOUT", "NODE_FAIL") and not (
            isinstance(status, str) and re.fullmatch(r"SIGNALED:\d+", status)):
        raise ValueError("RESUME dead writer exit status differs")
    for field in ("init_sha256", "context_sha256", "numerical_spec_sha256",
                  "source_bundle_sha256", "schedule_sha256",
                  "predecessor_sha256", "predecessor_valid_prefix_sha256",
                  "predecessor_torn_sha256", "predecessor_last_record_sha",
                  "previous_state_hash", "previous_manifest_sha256",
                  "dead_writer_terminal_sha256", "retirement_prefix_sha256"):
        if not _hex(resume[field]):
            raise ValueError(f"RESUME {field} invalid")
    if resume["schedule_sha256"] != init["schedule_sha256"]:
        raise ValueError("RESUME schedule differs")
    if type(resume["previous_commit"]) is not int or resume["previous_commit"] < 0:
        raise ValueError("RESUME previous commit invalid")
    if resume["next_offset"] != 8 * resume["previous_commit"] or resume["mod_offset"] != (8 * resume["previous_commit"]) % 1200:
        raise ValueError("RESUME offsets differ")
    if not isinstance(resume["cumulative"], dict) or set(resume["cumulative"]) != CUMULATIVE_KEYS:
        raise ValueError("RESUME cumulative fields differ")
    for v in resume["cumulative"].values():
        if type(v) is not int or v < 0:
            raise ValueError("RESUME cumulative values invalid")
    if resume["cumulative"]["committed"] != resume["previous_commit"]:
        raise ValueError("RESUME cumulative commit differs")
    if resume["mode"] == "ORPHAN_COMMIT":
        if not isinstance(resume["orphan"], dict) or set(resume["orphan"]) != ORPHAN_KEYS:
            raise ValueError("RESUME orphan fields differ")
        if resume["orphan"]["update"] != resume["previous_commit"]:
            raise ValueError("RESUME orphan update differs")
        for field in ("manifest_sha256", "state_digest", "step_done_record_sha256",
                      "journal_prefix_sha256", "packet_sha256"):
            if not _hex(resume["orphan"][field]):
                raise ValueError(f"RESUME orphan {field} invalid")
    elif resume["orphan"] is not None:
        raise ValueError("non-orphan RESUME carries orphan evidence")
    try:
        stamp = datetime.fromisoformat(resume["created_utc"])
    except (TypeError, ValueError) as exc:
        raise ValueError("RESUME created_utc invalid") from exc
    if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise ValueError("RESUME created_utc must be UTC")
    return resume


def _validate_v2_base(record, seq, prev, resume):
    if not isinstance(record, dict) or record.get("kind") not in schema.KINDS:
        raise ValueError("v2 record kind invalid")
    kind = record["kind"]
    if set(record) != V2_BASE | schema.PAYLOAD[kind]:
        raise ValueError("v2 record fields differ")
    if record["seq"] != seq or record["prev"] != prev:
        raise ValueError("v2 sequence/prev differs")
    if (record["run_id"] != resume["run_id"] or record["trial_id"] != resume["trial_id"]
            or record["claim"] != resume["new_claim"]):
        raise ValueError("v2 record claim/identity differs")
    try:
        stamp = datetime.fromisoformat(record["utc"])
    except (TypeError, ValueError) as exc:
        raise ValueError("v2 utc invalid") from exc
    if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise ValueError("v2 utc must be UTC")


def replay_v2(records, init, resume):
    """Replay a V2 segment starting from authenticated RESUME state."""
    _validate_resume(resume, init)
    if not records or records[0] != resume:
        raise ValueError("v2 segment must begin with the supplied RESUME")
    c = resume["cumulative"]
    state = {"phase": "IDLE", "committed": c["committed"],
             "update": c["committed"], "next_micro": 0,
             "actual_bw_starts": c["actual_bw_starts"],
             "actual_bw_done": c["actual_bw_dones"],
             "forward_starts": c["forward_starts"],
             "checkpoint_recomputes": c["checkpoint_recomputes"],
             "regularizer_starts": c["regularizer_starts"],
             "regularizer_done": c["regularizer_done"],
             "step_starts": c["step_starts"], "step_done": c["step_done"],
             "schedule_sha256": resume["schedule_sha256"],
             "resume_mode": resume["mode"]}
    prev = _sha(records[0])
    begin = None
    done_micro = set()
    started_bw = set()
    fwd_started = set()
    last_state_hash = resume["previous_state_hash"]
    step_hash = None
    for seq, record in enumerate(records[1:], 2):
        _validate_v2_base(record, seq, prev, resume)
        kind = record["kind"]
        p = {k: v for k, v in record.items() if k not in V2_BASE}
        if kind == "BEGIN":
            if state["phase"] != "IDLE" or begin is not None:
                raise ValueError("BEGIN out of order")
            update = _int(p["update"], 1, 256)
            if update != state["committed"] + 1:
                raise ValueError("BEGIN is not next update")
            if p["prev_state_hash"] != last_state_hash:
                raise ValueError("BEGIN prev state differs")
            offset = 8 * (update - 1)
            if p["offset"] != offset or p["mod_offset"] != offset % 1200:
                raise ValueError("BEGIN offset differs")
            ids = [init["schedule_ids"][(offset + j) % 1200] for j in range(8)]
            if p["positions"] != list(range(offset, offset + 8)) or p["item_ids"] != ids:
                raise ValueError("BEGIN schedule differs")
            begin = {"update": update, "positions": p["positions"], "ids": ids,
                     "prev_state_hash": p["prev_state_hash"]}
            done_micro, started_bw, fwd_started = set(), set(), set()
            state.update(phase="BEGIN", update=update, next_micro=0)
        elif kind == "FORWARD_START":
            if begin is None or state["phase"] != "BEGIN":
                raise ValueError("FORWARD_START without BEGIN")
            _int(p["update"], begin["update"], begin["update"])
            micro = _int(p["microbatch"], 0, 7)
            if micro != state["next_micro"] or micro in fwd_started or micro in started_bw:
                raise ValueError("FORWARD_START order")
            if p["position"] != begin["positions"][micro] or p["item_id"] != begin["ids"][micro]:
                raise ValueError("FORWARD_START schedule differs")
            fwd_started.add(micro)
            state["forward_starts"] += 1
            state["checkpoint_recomputes"] += _int(p["recomputes"], 0)
        elif kind == "BACKWARD_START":
            if begin is None or state["phase"] != "BEGIN":
                raise ValueError("BACKWARD_START without BEGIN")
            _int(p["update"], begin["update"], begin["update"])
            micro = _int(p["microbatch"], 0, 7)
            if micro != state["next_micro"] or micro in started_bw or micro not in fwd_started:
                raise ValueError("BACKWARD_START order")
            if p["position"] != begin["positions"][micro] or p["item_id"] != begin["ids"][micro]:
                raise ValueError("BACKWARD_START schedule differs")
            started_bw.add(micro)
            state["actual_bw_starts"] += 1
        elif kind == "BACKWARD_DONE":
            if begin is None or state["phase"] != "BEGIN":
                raise ValueError("BACKWARD_DONE without BEGIN")
            _int(p["update"], begin["update"], begin["update"])
            micro = _int(p["microbatch"], 0, 7)
            if micro not in started_bw or micro in done_micro:
                raise ValueError("BACKWARD_DONE order")
            if p["position"] != begin["positions"][micro] or p["item_id"] != begin["ids"][micro]:
                raise ValueError("BACKWARD_DONE schedule differs")
            if p["both_suffixes_complete"] is not True or p["finite"] is not True:
                raise ValueError("BACKWARD_DONE facts differ")
            done_micro.add(micro)
            state["actual_bw_done"] += 1
            state["next_micro"] += 1
            if state["next_micro"] == 8:
                state["phase"] = "AFTER_BWD"
        elif kind == "REGULARIZER_START":
            _int(p["update"], begin["update"], begin["update"])
            if state["phase"] != "AFTER_BWD":
                raise ValueError("REGULARIZER_START order")
            state["regularizer_starts"] += 1
            state["phase"] = "REG"
        elif kind == "REGULARIZER_DONE":
            _int(p["update"], begin["update"], begin["update"])
            if state["phase"] != "REG":
                raise ValueError("REGULARIZER_DONE order")
            state["regularizer_done"] += 1
            state["phase"] = "REG_DONE"
        elif kind == "STEP_START":
            _int(p["update"], begin["update"], begin["update"])
            if state["phase"] != "REG_DONE":
                raise ValueError("STEP_START order")
            state["step_starts"] += 1
            state["phase"] = "STEP"
        elif kind == "STEP_DONE":
            _int(p["update"], begin["update"], begin["update"])
            if state["phase"] != "STEP":
                raise ValueError("STEP_DONE order")
            if not _hex(p["state_hash"]) or not _hex(p["s16_packet_sha256"]):
                raise ValueError("STEP_DONE hashes invalid")
            step_hash = p["state_hash"]
            state["step_done"] += 1
            state["phase"] = "STEP_DONE"
        elif kind == "COMMIT":
            if begin is None or state["phase"] != "STEP_DONE":
                raise ValueError("COMMIT order")
            if p["state_digest"] != step_hash or p["update"] != begin["update"]:
                raise ValueError("COMMIT state/update differs")
            if len(done_micro) != 8 or state["step_done"] != state["step_starts"]:
                raise ValueError("COMMIT incomplete")
            if (p["completed_examples"] != 8 * begin["update"]
                    or p["regularizer_updates"] != begin["update"]
                    or p["optimizer_updates"] != begin["update"]
                    or p["next_offset"] != 8 * begin["update"]):
                raise ValueError("COMMIT counters differ")
            last_state_hash = p["state_digest"]
            state.update(phase="IDLE", committed=begin["update"], update=begin["update"])
            begin = None
        else:
            raise ValueError("unsupported v2 event")
        prev = _sha(record)
    state["next_offset"] = 8 * state["committed"]
    state["schedule_positions_used"] = [init["schedule_ids"][(8 * state["committed"] + j) % 1200] for j in range(8)]
    state["ready_for_fit"] = False
    return state


def classify_predecessor(segment):
    """Return mode and the exact noncommitting/committing recovery semantics."""
    state = segment["state"]
    if state["phase"] == "IDLE":
        return "CONTINUE_COMMITTED"
    if state["phase"] == "BEGIN" and state["actual_bw_starts"] == 8 * state["committed"]:
        if state["actual_bw_done"] != 8 * state["committed"]:
            raise ValueError("RESTART_BEFORE_BW has ambiguous BW state")
        return "RESTART_BEFORE_BW"
    if (state["phase"] == "STEP_DONE" and state["update"] == state["committed"] + 1
            and state["actual_bw_starts"] == 8 * state["update"]
            and state["actual_bw_done"] == 8 * state["update"]
            and state["regularizer_done"] == state["update"]
            and state["step_done"] == state["update"]):
        return "ORPHAN_COMMIT"
    raise ValueError("predecessor is not a recoverable committed/before-BW/unique-orphan boundary")


def make_resume(segment, init, *, mode, new_claim, new_pid, new_host,
                segment_id, init_sha256, context_sha256, numerical_spec_sha256,
                source_bundle_sha256, dead_writer, previous_manifest_sha256,
                previous_state_hash, orphan=None, retirement_prefix_sha256="0" * 64):
    expected = classify_predecessor(segment)
    if mode != expected:
        raise ValueError(f"resume mode {mode} differs from predecessor {expected}")
    state = segment["state"]
    if mode == "CONTINUE_COMMITTED":
        committed = state["committed"]
    elif mode == "RESTART_BEFORE_BW":
        committed = state["committed"]
    else:
        committed = state["update"]
    cumulative = {
        "committed": committed,
        "actual_bw_starts": state["actual_bw_starts"],
        "actual_bw_dones": state["actual_bw_done"],
        "forward_starts": state["forward_starts"],
        "checkpoint_recomputes": state["checkpoint_recomputes"],
        "regularizer_starts": state["regularizer_starts"],
        "regularizer_done": state["regularizer_done"],
        "step_starts": state["step_starts"], "step_done": state["step_done"],
        "attempted_forwards": state["forward_starts"],
        "attempted_backwards": state["actual_bw_starts"],
        "attempted_regularizer": state["regularizer_starts"],
        "attempted_steps": state["step_starts"],
    }
    if mode == "ORPHAN_COMMIT":
        if not isinstance(orphan, dict) or set(orphan) != ORPHAN_KEYS:
            raise ValueError("ORPHAN_COMMIT requires exact orphan evidence")
        if orphan["update"] != committed:
            raise ValueError("orphan update differs")
    resume = {
        "schema": RESUME_SCHEMA, "mode": mode,
        "run_id": init["run_id"], "trial_id": init["trial_id"],
        "program": init["program"], "segment_id": segment_id,
        "new_claim": new_claim, "new_pid": new_pid, "new_host": new_host,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "init_sha256": init_sha256, "context_sha256": context_sha256,
        "numerical_spec_sha256": numerical_spec_sha256,
        "source_bundle_sha256": source_bundle_sha256,
        "schedule_sha256": init["schedule_sha256"],
        "predecessor_segment_id": segment["segment_id"],
        "predecessor_sha256": hashlib.sha256(segment["bytes"]).hexdigest(),
        "predecessor_length": segment["length"],
        "predecessor_valid_prefix_sha256": segment["valid_prefix_sha256"],
        "predecessor_valid_prefix_length": segment["valid_prefix_length"],
        "predecessor_torn_sha256": segment["torn_tail_sha256"],
        "predecessor_torn_length": segment["torn_tail_length"],
        "predecessor_last_seq": segment["last_seq"],
        "predecessor_last_record_sha": segment["last_record_sha256"],
        "previous_commit": committed,
        "previous_state_hash": previous_state_hash,
        "previous_manifest_sha256": previous_manifest_sha256,
        "dead_writer_job_id": dead_writer["job_id"],
        "dead_writer_host": dead_writer["host"],
        "dead_writer_pid": dead_writer["pid"],
        "dead_writer_start_identity": dead_writer["start_identity"],
        "dead_writer_terminal_sha256": dead_writer["terminal_sha256"],
        "dead_writer_exit_status": dead_writer["exit_status"],
        "cumulative": cumulative, "next_offset": 8 * committed,
        "mod_offset": (8 * committed) % 1200,
        "retirement_prefix_sha256": retirement_prefix_sha256,
        "orphan": orphan,
    }
    _validate_resume(resume, init)
    return resume


def new_v2_record(resume, records, kind, payload, utc=None):
    prev = _sha(records[-1]) if records else "0" * 64
    rec = {"seq": len(records) + 1, "prev": prev, "run_id": resume["run_id"],
           "trial_id": resume["trial_id"], "claim": resume["new_claim"],
           "utc": utc or datetime.now(timezone.utc).isoformat(), "kind": kind}
    rec.update(payload)
    return rec


def append_v2(records, init, resume, kind, payload):
    rec = new_v2_record(resume, records, kind, payload)
    state = replay_v2(records + [rec], init, resume)
    return rec, state


def retirement_records_validate(records, claim):
    """Pure RETIRE_INTENT -> RETIRED chain; no file deletion here."""
    if not records or records[0]["kind"] != "RETIRE_INTENT":
        raise ValueError("retirement must begin with INTENT")
    prev = "0" * 64
    seen = set()
    intent = None
    completed = 0
    for i, rec in enumerate(records, 1):
        if set(rec) != {"schema", "seq", "prev", "claim", "utc", "kind",
                        "target_update", "target_state_path", "target_state_sha256",
                        "anchor_manifest_sha256", "anchor_state_digest",
                        "newest_k_manifest_sha256", "newest_k1_manifest_sha256",
                        "target_device", "target_inode", "target_nlink",
                        "target_manifest_path", "target_manifest_sha256",
                        "newest_k_state_path", "newest_k_state_sha256",
                        "newest_k_packet_sha256", "newest_k1_state_path",
                        "newest_k1_state_sha256", "newest_k1_packet_sha256",
                        "verified_before_retirement"}:
            raise ValueError("retirement fields differ")
        if rec["schema"] != "j3-retirement-v2" or rec["seq"] != i or rec["prev"] != prev or rec["claim"] != claim:
            raise ValueError("retirement chain differs")
        if rec["kind"] not in ("RETIRE_INTENT", "RETIRED"):
            raise ValueError("retirement kind differs")
        if rec["kind"] == "RETIRE_INTENT":
            if rec["target_update"] in seen or intent is not None:
                raise ValueError("duplicate INTENT/target or unfinished INTENT")
            intent = rec
            seen.add(rec["target_update"])
            if rec["verified_before_retirement"] is not True:
                raise ValueError("INTENT lacks prior verification")
        else:
            if intent is None:
                raise ValueError("RETIRED without matching INTENT")
            for key in ("target_update", "target_state_path", "target_state_sha256",
                        "anchor_manifest_sha256", "anchor_state_digest",
                        "newest_k_manifest_sha256", "newest_k1_manifest_sha256",
                        "verified_before_retirement"):
                if rec[key] != intent[key]:
                    raise ValueError(f"RETIRED {key} differs from INTENT")
            intent = None
            completed += 1
        prev = _sha(rec)
    if completed == 0 and intent is None:
        raise ValueError("no INTENT")
    return {"intent": intent, "retired": intent is None, "completed": completed}


def composite_final_proof(*args, **kwargs):
    """Deprecated metadata-only stub; actual proof lives in composite.read_composite."""
    raise NotImplementedError(
        "composite_final_proof is disabled: use composite.read_composite on actual files")
