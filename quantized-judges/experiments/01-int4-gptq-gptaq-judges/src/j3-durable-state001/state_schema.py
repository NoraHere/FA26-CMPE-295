"""Pure state schema and journal replay validator for the J3 durable writer."""
import hashlib
import json
from datetime import datetime

import numpy as np

PROGRAMS = ("C_ADAM_0001", "C_ADAM_0003", "C_ADAM_0010",
            "A_COHERENCE_025", "A_COHERENCE_050", "A_COHERENCE_075")
KINDS = {"INIT", "BEGIN", "FORWARD_START", "BACKWARD_START", "BACKWARD_DONE",
         "REGULARIZER_START", "REGULARIZER_DONE", "STEP_START", "STEP_DONE",
         "COMMIT"}
BASE = {"seq", "prev", "run_id", "trial_id", "claim", "utc", "kind"}
PAYLOAD = {
    "INIT": {"state_hash", "program"},
    "BEGIN": {"update", "prev_state_hash", "offset", "mod_offset",
              "positions", "item_ids"},
    "FORWARD_START": {"update", "microbatch", "position", "item_id", "recomputes"},
    "BACKWARD_START": {"update", "microbatch", "position", "item_id"},
    "BACKWARD_DONE": {"update", "microbatch", "position", "item_id",
                      "both_suffixes_complete", "finite"},
    "REGULARIZER_START": {"update"},
    "REGULARIZER_DONE": {"update"},
    "STEP_START": {"update"},
    "STEP_DONE": {"update", "state_hash", "s16_packet_sha256"},
    "COMMIT": {"update", "manifest_sha256", "state_digest", "completed_examples",
               "regularizer_updates", "optimizer_updates", "next_offset"},
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _hex(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _event_update(payload, begin):
    update = _int(payload["update"], 1, 256)
    if begin is None or update != begin["update"]:
        raise ValueError("event update does not match open BEGIN")
    return update


def _int(value, minimum=None, maximum=None):
    if type(value) is not int:
        raise ValueError("counter/position must be a plain int")
    if minimum is not None and value < minimum:
        raise ValueError("counter/position below minimum")
    if maximum is not None and value > maximum:
        raise ValueError("counter/position above maximum")
    return value


def validate_state(arrays, expected_schema=None, initial=False):
    if not isinstance(arrays, dict) or not arrays:
        raise ValueError("state arrays must be a nonempty dict")
    rows = {}
    for key, arr in arrays.items():
        if not isinstance(key, str) or "::" not in key:
            raise ValueError("state key must be a::name/m::name/v::name")
        group, name = key.split("::", 1)
        if group not in ("a", "m", "v") or not name or "::" in name:
            raise ValueError("state key group/name invalid")
        if not isinstance(arr, np.ndarray) or arr.dtype != np.dtype("<f4"):
            raise ValueError(f"state tensor must be little-endian FP32: {key}")
        if not arr.flags.c_contiguous or arr.ndim != 2 or arr.size == 0:
            raise ValueError(f"state tensor must be nonempty 2D C-contiguous: {key}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"state tensor must be finite: {key}")
        if group == "v" and np.any(arr < 0):
            raise ValueError(f"v must be nonnegative: {key}")
        if initial and np.any(arr.view(np.uint32) != 0):
            raise ValueError(f"initial state must be exact positive zero: {key}")
        rows[key] = {"dtype": "<f4", "shape": list(arr.shape),
                     "sha256": hashlib.sha256(arr.tobytes()).hexdigest()}
    names = {key.split("::", 1)[1] for key in rows}
    for name in names:
        if any(f"{g}::{name}" not in rows for g in "amv"):
            raise ValueError(f"incomplete a/m/v group: {name}")
        shapes = {tuple(rows[f"{g}::{name}"]["shape"]) for g in "amv"}
        if len(shapes) != 1:
            raise ValueError(f"a/m/v shapes differ: {name}")
    if type(initial) is not bool:
        raise ValueError("initial must be bool")
    if expected_schema is not None:
        if not isinstance(expected_schema, dict) or set(expected_schema) != set(rows):
            raise ValueError("expected schema names differ")
        for key, shape in expected_schema.items():
            if (not isinstance(shape, (list, tuple)) or len(shape) != 2
                    or any(type(v) is not int or v <= 0 for v in shape)):
                raise ValueError(f"expected schema shape invalid: {key}")
            if list(shape) != rows[key]["shape"]:
                raise ValueError(f"expected schema shape differs: {key}")
    digest_rows = [{"key": key, **rows[key]} for key in sorted(rows)]
    digest = hashlib.sha256(_canonical(digest_rows)).hexdigest()
    return {"schema": "j3-state-schema-v1", "arrays": rows,
            "state_digest": digest, "initial": bool(initial)}


def _schedule_sha(ids):
    expanded = [ids[(8 * t + j) % 1200] for t in range(256) for j in range(8)]
    return hashlib.sha256(_canonical(expanded)).hexdigest(), expanded


def _validate_init(init):
    if not isinstance(init, dict):
        raise ValueError("init must be an object")
    required = {"run_id", "trial_id", "claim", "program", "initial_state_hash",
                "schedule_ids", "schedule_sha256"}
    if set(init) != required:
        raise ValueError("init fields differ")
    for key in ("run_id", "trial_id"):
        if not isinstance(init[key], str) or not init[key]:
            raise ValueError(f"init {key} invalid")
    if not _hex(init["claim"]):
        raise ValueError("init claim must be 64 hex")
    if init["program"] not in PROGRAMS:
        raise ValueError("init program not closed")
    if not _hex(init["initial_state_hash"]):
        raise ValueError("init state hash invalid")
    ids = init["schedule_ids"]
    if (not isinstance(ids, list) or len(ids) != 1200
            or any(not isinstance(x, str) or not x for x in ids)
            or len(set(ids)) != 1200):
        raise ValueError("init schedule must contain 1200 unique strings")
    want, _ = _schedule_sha(ids)
    if init["schedule_sha256"] != want:
        raise ValueError("init schedule SHA differs")
    return want


def _validate_base(record, seq, prev, init):
    if not isinstance(record, dict):
        raise ValueError("record must be object")
    kind = record.get("kind")
    if kind not in KINDS:
        raise ValueError("unsupported record kind")
    if set(record) != BASE | PAYLOAD[kind]:
        raise ValueError("record fields differ")
    if _int(record["seq"], 1) != seq:
        raise ValueError("record sequence differs")
    if record["prev"] != prev:
        raise ValueError("record prev hash differs")
    if record["run_id"] != init["run_id"] or record["trial_id"] != init["trial_id"]:
        raise ValueError("record run/trial differs from init")
    if record["claim"] != init["claim"]:
        raise ValueError("record claim differs from init")
    try:
        stamp = datetime.fromisoformat(record["utc"])
    except (TypeError, ValueError) as exc:
        raise ValueError("record UTC invalid") from exc
    if stamp.tzinfo is None or stamp.utcoffset() != __import__("datetime").timedelta(0):
        raise ValueError("record UTC must have zero offset")



def replay(records, init):
    """Pure strict event replay; returns authoritative state/counters."""
    _validate_init(init)
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a nonempty list")
    expected_schedule, expanded = _schedule_sha(init["schedule_ids"])
    state = {"phase": "INIT", "committed": 0, "update": 0, "next_micro": 0,
             "actual_bw_starts": 0, "actual_bw_done": 0,
             "forward_starts": 0, "checkpoint_recomputes": 0,
             "regularizer_starts": 0,
             "regularizer_done": 0, "step_starts": 0, "step_done": 0,
             "schedule_sha256": expected_schedule}
    prev = "0" * 64
    begin = None
    done_micro = set()
    started_bw = set()
    fwd_started = set()
    last_state_hash = init["initial_state_hash"]
    step_hash = None
    for seq, record in enumerate(records, 1):
        _validate_base(record, seq, prev, init)
        kind = record["kind"]
        payload = {k: v for k, v in record.items() if k not in BASE}
        if kind == "INIT":
            if seq != 1 or state["phase"] != "INIT":
                raise ValueError("INIT must be first and once")
            if payload["state_hash"] != init["initial_state_hash"] or payload["program"] != init["program"]:
                raise ValueError("INIT state/program differs")
            state["phase"] = "IDLE"
        elif kind == "BEGIN":
            if state["phase"] != "IDLE" or begin is not None:
                raise ValueError("BEGIN out of order")
            update = _int(payload["update"], 1, 256)
            if update != state["committed"] + 1:
                raise ValueError("BEGIN is not next update")
            if not _hex(payload["prev_state_hash"]):
                raise ValueError("BEGIN prev state hash invalid")
            if payload["prev_state_hash"] != last_state_hash:
                raise ValueError("BEGIN prev state differs from last commit")
            offset = 8 * (update - 1)
            if _int(payload["offset"], 0) != offset or _int(payload["mod_offset"], 0) != offset % 1200:
                raise ValueError("BEGIN offset differs")
            positions = payload["positions"]
            ids = payload["item_ids"]
            if (not isinstance(positions, list) or len(positions) != 8
                    or any(type(v) is not int for v in positions)
                    or not isinstance(ids, list) or len(ids) != 8):
                raise ValueError("BEGIN schedule cardinality")
            if positions != list(range(offset, offset + 8)):
                raise ValueError("BEGIN positions differ")
            want_ids = [init["schedule_ids"][(offset + j) % 1200] for j in range(8)]
            if ids != want_ids:
                raise ValueError("BEGIN item IDs differ")
            begin = {"update": update, "prev_state_hash": payload["prev_state_hash"],
                     "ids": ids, "positions": positions}
            done_micro, started_bw, fwd_started = set(), set(), set()
            state.update(phase="BEGIN", update=update, next_micro=0)
        elif kind == "FORWARD_START":
            if begin is None or state["phase"] != "BEGIN":
                raise ValueError("FORWARD_START without BEGIN")
            _event_update(payload, begin)
            micro = _int(payload["microbatch"], 0, 7)
            if micro != state["next_micro"] or micro in fwd_started:
                raise ValueError("FORWARD_START microbatch out of order/duplicate")
            if _int(payload["position"], 0) != begin["positions"][micro] or payload["item_id"] != begin["ids"][micro]:
                raise ValueError("FORWARD_START schedule differs")
            state["checkpoint_recomputes"] += _int(payload["recomputes"], 0)
            if micro in started_bw:
                raise ValueError("FORWARD_START after BW_START")
            fwd_started.add(micro)
            state["forward_starts"] += 1
        elif kind == "BACKWARD_START":
            if begin is None or state["phase"] != "BEGIN":
                raise ValueError("BACKWARD_START without BEGIN")
            _event_update(payload, begin)
            micro = _int(payload["microbatch"], 0, 7)
            if micro != state["next_micro"] or micro in started_bw or micro not in fwd_started:
                raise ValueError("BACKWARD_START order/duplicate/missing FORWARD_START")
            if _int(payload["position"], 0) != begin["positions"][micro] or payload["item_id"] != begin["ids"][micro]:
                raise ValueError("BACKWARD_START schedule differs")
            started_bw.add(micro)
            state["actual_bw_starts"] += 1
            if state["actual_bw_starts"] > 2048:
                raise ValueError("actual backward starts exceed 2048")
        elif kind == "BACKWARD_DONE":
            if begin is None or state["phase"] != "BEGIN":
                raise ValueError("BACKWARD_DONE without BEGIN")
            _event_update(payload, begin)
            micro = _int(payload["microbatch"], 0, 7)
            if micro not in started_bw or micro in done_micro:
                raise ValueError("BACKWARD_DONE without matching START/duplicate")
            if _int(payload["position"], 0) != begin["positions"][micro] or payload["item_id"] != begin["ids"][micro]:
                raise ValueError("BACKWARD_DONE schedule differs")
            if payload["both_suffixes_complete"] is not True or payload["finite"] is not True:
                raise ValueError("BACKWARD_DONE lacks both-suffix/finite proof")
            done_micro.add(micro)
            state["actual_bw_done"] += 1
            state["next_micro"] += 1
            if state["next_micro"] == 8:
                state["phase"] = "AFTER_BWD"
        elif kind == "REGULARIZER_START":
            _event_update(payload, begin)
            if state["phase"] != "AFTER_BWD":
                raise ValueError("REGULARIZER_START order")
            state["regularizer_starts"] += 1
            state["phase"] = "REG"
        elif kind == "REGULARIZER_DONE":
            _event_update(payload, begin)
            if state["phase"] != "REG":
                raise ValueError("REGULARIZER_DONE order")
            state["regularizer_done"] += 1
            state["phase"] = "REG_DONE"
        elif kind == "STEP_START":
            _event_update(payload, begin)
            if state["phase"] != "REG_DONE":
                raise ValueError("STEP_START order")
            state["step_starts"] += 1
            state["phase"] = "STEP"
        elif kind == "STEP_DONE":
            _event_update(payload, begin)
            if state["phase"] != "STEP":
                raise ValueError("STEP_DONE order")
            if not _hex(payload["state_hash"]) or not _hex(payload["s16_packet_sha256"]):
                raise ValueError("STEP_DONE hash invalid")
            step_hash = payload["state_hash"]
            state["step_done"] += 1
            state["phase"] = "STEP_DONE"
        elif kind == "COMMIT":
            if begin is None or state["phase"] != "STEP_DONE":
                raise ValueError("COMMIT order")
            if not _hex(payload["manifest_sha256"]) or not _hex(payload["state_digest"]):
                raise ValueError("COMMIT hash invalid")
            if payload["state_digest"] != step_hash:
                raise ValueError("COMMIT state digest differs from STEP_DONE")
            update = _int(payload["update"], 1, 256)
            if update != begin["update"]:
                raise ValueError("COMMIT update differs")
            if len(done_micro) != 8 or state["regularizer_done"] != state["regularizer_starts"] or state["step_done"] != state["step_starts"]:
                raise ValueError("COMMIT incomplete events")
            completed = _int(payload["completed_examples"], 0)
            reg = _int(payload["regularizer_updates"], 0)
            opt = _int(payload["optimizer_updates"], 0)
            nxt = _int(payload["next_offset"], 0)
            if completed != 8 * update or reg != update or opt != update or nxt != 8 * update:
                raise ValueError("COMMIT counters differ")
            last_state_hash = payload["state_digest"]
            state.update(phase="IDLE", committed=update, update=update,
                         next_micro=0)
            begin = None
        prev = _sha(record)
    if records[0]["kind"] != "INIT":
        raise ValueError("first record must be INIT")
    if begin is not None:
        if not started_bw:
            classification = "BEFORE_FIRST_BW"
        elif any(m not in done_micro for m in started_bw):
            classification = "POSSIBLY_CONSUMED_STARTED_BW"
        elif state["step_done"] == 0:
            classification = "LOST_GRADIENT_WORK"
        elif state["phase"] == "STEP_DONE":
            classification = "PUBLISHED_ORPHAN_CHECK_REQUIRED"
        else:
            classification = "LOST_GRADIENT_WORK"
        state["incomplete"] = classification
    else:
        state["incomplete"] = None
    state["ready_for_fit"] = False
    state["next_offset"] = 8 * state["committed"]
    state["schedule_positions_used"] = expanded[:8 * state["committed"]]
    return state
