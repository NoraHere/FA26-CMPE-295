"""Fixed OLD FIT-200 collector for operating point 060; no fit/teacher/math."""
import hashlib
import json
from pathlib import Path

PRIMARY_COUNT = 1200
REPEAT_COUNT = 16
GROUP_COUNT = 200
PARTITION = "FIT"
VARIANTS = (1, 2, 3, 4, 5, 6)
TRUTH = (True, True, True, False, False, False)
PASSTHROUGH = ("partition_question_index", "capture_fit", "continuations")


def _sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_ids(ids):
    return hashlib.sha256(
        json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def validate_items(items):
    if not isinstance(items, list) or len(items) != PRIMARY_COUNT:
        raise ValueError("operating-point060 requires exactly 1200 FIT items")
    seen_ids, seen_tokens, groups = set(), set(), []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("item is not an object")
        required = ("item_id", "problem_id", "partition", "variant_index",
                    "audit_correct", "input_ids", "text", "prompt_sha256",
                    "token_sha256")
        if any(k not in item for k in required):
            raise ValueError(f"item missing required field at {i}")
        if item["partition"] != PARTITION:
            raise ValueError("item partition differs from FIT")
        if item["variant_index"] not in VARIANTS:
            raise ValueError("variant index differs")
        if item["audit_correct"] is not TRUTH[item["variant_index"] - 1]:
            raise ValueError("audit_correct/order truth differs")
        if not isinstance(item["item_id"], str) or not item["item_id"] or \
                item["item_id"] in seen_ids:
            raise ValueError("item_id duplicate/invalid nonempty string")
        seen_ids.add(item["item_id"])
        if not isinstance(item["problem_id"], str) or not item["problem_id"]:
            raise ValueError("problem_id invalid")
        ids = item["input_ids"]
        if not isinstance(ids, list) or not ids or any(
                not isinstance(x, int) or isinstance(x, bool) for x in ids):
            raise ValueError("input_ids invalid")
        if not isinstance(item["text"], str) or not item["text"]:
            raise ValueError("text invalid")
        if item["prompt_sha256"] != _sha_text(item["text"]):
            raise ValueError("prompt_sha256 differs")
        if item["token_sha256"] != _sha_ids(ids):
            raise ValueError("token_sha256 differs")
        if item["token_sha256"] in seen_tokens:
            raise ValueError("duplicate token identity")
        seen_tokens.add(item["token_sha256"])
        groups.append(item["problem_id"])
    for g in range(GROUP_COUNT):
        block = items[g * 6:(g + 1) * 6]
        if len({b["problem_id"] for b in block}) != 1:
            raise ValueError("group boundary/problem_id differs")
        if [b["variant_index"] for b in block] != list(VARIANTS):
            raise ValueError("variant order differs")
        if [b["audit_correct"] for b in block] != list(TRUTH):
            raise ValueError("truth order differs")
        if len({b["item_id"] for b in block}) != 6:
            raise ValueError("group item IDs not unique")
    if len(set(groups)) != GROUP_COUNT:
        raise ValueError("group count differs")
    return items


def collect(items, generate, out_dir, parse_label, token_hash,
            phase_context=None):
    validate_items(items)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    counts = {"primary": 0, "repeat": 0, "primary_attempts": 0,
              "repeat_attempts": 0, "teacher_calls": 0,
              "calibration_calls": 0, "math_calls": 0,
              "generation_queries": 0}
    primary_path = out / "primary.jsonl"
    repeat_path = out / "repeat.jsonl"
    try:
        with primary_path.open("x", encoding="utf-8") as pf, \
                repeat_path.open("x", encoding="utf-8") as rf:
            primary = []
            for item in items:
                rec = _one(item, "primary", generate, parse_label, token_hash)
                pf.write(json.dumps(rec, sort_keys=True) + "\n")
                pf.flush()
                primary.append(rec)
                counts["primary"] += 1
                counts["primary_attempts"] += 1
                counts["generation_queries"] += 1
            repeats = []
            for item, prec in zip(items[:REPEAT_COUNT], primary[:REPEAT_COUNT]):
                counts["repeat_attempts"] += 1
                counts["generation_queries"] += 1
                rr = _one(item, "repeat", generate, parse_label, token_hash)
                # Raw repeat evidence is durable before the equality verdict.
                rf.write(json.dumps(rr, sort_keys=True) + "\n")
                rf.flush()
                for key in ("decoder_text", "token_ids", "output_token_sha256",
                            "finish_reason", "stop_reason"):
                    if rr[key] != prec[key]:
                        raise ValueError(f"repeat differs from primary: {item['item_id']}")
                repeats.append(rr)
                counts["repeat"] += 1
        if counts["primary"] != PRIMARY_COUNT or counts["repeat"] != REPEAT_COUNT:
            raise ValueError("collector logical counts differ")
        counts.update(teacher_calls=0, calibration_calls=0, math_calls=0)
        (out / "counts.json").write_text(json.dumps(counts, sort_keys=True))
        return {"primary": primary, "repeat": repeats, "counts": counts}
    except BaseException as exc:
        (out / "collector-error.json").write_text(json.dumps({
            "error": repr(exc), "error_kind": "technical",
            "quality_data_retained": True, "counts": counts,
            "phase_context": phase_context, "no_retry": True}, sort_keys=True))
        raise


def _one(item, phase, generate, parse_label, token_hash):
    raw = generate(item, phase)
    if not isinstance(raw, dict):
        raise ValueError("generate returned non-dict")
    for key in ("text", "token_ids", "finish_reason", "stop_reason"):
        if key not in raw:
            raise ValueError(f"generate result missing {key}")
    ids = raw["token_ids"]
    if not isinstance(ids, list) or any(
            not isinstance(x, int) or isinstance(x, bool) for x in ids):
        raise ValueError("generated token_ids invalid")
    label = parse_label(raw["text"])
    if label not in ("CORRECT", "INCORRECT", "INVALID"):
        raise ValueError("strict parser returned invalid label")
    th = token_hash(ids)
    if not isinstance(th, str) or len(th) != 64:
        raise ValueError("token hash invalid")
    record = {"item_id": item["item_id"], "problem_id": item["problem_id"],
              "partition": PARTITION, "variant_index": item["variant_index"],
              "audit_correct": item["audit_correct"], "phase": phase,
              "decoder_text": raw["text"], "token_ids": ids,
              "output_token_sha256": th,
              "prompt_token_sha256": item["token_sha256"],
              "prompt_sha256": item["prompt_sha256"],
              "parsed_label": label, "finish_reason": raw["finish_reason"],
              "stop_reason": raw["stop_reason"]}
    for key in PASSTHROUGH:
        if key in item:
            record[key] = item[key]
    return record
