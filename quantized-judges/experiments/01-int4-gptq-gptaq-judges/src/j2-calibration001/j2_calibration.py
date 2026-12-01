"""J2 calibration adapter: frozen plan validation and copied 128x2048 rows.

Provenance schema version j2-calibration-provenance-v1 is root-supplied. It binds
immutable source/reference hashes, ordered Wiki row token hashes, tokenizer file
hashes, FIT split/request/stream/boundary receipt hashes, root-sealed judge-prefix
row hashes, per-arm row hashes/digests and plan canonical hashes. No PASS boolean
is trusted. The adapter reads already-frozen IDs only: no retokenization, shuffle,
filter, padding, trimming, concatenation or special-token stripping.
"""
import copy
import hashlib
import json
import re
import sys
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for candidate in (ROOT, ROOT.parent, ROOT.parent / "refs"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import judge_baseline_001 as jb
import judge_int4_001 as q
import token_plans

SCHEMA = "j2-calibration-provenance-v1"
N_ROWS, SEQ_LEN = 128, 2048
VOCAB_SIZE, EOS = 151936, 151645
ARMS = ("WIKI_REPLAY", "JUDGE_MIX")
PLAN_KEYS = {"WIKI_REPLAY", "JUDGE_MIX", "provenance"}
PLAN_PROVENANCE_KEYS = {"original_stream_length", "requested_token_budget",
                        "emitted_token_budget", "requested_judge_windows",
                        "repetition", "canonical_sha256",
                        "equal_unique_information_claimed", "note"}
SEALED_KEYS = {"schema", "contract_sha256", "plan_file_sha256", "vocab_size",
               "eos_token_id", "source", "plans", "plan_canonical_sha256"}
SOURCE_KEYS = {"reference_sha256", "wiki", "tokenizer", "fit_split",
               "fit_request_plan", "fit_stream", "boundary_receipt",
               "judge_prefix"}
PLAN_EVIDENCE_KEYS = {"row_token_hashes", "rows_digest", "canonical_sha256"}
HEX = re.compile(r"[0-9a-f]{64}\Z")
J2Calibration = namedtuple("J2Calibration", "rows provenance provenance_sha256")

PROVENANCE_SCHEMA = {
    "version": SCHEMA,
    "top_level_keys": sorted(SEALED_KEYS),
    "source_keys": sorted(SOURCE_KEYS),
    "plan_evidence_keys": sorted(PLAN_EVIDENCE_KEYS),
    "row_hash_counts": {"source.wiki": 128, "source.judge_prefix": 64,
                        "plans.WIKI_REPLAY": 128, "plans.JUDGE_MIX": 128},
    "vocab_size": VOCAB_SIZE,
    "eos_token_id": EOS,
    "note": "Use 64 lowercase hex hashes from root evidence; this template is invented, not observed data.",
}


def provenance_template():
    """Invented zero-hash template only; never use as real evidence."""
    zero = "0" * 64
    return {
        "schema": SCHEMA, "contract_sha256": zero, "plan_file_sha256": zero,
        "vocab_size": VOCAB_SIZE, "eos_token_id": EOS,
        "source": {
            "reference_sha256": zero,
            "wiki": {"sha256": zero, "row_token_hashes": [zero] * N_ROWS},
            "tokenizer": {"files_sha256": {"tokenizer.json": zero}},
            "fit_split": {"sha256": zero}, "fit_request_plan": {"sha256": zero},
            "fit_stream": {"sha256": zero}, "boundary_receipt": {"sha256": zero},
            "judge_prefix": {"sha256": zero, "row_token_hashes": [zero] * 64},
        },
        "plans": {arm: {"row_token_hashes": [zero] * N_ROWS,
                        "rows_digest": zero, "canonical_sha256": zero}
                  for arm in ARMS},
        "plan_canonical_sha256": {arm: zero for arm in ARMS},
    }


def _exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label} must have exactly {sorted(keys)}")


def _hash(value, label):
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise ValueError(f"{label} must be 64 lowercase hex")


def _hash_list(value, count, label):
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"{label} must contain exactly {count} hashes")
    for index, item in enumerate(value):
        _hash(item, f"{label}[{index}]")


def _json_sha(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return jb.sha256_text(data)


def _load_json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON constant {value}")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject)


def _validate_sealed(sealed, expected_sha):
    _exact(sealed, SEALED_KEYS, "sealed_provenance")
    if sealed["schema"] != SCHEMA:
        raise ValueError("sealed provenance schema differs from the supported version")
    for key in ("contract_sha256", "plan_file_sha256"):
        _hash(sealed[key], key)
    if sealed["plan_file_sha256"] != expected_sha:
        raise ValueError("sealed plan_file_sha256 differs from expected_plan_sha")
    if sealed["vocab_size"] != VOCAB_SIZE or sealed["eos_token_id"] != EOS:
        raise ValueError("sealed vocab/EOS differ from the pinned values")
    source = sealed["source"]
    _exact(source, SOURCE_KEYS, "source")
    _hash(source["reference_sha256"], "source.reference_sha256")
    _exact(source["wiki"], {"sha256", "row_token_hashes"}, "source.wiki")
    _hash(source["wiki"]["sha256"], "source.wiki.sha256")
    _hash_list(source["wiki"]["row_token_hashes"], N_ROWS, "source.wiki.row_token_hashes")
    _exact(source["tokenizer"], {"files_sha256"}, "source.tokenizer")
    tokenizer = source["tokenizer"]["files_sha256"]
    if not isinstance(tokenizer, dict) or not tokenizer:
        raise ValueError("source.tokenizer.files_sha256 must be a nonempty map")
    for name, digest in tokenizer.items():
        if not isinstance(name, str) or not name:
            raise ValueError("tokenizer file name must be nonempty")
        _hash(digest, f"source.tokenizer.files_sha256[{name}]")
    for key in ("fit_split", "fit_request_plan", "fit_stream", "boundary_receipt"):
        _exact(source[key], {"sha256"}, f"source.{key}")
        _hash(source[key]["sha256"], f"source.{key}.sha256")
    _exact(source["judge_prefix"], {"sha256", "row_token_hashes"}, "source.judge_prefix")
    _hash(source["judge_prefix"]["sha256"], "source.judge_prefix.sha256")
    _hash_list(source["judge_prefix"]["row_token_hashes"], 64,
               "source.judge_prefix.row_token_hashes")
    plans = sealed["plans"]
    _exact(plans, set(ARMS), "plans")
    for arm in ARMS:
        _exact(plans[arm], PLAN_EVIDENCE_KEYS, f"plans.{arm}")
        _hash_list(plans[arm]["row_token_hashes"], N_ROWS,
                   f"plans.{arm}.row_token_hashes")
        _hash(plans[arm]["rows_digest"], f"plans.{arm}.rows_digest")
        _hash(plans[arm]["canonical_sha256"], f"plans.{arm}.canonical_sha256")
        if plans[arm]["rows_digest"] != q.rows_digest(plans[arm]["row_token_hashes"]):
            raise ValueError(f"plans.{arm}.rows_digest differs from row hashes")
    _exact(sealed["plan_canonical_sha256"], set(ARMS), "plan_canonical_sha256")
    for arm in ARMS:
        _hash(sealed["plan_canonical_sha256"][arm], f"plan_canonical_sha256.{arm}")
        if sealed["plan_canonical_sha256"][arm] != plans[arm]["canonical_sha256"]:
            raise ValueError(f"plan canonical hash differs for {arm}")
    if plans["WIKI_REPLAY"]["row_token_hashes"] != source["wiki"]["row_token_hashes"]:
        raise ValueError("WIKI_REPLAY row order/hashes differ from original Wiki rows")
    judge_rows = plans["JUDGE_MIX"]["row_token_hashes"]
    if judge_rows[:64] != source["wiki"]["row_token_hashes"][:64]:
        raise ValueError("JUDGE_MIX first64 differ from WIKI_REPLAY first64")
    if judge_rows[64:] != source["judge_prefix"]["row_token_hashes"]:
        raise ValueError("JUDGE_MIX windows differ from the root-sealed judge prefix")


def _validate_plan(plan):
    _exact(plan, PLAN_KEYS, "plan")
    provenance = plan["provenance"]
    _exact(provenance, PLAN_PROVENANCE_KEYS, "plan.provenance")
    expected = {"original_stream_length": 317074,
                "requested_token_budget": 131072,
                "emitted_token_budget": 131072,
                "requested_judge_windows": 64,
                "repetition": False,
                "equal_unique_information_claimed": False}
    for key, value in expected.items():
        if provenance[key] != value or type(provenance[key]) is not type(value):
            raise ValueError(f"plan.provenance.{key} differs from the frozen value")
    if not isinstance(provenance["note"], str) or not provenance["note"]:
        raise ValueError("plan.provenance.note must be a nonempty string")
    _exact(provenance["canonical_sha256"], set(ARMS), "plan.provenance.canonical_sha256")
    for arm in ARMS:
        _hash(provenance["canonical_sha256"][arm],
              f"plan.provenance.canonical_sha256.{arm}")
    for arm in ARMS:
        rows = plan[arm]
        if not isinstance(rows, list) or len(rows) != N_ROWS:
            raise ValueError(f"{arm} must contain exactly {N_ROWS} rows")
        for index, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != SEQ_LEN:
                raise ValueError(f"{arm}[{index}] must contain exactly {SEQ_LEN} IDs")
            for token in row:
                if type(token) is not int or token < 0 or token >= VOCAB_SIZE:
                    raise ValueError(f"{arm}[{index}] has an invalid token ID")
        if provenance["canonical_sha256"][arm] != token_plans._canon(rows):
            raise ValueError(f"{arm} canonical hash differs from the plan rows")
    return provenance


def load_j2_calibration(plan_path, expected_plan_sha, arm, sealed_provenance):
    if arm not in ARMS:
        raise ValueError(f"unknown calibration arm {arm!r}")
    _hash(expected_plan_sha, "expected_plan_sha")
    actual_sha = jb.sha256_file(plan_path)
    if actual_sha != expected_plan_sha:
        raise ValueError("plan file SHA256 differs from expected_plan_sha")
    plan = _load_json(plan_path)
    provenance = _validate_plan(plan)
    _validate_sealed(sealed_provenance, expected_plan_sha)
    sealed_plan_hashes = sealed_provenance["plans"][arm]["row_token_hashes"]
    rows = []
    for index, row in enumerate(plan[arm]):
        row_hash = jb.token_hash(row)
        if row_hash != sealed_plan_hashes[index]:
            raise ValueError(f"{arm}[{index}] token hash differs from sealed provenance")
        rows.append({"input_ids": list(row), "attention_mask": [1] * SEQ_LEN})
    canonical = token_plans._canon(plan[arm])
    if canonical != provenance["canonical_sha256"][arm]:
        raise ValueError(f"{arm} canonical hash differs from plan provenance")
    if sealed_provenance["plan_canonical_sha256"][arm] != canonical:
        raise ValueError(f"{arm} canonical hash differs from sealed provenance")
    row_hashes = [jb.token_hash(row) for row in plan[arm]]
    new_provenance = {
        "schema": SCHEMA, "arm": arm, "plan_file_sha256": expected_plan_sha,
        "vocab_size": VOCAB_SIZE, "eos_token_id": EOS, "rows": N_ROWS,
        "seq_len": SEQ_LEN, "row_token_hashes": row_hashes,
        "rows_digest": q.rows_digest(row_hashes), "canonical_sha256": canonical,
        "source": copy.deepcopy(sealed_provenance["source"]),
        "sealed_provenance_sha256": _json_sha(sealed_provenance),
        "note": "Copied frozen rows; no retokenization, shuffle, filter, padding, trimming, concatenation or special-token stripping.",
    }
    return J2Calibration(rows, new_provenance, _json_sha(new_provenance))
