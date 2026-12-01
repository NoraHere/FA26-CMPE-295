"""Pure M3 forward-only summarizer; no model imports or numerical recipes."""
import hashlib
import json
import math

FULL_TOKENS = 8400
FULL_MARGINS = 1200
REPEAT_CONTEXTS = 24
REPEAT_PASSES = 2
REPEAT_TOKEN_VALUES_PER_BACKEND = 336
REPEAT_DELTAS_PER_BACKEND = 168
MATCHED_TOKENS = 168
MATCHED_MARGINS = 24
SUFFIXES = {"CORRECT": 3, "INCORRECT": 4}


def _canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _rmse(values):
    return math.sqrt(sum(v * v for v in values) / len(values))


def _check_rows(rows, expected, label, require_logits=False):
    if not isinstance(rows, list) or len(rows) != expected:
        raise ValueError(f"{label} row count differs")
    seen = set()
    out = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} row must be object")
        iid = row.get("item_id")
        if not isinstance(iid, str) or iid in seen:
            raise ValueError(f"{label} item id missing/duplicate")
        seen.add(iid)
        suffix = row.get("suffix")
        if not isinstance(suffix, dict) or set(suffix) != set(SUFFIXES):
            raise ValueError(f"{label} suffix fields differ")
        for name, n in SUFFIXES.items():
            vals = suffix[name]
            if (not isinstance(vals, list) or len(vals) != n
                    or any(not _finite(v) for v in vals)):
                raise ValueError(f"{label} suffix values differ")
        if not _finite(row.get("margin")):
            raise ValueError(f"{label} margin invalid")
        if require_logits:
            hashes = row.get("logits_sha256")
            if (not isinstance(hashes, dict) or set(hashes) != set(SUFFIXES)
                    or any(not isinstance(v, str) or len(v) != 64 for v in hashes.values())):
                raise ValueError(f"{label} logits hashes differ")
        out[iid] = row
    return out


def adapt_reference(reference):
    """Losslessly map the actual reference object to summary rows."""
    rows = []
    for row in reference["rows"]:
        score = row["score"]
        rows.append({"item_id": row["item_id"], "problem_id": row["problem_id"],
                     "variant_index": row["variant_index"],
                     "token_sha256": row["token_sha256"],
                     "suffix": {"CORRECT": list(score["CORRECT"]["logprobs"]),
                                "INCORRECT": list(score["INCORRECT"]["logprobs"])},
                     "margin": score["margin"]})
    return rows


def summarize(surrogate_rows, cached_reference_rows, repeat_rows, external_plan_sha,
              expected_repeat_ids=None):
    """Compare surrogate to cached WIKI scores and native/surrogate repeats."""
    sur = _check_rows(surrogate_rows, 1200, "surrogate")
    cached = _check_rows(cached_reference_rows, 1200, "cached reference")
    if [r["item_id"] for r in surrogate_rows] != [r["item_id"] for r in cached_reference_rows]:
        raise ValueError("surrogate/cached source order differs")
    for a, b in zip(surrogate_rows, cached_reference_rows):
        if (a["problem_id"], a["variant_index"], a["token_sha256"]) != (
                b["problem_id"], b["variant_index"], b["token_sha256"]):
            raise ValueError("surrogate/cached item identity or token hash differs")
    token_res, margin_res = [], []
    for iid in sur:
        for name in SUFFIXES:
            for a, b in zip(sur[iid]["suffix"][name], cached[iid]["suffix"][name]):
                token_res.append(a - b)
        margin_res.append(sur[iid]["margin"] - cached[iid]["margin"])
    if len(token_res) != FULL_TOKENS or len(margin_res) != FULL_MARGINS:
        raise ValueError("full token/margin count differs")
    full = {"tokens": len(token_res), "token_rmse": _rmse(token_res),
            "token_max": max(abs(v) for v in token_res),
            "margins": len(margin_res), "margin_rmse": _rmse(margin_res),
            "margin_max": max(abs(v) for v in margin_res)}
    if full["token_rmse"] > 0.25 or full["token_max"] > 1.0:
        raise ValueError("full token gate failed")
    if full["margin_rmse"] > 0.5 or full["margin_max"] > 1.5:
        raise ValueError("full margin gate failed")

    if not isinstance(repeat_rows, dict) or set(repeat_rows) != {"native", "surrogate"}:
        raise ValueError("repeat backends differ")
    parsed = {}
    for backend in ("native", "surrogate"):
        passes = repeat_rows[backend]
        if not isinstance(passes, list) or len(passes) != REPEAT_PASSES:
            raise ValueError(f"{backend} repeat pass count differs")
        parsed[backend] = [_check_rows(p, REPEAT_CONTEXTS, f"{backend} repeat",
                                       require_logits=(backend == "surrogate"))
                           for p in passes]
        if [r["item_id"] for r in passes[0]] != [r["item_id"] for r in passes[1]]:
            raise ValueError(f"{backend} repeat ids/order differ")
        if expected_repeat_ids is not None:
            if [r["item_id"] for r in passes[0]] != list(expected_repeat_ids):
                raise ValueError(f"{backend} repeat ids/order differ from frozen plan")
        for row in passes[0] + passes[1]:
            if row["item_id"] not in sur:
                raise ValueError("repeat id absent from full rows")
            if row["token_sha256"] != sur[row["item_id"]]["token_sha256"]:
                raise ValueError("repeat token hash differs from full row")
        token_deltas, margin_deltas = [], []
        for iid in parsed[backend][0]:
            for name in SUFFIXES:
                for a, b in zip(parsed[backend][0][iid]["suffix"][name],
                                parsed[backend][1][iid]["suffix"][name]):
                    token_deltas.append(a - b)
            margin_deltas.append(parsed[backend][0][iid]["margin"] -
                                 parsed[backend][1][iid]["margin"])
        if len(token_deltas) != REPEAT_DELTAS_PER_BACKEND:
            raise ValueError(f"{backend} repeat token count differs")
        if max(abs(v) for v in token_deltas) > 0.25:
            raise ValueError(f"{backend} repeat token gate failed")
        if max(abs(v) for v in margin_deltas) > 0.5:
            raise ValueError(f"{backend} repeat margin gate failed")

    if set(parsed["native"][0]) != set(parsed["surrogate"][0]):
        raise ValueError("matched repeat ids differ")
    matched_by_index = []
    for idx in (0, 1):
        matched_tokens, matched_margins = [], []
        for iid in parsed["native"][idx]:
            for name in SUFFIXES:
                for a, b in zip(parsed["native"][idx][iid]["suffix"][name],
                                parsed["surrogate"][idx][iid]["suffix"][name]):
                    matched_tokens.append(a - b)
            matched_margins.append(parsed["native"][idx][iid]["margin"] -
                                   parsed["surrogate"][idx][iid]["margin"])
        if len(matched_tokens) != MATCHED_TOKENS or len(matched_margins) != MATCHED_MARGINS:
            raise ValueError("matched repeat counts differ")
        matched = {"index": idx, "tokens": len(matched_tokens),
                   "token_rmse": _rmse(matched_tokens),
                   "token_max": max(abs(v) for v in matched_tokens),
                   "margins": len(matched_margins),
                   "margin_rmse": _rmse(matched_margins),
                   "margin_max": max(abs(v) for v in matched_margins)}
        if matched["token_rmse"] > 0.25 or matched["token_max"] > 1.0:
            raise ValueError(f"matched repeat {idx} token gate failed")
        if matched["margin_rmse"] > 0.5 or matched["margin_max"] > 1.5:
            raise ValueError(f"matched repeat {idx} margin gate failed")
        matched_by_index.append(matched)
    matched = matched_by_index[0]

    for iid in parsed["surrogate"][0]:
        a, b = parsed["surrogate"][0][iid], parsed["surrogate"][1][iid]
        if (a["logits_sha256"] != b["logits_sha256"]
                or a.get("logits_dtype") != b.get("logits_dtype")
                or a.get("logits_shape") != b.get("logits_shape")):
            raise ValueError("checkpoint/noncheckpoint logits hash/dtype/shape differ")
    return {"schema": "j3-m3-qualification-summary-v1", "status": "M3_SUMMARY_PASS",
            "external_plan_sha256": external_plan_sha, "full": full,
            "matched_repeat": matched, "matched_repeats": matched_by_index,
            "repeat_token_max": {
                b: max(abs(x) for x in [a - c for iid in parsed[b][0]
                                        for name in SUFFIXES
                                        for a, c in zip(parsed[b][0][iid]["suffix"][name],
                                                        parsed[b][1][iid]["suffix"][name])])
                for b in ("native", "surrogate")},
            "surrogate_paths": 2496, "native_paths": 96, "scored_paths": 2592,
            "ready_for_fit": False}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
