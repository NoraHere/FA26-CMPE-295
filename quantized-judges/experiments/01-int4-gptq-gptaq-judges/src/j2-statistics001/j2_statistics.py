"""Pure closed J2 statistics and preservation rules (no model/data execution)."""
from functools import lru_cache
import math

import numpy as np

LABELS = ("CORRECT", "INCORRECT", "INVALID")
TRUTH = ("CORRECT", "CORRECT", "CORRECT", "INCORRECT", "INCORRECT", "INCORRECT")
Z95 = 1.95996398454
DRAWS = 10000
SEED = 295
JUDGE_N = 100
MATH_N = 200


def wilson95(count, n):
    """Finite Wilson score interval for count/n; no normal approximation."""
    if type(count) is not int or type(n) is not int or n <= 0 or not 0 <= count <= n:
        raise ValueError("wilson95 requires integer 0 <= count <= n, n > 0")
    p = count / n
    z2 = Z95 * Z95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = Z95 * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return {"low": max(0.0, center - half), "high": min(1.0, center + half),
            "count": count, "n": n, "p": p}


def _judge_input(packet, n=None):
    if not isinstance(packet, dict) or set(packet) != {"question_ids", "labels"}:
        raise ValueError("judge packet must have exactly question_ids/labels")
    qids = packet["question_ids"]
    labels = packet["labels"]
    if (not isinstance(qids, list) or not qids
            or any(not isinstance(q, str) or not q for q in qids)
            or len(set(qids)) != len(qids)):
        raise ValueError("judge question_ids must be ordered unique nonempty strings")
    if n is not None and len(qids) != n:
        raise ValueError(f"judge packet requires exactly {n} questions")
    if not isinstance(labels, list) or len(labels) != len(qids):
        raise ValueError("judge labels must align with question_ids")
    for row in labels:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("each judge row must have exactly six labels")
        if any(not isinstance(v, str) or v not in LABELS for v in row):
            raise ValueError("judge labels must be CORRECT/INCORRECT/INVALID only")
    return qids, labels


def _math_input(packet, n=None):
    if not isinstance(packet, dict) or set(packet) != {"question_ids", "correct"}:
        raise ValueError("math packet must have exactly question_ids/correct")
    qids = packet["question_ids"]
    correct = packet["correct"]
    if (not isinstance(qids, list) or not qids
            or any(not isinstance(q, str) or not q for q in qids)
            or len(set(qids)) != len(qids)):
        raise ValueError("math question_ids must be ordered unique nonempty strings")
    if n is not None and len(qids) != n:
        raise ValueError(f"math packet requires exactly {n} questions")
    if not isinstance(correct, list) or len(correct) != len(qids):
        raise ValueError("math correct vector must align with question_ids")
    if any(type(v) is not bool for v in correct):
        raise ValueError("math correct values must be bool")
    return qids, correct


def judge_counts(packet, n=None):
    qids, labels = _judge_input(packet, n)
    arr = np.asarray(labels, dtype=object)
    truth = np.asarray(TRUTH, dtype=object)
    ok = arr == truth
    correct_fail = [int(np.sum(arr[:, t] != "CORRECT")) for t in range(3)]
    wrong_false = [int(np.sum(arr[:, t + 3] == "CORRECT")) for t in range(3)]
    wrong_fail = [int(np.sum(arr[:, t + 3] != "INCORRECT")) for t in range(3)]
    invalid = [int(np.sum(arr[:, t] == "INVALID")) for t in range(6)]
    total_correct = int(np.sum(ok))
    return {
        "n_questions": len(qids), "n_cases": len(qids) * 6,
        "total_correct": total_correct,
        "native_accuracy": total_correct / (6.0 * len(qids)),
        "all_six_correct_groups": int(np.sum(np.all(ok, axis=1))),
        "total_invalid": int(np.sum(arr == "INVALID")),
        "invalid_by_column": invalid,
        "correct_fail": correct_fail,
        "wrong_false_accept": wrong_false,
        "wrong_fail_including_invalid": wrong_fail,
        "correct_fail_wilson95": [wilson95(v, len(qids)) for v in correct_fail],
        "wrong_false_accept_wilson95": [wilson95(v, len(qids)) for v in wrong_false],
        "wrong_fail_wilson95": [wilson95(v, len(qids)) for v in wrong_fail],
        "per_question_correct": [int(v) for v in np.sum(ok, axis=1)],
    }


def math_counts(packet, n=None):
    qids, correct = _math_input(packet, n)
    return {"n_questions": len(qids), "total_correct": int(sum(correct)),
            "native_accuracy": sum(correct) / float(len(qids))}


def _preservation_counts(a, r):
    return {
        "correct_fail": [a["correct_fail"][t] <= r["correct_fail"][t] for t in range(3)],
        "wrong_false_accept": [a["wrong_false_accept"][t] <= r["wrong_false_accept"][t]
                               for t in range(3)],
        "wrong_fail_including_invalid": [
            a["wrong_fail_including_invalid"][t] <= r["wrong_fail_including_invalid"][t]
            for t in range(3)],
        "total_invalid": a["total_invalid"] <= r["total_invalid"],
        "all_six_correct_groups": a["all_six_correct_groups"] >= r["all_six_correct_groups"],
    }


def _judge_preservation(a, r):
    detail = _preservation_counts(a, r)
    detail["passed"] = bool(
        all(detail["correct_fail"]) and all(detail["wrong_false_accept"])
        and all(detail["wrong_fail_including_invalid"])
        and detail["total_invalid"] and detail["all_six_correct_groups"])
    return detail


@lru_cache(maxsize=None)
def _judge_draws(n):
    if type(n) is not int or n <= 0:
        raise ValueError("judge n must be positive")
    rng = np.random.default_rng(SEED)
    out = rng.integers(0, n, size=(DRAWS, n), dtype=np.int64)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=None)
def _math_draws(n):
    if type(n) is not int or n <= 0:
        raise ValueError("math n must be positive")
    rng = np.random.default_rng(SEED)
    out = rng.integers(0, n, size=(DRAWS, n), dtype=np.int64)
    out.setflags(write=False)
    return out


def paired_judge(a_packet, r_packet, n=None):
    if not isinstance(a_packet, dict) or not isinstance(r_packet, dict):
        raise ValueError("judge comparison packets must be objects")
    if a_packet.get("question_ids") != r_packet.get("question_ids"):
        raise ValueError("judge comparisons require identical ordered question_ids")
    a = judge_counts(a_packet, n)
    r = judge_counts(r_packet, n)
    nq = a["n_questions"]
    if nq != r["n_questions"]:
        raise ValueError("judge comparisons require identical question counts")
    diff = np.asarray(a["per_question_correct"], dtype=np.int64) - np.asarray(
        r["per_question_correct"], dtype=np.int64)
    draws = _judge_draws(nq)
    sampled = np.sum(diff[draws], axis=1, dtype=np.int64)
    lo, hi = np.percentile(sampled, [2.5, 97.5], method="linear")
    denom = 6.0 * nq
    return {"count_diff": int(np.sum(diff)), "point": float(np.sum(diff)) / denom,
            "ci_lower": float(lo) / denom, "ci_upper": float(hi) / denom,
            "gains": int(np.sum(diff > 0)), "losses": int(np.sum(diff < 0)),
            "n_questions": nq, "units": "fraction"}


def paired_math(a_packet, r_packet, n=None):
    if not isinstance(a_packet, dict) or not isinstance(r_packet, dict):
        raise ValueError("math comparison packets must be objects")
    if a_packet.get("question_ids") != r_packet.get("question_ids"):
        raise ValueError("math comparisons require identical ordered question_ids")
    a = math_counts(a_packet, n)
    r = math_counts(r_packet, n)
    nq = a["n_questions"]
    if nq != r["n_questions"]:
        raise ValueError("math comparisons require identical question counts")
    av = np.asarray(a_packet["correct"], dtype=np.int64)
    rv = np.asarray(r_packet["correct"], dtype=np.int64)
    diff = av - rv
    draws = _math_draws(nq)
    sampled = np.sum(diff[draws], axis=1, dtype=np.int64)
    lo, hi = np.percentile(sampled, [2.5, 97.5], method="linear")
    point_count = int(np.sum(diff))
    # Exact count-scale equivalents of -2pp and strict -5pp; N=200 gives -4/-10.
    return {"count_diff": point_count, "point": point_count / float(nq),
            "ci_lower": float(lo) / float(nq), "ci_upper": float(hi) / float(nq),
            "point_ge_minus_4": point_count * 100 >= -2 * nq,
            "lower_strict_gt_minus_10": bool(float(lo) * 100 > -5 * nq),
            "n_questions": nq, "units": "fraction"}


def math_guard(a_packet, r_packet, n=None):
    p = paired_math(a_packet, r_packet, n)
    p["passed"] = bool(p["point_ge_minus_4"] and p["lower_strict_gt_minus_10"])
    return p


def _math_ok(guard):
    return bool(guard["passed"])


def _preservation(a, r, math_guard_result):
    detail = _judge_preservation(a, r)
    detail["math"] = math_guard_result
    detail["passed"] = bool(detail["passed"] and _math_ok(math_guard_result))
    return detail


def summarize_j2(bf16_judge, original_w4_judge, wiki_judge, judge_mix_judge,
                 original_math, wiki_math, judge_mix_math):
    """Compute closed counts, paired CIs, guards and recovery/parent booleans."""
    jq = [bf16_judge, original_w4_judge, wiki_judge, judge_mix_judge]
    mq = [original_math, wiki_math, judge_mix_math]
    for packet in jq:
        _judge_input(packet, JUDGE_N)
    for packet in mq:
        _math_input(packet, MATH_N)
    qids = bf16_judge["question_ids"]
    for packet in jq[1:]:
        if packet["question_ids"] != qids:
            raise ValueError("all judge packets require identical ordered question_ids")
    mqids = original_math["question_ids"]
    for packet in mq[1:]:
        if packet["question_ids"] != mqids:
            raise ValueError("all math packets require identical ordered question_ids")

    counts = {
        "bf16": judge_counts(bf16_judge, JUDGE_N),
        "original_w4": judge_counts(original_w4_judge, JUDGE_N),
        "wiki_replay": judge_counts(wiki_judge, JUDGE_N),
        "judge_mix": judge_counts(judge_mix_judge, JUDGE_N),
    }
    mcounts = {
        "original_w4": math_counts(original_math, MATH_N),
        "wiki_replay": math_counts(wiki_math, MATH_N),
        "judge_mix": math_counts(judge_mix_math, MATH_N),
    }
    judge_ci = {
        "bf16_vs_original_w4": paired_judge(bf16_judge, original_w4_judge, JUDGE_N),
        "bf16_vs_wiki_replay": paired_judge(bf16_judge, wiki_judge, JUDGE_N),
        "bf16_vs_judge_mix": paired_judge(bf16_judge, judge_mix_judge, JUDGE_N),
        "original_w4_vs_wiki_replay": paired_judge(original_w4_judge, wiki_judge, JUDGE_N),
        "judge_mix_vs_original_w4": paired_judge(judge_mix_judge, original_w4_judge, JUDGE_N),
        "judge_mix_vs_wiki_replay": paired_judge(judge_mix_judge, wiki_judge, JUDGE_N),
    }
    math_guards = {
        "judge_mix_vs_original_w4": math_guard(judge_mix_math, original_math, MATH_N),
        "judge_mix_vs_wiki_replay": math_guard(judge_mix_math, wiki_math, MATH_N),
    }
    class_guards = {
        "judge_mix_vs_original_w4": _judge_preservation(
            counts["judge_mix"], counts["original_w4"]),
        "judge_mix_vs_wiki_replay": _judge_preservation(
            counts["judge_mix"], counts["wiki_replay"]),
        "bf16_vs_original_w4": _judge_preservation(counts["bf16"], counts["original_w4"]),
        "bf16_vs_wiki_replay": _judge_preservation(counts["bf16"], counts["wiki_replay"]),
    }
    pres_original = _preservation(
        counts["judge_mix"], counts["original_w4"],
        math_guards["judge_mix_vs_original_w4"])
    pres_wiki = _preservation(
        counts["judge_mix"], counts["wiki_replay"],
        math_guards["judge_mix_vs_wiki_replay"])
    B = counts["bf16"]["total_correct"]
    W = counts["wiki_replay"]["total_correct"]
    J = counts["judge_mix"]["total_correct"]
    denom = B - W
    numerator = J - W
    recovery = {
        "bf16_correct": B, "wiki_correct": W, "judge_mix_correct": J,
        "numerator": numerator, "denominator": denom,
        "defined": denom > 0,
        "ratio": (numerator / denom) if denom > 0 else None,
        "ge_80_exact": bool(denom > 0 and 5 * numerator >= 4 * denom),
    }
    calibration_only = bool(
        recovery["ge_80_exact"] and pres_original["passed"] and pres_wiki["passed"])
    parent = ("JUDGE_MIX" if (J > W and pres_wiki["passed"]) else "WIKI_REPLAY")
    return {
        "counts": counts, "math_counts": mcounts,
        "paired_judge_ci": judge_ci, "math_guards": math_guards,
        "class_guards": class_guards,
        "preservation_vs_original_w4": pres_original,
        "preservation_vs_wiki_replay": pres_wiki,
        "recovery": recovery,
        "calibration_only_eligible": calibration_only,
        "common_parent_if_direct_search": parent,
        "judge_question_ids": list(qids), "math_question_ids": list(mqids),
        "units": {"judge": "fraction", "math": "fraction"},
    }
