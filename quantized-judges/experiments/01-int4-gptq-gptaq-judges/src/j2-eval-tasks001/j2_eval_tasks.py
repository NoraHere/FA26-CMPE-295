"""Reusable J2 evaluation collection kernels (no loaders, acceptance or HPC)."""
import copy
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for candidate in (ROOT.parent / "refs", ROOT.parent, ROOT.parent / "j2-export001",
                  ROOT.parent / "j2-solve001", ROOT.parent / "j2-calibration001"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import judge_baseline_001 as jb
import judge_compression_eval_001 as ce
import judge_fresh_001 as fr
import margin_score
import semantic_math_001 as sm
import j1_run_reference as j1

OWN_RUN_ID = "direct-int4-judge-001|j2-eval"
JUDGE_TOTAL, FIT_ITEMS, SELECT_ITEMS = 1800, 1200, 600
JUDGE_REPEAT, MATH_REPEAT = 16, 8
CORRECT_IDS = [52320, 44840, 151645]
INCORRECT_IDS = [38439, 868, 44840, 151645]


def _new_out(path):
    out = Path(path)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    out.mkdir(parents=False)
    return out


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1, sort_keys=True)


def _append(handle, value):
    handle.write(json.dumps(value, sort_keys=True) + "\n")


def _counts(counter, counts):
    trace = getattr(counter, "trace", None)
    return {"run_id": OWN_RUN_ID, "counts": counts,
            "counter_phases": copy.deepcopy(trace) if trace is not None else {}}


def _validate_binding(binding):
    if not isinstance(binding, dict):
        raise ValueError("binding must be an object")
    continuations = binding.get("continuations")
    if (not isinstance(continuations, dict)
            or continuations.get("CORRECT") != CORRECT_IDS
            or continuations.get("INCORRECT") != INCORRECT_IDS):
        raise ValueError("binding continuations differ from the frozen pins")
    return continuations


def _validate_judge_items(items):
    if not isinstance(items, list) or len(items) != JUDGE_TOTAL:
        raise ValueError("judge collection requires exactly 1800 items")
    partitions, variants = {}, {1: [0, 0], 2: [0, 0], 3: [0, 0],
                                4: [0, 0], 5: [0, 0], 6: [0, 0]}
    seen_ids, seen_pairs, groups = set(), set(), {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("judge item is not an object")
        item_id, problem_id = item.get("item_id"), item.get("problem_id")
        partition, variant = item.get("partition"), item.get("variant_index")
        if (not isinstance(item_id, str) or not item_id
                or not isinstance(problem_id, str) or not problem_id):
            raise ValueError("judge item id/problem_id is invalid")
        if partition not in ("FIT", "SELECT") or variant not in variants:
            raise ValueError("judge partition/variant is invalid")
        if item_id in seen_ids or (problem_id, variant) in seen_pairs:
            raise ValueError("duplicate judge item/group variant")
        if type(item.get("audit_correct")) is not bool:
            raise ValueError("judge audit_correct must be bool")
        ids = item.get("input_ids")
        if (not isinstance(ids, list) or not ids
                or any(type(t) is not int or t < 0 for t in ids)):
            raise ValueError("judge input_ids must be nonnegative ints")
        seen_ids.add(item_id)
        seen_pairs.add((problem_id, variant))
        partitions[partition] = partitions.get(partition, 0) + 1
        variants[variant][0 if partition == "FIT" else 1] += 1
        groups.setdefault(partition, {}).setdefault(problem_id, set()).add(variant)
    if partitions != {"FIT": FIT_ITEMS, "SELECT": SELECT_ITEMS}:
        raise ValueError("judge FIT/SELECT counts differ from 1200/600")
    for variant, (fit, select) in variants.items():
        if (fit, select) != (200, 100):
            raise ValueError(f"variant {variant} counts differ from 200/100")
    if (len(groups["FIT"]), len(groups["SELECT"])) != (200, 100):
        raise ValueError("judge FIT/SELECT group counts differ from 200/100")
    for partition, want in (("FIT", 200), ("SELECT", 100)):
        for problem_id, got in groups[partition].items():
            if got != set(range(1, 7)):
                raise ValueError(f"{partition}/{problem_id} does not have six variants")
    return items


def _validate_math_items(items):
    if not isinstance(items, list) or len(items) != 200:
        raise ValueError("math collection requires exactly 200 prepared items")
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("math item is not an object")
        problem_id, ids = item.get("problem_id"), item.get("_ids")
        if not isinstance(problem_id, str) or not problem_id or problem_id in seen:
            raise ValueError("math problem_id is missing/duplicated")
        if not isinstance(item.get("_text"), str) or not item["_text"]:
            raise ValueError("math _text is missing")
        if (not isinstance(ids, list) or not ids
                or any(type(t) is not int or t < 0 for t in ids)):
            raise ValueError("math _ids must be nonnegative ints")
        seen.add(problem_id)
    return items


def _gold_map(identity):
    gold = identity.get("gold") if isinstance(identity, dict) else None
    if not isinstance(gold, dict) or len(gold) != 200:
        raise ValueError("identity.gold must contain exactly 200 problems")
    out = {}
    for problem_id, value in gold.items():
        if isinstance(value, Fraction):
            out[problem_id] = value
        else:
            try:
                out[problem_id] = Fraction(str(value))
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError(f"invalid gold fraction for {problem_id}") from exc
    return out


def collect_judge(hf, items, binding, out_dir, counter, gen=None, scorer=None,
                  native_facts=None):
    """Collect the frozen 1800-item judge panel, FIT threshold, then SELECT."""
    items = _validate_judge_items(items)
    continuations = _validate_binding(binding)
    out = _new_out(out_dir)
    counts = {"native_primary": 0, "native_prompt_tokens": 0,
              "native_output_tokens": 0, "teacher_forwards": 0,
              "teacher_pairs_attempted": 0, "teacher_pairs_completed": 0,
              "teacher_input_tokens": 0, "native_repeats": 0,
              "repeat_prompt_tokens": 0, "repeat_output_tokens": 0}
    scores = repeats = native_journal = None
    completed = False
    error = None
    try:
        if gen is None:
            def gen(item, phase):
                return jb.hf_generate_one(hf, item["input_ids"])
        if scorer is None:
            def scorer(item, phase):
                return margin_score.score_pair(
                    hf["model"], item["input_ids"], continuations, "cuda:0")
        generator = gen
        if native_facts is not None:
            import torch
            generator = ce.native_wrap(generator, torch, native_facts)
        scores = (out / "scores.jsonl").open("x", encoding="utf-8")
        repeats = (out / "repeat.jsonl").open("x", encoding="utf-8")
        native_journal = (out / "native-primary.jsonl").open("x", encoding="utf-8")
        fit = [item for item in items if item["partition"] == "FIT"]
        select = [item for item in items if item["partition"] == "SELECT"]
        fit_margins, fit_truth, first = [], [], {}
        threshold = threshold_counts = balanced = nfit = None
        threshold_path = out / "threshold-fit.json"

        def run_item(item, use_threshold):
            with counter.phase("native_primary"):
                generated = generator(item, "primary")
            counts["native_primary"] += 1
            counts["native_prompt_tokens"] += len(item["input_ids"])
            counts["native_output_tokens"] += len(generated["token_ids"])
            _append(native_journal, {
                "run_id": OWN_RUN_ID, "item_id": item["item_id"], "phase": "primary",
                "text": generated["text"], "token_ids": generated["token_ids"],
                "finish_reason": generated["finish_reason"],
                "stop_reason": generated["stop_reason"],
                "native_label": jb.parse_label(generated["text"]),
            })
            native_journal.flush()
            counts["teacher_pairs_attempted"] += 1
            with counter.phase("teacher"):
                score = scorer(item, "primary")
            counts["teacher_pairs_completed"] += 1
            counts["teacher_forwards"] += 2
            counts["teacher_input_tokens"] += sum(
                len(item["input_ids"]) + len(cont) - 1
                for cont in continuations.values())
            record = j1._score_record(item, generated, score)
            record["run_id"] = OWN_RUN_ID
            record["collector"] = "j2-eval"
            record["native_classifier"] = record["native"]["label"]
            record["zero_classifier"] = score["zero_threshold_verdict"]
            record["fitted_classifier"] = None
            if use_threshold:
                record["threshold"] = threshold
                record["fitted_classifier"] = (
                    "CORRECT" if score["margin"] > threshold else "INCORRECT")
                record["fitted_verdict"] = record["fitted_classifier"]
            _append(scores, record)
            if item["partition"] == "FIT":
                fit_margins.append(score["margin"])
                fit_truth.append(item["audit_correct"])
            if len(first) < JUDGE_REPEAT:
                first[item["item_id"]] = generated
            return record

        for item in fit:
            run_item(item, False)
        threshold, threshold_counts, balanced, nfit = margin_score.fit_threshold(
            fit_margins, fit_truth)
        _write_json(threshold_path, {"threshold": threshold, "counts": threshold_counts,
                                     "balancedacc": balanced, "nfit": nfit,
                                     "run_id": OWN_RUN_ID})
        for item in select:
            run_item(item, True)
        for item in items[:JUDGE_REPEAT]:
            with counter.phase("native_repeat"):
                generated = generator(item, "repeat")
            base = first[item["item_id"]]
            same = (generated["token_ids"] == base["token_ids"]
                    and generated["text"] == base["text"]
                    and generated["finish_reason"] == base["finish_reason"]
                    and generated["stop_reason"] == base["stop_reason"])
            _append(repeats, {"run_id": OWN_RUN_ID, "item_id": item["item_id"],
                              "match": same, "token_ids": generated["token_ids"],
                              "text": generated["text"],
                              "finish_reason": generated["finish_reason"],
                              "stop_reason": generated["stop_reason"]})
            counts["native_repeats"] += 1
            counts["repeat_prompt_tokens"] += len(item["input_ids"])
            counts["repeat_output_tokens"] += len(generated["token_ids"])
            if not same:
                raise AssertionError(f"native repeat mismatch for {item['item_id']}")
        completed = True
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        for handle in (scores, repeats, native_journal):
            if handle is not None:
                handle.close()
        body = _counts(counter, counts)
        body.update(completed=completed, error=error,
                    threshold_file="threshold-fit.json" if (out / "threshold-fit.json").is_file() else None)
        _write_json(out / "counts.json", body)
    return {"run_id": OWN_RUN_ID, "counts": counts, "completed": completed}


def collect_math(hf, prepared_math, out_dir, counter, identity, gen=None):
    """Collect the frozen 200-item math panel with a copied 1024-token config."""
    prepared_math = _validate_math_items(prepared_math)
    if not isinstance(identity, dict):
        raise ValueError("math identity must be an object")
    for key in ("plan_sha256", "arm", "profile", "param_sha256", "artifact_sha256"):
        if not isinstance(identity.get(key), str) or not identity[key]:
            raise ValueError(f"math identity.{key} is missing")
    gold = _gold_map(identity)
    if set(gold) != {item["problem_id"] for item in prepared_math}:
        raise ValueError("gold keys do not match the prepared math problems")
    eos_ids = identity.get("eos_ids", hf.get("eos_ids"))
    if not isinstance(eos_ids, list) or not eos_ids:
        raise ValueError("math eos_ids are missing")
    out = _new_out(out_dir)
    gcm = copy.deepcopy(hf["gc"])
    gcm.max_new_tokens = fr.MATH_MAX_NEW
    if (gcm.max_new_tokens, gcm.do_sample, gcm.num_beams,
            gcm.repetition_penalty) != (fr.MATH_MAX_NEW, False, 1, 1.0):
        raise ValueError("math generation config is not greedy max_new_tokens=1024")
    hf_math = {**hf, "gc": gcm}
    counts = {"primary": 0, "repeat": 0, "primary_prompt_tokens": 0,
              "primary_output_tokens": 0, "repeat_prompt_tokens": 0,
              "repeat_output_tokens": 0}
    rows = repeat_rows = None
    completed = False
    error = None
    try:
        if gen is None:
            def gen(item, phase):
                return jb.hf_generate_one(hf_math, item["_ids"])
        rows = (out / "math.jsonl").open("x", encoding="utf-8")
        repeat_rows = (out / "math_repeat.jsonl").open("x", encoding="utf-8")
        first = {}
        for index, item in enumerate(prepared_math):
            base = {"item_id": item.get("item_id", item["problem_id"]),
                    "problem_id": item["problem_id"], "arm": item.get("arm", "MATH"),
                    "question_index": item.get("question_index", index),
                    "variant_index": item.get("variant_index", 0),
                    "arm_index": item.get("arm_index", index),
                    "prompt_sha256": item.get("prompt_sha256", jb.sha256_text(item["_text"])),
                    "token_sha256": item.get("token_sha256", jb.token_hash(item["_ids"])),
                    "n_prompt_tokens": item.get("n_prompt_tokens", len(item["_ids"])),
                    "_ids": item["_ids"], "_text": item["_text"]}
            with counter.phase("math_primary"):
                generated = gen(base, "primary")
            record = ce.build_record(identity["plan_sha256"], identity["arm"], "math",
                                     identity["profile"], identity["param_sha256"],
                                     identity["artifact_sha256"], base, "primary",
                                     generated, eos_ids, gold)
            record["run_id"] = OWN_RUN_ID
            record["collector"] = "j2-eval"
            _append(rows, record)
            counts["primary"] += 1
            counts["primary_prompt_tokens"] += len(base["_ids"])
            counts["primary_output_tokens"] += len(generated["token_ids"])
            if index < MATH_REPEAT:
                first[base["item_id"]] = (base, generated)
        for item_id, (base, original) in first.items():
            with counter.phase("math_repeat"):
                generated = gen(base, "repeat")
            same = (generated["token_ids"] == original["token_ids"]
                    and generated["text"] == original["text"]
                    and generated["finish_reason"] == original["finish_reason"]
                    and generated["stop_reason"] == original["stop_reason"])
            record = ce.build_record(identity["plan_sha256"], identity["arm"], "math",
                                     identity["profile"], identity["param_sha256"],
                                     identity["artifact_sha256"], base, "repeat",
                                     generated, eos_ids, gold)
            record["run_id"] = OWN_RUN_ID
            record["collector"] = "j2-eval"
            record["primary_token_ids_equal"] = same
            _append(repeat_rows, record)
            counts["repeat"] += 1
            counts["repeat_prompt_tokens"] += len(base["_ids"])
            counts["repeat_output_tokens"] += len(generated["token_ids"])
            if not same:
                raise AssertionError(f"math repeat mismatch for {item_id}")
        completed = True
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        for handle in (rows, repeat_rows):
            if handle is not None:
                handle.close()
        body = _counts(counter, counts)
        body.update(completed=completed, error=error)
        _write_json(out / "counts.json", body)
    return {"run_id": OWN_RUN_ID, "counts": counts, "completed": completed}
