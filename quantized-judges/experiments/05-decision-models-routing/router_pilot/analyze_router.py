"""Frozen retrospective routing analysis; CPU only, root supplies separated outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from prepare_inputs import read_jsonl
from run_router import digest, file_digest, load_questions, validate_response

SEED = 295001


def tier(value):
    return ("easy", "medium", "hard", "veryhard")[min(3, int(value / .75))]


def threshold(scores, invalid, dev, target):
    values = scores[dev & ~invalid]
    return None if not len(values) else float(np.quantile(values, 1 - target, method="linear"))


def route(scores, invalid, cut):
    return np.ones(len(scores), dtype=bool) if cut is None else invalid | (scores > cut)


def metrics(bf, quant, selected):
    result = np.where(selected, bf, quant)
    n = len(bf); p = float(selected.mean())
    recover = bf & ~quant
    breaks = ~bf & quant
    random_accuracy = float(quant.mean() + p * (bf.mean() - quant.mean()))
    return dict(n=n, accuracy=float(result.mean()), all_quantized_accuracy=float(quant.mean()),
                all_bf16_accuracy=float(bf.mean()), delta_vs_quantized=float(result.mean() - quant.mean()),
                same_rate_random_accuracy=random_accuracy, delta_vs_random=float(result.mean() - random_accuracy),
                delta_vs_bf16=float(result.mean() - bf.mean()), bf16_fraction=p,
                offload_fraction=1-p, escalated=int(selected.sum()),
                recoverable_count=int(recover.sum()), recoverable_captured=int((recover & selected).sum()),
                recoverable_capture_fraction=float((recover & selected).sum()/recover.sum()) if recover.any() else None,
                break_count=int((breaks & selected).sum()), both_wrong_count=int((~bf & ~quant).sum()),
                escalated_both_wrong_count=int((~bf & ~quant & selected).sum()),
                non_escalated_errors=int((~selected & ~quant).sum()))


def bootstrap(bf, quant, selected, group_ids, draws):
    """Paired group resampling; same-rate random recomputed within every resample."""
    groups = sorted(set(group_ids))
    summaries = []
    for gid in groups:
        ix = np.asarray([x == gid for x in group_ids])
        summaries.append([ix.sum(), bf[ix].sum(), quant[ix].sum(), selected[ix].sum(),
                          np.where(selected[ix], bf[ix], quant[ix]).sum()])
    # Counts are fixed by group. Identical draws are shared by policies and arms.
    values = np.asarray(summaries, dtype=np.float64)[draws].sum(axis=1)
    n, b, q, s, r = values.T
    b, q, s, r = b/n, q/n, s/n, r/n
    stats = dict(accuracy=r, delta_vs_quantized=r-q, delta_vs_random=r-(q+s*(b-q)),
                 delta_vs_bf16=r-b, bf16_fraction=s)
    return {key: [float(x) for x in np.quantile(v, [.025, .975], method="linear")] for key, v in stats.items()}


def join_predictions(predictions, outcomes, questions, expected_rows=1800, expected_groups=300):
    pp = {r["id"]: r for r in predictions}; yy = {r["id"]: r for r in outcomes}
    if len(pp) != len(predictions) or len(yy) != len(outcomes) or set(pp) != set(yy):
        raise ValueError("duplicate or mismatched prediction/outcome IDs")
    if len(pp) != expected_rows or len({r["group_id"] for r in outcomes}) != expected_groups:
        raise ValueError("unexpected complete-panel row/group counts")
    ordered = []
    for iid in sorted(pp):
        p, y = pp[iid], yy[iid]
        if p["group_id"] != y["group_id"] or p["split"] != y["split"]:
            raise ValueError("group/split join mismatch")
        if p["prompt_text_sha256"] != y["prompt_sha256"] or p["char_count"] != y["char_count"]:
            raise ValueError("prompt identity mismatch")
        if p["questions_sha256"] != digest(questions):
            raise ValueError("question pack mismatch")
        invalid = bool(p.get("error"))
        if not invalid:
            try:
                validate_response(p["response"], questions)
            except (ValueError, KeyError, TypeError):
                invalid = True
        risk = float(p["response"]["answers"]["escalation"]["noul"]) if not invalid else 0.
        difficulty = float(p["response"]["answers"]["difficulty"]["score"]) if not invalid else 0.
        if set(y["correct"]) != {"bf16", "primary", "secondary"} or any(type(v) is not bool for v in y["correct"].values()):
            raise ValueError("incorrect outcomes contract")
        ordered.append(dict(**y, risk=risk, difficulty=difficulty, invalid=invalid, seconds=p["seconds"]))
    for gid in {r["group_id"] for r in ordered}:
        rows = [r for r in ordered if r["group_id"] == gid]
        if len({r["split"] for r in rows}) != 1 or sorted(r["variant_index"] for r in rows) != list(range(1, 7)):
            raise ValueError("split leakage or incomplete variants")
    return ordered


def analyze(rows, resamples=10000, seed=SEED):
    dev = np.asarray([r["split"] == "DEV" for r in rows]); test = ~dev
    if not dev.any() or not test.any() or any(r["split"] not in ("DEV", "TEST") for r in rows):
        raise ValueError("invalid split")
    risk = np.asarray([r["risk"] for r in rows]); difficulty = np.asarray([r["difficulty"] for r in rows])
    length = np.asarray([r["char_count"] for r in rows]); invalid = np.asarray([r["invalid"] for r in rows])
    policies, cuts = {}, {}
    for name, score, target, bad in (("risk25_primary", risk, .25, invalid), ("risk10", risk, .10, invalid),
                                     ("risk50", risk, .50, invalid), ("difficulty25", difficulty, .25, invalid),
                                     ("length25", length, .25, np.zeros(len(rows), dtype=bool))):
        cuts[name] = threshold(score, bad, dev, target)
        policies[name] = route(score, bad, cuts[name])[test]
    tested = [r for r in rows if r["split"] == "TEST"]
    gids = [r["group_id"] for r in tested]
    ng = len(set(gids))
    draws = np.random.default_rng(seed).integers(0, ng, size=(resamples, ng))
    bf = np.asarray([r["correct"]["bf16"] for r in tested])
    result = dict(protocol="router-pilot-001", bootstrap=dict(seed=seed, resamples=resamples,
                  unit="question group", test_groups=ng, thresholds_held_fixed=True), thresholds=cuts,
                  counts=dict(rows=len(rows), dev=int(dev.sum()), test=int(test.sum()), invalid=int(invalid.sum()),
                              invalid_dev=int(invalid[dev].sum()), invalid_test=int(invalid[test].sum())), arms={})
    for arm in ("primary", "secondary"):
        quant = np.asarray([r["correct"][arm] for r in tested])
        arm_result = dict(designation="GPTAQ_JUDGE_MIX primary" if arm == "primary" else "WIKI_REPLAY secondary sensitivity",
                          all_quantized_accuracy=float(quant.mean()), all_bf16_accuracy=float(bf.mean()),
                          oracle_accuracy=float((bf | quant).mean()),
                          oracle_bf16_fraction=float((bf & ~quant).mean()), policies={})
        arm_result["fixed_baselines"] = {}
        for name, selected in (("all_quantized", np.zeros(len(bf), dtype=bool)),
                               ("all_bf16", np.ones(len(bf), dtype=bool)), ("oracle", bf & ~quant)):
            baseline = metrics(bf, quant, selected)
            baseline["ci95"] = bootstrap(bf, quant, selected, gids, draws)
            arm_result["fixed_baselines"][name] = baseline
        for name, selected in policies.items():
            m = metrics(bf, quant, selected)
            ci = bootstrap(bf, quant, selected, gids, draws)
            m["ci95"] = ci
            m["accuracy_advantage_supported"] = ci["delta_vs_quantized"][0] > 0 and ci["delta_vs_random"][0] > 0
            m["preliminary_bf16_preservation_supported"] = ci["delta_vs_bf16"][0] >= -.01 and m["offload_fraction"] >= .5
            strata = {}
            for kind, labels in (("variant_index", [str(r["variant_index"]) for r in tested]),
                                 ("predicted_tier", ["invalid" if r["invalid"] else tier(r["difficulty"]) for r in tested])):
                strata[kind] = {}
                for value in sorted(set(labels)):
                    ix = np.asarray([x == value for x in labels])
                    strata[kind][value] = metrics(bf[ix], quant[ix], selected[ix])
            m["strata"] = strata
            arm_result["policies"][name] = m
        result["arms"][arm] = arm_result
    seconds = np.asarray([r["seconds"] for r in rows])
    result["router_timing"] = dict(total_measured_seconds=float(seconds.sum()), mean_seconds=float(seconds.mean()),
                                  median_seconds=float(np.median(seconds)), p95_seconds=float(np.quantile(seconds, .95)))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--outcomes", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--inference-manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError("analysis output already exists")
    manifest = json.loads(a.inference_manifest.read_text(encoding="utf-8-sig"))
    if manifest["status"] != "complete" or manifest["completed"] != 1800 or manifest["output_file_sha256"] != file_digest(a.predictions):
        raise ValueError("complete unchanged 1800-row inference receipt required before scoring")
    questions = load_questions(a.questions)
    rows = join_predictions(read_jsonl(a.predictions), read_jsonl(a.outcomes), questions)
    if Counter(r["split"] for r in rows) != {"DEV": 450, "TEST": 1350}:
        raise ValueError("expected 450DEV/1350TEST rows")
    result = analyze(rows)
    result["receipts"] = dict(predictions_sha256=file_digest(a.predictions), outcomes_sha256=file_digest(a.outcomes),
                              questions_sha256=file_digest(a.questions), inference_manifest_sha256=file_digest(a.inference_manifest),
                              analysis_script_sha256=file_digest(__file__))
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": "complete", "output_sha256": file_digest(a.output), "counts": result["counts"]}))


if __name__ == "__main__":
    main()
