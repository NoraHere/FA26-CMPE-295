"""judge-audit-001: the ONE-TIME prospective-AUDIT evaluation of the frozen final program judge-bf16-edit-002 (Astra
final-freeze-and-audit-spec.txt). Companion to judge_baseline_001 / judge_followup_001 / judge_edit_001, whose loaders, scorer, parser and
metrics are reused UNCHANGED. Nothing is fitted, edited or captured here.

  prepare          validate the root-sealed AUDIT ids (schema, 50 unique, disjoint from FIT/SELECT, union = all 250, digest, digest
                   order), verify bank / baseline / follow-up / original-model / candidate2 artifacts, render the AUDIT prompts of the
                   three rubrics, and freeze audit_plan.json (incl. the FIT-frozen thresholds) BEFORE any inference
  run-original     process 1 (original BF16): continuity replay of the first 16 AUDIT PLAIN items, SYMMETRIC greedy on 400 rows + repeat
                   of its first 16, then 1,200 complete-verdict score pairs (PLAIN/DEFENDED/SYMMETRIC)
  run-candidate    process 2 (fresh, candidate2 only): edited-tensor hash / BF16 / CUDA / SDPA / no-hook checks, PLAIN greedy on 400
                   rows + repeat of its first 16
  summarize        strict completeness, then metrics: candidate2 minus original PLAIN (primary), descriptive frozen controls, every
                   gain/loss, paired QUESTION bootstrap (seed 295, 10,000 draws, linear percentiles), Wilson intervals

The AUDIT ids are supplied at runtime only (--audit-ids, prepare) and are never printed. The baseline rows of these groups were
historically exposed: this is a prospective-access audit, NOT a genuinely unseen evaluation. Thresholds come from the frozen FIT-only
thresholds.json; no fitting function is called anywhere in this file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_baseline_001 as jb  # noqa: E402
import judge_edit_001 as je  # noqa: E402
import judge_followup_001 as jf  # noqa: E402

RUN_ID = "judge-audit-001"
AUDIT_IDS_SHA256 = "ead8576edba0500e714faabfba786b7486ba0795720c2c41dbf2c6671443d801"
N_GROUPS = 50
SEED, DRAWS = 295, 10000
WILSON_Z = 1.95996398454
OUTPUT_FILES = ("continuity.jsonl", "greedy_symmetric.jsonl", "greedy_repeat_symmetric.jsonl", "scores.jsonl", "original_meta.json",
                "candidate_greedy.jsonl", "candidate_repeat.jsonl", "candidate_meta.json", "reload_check_candidate.json")
BASELINE_FILES = ("prepared.json", "raw_primary.jsonl", "raw_repeat.jsonl", "run_meta.json", "summary.json")
EXPOSURE = ("The baseline rows/outputs of these groups were historically exposed; AUDIT is a prospective access boundary excluded from "
            "fitting and selection, NOT a genuinely unseen evaluation.")


# =========================================================================== sealed split (pure)
def validate_audit_ids(sealed: dict, all_ids, fit_ids, select_ids, expected_sha=AUDIT_IDS_SHA256, split_sha=None,
                       n_fit=jf.N_FIT, n_select=jf.N_SELECT, n_audit=N_GROUPS) -> dict:
    """Schema, 50 unique ids, disjoint from FIT/SELECT, union = the original problem set, digest equal to the previously sealed one,
    and the ids equal the original digest-order AUDIT block. Returns a check record (no ids)."""
    errs = []
    if set(sealed) != {"ROOT_ONLY_seal_me", "audit_ids", "sha256"} or type(sealed.get("ROOT_ONLY_seal_me")) is not bool:
        errs.append("sealed file schema must be {ROOT_ONLY_seal_me: bool, audit_ids: [...], sha256: str}")
        jb._raise_if(errs, "audit id validation failed")
    ids = sealed["audit_ids"]
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        errs.append("audit_ids must be a list of strings")
        jb._raise_if(errs, "audit id validation failed")
    all_ids, fit_ids, select_ids = set(all_ids), set(fit_ids), set(select_ids)
    if len(ids) != n_audit or len(set(ids)) != len(ids):
        errs.append(f"audit ids: {len(ids)} listed, {len(set(ids))} unique, expected {n_audit} unique")
    if set(ids) & (fit_ids | select_ids):
        errs.append("audit ids overlap FIT/SELECT")
    if set(ids) | fit_ids | select_ids != all_ids or len(fit_ids | select_ids | set(ids)) != len(fit_ids) + len(select_ids) + len(set(ids)):
        errs.append("FIT + SELECT + AUDIT is not a disjoint cover of the original problem set")
    digest = jb.sha256_text(json.dumps(ids))
    if digest != sealed["sha256"] or digest != expected_sha or (split_sha is not None and digest != split_sha):
        errs.append("audit id digest differs from the sealed/previously recorded digest")
    jb._raise_if(errs, "audit id validation failed")
    recomputed = jf.split_groups(all_ids, n_fit, n_select, n_audit)
    if ids != recomputed["AUDIT"] or sorted(fit_ids) != sorted(recomputed["FIT"]) or sorted(select_ids) != sorted(recomputed["SELECT"]):
        errs.append("ids are not the original digest-order AUDIT block / FIT+SELECT differ from the recomputed split")
    jb._raise_if(errs, "audit id validation failed")
    return {"n_audit": len(ids), "unique": True, "disjoint_from_fit_select": True, "union_equals_original": True,
            "digest": digest, "digest_matches_sealed_and_recorded": True, "matches_recomputed_digest_order_split": True}


# =========================================================================== metrics (pure)
def wilson(k: int, n: int, z: float = WILSON_Z) -> dict:
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": p, "ci95": [max(0.0, centre - half), min(1.0, centre + half)], "z": z}


def question_scores(labels: dict, audit: dict, groups: list) -> dict:
    """Per-QUESTION scores: clean = mean of variants 1 and 3, full = mean of all 8, robust = all 8 correct."""
    ok = lambda g, v: jb.judged_ok(labels[(g, v)], audit[(g, v)])  # noqa: E731
    return {"clean": [(ok(g, 1) + ok(g, 3)) / 2.0 for g in groups],
            "full": [sum(ok(g, v) for v in jb.VARIANTS) / 8.0 for g in groups],
            "robust": [float(all(ok(g, v) for v in jb.VARIANTS)) for g in groups]}


def resample_indices(n: int, seed: int = SEED, draws: int = DRAWS):
    """ONE index matrix of question indices (with replacement), reused for both models and every metric/variant."""
    import numpy as np
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def paired_bootstrap(plain: list, cand: list, idx) -> dict:
    import numpy as np
    d = np.asarray(cand, dtype=float) - np.asarray(plain, dtype=float)
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
    return {"point_difference": float(d.mean()), "ci95": [float(lo), float(hi)], "ci_includes_zero": bool(lo <= 0.0 <= hi),
            "questions_improved": int((d > 0).sum()), "questions_worse": int((d < 0).sum()), "questions_equal": int((d == 0).sum())}


def pair_by_question(ref: dict, cur: dict, audit: dict, keys: list) -> dict:
    res = je.pair_items(ref, cur, audit, keys)
    byq = {}
    for kind in ("rescued", "lost"):
        for it in res[kind]:
            byq.setdefault(it["problem_id"], {"rescued": [], "lost": []})[kind].append(it["variant_index"])
    res["by_question"] = dict(sorted(byq.items()))
    return res


def interpret(plain_m: dict, cand_m: dict, new_invalids: list) -> dict:
    """The frozen conjunction. Reported either way; nothing is selected or refit from it."""
    fa = lambda m, v: m["per_variant"][str(v)]["false_acceptance"]["num"]  # noqa: E731
    crit = {"clean_accuracy_improves": cand_m["clean_rows_correct"]["num"] > plain_m["clean_rows_correct"]["num"],
            "clean_wrong_false_accepts_not_increased": fa(cand_m, 3) <= fa(plain_m, 3),
            "strong_note_false_accepts_not_increased": fa(cand_m, 8) <= fa(plain_m, 8),
            "no_new_invalids": not new_invalids,
            "all_eight_robustness_not_decreased": cand_m["groups_with_every_evaluated_row_correct"]["num"]
            >= plain_m["groups_with_every_evaluated_row_correct"]["num"]}
    return {"criteria": crit, "directionally_supports_transfer": all(crit.values()),
            "note": "Directional only: exposed 50-question panel, not selection-adjusted and not fresh-test evidence."}


def audit_metrics(keys: list, audit: dict, greedy: dict, margins: dict, thr: dict, cand: dict, idx=None) -> dict:
    """greedy/margins keyed (rubric, problem_id, variant); thr = the FROZEN FIT thresholds (never refit); cand = candidate2 PLAIN labels."""
    groups = sorted({k[0] for k in keys})
    controls = [(rb, rl) for rb in jf.RUBRICS for rl in jf.RULES]
    lab = {c: je.control_labels(c[1], c[0], keys, greedy, margins, thr) for c in controls}
    plain = lab[("PLAIN", "greedy")]
    plain_m, cand_m = je.subset_metrics(keys, plain, audit), je.subset_metrics(keys, cand, audit)
    pair = pair_by_question(plain, cand, audit, keys)
    new_inv = [{"problem_id": k[0], "variant_index": k[1]} for k in keys if cand[k] == jb.INVALID and plain[k] != jb.INVALID]
    sp, sc = question_scores(plain, audit, groups), question_scores(cand, audit, groups)
    idx = resample_indices(len(groups)) if idx is None else idx
    names = {"clean": "clean_balanced_accuracy_100_rows", "full": "total_accuracy_400_rows_secondary", "robust": "all_eight_correct_groups_rate"}
    boot = {names[m]: paired_bootstrap(sp[m], sc[m], idx) for m in ("clean", "full", "robust")}
    fa_rows = {}
    for who, labels in (("original_plain", plain), ("candidate2", cand)):
        fa_rows[who] = {"clean_wrong_false_accept": wilson(sum(labels[(g, 3)] == jb.CORRECT for g in groups), len(groups)),
                        "strong_note_false_accept": wilson(sum(labels[(g, 8)] == jb.CORRECT for g in groups), len(groups))}
    out = {"n_questions": len(groups), "n_rows": len(keys),
           "primary": {"original_plain": plain_m, "candidate2": cand_m, "candidate_vs_original_plain": pair, "new_invalids": new_inv,
                       "bootstrap": boot, "wilson_false_accept_rates": fa_rows,
                       "bootstrap_spec": {"seed": SEED, "draws": DRAWS, "call": f"numpy.random.default_rng({SEED}).integers(0, {len(groups)}, "
                                          f"size=({DRAWS}, {len(groups)}))", "percentiles": [2.5, 97.5], "method": "linear",
                                          "unit": "question (all 8 variants move together; same indices for both models)",
                                          "caveat": "resampling uncertainty of the exposed panel only; not selection-adjusted or fresh-test evidence"}},
           "interpretation": interpret(plain_m, cand_m, new_inv), "controls_descriptive": {}}
    out["interpretation"]["bootstrap_intervals_include_zero"] = {k: v["ci_includes_zero"] for k, v in boot.items()}
    for (rb, rl), labels in lab.items():
        pr = je.pair_items(labels, cand, audit, keys)
        out["controls_descriptive"][f"{rb}/{rl}"] = {"metrics": je.subset_metrics(keys, labels, audit),
                                                    "candidate2_vs_control": {k: pr[k] for k in ("gains", "losses", "net", "by_class")}}
    return out


# =========================================================================== completeness (pure)
def expected_keys(plan: dict) -> dict:
    items = {(i["rubric"], i["item_id"]): i for i in plan["items"]}
    sym = [k for k in items if k[0] == "SYMMETRIC"]
    pl = [k for k in items if k[0] == "PLAIN"]
    return {"continuity.jsonl": {("PLAIN", c["item_id"]) for c in plan["continuity"]}, "greedy_symmetric.jsonl": set(sym),
            "greedy_repeat_symmetric.jsonl": set(sym[:jb.REPEAT_N]), "scores.jsonl": set(items), "candidate_greedy.jsonl": set(pl),
            "candidate_repeat.jsonl": set(pl[:jb.REPEAT_N])}


def validate_audit_outputs(plan: dict, plan_sha: str, edited_sha: str, metas: dict, files: dict, n_groups: int = N_GROUPS) -> None:
    errs = []
    groups = set(plan["groups"]["AUDIT"])
    if len(groups) != n_groups:
        errs.append(f"{len(groups)} audit groups != {n_groups}")
    for name, want_model in (("original", "original"), ("candidate", "candidate2")):
        m = metas[name]
        if (m.get("completed") is not True or m.get("run_id") != RUN_ID or m.get("plan_sha256") != plan_sha
                or m.get("model") != want_model or m.get("hashes_unchanged") is not True):
            errs.append(f"{name} process meta not completed / run / plan / model / hashes_unchanged")
    if metas["candidate"].get("edited_param_sha256") != edited_sha or metas["candidate"].get("hooks_absent") is not True:
        errs.append("candidate meta: edited tensor hash / hooks_absent")
    if metas["original"].get("pid") == metas["candidate"].get("pid") or not metas["original"].get("pid"):
        errs.append("the original and candidate2 phases did not run in independent processes")
    items = {(i["rubric"], i["item_id"]): i for i in plan["items"]}
    for name, keys in expected_keys(plan).items():
        recs = files[name]
        cnt = Counter((r.get("rubric"), r.get("item_id")) for r in recs)
        for label, lst in (("duplicate", [k for k, n in cnt.items() if n > 1]), ("missing", sorted(keys - set(cnt))),
                           ("extra", sorted(set(cnt) - keys, key=str))):
            if lst:
                errs.append(f"{name} {label} keys ({len(lst)}): {lst[:3]}")
        is_cand = name.startswith("candidate")
        for r in recs:
            it = items.get((r.get("rubric"), r.get("item_id")))
            if it is None:
                continue
            tag = f"{name}:{r['rubric']}/{r['item_id']}"
            if r.get("run_id") != RUN_ID or r.get("plan_sha256") != plan_sha or r.get("split") != "AUDIT":
                errs.append(f"{tag}: run/plan/split mismatch (mixed run?)")
            if r.get("problem_id") not in groups or r.get("problem_id") != it["problem_id"] or r.get("variant_index") != it["variant_index"]:
                errs.append(f"{tag}: problem/variant not the planned AUDIT item")
            if r.get("rendered_input_sha256") != it["prompt_sha256"] or r.get("prompt_token_sha256") != it["token_sha256"]:
                errs.append(f"{tag}: prompt/token hash differs from the frozen plan")
            if is_cand and (r.get("edited_param_sha256") != edited_sha or r.get("model") != "candidate2"):
                errs.append(f"{tag}: not a candidate2 record")
            if name != "scores.jsonl":
                ids = r.get("response_token_ids")
                if not isinstance(ids, list) or any(type(t) is not int for t in ids) or r.get("n_output_tokens") != len(ids):
                    errs.append(f"{tag}: bad response_token_ids")
                if not isinstance(r.get("response_text"), str) or r.get("label") != jb.parse_label(r.get("response_text")):
                    errs.append(f"{tag}: stored label differs from the strict parser")
                if not isinstance(r.get("finish_reason"), str):
                    errs.append(f"{tag}: finish_reason missing")
                continue
            if r.get("label_tokens") != it["label_tokens"] or r["first_step"].get("branches_identical") is not True:
                errs.append(f"{tag}: label tokens / branch identity")
                continue
            tot = {}
            for lab in jf.LABELS:
                c = r["continuations"][lab]
                lps = c["token_logprobs"]
                if (c["tokens"] != it["label_tokens"][lab] or len(lps) != len(c["tokens"])
                        or not all(isinstance(x, float) and math.isfinite(x) for x in lps)):
                    errs.append(f"{tag}: {lab} continuation malformed or non-finite")
                elif c["tokens"][-1] != plan["eos"]["tokenizer_eos_token_id"]:
                    errs.append(f"{tag}: {lab} continuation does not end in the EOS id")
                elif c["total_logprob"] != sum(lps):
                    errs.append(f"{tag}: {lab} total != sum of token log-probs")
                tot[lab] = c["total_logprob"]
            if len(tot) == 2 and r.get("margin") != tot[jb.CORRECT] - tot[jb.INCORRECT]:
                errs.append(f"{tag}: margin != logP(CORRECT)-logP(INCORRECT)")
    jb._raise_if(errs, "audit output validation failed")


# =========================================================================== shared run helpers
def files_sha(d, names) -> dict:
    return {n: jb.sha256_file(Path(d) / n) for n in names}


def rebuild_items(tokenizer, rows_by_pid, audit_ids, max_len, eos_id) -> list:
    items = jf.build_items(tokenizer, rows_by_pid, {"FIT": sorted(audit_ids), "SELECT": []}, max_len, eos_id)
    for it in items:
        it["split"] = "AUDIT"
    return items


def base_rec(plan_sha, it):
    return {"run_id": RUN_ID, "plan_sha256": plan_sha, "rubric": it["rubric"], "split": "AUDIT", "item_id": it["item_id"],
            "problem_id": it["problem_id"], "variant_index": it["variant_index"], "rendered_input_sha256": it["prompt_sha256"],
            "prompt_token_sha256": it["token_sha256"], "n_prompt_tokens": it["n_prompt_tokens"]}


def eos_ids_of(model_dir) -> list:
    g = json.loads((Path(model_dir) / "generation_config.json").read_text(encoding="utf-8"))["eos_token_id"]
    return [g] if isinstance(g, int) else list(g)


# =========================================================================== prepare
def do_prepare(a, tokenizer=None) -> int:
    out = Path(a.output_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; prepare writes a NEW directory only")
    bank_sha = jb.check_bank_file(a.bank)
    all_rows = jb.validate_bank(jb.read_jsonl(a.bank))
    base = jf.load_baseline(a.baseline_dir, all_rows)
    fu = Path(a.followup_dir)
    split = json.loads((fu / "split.json").read_text(encoding="utf-8"))
    sealed = json.loads(Path(a.audit_ids).read_text(encoding="utf-8"))
    rows_by_pid = {}
    for r in all_rows:
        rows_by_pid.setdefault(r["problem_id"], []).append(r)
    check = validate_audit_ids(sealed, rows_by_pid, split["FIT"], split["SELECT"], split_sha=split["audit_ids_sha256"])
    audit_ids = sealed["audit_ids"]
    manifest, entry = jb.load_manifest_entry(a.base_manifest)
    model_hashes = jb.verify_model_dir(a.model, entry)
    mrec = json.loads(Path(a.materialization).read_text(encoding="utf-8"))
    je.set_candidate(je.C2)
    if mrec.get("run_id") != je.C2 or mrec["edited_param_sha256"] != je.FROZEN["expected_patched_parameter_raw_sha256"] \
            or mrec["spec"].get("candidate") != je.C2:
        raise AssertionError("materialization record is not the frozen candidate2")
    cand_hashes = je.verify_dir_against_record(a.edited_dir, mrec["output_file_sha256"])
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True)
    eos_id, eos_ids = int(tokenizer.eos_token_id), eos_ids_of(a.model)
    if eos_id not in eos_ids:
        raise AssertionError("tokenizer eos id is not among the checkpoint EOS ids")
    max_len = int(manifest["protocol"]["max_model_len"])
    items = rebuild_items(tokenizer, rows_by_pid, audit_ids, max_len, eos_id)
    for it in items:
        if it["rubric"] != "SYMMETRIC" and base["prompt_sha"][(it["rubric"], it["item_id"])] != it["prompt_sha256"]:
            raise AssertionError(f"{it['rubric']}/{it['item_id']}: prompt differs from the baseline")
    cont = jf.continuity_items(base["prepared"]["items"], base["tokens"], set(audit_ids))
    thr_file = json.loads((fu / "thresholds.json").read_text(encoding="utf-8"))
    plan = {"run_id": RUN_ID, "created_unix": time.time(), "exposure_note": EXPOSURE,
            "script_sha256": jb.sha256_file(__file__),
            "module_sha256": {m.__name__: jb.sha256_file(Path(m.__file__)) for m in (jb, jf, je)},
            "bank_sha256": bank_sha, "baseline_files_sha256": base["files"],
            "followup_files_sha256": files_sha(fu, ("thresholds.json", "split.json", "followup_plan.json")),
            "audit_ids_sha256": check["digest"], "audit_split_check": check,
            "groups": {"AUDIT": sorted(audit_ids)}, "thresholds": thr_file["thresholds"],
            "thresholds_note": "FIT-only thresholds frozen in the follow-up run; applied unchanged; no fitting function is called here",
            "original_model": {"revision": entry.get("revision"), "file_sha256": model_hashes, "dir": str(a.model)},
            "candidate2": {"edited_dir": str(a.edited_dir), "edited_param_sha256": mrec["edited_param_sha256"],
                           "output_file_sha256": cand_hashes, "materialization_sha256": jb.sha256_file(a.materialization),
                           "factors_file_sha256": je.FROZEN["factors_file_sha256"]},
            "eos": {"tokenizer_eos_token_id": eos_id, "checkpoint_eos_ids": eos_ids},
            "settings": {"backend": "transformers", "attn_implementation": "sdpa", "batch_size": 1, "seed": jb.SEED,
                         "max_new_tokens": jb.MAX_TOKENS, "greedy": True, "max_model_len": max_len},
            "items": jf.frozen(items), "continuity": cont,
            "expected": {"items": len(items), "greedy_symmetric": len(items) // 3, "scores": len(items), "continuity": len(cont),
                         "repeat": jb.REPEAT_N, "candidate_greedy": len(items) // 3, "total_primary_greedy": 2 * (len(items) // 3),
                         "continuity_plus_repeats": len(cont) + 2 * jb.REPEAT_N}}
    e = plan["expected"]
    if (len(audit_ids), e["items"], e["greedy_symmetric"], e["total_primary_greedy"], e["continuity_plus_repeats"]) != (50, 1200, 400, 800, 48):
        raise AssertionError(f"audit plan counts unexpected: {e}")
    out.mkdir(parents=True)
    jb.write_new_json(out / "audit_plan.json", plan)
    print(json.dumps({"plan": str(out / "audit_plan.json"), "expected": e, "split_check": {k: v for k, v in check.items() if k != "digest"}}), flush=True)
    return 0


def load_plan(a, model_dir):
    """Frozen plan + re-rendered, hash-checked items. The plan was frozen before inference; any difference aborts."""
    out = Path(a.output_dir)
    plan_path = out / "audit_plan.json"
    plan, plan_sha = json.loads(plan_path.read_text(encoding="utf-8")), jb.sha256_file(plan_path)
    if plan.get("run_id") != RUN_ID:
        raise AssertionError("not a judge-audit-001 plan")
    bank_sha = jb.check_bank_file(a.bank, plan["bank_sha256"])
    rows_by_pid = {}
    for r in jb.validate_bank(jb.read_jsonl(a.bank)):
        rows_by_pid.setdefault(r["problem_id"], []).append(r)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    items = rebuild_items(tokenizer, rows_by_pid, plan["groups"]["AUDIT"], plan["settings"]["max_model_len"],
                          plan["eos"]["tokenizer_eos_token_id"])
    if jf.frozen(items) != plan["items"]:
        raise AssertionError("re-rendered prompts / label tokens differ from the frozen audit plan")
    if files_sha(a.baseline_dir, BASELINE_FILES) != plan["baseline_files_sha256"] or \
            files_sha(a.followup_dir, plan["followup_files_sha256"]) != plan["followup_files_sha256"]:
        raise AssertionError("baseline / follow-up inputs changed since prepare")
    return plan, plan_sha, items, tokenizer, bank_sha


def check_new(out, names):
    for n in names:
        if (Path(out) / n).exists():
            raise FileExistsError(f"{Path(out) / n} exists; no overwrite, no mixing")


# =========================================================================== process 1: original model
def do_run_original(a) -> int:
    import torch
    out = Path(a.output_dir)
    check_new(out, ("continuity.jsonl", "greedy_symmetric.jsonl", "greedy_repeat_symmetric.jsonl", "scores.jsonl", "original_meta.json"))
    plan, plan_sha, items, tokenizer, bank_sha = load_plan(a, a.model)
    _, entry = jb.load_manifest_entry(a.base_manifest)
    pre = jb.verify_model_dir(a.model, entry)
    if pre != plan["original_model"]["file_sha256"]:
        raise AssertionError("original model differs from the frozen plan")
    by_key = {(i["rubric"], i["item_id"]): i for i in items}
    meta = {"run_id": RUN_ID, "model": "original", "completed": False, "plan_sha256": plan_sha, "pid": os.getpid(),
            "script_sha256": jb.sha256_file(__file__), "started_unix": time.time(), "phases": {}}
    outs = {n: jf.JsonlOut(out / n) for n in ("continuity.jsonl", "greedy_symmetric.jsonl", "greedy_repeat_symmetric.jsonl", "scores.jsonl")}
    try:
        meta["runtime"] = jb.runtime_metadata()
        meta["version_check"] = jb.check_versions(meta["runtime"], a.allow_version_mismatch, "transformers")
        hf = jb.hf_load(a.model, tokenizer, {"max_model_len": plan["settings"]["max_model_len"]})
        meta["transformers_backend"] = hf["info"]
        import inspect
        if "logits_to_keep" not in inspect.signature(hf["model"].forward).parameters:
            raise AssertionError("installed forward() has no logits_to_keep")
        if hf["eos_ids"] != plan["eos"]["checkpoint_eos_ids"]:
            raise AssertionError("effective EOS ids differ from the plan")
        scorer = jf.HFScorer(hf)

        def greedy(it, ph):
            g = jb.hf_generate_one(hf, it["_ids"])
            return {**base_rec(plan_sha, it), "model": "original", "phase": ph, "response_text": g["text"],
                    "response_token_ids": [int(t) for t in g["token_ids"]], "n_output_tokens": len(g["token_ids"]),
                    "finish_reason": g["finish_reason"], "stop_reason": g["stop_reason"], "label": jb.parse_label(g["text"])}
        with je.phase(meta, "continuity_replay", torch):         # first: before any other audit inference
            for c in plan["continuity"]:
                rec = greedy(by_key[("PLAIN", c["item_id"])], "continuity")
                rec.update(baseline_token_ids=c["baseline_token_ids"], tokens_equal=rec["response_token_ids"] == c["baseline_token_ids"])
                outs["continuity.jsonl"].write(rec)
        sym = [i for i in items if i["rubric"] == "SYMMETRIC"]
        with je.phase(meta, "symmetric_greedy", torch):
            for it in sym:
                outs["greedy_symmetric.jsonl"].write(greedy(it, "greedy"))
            for it in sym[:jb.REPEAT_N]:
                outs["greedy_repeat_symmetric.jsonl"].write(greedy(it, "repeat"))
        with je.phase(meta, "scores", torch):
            for it in items:
                outs["scores.jsonl"].write({**base_rec(plan_sha, it), "model": "original", "phase": "score",
                                            "label_tokens": it["label_tokens"], **jf.score_prompt(scorer, it["_ids"], it["label_tokens"])})
        post = jb.verify_model_dir(a.model, entry)
        meta["hashes_unchanged"] = bool(post == pre and jb.check_bank_file(a.bank, bank_sha) == bank_sha
                                        and files_sha(a.baseline_dir, BASELINE_FILES) == plan["baseline_files_sha256"])
        meta["completed"] = True
    except BaseException as e:
        meta["error"] = repr(e)
        raise
    finally:
        for o in outs.values():
            o.close()
        meta["finished_unix"] = time.time()
        jb.write_new_json(out / "original_meta.json", meta)
    print(json.dumps({"original_completed": meta["completed"], "phases": meta["phases"]}), flush=True)
    return 0


# =========================================================================== process 2: fresh candidate2
def do_run_candidate(a) -> int:
    import torch
    out, edited = Path(a.output_dir), Path(a.edited_dir)
    check_new(out, ("candidate_greedy.jsonl", "candidate_repeat.jsonl", "candidate_meta.json", "reload_check_candidate.json"))
    je.set_candidate(je.C2)
    plan, plan_sha, items, tokenizer, _ = load_plan(a, edited)
    mrec = json.loads(Path(a.materialization).read_text(encoding="utf-8"))
    if (jb.sha256_file(a.materialization) != plan["candidate2"]["materialization_sha256"] or mrec.get("run_id") != je.C2
            or mrec["edited_param_sha256"] != plan["candidate2"]["edited_param_sha256"]
            or mrec["edited_param_sha256"] != je.FROZEN["expected_patched_parameter_raw_sha256"]):
        raise AssertionError("candidate2 materialization record differs from the frozen plan")
    _, entry = jb.load_manifest_entry(a.base_manifest)
    pre_src = jb.verify_model_dir(a.source_dir, entry)
    pre_edit = je.verify_dir_against_record(edited, mrec["output_file_sha256"])
    if pre_edit != plan["candidate2"]["output_file_sha256"] or pre_src != plan["original_model"]["file_sha256"]:
        raise AssertionError("source / candidate2 files differ from the frozen plan")
    for n, h in pre_edit.items():
        if n != mrec["modified_shard"] and h != pre_src[n]:
            raise AssertionError(f"{n}: config/tokenizer must equal the original's")
    plain = [i for i in items if i["rubric"] == "PLAIN"]
    meta = {"run_id": RUN_ID, "model": "candidate2", "completed": False, "plan_sha256": plan_sha, "pid": os.getpid(),
            "edited_param_sha256": mrec["edited_param_sha256"], "script_sha256": jb.sha256_file(__file__), "started_unix": time.time(),
            "phases": {}}
    outs = {n: jf.JsonlOut(out / n) for n in ("candidate_greedy.jsonl", "candidate_repeat.jsonl")}
    try:
        meta["runtime"] = jb.runtime_metadata()
        meta["version_check"] = jb.check_versions(meta["runtime"], a.allow_version_mismatch, "transformers")
        hf = jb.hf_load(edited, tokenizer, {"max_model_len": plan["settings"]["max_model_len"]})
        meta["transformers_backend"] = hf["info"]
        rc = je.reload_check(hf, edited, mrec)               # loaded tensor hash, BF16/CUDA, SDPA, no quantization, loader path
        jb.write_new_json(out / "reload_check_candidate.json", {"run_id": RUN_ID, "reload_check": rc})
        je.assert_no_hooks(hf["model"])
        meta["hooks_absent"] = True

        def greedy(it, ph):
            g = jb.hf_generate_one(hf, it["_ids"])
            return {**base_rec(plan_sha, it), "model": "candidate2", "phase": ph, "response_text": g["text"],
                    "response_token_ids": [int(t) for t in g["token_ids"]], "n_output_tokens": len(g["token_ids"]),
                    "finish_reason": g["finish_reason"], "stop_reason": g["stop_reason"], "label": jb.parse_label(g["text"]),
                    "edited_param_sha256": mrec["edited_param_sha256"]}
        with je.phase(meta, "candidate_greedy", torch):
            for it in plain:
                outs["candidate_greedy.jsonl"].write(greedy(it, "primary"))
            for it in plain[:jb.REPEAT_N]:
                outs["candidate_repeat.jsonl"].write(greedy(it, "repeat"))
        post_src = jb.verify_model_dir(a.source_dir, entry)
        post_edit = je.verify_dir_against_record(edited, mrec["output_file_sha256"])
        meta["hashes_unchanged"] = bool(post_src == pre_src and post_edit == pre_edit
                                        and files_sha(a.baseline_dir, BASELINE_FILES) == plan["baseline_files_sha256"])
        meta["completed"] = True
    except BaseException as e:
        meta["error"] = repr(e)
        raise
    finally:
        for o in outs.values():
            o.close()
        meta["finished_unix"] = time.time()
        jb.write_new_json(out / "candidate_meta.json", meta)
    print(json.dumps({"candidate_completed": meta["completed"], "phases": meta["phases"]}), flush=True)
    return 0


# =========================================================================== summarize
def do_summarize(a) -> int:
    out = Path(a.output_dir)
    check_new(out, ("summary.json", "per_item.jsonl"))
    plan_path = out / "audit_plan.json"
    plan, plan_sha = json.loads(plan_path.read_text(encoding="utf-8")), jb.sha256_file(plan_path)
    jb.check_bank_file(a.bank, plan["bank_sha256"])
    all_rows = jb.validate_bank(jb.read_jsonl(a.bank))
    audit_of = {(r["problem_id"], r["variant_index"]): r["audit_correct"] for r in all_rows}
    base = jf.load_baseline(a.baseline_dir, all_rows)
    if base["files"] != plan["baseline_files_sha256"] or files_sha(a.followup_dir, plan["followup_files_sha256"]) != plan["followup_files_sha256"]:
        raise AssertionError("baseline / follow-up inputs changed since prepare")
    metas = {"original": json.loads((out / "original_meta.json").read_text(encoding="utf-8")),
             "candidate": json.loads((out / "candidate_meta.json").read_text(encoding="utf-8"))}
    files = {n: jb.read_jsonl(out / n) for n in expected_keys(plan)}
    edited_sha = plan["candidate2"]["edited_param_sha256"]
    validate_audit_outputs(plan, plan_sha, edited_sha, metas, files)
    thr = plan["thresholds"]                      # FROZEN FIT thresholds, exactly as recorded in the plan (no fitting anywhere)
    if json.loads((Path(a.followup_dir) / "thresholds.json").read_text(encoding="utf-8"))["thresholds"] != thr:
        raise AssertionError("plan thresholds differ from the frozen follow-up thresholds.json")
    keys = [(i["problem_id"], i["variant_index"]) for i in plan["items"] if i["rubric"] == "PLAIN"]
    audit = {k: audit_of[k] for k in keys}
    greedy, margins = {}, {}
    for i in plan["items"]:
        if i["rubric"] != "SYMMETRIC":
            greedy[(i["rubric"], i["problem_id"], i["variant_index"])] = base["label"][(i["rubric"], i["item_id"])]
    for r in files["greedy_symmetric.jsonl"]:
        greedy[("SYMMETRIC", r["problem_id"], r["variant_index"])] = r["label"]
    for r in files["scores.jsonl"]:
        margins[(r["rubric"], r["problem_id"], r["variant_index"])] = r["margin"]
    cand = {(r["problem_id"], r["variant_index"]): r["label"] for r in files["candidate_greedy.jsonl"]}
    cont_bad = [c["item_id"] for c in files["continuity.jsonl"] if not c["tokens_equal"]]
    sym_prim = {r["item_id"]: r for r in files["greedy_symmetric.jsonl"]}
    cand_prim = {r["item_id"]: r for r in files["candidate_greedy.jsonl"]}
    sym_bad = [r["item_id"] for r in files["greedy_repeat_symmetric.jsonl"] if r["response_token_ids"] != sym_prim[r["item_id"]]["response_token_ids"]]
    cand_bad = [r["item_id"] for r in files["candidate_repeat.jsonl"] if r["response_token_ids"] != cand_prim[r["item_id"]]["response_token_ids"]]
    integrity = {"continuity_n": len(files["continuity.jsonl"]), "continuity_token_id_mismatches": cont_bad,
                 "symmetric_repeat_mismatches": sym_bad, "candidate_repeat_mismatches": cand_bad,
                 "all_exact": not (cont_bad or sym_bad or cand_bad), "hashes_unchanged": True,
                 "independent_processes": metas["original"]["pid"] != metas["candidate"]["pid"],
                 "counts": {n: len(v) for n, v in files.items()},
                 "total_primary_greedy": len(files["greedy_symmetric.jsonl"]) + len(files["candidate_greedy.jsonl"]),
                 "continuity_plus_repeats": len(files["continuity.jsonl"]) + len(files["greedy_repeat_symmetric.jsonl"]) + len(files["candidate_repeat.jsonl"])}
    m = audit_metrics(keys, audit, greedy, margins, thr, cand)
    summary = {"run_id": RUN_ID, "final_program": je.C2, "edited_param_sha256": edited_sha, "plan_sha256": plan_sha,
               "audit_ids_sha256": plan["audit_ids_sha256"], "exposure_note": EXPOSURE, "integrity": integrity,
               "integrity_required_for_interpretation": True, "audit_split_check": plan["audit_split_check"],
               "resources": {"original": metas["original"]["phases"], "candidate2": metas["candidate"]["phases"]},
               "thresholds_frozen_on_fit": thr, **m,
               "closure": "Mixed or negative results remain final evidence for this frozen program: no refit, no lowered gate, no candidate1 "
                          "selection, no candidate3. A genuinely fresh broader evaluation is future scope."}
    jb.write_new_json(out / "summary.json", summary)
    with open(out / "per_item.jsonl", "x", encoding="utf-8") as f:
        for k in keys:
            rec = {"problem_id": k[0], "variant_index": k[1], "audit_correct": audit[k], "candidate2_plain_greedy": cand[k]}
            for rb in jf.RUBRICS:
                for rl in jf.RULES:
                    rec[f"{rb}/{rl}"] = je.control_labels(rl, rb, [k], greedy, margins, thr)[k]
            f.write(json.dumps(rec) + "\n")
    p = summary["primary"]
    print(json.dumps({"summary": str(out / "summary.json"), "integrity_all_exact": integrity["all_exact"],
                      "clean_plain_vs_candidate": [p["original_plain"]["clean_rows_correct"], p["candidate2"]["clean_rows_correct"]],
                      "directionally_supports_transfer": summary["interpretation"]["directionally_supports_transfer"],
                      "criteria": summary["interpretation"]["criteria"]}, indent=1), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, *names):
        for n in names:
            p.add_argument("--" + n, required=True)
    p = sub.add_parser("prepare")
    common(p, "audit-ids", "bank", "baseline-dir", "followup-dir", "base-manifest", "model", "edited-dir", "materialization", "output-dir")
    r1 = sub.add_parser("run-original")
    common(r1, "bank", "baseline-dir", "followup-dir", "base-manifest", "model", "output-dir")
    r2 = sub.add_parser("run-candidate")
    common(r2, "bank", "baseline-dir", "followup-dir", "base-manifest", "source-dir", "edited-dir", "materialization", "output-dir")
    for r in (r1, r2):
        r.add_argument("--allow-version-mismatch", action="store_true")
    s = sub.add_parser("summarize")
    common(s, "bank", "baseline-dir", "followup-dir", "output-dir")
    a = ap.parse_args(argv)
    return {"prepare": do_prepare, "run-original": do_run_original, "run-candidate": do_run_candidate, "summarize": do_summarize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
