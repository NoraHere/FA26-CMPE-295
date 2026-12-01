"""Evaluation harness for a serialized canonical INT4 model (baseline reload or candidate).

generate     fresh-process native GPTQMarlin load; greedy 1024 new tokens; ORIGINAL prompt bytes,
             order, groups of 16 (incl. final partial group), preserved scoring (evaluate.py).
             No hooks / adapters / interception are installed in this mode.
compare      paired report against BOTH original arms (CPU). Never changes the parser.
delta-check  gate-5 helper (CPU): EMPIRICAL comparison of the native patch delta (candidate capture -
             baseline capture, identical inputs required) with the runtime-equivalent dense delta, reporting
             elementwise/RMS errors and the measured baseline/candidate native-minus-dense residuals. It has NO
             acceptance rule and makes no statistical-envelope claim; kernel-level proof checks are listed as
             PENDING in its output. Captures come from `diagnostic_001.py capture` (hooks live ONLY there).

All output paths must be new. No decision about which candidate to evaluate is made here.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canonical_gptq as cg  # noqa: E402
from common import (env_info, load_preserved_evaluate, read_jsonl, require_new_dir, sha256_file,  # noqa: E402
                    sha256_text, to_jsonable, write_new_json)

TARGET_NUMBERS = [3217, 3613, 5006, 556, 5183, 6211, 2987, 4289]   # answer-fidelity targets (spec)
CONSERVATIVE_NUMBERS = [488, 3217, 6995]                           # both-batch set (spec)
# Addendum 001A: INT4-gain cases where BF16 itself corrupts the final number despite correct prose (documentation).
BF16_FINAL_NUMBER_CORRUPTION_GAINS = [5449, 6708, 4079, 630, 1657, 2179, 825, 3936, 3291, 91, 4315, 551, 4418]
CAVEATS = [
    "Final-number corruption with correct prose also occurs in BF16 on 13 INT4-gain cases; the 8 target losses do not "
    "establish a quantization-specific subtype mechanism. Goal: repair selected quantization damage without "
    "reintroducing BF16 failures, not restore all BF16 behavior. All 300 examples and all gains are scored.",
    "Development-only pilot. Conclusions concern this concrete repair vs the baseline/control, not a general agent "
    "advantage; the uniform control changes the objective, so it alone cannot isolate agent reasoning.",
]
ID_PREFIX = "gsm8k-main-train-"
MAX_NEW_TOKENS = 1024
SEED = 295
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")
PATCH_SIDECARS = {"patch_record.json", "patch_plan.jsonl", "actual_edits.json"}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


# =========================================================================== P5 protocol / provenance helpers
def resolve_protocol(subset: str, max_tokens: int, batch_size) -> dict:
    """Fixed settings for scored runs. full300 and first16 (the original-group reproduction) must use exactly
    max_new_tokens=1024 and groups of 16; any other length/batch belongs only in the explicit secondary `ids` mode."""
    if subset in ("full300", "first16"):
        if max_tokens != MAX_NEW_TOKENS:
            raise ValueError(f"{subset} requires --max-tokens {MAX_NEW_TOKENS} (got {max_tokens}); use --subset ids "
                             "for explicitly secondary diagnostics")
        batch = batch_size or 16
        if batch != 16:
            raise ValueError(f"{subset} must use the original groups of 16 (got batch {batch})")
        return {"batch": 16, "scored_protocol": subset == "full300", "secondary_diagnostic": False}
    if subset == "ids":
        return {"batch": batch_size or 1, "scored_protocol": False, "secondary_diagnostic": True}
    raise ValueError(subset)


def verify_bf16_tokenizer(manifest: dict, bf16_dir) -> dict:
    out = {}
    for name in TOKENIZER_FILES:
        want = manifest["models"]["bf16"]["files"][name]["sha256"]
        got = sha256_file(Path(bf16_dir) / name)
        if got != want:
            raise AssertionError(f"BF16 tokenizer asset {name} does not match the pinned manifest")
        out[name] = got
    return out


def verify_candidate_assets(model_dir, rec: dict, manifest: dict) -> dict:
    """Weight file vs patch record, every copied non-weight asset (config, generation_config, tokenizer files, ...) vs
    BOTH the patch record and the manifest, and no unexpected weight-like extra files in the candidate directory."""
    model_dir = Path(model_dir)
    files = manifest["models"]["int4"]["files"]
    wsha = sha256_file(model_dir / "model.safetensors")
    if wsha != rec["output_model_safetensors_sha256"]:
        raise AssertionError("model.safetensors does not match the patch record hash")
    expected = {n for n in files if n != "model.safetensors"}
    copied = rec["copied_non_weight_files"]
    if set(copied) != expected:
        raise AssertionError(f"patch record asset set {sorted(copied)} != manifest assets {sorted(expected)}")
    assets = {}
    for name in sorted(expected):
        want = files[name]["sha256"]
        if copied[name] != want:
            raise AssertionError(f"patch record hash for {name} differs from the manifest")
        got = sha256_file(model_dir / name)
        if got != want:
            raise AssertionError(f"candidate asset {name} differs from the manifest/patch record")
        assets[name] = got
    extras = sorted(p.name for p in model_dir.iterdir() if p.name not in files and p.name not in PATCH_SIDECARS)
    bad = [n for n in extras if n.lower().endswith(WEIGHT_SUFFIXES)]
    if bad:
        raise AssertionError(f"unexpected weight-like files in candidate directory: {bad}")
    return {"model_safetensors_sha256": wsha, "assets": assets, "extra_files_ignored": extras}


def describe_engine(llm) -> dict:
    """Effective engine settings read back from the live engine. Attribute names are ASSUMED for vllm 0.8.5.post1;
    anything unreadable is recorded as null (and therefore not checked) rather than guessed."""
    e = getattr(llm, "llm_engine", None)
    mc, cc, sc = (getattr(e, n, None) for n in ("model_config", "cache_config", "scheduler_config"))
    return {"max_model_len": getattr(mc, "max_model_len", None), "dtype": str(getattr(mc, "dtype", None)),
            "enforce_eager": getattr(mc, "enforce_eager", None), "seed": getattr(mc, "seed", None),
            "enable_prefix_caching": getattr(cc, "enable_prefix_caching", None),
            "gpu_memory_utilization": getattr(cc, "gpu_memory_utilization", None),
            "max_num_seqs": getattr(sc, "max_num_seqs", None),
            "max_num_batched_tokens": getattr(sc, "max_num_batched_tokens", None),
            "chunked_prefill_enabled": getattr(sc, "chunked_prefill_enabled", None)}


def check_engine_flags(desc: dict, protocol: dict, memory: float) -> list:
    """Raise if any READABLE effective setting differs from the evaluate.load_engine/manifest protocol.
    Returns the names of settings that were unreadable (null) so the record shows what was not verified."""
    expect = {"max_model_len": protocol["max_model_len"], "enforce_eager": True, "enable_prefix_caching": False,
              "seed": SEED, "max_num_seqs": 16, "max_num_batched_tokens": 4096}
    bad = {k: (desc.get(k), v) for k, v in expect.items() if desc.get(k) is not None and desc[k] != v}
    if desc.get("dtype") not in (None, "None") and "bfloat16" not in desc["dtype"]:
        bad["dtype"] = (desc["dtype"], "bfloat16")
    gmu = desc.get("gpu_memory_utilization")
    if gmu is not None and abs(gmu - memory) > 1e-9:
        bad["gpu_memory_utilization"] = (gmu, memory)
    if bad:
        raise AssertionError(f"effective engine settings differ from the pinned protocol: {bad}")
    return sorted(k for k in list(expect) + ["dtype", "gpu_memory_utilization"] if desc.get(k) in (None, "None"))


# =========================================================================== generate
def cmd_generate(a) -> int:
    from vllm import SamplingParams
    import torch
    ev, ev_sha = load_preserved_evaluate(a.evaluate_src_dir)
    manifest = json.loads(Path(a.manifest).read_text())
    rows = read_jsonl(a.dev_records)  # exposed development records (original prompts); never reserved data
    if [r["id"] for r in rows] != [f"{ID_PREFIX}{n}" for n in manifest["dataset"]["dev_ids"]]:
        raise AssertionError("dev records are not the 300 manifest dev ids in original order")
    for r in rows:
        if sha256_text(r["rendered_prompt"]) != r["prompt_sha256"]:
            raise AssertionError(f"prompt bytes changed for {r['id']}")
        if r["reference_answer"].split("####")[-1].strip() != r["gold"]:
            raise AssertionError(f"gold mismatch for {r['id']}")
    proto = resolve_protocol(a.subset, a.max_tokens, a.batch_size)   # P5: fixed 1024 / groups of 16 for scored runs
    batch = proto["batch"]
    if a.subset == "full300":
        sel = rows
    elif a.subset == "first16":
        sel = rows[:16]   # == the original first group, same order
    else:
        if not a.ids:
            raise ValueError("--subset ids requires --ids")
        want = [i if i.startswith(ID_PREFIX) else f"{ID_PREFIX}{i}" for i in a.ids.split(",")]
        by_id = {r["id"]: r for r in rows}
        sel = [by_id[i] for i in want]

    bf16_dir = a.bf16_dir or manifest["models"]["bf16"]["path"]
    tokenizer_hashes = verify_bf16_tokenizer(manifest, bf16_dir)   # independently pinned BF16 tokenizer source
    provenance = {"candidate_label": a.label, "run_id": a.run_id, "model_dir": str(a.model_dir),
                  "bf16_tokenizer_dir": str(bf16_dir), "bf16_tokenizer_sha256": tokenizer_hashes}
    if a.patch_record:
        rec = json.loads(Path(a.patch_record).read_text())
        assets = verify_candidate_assets(a.model_dir, rec, manifest)   # weight + config/generation/tokenizer assets
        provenance.update(patch_run_id=rec["run_id"], patch_plan_sha256=rec["plan_sha256"],
                          model_safetensors_sha256=assets["model_safetensors_sha256"], patch_module=rec["module"],
                          patch_edits=rec["edits"], candidate_assets_verified=assets,
                          patch_record_sha256=sha256_file(a.patch_record))
    elif a.verify_manifest:
        cg.verify_manifest_dir(a.manifest, "int4", a.model_dir)
        provenance["manifest_verified_dir"] = True
    else:
        raise ValueError("provide --patch-record (candidate) or --verify-manifest (unchanged baseline reload)")

    out = require_new_dir(a.out_dir)
    m2 = copy.deepcopy(manifest)
    m2["models"]["int4"]["path"] = str(a.model_dir)   # engine options otherwise exactly evaluate.load_engine
    t0 = time.monotonic()
    llm = ev.load_engine("int4", m2, memory=a.memory)
    load_seconds = time.monotonic() - t0
    engine_desc = describe_engine(llm)
    engine_unverified = check_engine_flags(engine_desc, manifest["protocol"], a.memory)
    native = ev.get_native_model(llm)
    methods = sorted({type(getattr(m, "quant_method", None)).__name__ for m in native.modules()
                      if getattr(m, "quant_method", None) is not None})
    kernels = sorted({type(m.quant_method.kernel).__name__ for m in native.modules()
                      if getattr(getattr(m, "quant_method", None), "kernel", None) is not None})
    assert any("GPTQMarlin" in n for n in methods), methods
    assert any("Marlin" in n for n in kernels), kernels
    tok = llm.get_tokenizer()
    prompts = [r["rendered_prompt"] for r in sel]
    for r in sel:  # stored bytes must equal what the BF16 tokenizer template renders now
        again = tok.apply_chat_template([{"role": "user", "content": ev.user_text(r["question"])}],
                                        tokenize=False, add_generation_prompt=True)
        if again != r["rendered_prompt"]:
            raise AssertionError(f"re-rendered prompt differs for {r['id']}")
    params = SamplingParams(temperature=0, max_tokens=a.max_tokens, seed=SEED)
    rec_path = out / "records.jsonl"
    total_tokens, t_gen = 0, time.monotonic()
    with open(rec_path, "x") as f:
        for off in range(0, len(sel), batch):
            group = sel[off:off + batch]
            t = time.monotonic()
            outs = llm.generate(prompts[off:off + len(group)], params, use_tqdm=False)
            bsec = time.monotonic() - t
            for row, prompt, res in zip(group, prompts[off:off + len(group)], outs):
                comp = res.outputs[0]
                pred, method = ev.extract(comp.text)
                gold = row["gold"]
                record = {"id": row["id"], "gold": gold, "rendered_prompt": prompt,
                          "prompt_sha256": row["prompt_sha256"], "response": comp.text, "prediction": pred,
                          "parse_method": method,
                          "correct": pred is not None and ev.numeric(pred) == ev.numeric(gold),
                          "finish_reason": comp.finish_reason, "stop_reason": comp.stop_reason,
                          "prompt_tokens": len(res.prompt_token_ids), "generated_tokens": len(comp.token_ids),
                          "batch_seconds": bsec, "batch_offset": off, "batch_size": batch,
                          "candidate_label": a.label}
                total_tokens += len(comp.token_ids)
                f.write(json.dumps(record) + "\n")
            f.flush()
            print(json.dumps({"label": a.label, "completed": min(off + batch, len(sel)), "total": len(sel)}), flush=True)
    gen_seconds = time.monotonic() - t_gen
    scored = read_jsonl(rec_path)
    summary = {**provenance, "subset": a.subset, "batch_size": batch, "n": len(scored),
               "correct": sum(r["correct"] for r in scored),
               "truncated": sum(r["finish_reason"] == "length" for r in scored),
               "unparsed": sum(r["prediction"] is None for r in scored),
               "fallback_parses": sum(r["parse_method"] == "last-number-fallback" for r in scored),
               "quantization_methods": methods, "native_linear_kernels": kernels, "load_seconds": load_seconds,
               "generation_seconds": gen_seconds, "generated_tokens": total_tokens,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "max_new_tokens": a.max_tokens,
               "seed": SEED, "hooks_installed": False, "evaluate_py_sha256": ev_sha,
               "records_sha256": sha256_file(rec_path), "env": env_info(),
               "script_sha256": sha256_file(__file__),
               "secondary_report_only": a.subset == "ids", "scored_protocol": proto["scored_protocol"],
               "secondary_diagnostic": proto["secondary_diagnostic"],
               "engine_effective": engine_desc, "engine_settings_unreadable_not_verified": engine_unverified,
               "memory_requested": a.memory, "protocol_max_model_len": manifest["protocol"]["max_model_len"]}
    write_new_json(out / "summary.json", summary)
    print(json.dumps(to_jsonable(summary)), flush=True)
    return 0


# =========================================================================== compare
def category(bf_ok: bool, q_ok: bool) -> str:
    return ("regression" if bf_ok and not q_ok else "preserved_correct" if bf_ok and q_ok
            else "int4_gain" if q_ok else "both_wrong")


def compare_arms(bf16: dict, int4: dict, cand: dict) -> dict:
    """Pure function over id->record dicts. `cand` may be a subset (partial reports are labeled)."""
    ids = list(cand)
    missing = [i for i in ids if i not in int4 or i not in bf16]
    if missing:
        raise KeyError(f"candidate ids missing from original arms: {missing[:3]}")
    cats = {i: category(bf16[i]["correct"], int4[i]["correct"]) for i in ids}
    by_cat = {c: [i for i in ids if cats[i] == c] for c in ("regression", "preserved_correct", "int4_gain", "both_wrong")}
    full = len(ids) == len(int4) == len(bf16)
    ok = lambda i: bool(cand[i]["correct"])  # noqa: E731
    same_int4 = lambda i: cand[i]["response"] == int4[i]["response"]  # noqa: E731
    same_bf16 = lambda i: cand[i]["response"] == bf16[i]["response"]  # noqa: E731

    def case(i):
        return {"id": i, "category": cats[i], "gold": cand[i]["gold"], "original_int4_prediction": int4[i]["prediction"],
                "original_int4_correct": int4[i]["correct"], "original_bf16_correct": bf16[i]["correct"],
                "candidate_prediction": cand[i]["prediction"], "candidate_correct": ok(i),
                "candidate_parse_method": cand[i]["parse_method"], "candidate_finish_reason": cand[i]["finish_reason"],
                "response_identical_to_int4": same_int4(i), "response_identical_to_bf16": same_bf16(i)}
    int4_correct_ids = by_cat["preserved_correct"] + by_cat["int4_gain"]
    broken_pres = [i for i in by_cat["preserved_correct"] if not ok(i)]
    broken_gain = [i for i in by_cat["int4_gain"] if not ok(i)]
    n_cand = sum(ok(i) for i in ids)
    n_int4 = sum(int4[i]["correct"] for i in ids)
    n_bf16 = sum(bf16[i]["correct"] for i in ids)
    fidelity = [f"{ID_PREFIX}{n}" for n in TARGET_NUMBERS if f"{ID_PREFIX}{n}" in cand]
    conservative = [f"{ID_PREFIX}{n}" for n in CONSERVATIVE_NUMBERS if f"{ID_PREFIX}{n}" in cand]
    report = {
        "scope": "FULL 300 development set" if full else f"PARTIAL ({len(ids)} ids) - not a full-development result",
        "note": "Development-only pilot; no significance or generality claim is made.",
        "n": len(ids), "candidate_correct": n_cand, "original_int4_correct": n_int4, "original_bf16_correct": n_bf16,
        "net_paired_difference_vs_int4": n_cand - n_int4,
        "category_sizes": {c: len(v) for c, v in by_cat.items()},
        "rescued_original_regressions": sum(ok(i) for i in by_cat["regression"]),
        "of_regressions": len(by_cat["regression"]),
        "broken_original_preserved_correct": len(broken_pres), "of_preserved_correct": len(by_cat["preserved_correct"]),
        "broken_original_int4_gains": len(broken_gain), "of_int4_gains": len(by_cat["int4_gain"]),
        "both_wrong_now_correct": sum(ok(i) for i in by_cat["both_wrong"]),
        "both_wrong_response_changed": sum(not same_int4(i) for i in by_cat["both_wrong"]),
        "of_both_wrong": len(by_cat["both_wrong"]),
        "new_errors_among_int4_correct": len(broken_pres) + len(broken_gain), "of_int4_correct": len(int4_correct_ids),
        "response_exact_match_to_int4": sum(same_int4(i) for i in ids),
        "response_exact_match_to_bf16": sum(same_bf16(i) for i in ids),
        "exact_match_to_int4_by_category": {c: sum(same_int4(i) for i in v) for c, v in by_cat.items()},
        "truncated": sum(cand[i]["finish_reason"] == "length" for i in ids),
        "unparsed": sum(cand[i]["prediction"] is None for i in ids),
        "fallback_parses": sum(cand[i]["parse_method"] == "last-number-fallback" for i in ids),
        "caveats": CAVEATS,
        "bf16_final_number_corruption_gains": {
            "ids_present": [i for i in (f"{ID_PREFIX}{n}" for n in BF16_FINAL_NUMBER_CORRUPTION_GAINS) if i in cand],
            "still_correct": sum(ok(i) for i in (f"{ID_PREFIX}{n}" for n in BF16_FINAL_NUMBER_CORRUPTION_GAINS) if i in cand),
            "broken": [i for i in (f"{ID_PREFIX}{n}" for n in BF16_FINAL_NUMBER_CORRUPTION_GAINS) if i in cand and not ok(i)]},
        "answer_fidelity_targets": [case(i) for i in fidelity],
        "answer_fidelity_targets_correct": sum(ok(i) for i in fidelity),
        "conservative_three": [case(i) for i in conservative],
        "negative_cases_candidate_wrong_where_int4_correct": [case(i) for i in broken_pres + broken_gain],
        "all_changed_correctness": [case(i) for i in ids if ok(i) != bool(int4[i]["correct"])],
        "all_cases": [case(i) for i in ids],
    }
    return report


def cmd_compare(a) -> int:
    idx = lambda p: {r["id"]: r for r in read_jsonl(p)}  # noqa: E731
    rep = compare_arms(idx(a.bf16), idx(a.int4), idx(a.candidate))
    rep["candidate_records"] = str(a.candidate)
    rep["candidate_records_sha256"] = sha256_file(a.candidate)
    rep["label"] = a.label
    write_new_json(a.out, rep)
    keys = ["scope", "n", "candidate_correct", "original_int4_correct", "original_bf16_correct",
            "net_paired_difference_vs_int4", "rescued_original_regressions", "of_regressions",
            "broken_original_preserved_correct", "of_preserved_correct", "broken_original_int4_gains", "of_int4_gains",
            "both_wrong_now_correct", "both_wrong_response_changed", "of_both_wrong",
            "new_errors_among_int4_correct", "of_int4_correct", "response_exact_match_to_int4",
            "response_exact_match_to_bf16", "answer_fidelity_targets_correct", "truncated", "unparsed"]
    for k in keys:
        print(f"{k:<40} {rep[k]}")
    print("answer-fidelity targets:", [(c["id"].split("-")[-1], c["candidate_correct"]) for c in rep["answer_fidelity_targets"]])
    print("negative cases:", [c["id"].split("-")[-1] for c in rep["negative_cases_candidate_wrong_where_int4_correct"]])
    return 0


# =========================================================================== delta-check (gate 5)
def bf16_ulp(y):
    """Spacing of bfloat16 (8 significant bits) around |y|: 2**(e-8) with |y| = m*2**e, m in [0.5,1)."""
    import torch
    _, e = torch.frexp(y.abs().clamp_min(1e-30))
    return torch.pow(2.0, (e - 8).to(y.dtype))


class InputMismatch(AssertionError):
    """Base and candidate captures saw different inputs at the edited module: a local delta claim is impossible."""


def require_identical_inputs(x_base, x_cand) -> None:
    import torch
    if x_base.shape != x_cand.shape or x_base.dtype != x_cand.dtype or not torch.equal(x_base, x_cand):
        diff = ((x_base.float() - x_cand.float()).abs() if x_base.shape == x_cand.shape else None)
        raise InputMismatch("edited-module inputs differ between baseline and candidate captures "
                            f"(shape {tuple(x_base.shape)} vs {tuple(x_cand.shape)}, dtype {x_base.dtype} vs {x_cand.dtype}, "
                            f"max abs diff {None if diff is None else float(diff.max())}); causal-delta verification aborted: "
                            "diagnose nondeterminism/upstream change instead")


def _stats(t) -> dict:
    d = t.double()
    if d.numel() == 0:
        return {"n": 0, "rms": None, "max_abs": None, "mean_abs": None}
    return {"n": int(d.numel()), "rms": float(d.square().mean().sqrt()), "max_abs": float(d.abs().max()),
            "mean_abs": float(d.abs().mean())}


PENDING_MEASURED_CHECKS = [
    "baseline-vs-baseline repeat determinism of the native module output (run `capture` twice on the unchanged model; pass "
    "the second capture as --base-capture-repeat) -- absent unless supplied",
    "single-code-step kernel experiment: apply one +-1 code step in an otherwise fixed synthetic Marlin layer under the "
    "production runtime and compare the native response with s*dq and with full runtime-equivalent dequantization; this "
    "would establish whether the linear model (and loader scale/product rounding) is exact enough to define a proof gate",
    "loader/kernel scale handling (fp16->runtime-dtype cast, dequant product rounding, accumulation order) is assumed "
    "from source inspection only; all 'runtime-equivalent' dense numbers below are CONDITIONAL on it",
]


def delta_check(x_base, y_base, x_cand, y_cand, dense_base, dense_cand, edits, num_mask,
                y_base_repeat=None, linear_delta=None):
    """Empirical native-vs-dense comparison of a code patch at IDENTICAL inputs. Returns (report, tensors).

    dense_base/dense_cand: runtime-equivalent dense outputs X@Wq.T of the baseline/candidate codes (float32).
    residuals: rb = native_base - dense_base, rc = native_cand - dense_cand (the measured native-vs-dense discrepancy);
    residual difference = rc - rb = native_delta - dense_delta. No acceptance rule or probability model is applied."""
    import torch
    require_identical_inputs(x_base, x_cand)
    out_features = y_base.shape[1]
    cols = sorted({e.output for e in edits})
    cmask = torch.zeros(out_features, dtype=torch.bool)
    cmask[cols] = True
    yb, yc = y_base.float(), y_cand.float()
    native = yc - yb
    dense_delta = dense_cand - dense_base
    rb, rc = yb - dense_base, yc - dense_cand
    rdiff = rc - rb
    ulp = bf16_ulp(yb)
    regions = {}
    tensors = {}
    for name, rows in (("numeric_rows", num_mask), ("all_rows", torch.ones_like(num_mask))):
        ed = lambda t: t[rows][:, cmask]      # noqa: E731
        un = lambda t: t[rows][:, ~cmask]     # noqa: E731
        un_native = un(native) if bool((~cmask).any()) else native[rows][:, :0]
        bound = float(ed(rb).abs().max() + ed(rc).abs().max()) if ed(rb).numel() else None
        res = {
            "rows": int(rows.sum()),
            "unedited_columns": {"native_delta": _stats(un_native), "nonzero_count": int((un_native != 0).sum()),
                                 "clean_local_delta": bool((un_native == 0).all()),
                                 "note": "any nonzero entry needs a runtime-rounding explanation before a clean-delta claim"},
            "edited_columns": {
                "dense_delta": _stats(ed(dense_delta)), "native_delta": _stats(ed(native)),
                "elementwise_error_native_minus_dense_delta": _stats(ed(rdiff)),
                "baseline_residual_native_minus_dense": _stats(ed(rb)),
                "candidate_residual_native_minus_dense": _stats(ed(rc)),
                "residual_difference_candidate_minus_baseline": _stats(ed(rdiff)),
                "descriptive_bound_max_abs_rb_plus_max_abs_rc": bound,
                "bound_note": "descriptive only (|rc-rb| <= max|rb|+max|rc|); NOT a probabilistic guarantee",
                "fraction_abs_dense_delta_gt_descriptive_bound": (float((ed(dense_delta).abs() > bound).double().mean())
                                                                  if bound is not None else None),
                "signal_rms_over_residual_difference_rms": (
                    _stats(ed(dense_delta))["rms"] / _stats(ed(rdiff))["rms"]
                    if ed(rdiff).numel() and _stats(ed(rdiff))["rms"] else None),
                "baseline_bf16_output_spacing_rms_descriptive": _stats(ed(ulp))["rms"],
                "per_column": {str(c): {"dense_delta_rms": _stats(dense_delta[rows][:, c])["rms"],
                                        "native_delta_rms": _stats(native[rows][:, c])["rms"],
                                        "error_rms": _stats(rdiff[rows][:, c])["rms"]} for c in cols}},
            "all_columns_baseline_residual_native_minus_dense": _stats(rb[rows]),
        }
        if linear_delta is not None:
            res["linear_s_times_dq_vs_full_dequant_delta"] = _stats(ed(linear_delta) - ed(dense_delta))
        regions[name] = res
        if name == "all_rows":
            tensors = {"native_delta": ed(native).contiguous(), "dense_delta": ed(dense_delta).contiguous(),
                       "baseline_residual": ed(rb).contiguous(), "candidate_residual": ed(rc).contiguous(),
                       "edited_columns": torch.tensor(cols, dtype=torch.int64)}
    report = {"inputs_identical_exact": True, "edits": len(edits), "edited_output_columns": len(cols),
              "regions": regions,
              "NO_ACCEPTANCE_RULE": "No pass/fail threshold or statistical envelope is applied; the reader interprets the "
                                    "measured residuals. Limited detectability is a descriptive ratio, not a causal proof.",
              "PENDING_MEASURED_CHECKS": PENDING_MEASURED_CHECKS,
              "conditional_assumption": "'dense' = canonical codes dequantized with the RUNTIME-equivalent scale (conditional "
                                        "on the unverified loader cast/product-rounding behavior)"}
    if y_base_repeat is not None:
        rep = y_base_repeat.float() - yb
        report["baseline_repeat_determinism"] = {"max_abs_diff": float(rep.abs().max()), "nonzero_count": int((rep != 0).sum()),
                                                 "n": int(rep.numel())}
    return report, tensors


def verify_capture_files_local(cap_dir, summary: dict) -> dict:
    got = {"capture_sha256": sha256_file(Path(cap_dir) / "capture.safetensors"),
           "logprobs_sha256": sha256_file(Path(cap_dir) / "logprobs.json")}
    for k, v in got.items():
        if v != summary.get(k):
            raise AssertionError(f"{cap_dir}: {k} on disk {v} != capture summary {summary.get(k)}")
    return got


def check_capture_provenance(base_sum: dict, cand_sum: dict, rec: dict, plan_sha: str, source_dir, cand_dir,
                             layer: int) -> dict:
    """Both captures must come from the SAME plan/runtime, baseline from the verified source dir, candidate from the
    patched dir. Raises with every violation listed. (Model identity is bound by recorded model_dir paths plus the
    file hashes checked by the caller; capture summaries do not store weight hashes.)"""
    errs = []
    for name, s in (("baseline", base_sum), ("candidate", cand_sum)):
        if s.get("role") != "int4":
            errs.append(f"{name}: role {s.get('role')!r} != 'int4'")
        if s.get("plan_sha256") != plan_sha:
            errs.append(f"{name}: plan hash differs")
        if layer not in s.get("layers", []):
            errs.append(f"{name}: layer {layer} not captured")
        if not any("GPTQMarlin" in m for m in s.get("quantization_methods", [])) or \
                not any("Marlin" in k for k in s.get("native_linear_kernels", [])):
            errs.append(f"{name}: native GPTQMarlin/Marlin kernel not recorded")
        if s.get("request_batch_size") != 1:
            errs.append(f"{name}: request batch size {s.get('request_batch_size')} != 1")
    if Path(base_sum.get("model_dir", "")).resolve() != Path(source_dir).resolve():
        errs.append("baseline capture model_dir is not the source INT4 dir")
    vr = base_sum.get("verification_report")
    if not vr or Path(vr.get("model_dir", "")).resolve() != Path(source_dir).resolve():
        errs.append("baseline capture lacks a verification report for the source INT4 dir")
    if Path(cand_sum.get("model_dir", "")).resolve() != Path(cand_dir).resolve():
        errs.append("candidate capture model_dir is not the supplied candidate dir")
    for k in ("evaluate_py_sha256", "runtime_scale_dtype", "tensor_dtypes"):
        if base_sum.get(k) != cand_sum.get(k):
            errs.append(f"{k} differs between baseline and candidate captures")
    for k in ("torch", "vllm", "transformers", "VLLM_USE_V1"):
        if base_sum.get("env", {}).get(k) != cand_sum.get("env", {}).get(k):
            errs.append(f"runtime env {k} differs between captures")
    if errs:
        raise AssertionError("capture provenance check failed: " + "; ".join(errs))
    return {"plan_sha256": plan_sha, "baseline_model_dir": base_sum["model_dir"], "candidate_model_dir": cand_sum["model_dir"],
            "baseline_verification_report_sha256": vr["report_sha256"], "patch_run_id": rec["run_id"],
            "patch_record_output_dir": rec.get("output_dir")}


def dense_outputs(x, codes_kn, scales_f32, zeros, g_idx):
    return x.float() @ cg.dequantize_oj(codes_kn, scales_f32, zeros, g_idx).t()


def cmd_delta_check(a) -> int:
    import torch
    from safetensors.torch import load_file
    rec = json.loads(Path(a.patch_record).read_text())
    module = rec["module"]
    layer = int(re.match(r"model\.layers\.(\d+)\.", module).group(1))
    edits = [cg.CodeEdit(output=e["output"], input=e["input"], old_code=e["old_code"], new_code=e["new_code"])
             for e in rec["actual_edits"]]
    plan = json.loads(Path(a.plan).read_text())
    plan_sha = sha256_file(a.plan)
    # --- provenance (P4): recompute capture digests, check roles/plan/runtime/model dirs before touching tensors
    base_sum = json.loads((Path(a.base_capture) / "capture_summary.json").read_text())
    cand_sum = json.loads((Path(a.cand_capture) / "capture_summary.json").read_text())
    cap_hashes = {"baseline": verify_capture_files_local(a.base_capture, base_sum),
                  "candidate": verify_capture_files_local(a.cand_capture, cand_sum)}
    prov = check_capture_provenance(base_sum, cand_sum, rec, plan_sha, a.int4_dir, a.cand_dir, layer)
    rep_sum = None
    if a.base_capture_repeat:
        rep_sum = json.loads((Path(a.base_capture_repeat) / "capture_summary.json").read_text())
        verify_capture_files_local(a.base_capture_repeat, rep_sum)
        check_capture_provenance(base_sum, rep_sum, rec, plan_sha, a.int4_dir, a.int4_dir, layer)
    # --- model identity: candidate file/hash vs patch record; candidate differs from source by EXACTLY the listed nibbles
    if sha256_file(Path(a.cand_dir) / "model.safetensors") != rec["output_model_safetensors_sha256"]:
        raise AssertionError("candidate model.safetensors does not match the patch record hash")
    src = cg.load_module(Path(a.int4_dir) / "model.safetensors", module)
    cnd = cg.load_module(Path(a.cand_dir) / "model.safetensors", module)
    if cg.tensor_sha256(src.qweight) != rec["source_qweight_sha256"]:
        raise AssertionError("int4-dir qweight is not the patch source")
    if cg.tensor_sha256(cnd.qweight) != rec["output_qweight_sha256"]:
        raise AssertionError("candidate qweight hash differs from the patch record")
    for part in ("scales", "qzeros", "g_idx"):
        if cg.tensor_sha256(getattr(src, part)) != cg.tensor_sha256(getattr(cnd, part)):
            raise AssertionError(f"{part} differs between source and candidate")
    if cg.diff_nibbles(src.qweight, cnd.qweight) != sorted((e.input, e.output, e.old_code, e.new_code) for e in edits):
        raise AssertionError("candidate qweight differs from source by something other than the recorded edits")
    qcfg = cg.read_quant_config(Path(a.int4_dir) / "config.json")
    offset = cg.zero_offset_for_format(qcfg["checkpoint_format"])   # format gate was already applied by apply_code_patch
    cap = {n: load_file(str(Path(d) / "capture.safetensors")) for n, d in
           (("base", a.base_capture), ("cand", a.cand_capture))}
    key_in, key_out = f"layer{layer:02d}.down_input", f"layer{layer:02d}.down_output"
    xb, yb, xc, yc = cap["base"][key_in], cap["base"][key_out], cap["cand"][key_in], cap["cand"][key_out]
    require_identical_inputs(xb, xc)   # abort before any dense work if the local-delta premise fails
    yrep = None
    if a.base_capture_repeat:
        yrep = load_file(str(Path(a.base_capture_repeat) / "capture.safetensors"))[key_out]
    num_mask = torch.tensor([r["kind"] == "numeric" for r in plan["rows"]])
    report = {"module": module, "layer": layer, "patch_run_id": rec["run_id"], "provenance": prov,
              "capture_hashes_recomputed": cap_hashes, "primary_variant": cg.SCALE_BF16, "variants": {}}
    zeros = cg.decode_zeros(cg.unpack_qzeros_stored(src.qzeros), offset)
    codes_b, codes_c = cg.unpack_qweight(src.qweight), cg.unpack_qweight(cnd.qweight)
    all_tensors = {}
    for variant in cg.SCALE_VARIANTS:
        sc = cg.scales_as_float32(src.scales, variant)
        db = dense_outputs(xb, codes_b, sc, zeros, src.g_idx)
        dc = dense_outputs(xb, codes_c, sc, zeros, src.g_idx)
        lin = cg.predicted_output_delta(xb, edits, sc, src.g_idx, src.out_features)
        res, tens = delta_check(xb, yb, xc, yc, db, dc, edits, num_mask, y_base_repeat=yrep, linear_delta=lin)
        report["variants"][variant] = res
        all_tensors.update({f"{variant}.{k}": v for k, v in tens.items()})
    write_new_json(a.out, report)
    if a.out_tensors:
        from safetensors.torch import save_file
        save_file(all_tensors, a.out_tensors, metadata={"patch_run_id": str(rec["run_id"]), "plan_sha256": plan_sha})
    print(json.dumps(to_jsonable(report), indent=1))
    return 0


# =========================================================================== CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--evaluate-src-dir", required=True)
    g.add_argument("--manifest", required=True)
    g.add_argument("--dev-records", required=True, help="original dev/int4.jsonl (prompts, order)")
    g.add_argument("--model-dir", required=True, help="serialized canonical INT4 dir (candidate or baseline copy)")
    g.add_argument("--patch-record", help="patch_record.json (candidates); hash-checked against the model file")
    g.add_argument("--verify-manifest", action="store_true", help="unchanged baseline reload: hash dir vs manifest")
    g.add_argument("--subset", choices=["full300", "first16", "ids"], default="full300")
    g.add_argument("--ids", help="comma list (numbers or full ids) for --subset ids (batch1 secondary report)")
    g.add_argument("--batch-size", type=int, help="default 16 (full300/first16) or 1 (ids)")
    g.add_argument("--label", required=True)
    g.add_argument("--run-id", required=True)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS,
                   help="must be 1024 for full300/first16; other values only with --subset ids (secondary)")
    g.add_argument("--bf16-dir", help="BF16 tokenizer dir (default: manifest path); asset hashes are verified")
    g.add_argument("--memory", type=float, default=0.85, help="gpu_memory_utilization (evaluate.py default 0.85)")
    g.set_defaults(fn=cmd_generate)
    c = sub.add_parser("compare")
    c.add_argument("--bf16", required=True, help="original dev/bf16.jsonl")
    c.add_argument("--int4", required=True, help="original dev/int4.jsonl")
    c.add_argument("--candidate", required=True, help="records.jsonl from `generate`")
    c.add_argument("--label", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_compare)
    d = sub.add_parser("delta-check")
    d.add_argument("--plan", required=True)
    d.add_argument("--base-capture", required=True, help="diagnostic capture of the unchanged INT4 model")
    d.add_argument("--cand-capture", required=True, help="diagnostic capture of the candidate (fresh process)")
    d.add_argument("--patch-record", required=True)
    d.add_argument("--int4-dir", required=True, help="source canonical INT4 dir")
    d.add_argument("--cand-dir", required=True, help="serialized candidate dir that --cand-capture loaded")
    d.add_argument("--base-capture-repeat", help="optional second capture of the UNCHANGED model (determinism measurement)")
    d.add_argument("--out", required=True)
    d.add_argument("--out-tensors", help="optional NEW safetensors path for the elementwise edited-column tensors")
    d.set_defaults(fn=cmd_delta_check)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
