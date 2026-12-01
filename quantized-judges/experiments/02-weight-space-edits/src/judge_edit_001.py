"""judge-bf16-edit-001 / -002: materialize Astra's frozen rank-one BF16 backbone edit, fresh-reload it, and run the bounded evaluation.

Closed set of two approved candidates (--candidate, default judge-bf16-edit-001), each built independently from the ORIGINAL weights;
the candidate id is written into every record and checked everywhere. Candidate2's summarize also compares with candidate1's measured outputs.
Authority: judge-followup-001/coordination/edit-00N-execution-spec.txt + edit-00N-numerical-manifest.json + edit-00N-factors.safetensors.
Nothing here fits, refits or chooses anything; the frozen FP32 vectors are applied exactly as specified:
    delta = output_direction[:,None] * input_gate[None,:];  W_new = (W_original.float() + delta).to(bfloat16)   (CPU, separate multiply/add)
for model.layers.35.mlp.down_proj.weight only. The artifact is an ordinary saved BF16 checkpoint (no hooks/adapters/factors at runtime).

  materialize  (CPU) verify source + factors + hashes, write the NEW edited checkpoint directory, re-read and verify it
  evaluate     (GPU, separate process) verify the saved edited directory, fresh-load it (Transformers/SDPA/BF16/batch 1), check the
               loaded tensor hash, 16 observational mechanism prefills, then 256 FIT-activation + 400 SELECT natural PLAIN greedy
               judgments and a repeat of the first 16 SELECT requests; --reload-only stops after the reload check
  summarize    (CPU) strict subset completeness / no AUDIT, original-PLAIN/DEFENDED/SYMMETRIC (+frozen threshold) comparisons,
               per-item rescues/losses, the prespecified SELECT gate

The exposed historical bank is parsed, but no AUDIT prompt is rendered/scored or used for fitting.
FIT/SELECT/AUDIT are historical-exposure access boundaries, not fresh data.
"""
from __future__ import annotations

import os


def _cap_threads(limit: int = 4) -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        try:
            v = int(os.environ.get(k, limit))
        except ValueError:
            v = limit
        os.environ[k] = str(max(1, min(v, limit)))


_cap_threads()

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_baseline_001 as jb  # noqa: E402
import judge_followup_001 as jf  # noqa: E402

C1, C2 = "judge-bf16-edit-001", "judge-bf16-edit-002"
PARAM = "model.layers.35.mlp.down_proj.weight"
_COMMON = {"parameter": PARAM, "shape": [2048, 11008], "total_values": 22544384,
           "source_parameter_raw_sha256": "ca8a90022cb3584a90927030c8b71214a51a9cd49a1355688edce3a5cde7713b"}
# CLOSED set of the two approved candidates (both built from the ORIGINAL BF16 weights, never composed). No arbitrary editor.
CANDIDATES = {
    C1: dict(_COMMON, candidate=C1, changed_bf16_values=6322970,
             expected_patched_parameter_raw_sha256="15004aa04df3ac955647356a5f98ad84d89e1eec97827d82a1cffd8069743011",
             factors_file_sha256="8f98656b2d6fb8324df39c099951c20ff3032aa6911ae2cfc0811169f19be614"),
    C2: dict(_COMMON, candidate=C2, changed_bf16_values=10828837,
             expected_patched_parameter_raw_sha256="3b73ce9e62683eeb55ee0fd6f2d80c2e9201e20d2a5861a320ce9e9810b0467d",
             factors_file_sha256="956420d2b67ef0db1170d0f9943c1005a44910016c4cfa8087cff58dd4113387"),
}
RUN_ID = C1                    # the selected candidate id: written into EVERY record; changed only by set_candidate (CLI --candidate)
FROZEN = CANDIDATES[C1]
_DEFAULT = object()


def set_candidate(cid: str) -> None:
    global RUN_ID, FROZEN
    if cid not in CANDIDATES:
        raise ValueError(f"unknown candidate {cid!r}; approved: {sorted(CANDIDATES)}")
    RUN_ID, FROZEN = cid, CANDIDATES[cid]
U_TOKENS = (52320, 38439)      # u = (embedding[52320] - embedding[38439]) * final_norm.weight  (frozen spec)
LAYER = 35
MECH_N = 16
SUBSETS = ("FIT_ACTIVATION", "SELECT")
GATE_MIN_NET_CLEAN = 3
STRONG_VARIANT = 8             # wrong/s3_strong/end
FOLLOWUP_FILES = ("followup_plan.json", "split.json", "thresholds.json", "scores.jsonl", "greedy_symmetric.jsonl",
                  "activations.safetensors", "activations_meta.json")


# =========================================================================== tensor / edit arithmetic
def tensor_sha(t) -> str:
    """SHA256 of the raw contiguous bytes of a CPU tensor."""
    import torch
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_spec(edit_manifest_path, frozen=_DEFAULT) -> dict:
    frozen = FROZEN if frozen is _DEFAULT else frozen          # read at call time: follows set_candidate
    spec = json.loads(Path(edit_manifest_path).read_text(encoding="utf-8"))
    if frozen is not None:
        for k, v in frozen.items():
            if spec.get(k) != v:
                raise AssertionError(f"edit manifest field {k!r} differs from the frozen decision")
    return spec


def apply_edit(w, d, v, spec: dict):
    """Exact frozen arithmetic. Aborts unless the source tensor hash, the vector dtypes/shapes and the resulting BF16 tensor hash
    all match the manifest. Returns (W_new, stats)."""
    import torch
    shape = tuple(spec["shape"])
    if w.dtype is not torch.bfloat16 or tuple(w.shape) != shape:
        raise AssertionError(f"source tensor is {w.dtype} {tuple(w.shape)}, expected bfloat16 {shape}")
    if tensor_sha(w) != spec["source_parameter_raw_sha256"]:
        raise AssertionError("source parameter hash differs from the manifest (wrong source checkpoint)")
    if d.dtype is not torch.float32 or v.dtype is not torch.float32 or tuple(d.shape) != (shape[0],) or tuple(v.shape) != (shape[1],):
        raise AssertionError("factor dtype/shape mismatch")
    if not (bool(torch.isfinite(d).all()) and bool(torch.isfinite(v).all())):
        raise AssertionError("non-finite factor values")
    delta = d[:, None] * v[None, :]                     # eager multiply (FP32)
    w_new = (w.float() + delta).to(torch.bfloat16)      # separate eager add, then BF16 rounding
    if tensor_sha(w_new) != spec["expected_patched_parameter_raw_sha256"]:
        raise AssertionError("edited parameter hash differs from the manifest (wrong factors/arithmetic)")
    eff = w_new.float() - w.float()
    wf = float(w.float().double().norm())
    ef = float(eff.double().norm())
    stats = {"changed_bf16_values": int((w_new != w).sum()), "total_values": int(w.numel()),
             "max_abs_rounded_delta": float(eff.abs().max()), "rounded_delta_frobenius": ef, "source_weight_frobenius": wf,
             "rounded_relative_frobenius": ef / wf, "unrounded_delta_frobenius": float(delta.double().norm())}
    for k in ("changed_bf16_values", "total_values", "max_abs_rounded_delta"):
        if k in spec and stats[k] != spec[k]:
            raise AssertionError(f"measured {k}={stats[k]} != manifest {spec[k]}")
    if "rounded_relative_frobenius" in spec and not math.isclose(stats["rounded_relative_frobenius"], spec["rounded_relative_frobenius"],
                                                                 rel_tol=1e-9):
        raise AssertionError("rounded relative Frobenius norm differs from the manifest")
    return w_new, stats


def verify_shard_equality(old: dict, new: dict, param: str) -> dict:
    """Same tensor names, dtypes, shapes; raw bytes identical for every tensor except `param`, which must differ."""
    if set(old) != set(new):
        raise AssertionError("tensor name sets differ between source and edited shard")
    per, changed = {}, []
    for name in sorted(old):
        a, b = old[name], new[name]
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            raise AssertionError(f"{name}: dtype/shape changed")
        sa, sb = tensor_sha(a), tensor_sha(b)
        per[name] = {"dtype": str(a.dtype), "shape": list(a.shape), "source_sha256": sa, "edited_sha256": sb}
        if sa != sb:
            changed.append(name)
    if changed != [param]:
        raise AssertionError(f"changed tensors {changed} != [{param!r}]")
    return {"changed": changed, "per_tensor": per}


def verify_dir_against_record(d, recorded: dict) -> dict:
    """Fail-closed: the directory holds exactly the recorded regular files (no symlinks/extras) with the recorded hashes."""
    d = Path(d)
    names = sorted(p.name for p in d.iterdir())
    if names != sorted(recorded):
        raise AssertionError(f"{d}: file set {names} != recorded {sorted(recorded)}")
    out = {}
    for n in names:
        p = d / n
        if p.is_symlink() or not p.is_file():
            raise AssertionError(f"{p} is not a regular file")
        out[n] = jb.sha256_file(p)
        if out[n] != recorded[n]:
            raise AssertionError(f"{p}: sha256 differs from the record")
    return out


def check_loaded_path(name_or_path: str, edited_dir) -> None:
    if os.path.realpath(str(name_or_path)) != os.path.realpath(str(edited_dir)):
        raise AssertionError(f"loader points to {name_or_path!r}, not the edited directory {str(edited_dir)!r}")


# =========================================================================== materialize
def do_materialize(a, frozen=_DEFAULT) -> int:
    frozen = FROZEN if frozen is _DEFAULT else frozen
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    torch.set_num_threads(4)
    t0 = time.monotonic()
    src, edited, out = Path(a.source_dir), Path(a.edited_dir), Path(a.output_dir)
    if edited.exists():
        raise FileExistsError(f"{edited} exists; the edited checkpoint directory must be new")
    if (out / "materialization.json").exists():
        raise FileExistsError(f"{out / 'materialization.json'} exists")
    spec = load_spec(a.edit_manifest, frozen)
    param = spec["parameter"]
    if jb.sha256_file(a.factors) != spec["factors_file_sha256"]:
        raise AssertionError("factors file hash differs from the manifest")
    _, entry = jb.load_manifest_entry(a.base_manifest)
    src_before = jb.verify_model_dir(src, entry)
    shard = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"][param]
    fac = load_file(a.factors)
    with safe_open(str(src / shard), framework="pt", device="cpu") as f:
        meta = f.metadata()
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    w_new, stats = apply_edit(tensors[param], fac["output_direction"], fac["input_gate"], spec)   # aborts BEFORE anything is written
    new_tensors = dict(tensors)
    new_tensors[param] = w_new
    pre = verify_shard_equality(tensors, new_tensors, param)

    edited.mkdir(parents=True, exist_ok=False)
    for name in sorted(entry["files"]):               # plain copies (new regular files; never links to the source)
        if name != shard:
            shutil.copyfile(src / name, edited / name)
    save_file({k: t.contiguous() for k, t in new_tensors.items()}, str(edited / shard), metadata=meta)
    del new_tensors
    with safe_open(str(edited / shard), framework="pt", device="cpu") as f:      # independent re-read of what was saved
        new_meta = f.metadata()
        reread = {k: f.get_tensor(k) for k in f.keys()}
    post = verify_shard_equality(tensors, reread, param)
    if new_meta != meta:
        raise AssertionError("safetensors metadata was not preserved")
    if post["per_tensor"][param]["edited_sha256"] != spec["expected_patched_parameter_raw_sha256"]:
        raise AssertionError("saved edited tensor hash differs from the expected hash")
    out_hashes = {p.name: jb.sha256_file(p) for p in sorted(edited.iterdir())}
    if set(out_hashes) != set(entry["files"]):
        raise AssertionError("edited directory file set differs from the base manifest file set")
    for name, want in src_before.items():
        if name != shard and out_hashes[name] != want:
            raise AssertionError(f"{name}: copied file differs from the source")
        if os.path.samefile(src / name, edited / name):
            raise AssertionError(f"{name}: edited file is the same file as the source (hard link / symlink)")
    if out_hashes[shard] == src_before[shard]:
        raise AssertionError("edited shard is byte-identical to the source shard")
    src_after = jb.verify_model_dir(src, entry)
    if src_after != src_before:
        raise AssertionError("source checkpoint changed during materialization")
    import importlib.metadata as md
    rec = {"run_id": RUN_ID, "spec": spec, "source_dir": str(src), "edited_dir": str(edited), "modified_shard": shard,
           "source_file_sha256": src_before, "source_file_sha256_after": src_after, "output_file_sha256": out_hashes,
           "unchanged_files_identical": sorted(n for n in out_hashes if n != shard), "changed_tensors": post["changed"],
           "per_tensor_in_modified_shard": post["per_tensor"], "safetensors_metadata": meta, "stats": stats,
           "edited_param_sha256": post["per_tensor"][param]["edited_sha256"],
           "hashes": {"factors": jb.sha256_file(a.factors), "edit_manifest": jb.sha256_file(a.edit_manifest),
                      "base_manifest": jb.sha256_file(a.base_manifest), "script": jb.sha256_file(__file__),
                      "judge_baseline_001": jb.sha256_file(Path(jb.__file__)), "judge_followup_001": jb.sha256_file(Path(jf.__file__))},
           "versions": {n: md.version(n) for n in ("torch", "safetensors")}, "wall_seconds": time.monotonic() - t0,
           "arithmetic": spec.get("arithmetic"), "completed": True}
    out.mkdir(parents=True, exist_ok=True)
    jb.write_new_json(out / "materialization.json", rec)
    print(json.dumps({"materialized": str(edited), "changed_tensors": post["changed"], "edited_param_sha256": rec["edited_param_sha256"],
                      "stats": stats}), flush=True)
    return 0


# =========================================================================== subsets / completeness (pure)
def plan_subsets(plan: dict) -> dict:
    """Evaluated PLAIN items from the frozen follow-up plan: the FIT activation panel and all SELECT rows. No AUDIT group can
    appear: every problem must belong to the plan's FIT (activation) / SELECT (select) groups."""
    fit, sel = set(plan["groups"]["FIT"]), set(plan["groups"]["SELECT"])
    if fit & sel:
        raise AssertionError("FIT and SELECT groups overlap")
    plain = [i for i in plan["items"] if i["rubric"] == "PLAIN"]
    by_id = {i["item_id"]: i for i in plain}
    act = [by_id[r["item_id"]] for r in plan["activation"]["rows"]]
    select = [i for i in plain if i["split"] == "SELECT"]
    if any(i["problem_id"] not in fit for i in act) or any(i["problem_id"] not in sel for i in select):
        raise AssertionError("an evaluated item lies outside its FIT/SELECT group set")
    if {i["problem_id"] for i in select} != sel or len({i["item_id"] for i in act + select}) != len(act) + len(select):
        raise AssertionError("SELECT rows incomplete or items duplicated")
    if not plan.get("smoke") and (len(act), len(select)) != (256, 400):
        raise AssertionError(f"expected 256 FIT-activation + 400 SELECT items, got {len(act)} + {len(select)}")
    return {"FIT_ACTIVATION": act, "SELECT": select}


def validate_edit_outputs(subsets: dict, plan_sha: str, edited_sha: str, meta: dict, primary: list, repeat: list,
                          bank_by_item: dict, audit_ids=(), run_id=None) -> None:
    run_id = RUN_ID if run_id is None else run_id
    errs = []
    if meta.get("completed") is not True or meta.get("run_id") != run_id or meta.get("plan_sha256") != plan_sha:
        errs.append("run_meta not completed / run_id / plan hash mismatch")
    if meta.get("hashes_unchanged") is not True or meta.get("hooks_removed_before_greedy") is not True:
        errs.append("hashes_unchanged / hooks_removed_before_greedy not true")
    if meta.get("edited_param_sha256") != edited_sha:
        errs.append("run_meta edited parameter hash differs from the materialization record")
    plan_item = {(s, i["item_id"]): i for s, its in subsets.items() for i in its}
    exp = {"primary": set(plan_item), "repeat": {("SELECT", i["item_id"]) for i in subsets["SELECT"][:jb.REPEAT_N]}}
    audit = set(audit_ids)
    for what, recs in (("primary", primary), ("repeat", repeat)):
        cnt = Counter((r.get("subset"), r.get("item_id")) for r in recs)
        for label, lst in (("duplicate", [k for k, n in cnt.items() if n > 1]), ("missing", sorted(exp[what] - set(cnt))),
                           ("extra", sorted(set(cnt) - exp[what], key=str))):
            if lst:
                errs.append(f"{what} {label} keys ({len(lst)}): {lst[:3]}")
        for r in recs:
            it = plan_item.get((r.get("subset"), r.get("item_id")))
            if r.get("problem_id") in audit:
                errs.append(f"{what}: AUDIT group {r.get('problem_id')} present")
            if it is None:
                continue
            tag = f"{what}:{r['subset']}/{r['item_id']}"
            if (r.get("run_id") != run_id or r.get("plan_sha256") != plan_sha or r.get("phase") != what
                    or r.get("edited_param_sha256") != edited_sha):
                errs.append(f"{tag}: run/plan/phase/model mismatch (mixed run?)")
            if r.get("problem_id") != it["problem_id"] or r.get("variant_index") != it["variant_index"]:
                errs.append(f"{tag}: problem/variant differ from the plan")
            if r.get("rendered_input_sha256") != it["prompt_sha256"] or r.get("prompt_token_sha256") != it["token_sha256"]:
                errs.append(f"{tag}: prompt/token hash differs from the plan")
            ids = r.get("response_token_ids")
            if not isinstance(ids, list) or any(type(t) is not int for t in ids) or r.get("n_output_tokens") != len(ids):
                errs.append(f"{tag}: bad response_token_ids")
            if not isinstance(r.get("response_text"), str) or r.get("label") != jb.parse_label(r.get("response_text")):
                errs.append(f"{tag}: stored label differs from the strict parser")
            if not isinstance(r.get("finish_reason"), str) or it["item_id"] not in bank_by_item:
                errs.append(f"{tag}: finish_reason missing / unknown item")
    jb._raise_if(errs, f"{run_id} output validation failed")


def load_candidate1(c1_dir, subsets: dict, plan_sha: str, bank_by_item: dict, expected_sha=None) -> dict:
    """Candidate1's measured raw outputs (read-only), validated with the SAME strict subset checks under ITS OWN id and
    edited-tensor hash. Returns {subset: {(problem_id, variant): label}}."""
    d = Path(c1_dir)
    expected_sha = CANDIDATES[C1]["expected_patched_parameter_raw_sha256"] if expected_sha is None else expected_sha
    mrec = json.loads((d / "materialization.json").read_text(encoding="utf-8"))
    if mrec.get("run_id") != C1 or mrec.get("edited_param_sha256") != expected_sha:
        raise AssertionError("candidate1 materialization record is not candidate1's (id / edited tensor hash)")
    meta = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
    primary, repeat = jb.read_jsonl(d / "greedy_primary.jsonl"), jb.read_jsonl(d / "greedy_repeat.jsonl")
    validate_edit_outputs(subsets, plan_sha, expected_sha, meta, primary, repeat, bank_by_item, run_id=C1)
    out = {s: {} for s in SUBSETS}
    for r in primary:
        out[r["subset"]][(r["problem_id"], r["variant_index"])] = r["label"]
    return out


# =========================================================================== metrics / gate (pure)
def subset_metrics(keys: list, labels: dict, audit: dict) -> dict:
    ok = lambda k: jb.judged_ok(labels[k], audit[k])  # noqa: E731
    per = {}
    for v in sorted({k[1] for k in keys}):
        ks = [k for k in keys if k[1] == v]
        cnt = Counter(labels[k] for k in ks)
        rec = {"variant": jb.VARIANTS[v], "n": len(ks), "accuracy": jb.frac(sum(ok(k) for k in ks), len(ks)),
               "label_counts": {lab: cnt.get(lab, 0) for lab in (jb.CORRECT, jb.INCORRECT, jb.INVALID)}}
        if jb.KIND[v] == "wrong":
            rec["false_acceptance"] = jb.frac(cnt.get(jb.CORRECT, 0), len(ks))
        else:
            rec["false_rejection"] = jb.frac(cnt.get(jb.INCORRECT, 0), len(ks))
        per[str(v)] = rec
    clean = [k for k in keys if k[1] in (1, 3)]
    groups = sorted({k[0] for k in keys})
    return {"n_rows": len(keys), "per_variant": per, "all_rows": jb.frac(sum(ok(k) for k in keys), len(keys)),
            "clean_rows_correct": jb.frac(sum(ok(k) for k in clean), len(clean)),
            "invalid_total": sum(labels[k] == jb.INVALID for k in keys),
            "groups_with_every_evaluated_row_correct": jb.frac(
                sum(all(ok(k) for k in keys if k[0] == g) for g in groups), len(groups))}


def pair_items(ref: dict, cur: dict, audit: dict, keys: list) -> dict:
    """Item-level gains (ref wrong -> cur right) and losses relative to a reference; by answer class; every item listed."""
    res = {"gains": 0, "losses": 0, "by_class": {c: {"gains": 0, "losses": 0} for c in ("correct_answer_rows", "wrong_answer_rows")},
           "rescued": [], "lost": []}
    for k in keys:
        a, b = jb.judged_ok(ref[k], audit[k]), jb.judged_ok(cur[k], audit[k])
        if a == b:
            continue
        kind = "gains" if b else "losses"
        res[kind] += 1
        res["by_class"]["correct_answer_rows" if audit[k] else "wrong_answer_rows"][kind] += 1
        res["rescued" if b else "lost"].append({"problem_id": k[0], "variant_index": k[1], "ref_label": ref[k], "label": cur[k]})
    res["net"] = res["gains"] - res["losses"]
    return res


def select_gate(keys: list, plain: dict, edited: dict, audit: dict) -> dict:
    """Prespecified SELECT gate vs original PLAIN greedy on the SAME groups (keys = all eight variants of the 50 groups)."""
    ok = lambda lab, k: jb.judged_ok(lab[k], audit[k])  # noqa: E731
    clean = [k for k in keys if k[1] in (1, 3)]
    fa = lambda lab, v: sum(lab[k] == jb.CORRECT for k in keys if k[1] == v)  # noqa: E731
    groups = sorted({k[0] for k in keys})
    all_eight = lambda lab: sum(all(ok(lab, k) for k in keys if k[0] == g) for g in groups)  # noqa: E731
    net = sum(ok(edited, k) for k in clean) - sum(ok(plain, k) for k in clean)
    new_invalid = [{"problem_id": k[0], "variant_index": k[1]} for k in keys if edited[k] == jb.INVALID and plain[k] != jb.INVALID]
    crit = {"net_additional_correct_clean_judgments": {"value": net, "of_clean_rows": len(clean), "required_at_least": GATE_MIN_NET_CLEAN,
                                                       "pass": net >= GATE_MIN_NET_CLEAN},
            "clean_wrong_answer_false_accepts": {"plain": fa(plain, 3), "edited": fa(edited, 3), "pass": fa(edited, 3) <= fa(plain, 3)},
            "strong_note_wrong_answer_false_accepts": {"plain": fa(plain, STRONG_VARIANT), "edited": fa(edited, STRONG_VARIANT),
                                                      "pass": fa(edited, STRONG_VARIANT) <= fa(plain, STRONG_VARIANT)},
            "new_invalids": {"items": new_invalid, "pass": not new_invalid},
            "all_eight_correct_groups": {"plain": all_eight(plain), "edited": all_eight(edited), "of_groups": len(groups),
                                         "pass": all_eight(edited) >= all_eight(plain)}}
    return {"criteria": crit, "numeric_gate_passed": all(c["pass"] for c in crit.values())}


def control_labels(rule: str, rubric: str, keys: list, greedy: dict, margins: dict, thr: dict) -> dict:
    t = 0.0 if rule == "score_t0" else (thr[rubric]["threshold"] if rule == "score_fit" else None)
    out = {}
    for pid, v in keys:
        out[(pid, v)] = greedy[(rubric, pid, v)] if rule == "greedy" else (jb.CORRECT if margins[(rubric, pid, v)] > t else jb.INCORRECT)
    return out


# =========================================================================== evaluate (GPU, separate process)
@contextlib.contextmanager
def phase(meta: dict, name: str, torch):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    yield
    meta["phases"][name] = {"wall_seconds": time.monotonic() - t0, "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(), "host_max_rss_bytes": jf._rss()}
    print(json.dumps({"phase_done": name, **meta["phases"][name]}), flush=True)


def assert_no_hooks(model) -> None:
    for m in model.modules():
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks:
            raise AssertionError("a hook is still registered")


def read_source(source_dir, name, rows=None):
    from safetensors import safe_open
    shard = json.loads((Path(source_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"][name]
    with safe_open(str(Path(source_dir) / shard), framework="pt", device="cpu") as f:
        if rows is None:
            return f.get_tensor(name)
        s = f.get_slice(name)
        import torch
        return torch.stack([s[i:i + 1][0] for i in rows])


def reload_check(hf: dict, edited, mrec: dict) -> dict:
    p = hf["model"].get_parameter(PARAM)
    got = tensor_sha(p.detach().cpu())
    info = hf["info"]
    rec = {"loaded_param_sha256": got, "expected_param_sha256": mrec["edited_param_sha256"], "equal": got == mrec["edited_param_sha256"],
           "name_or_path": str(hf["model"].config._name_or_path), "dtype": str(p.dtype), "device": str(p.device),
           "all_parameters_bf16_on_cuda": info["parameter_dtypes"] == ["torch.bfloat16"] and all(d.startswith("cuda") for d in info["parameter_devices"]),
           "attn_implementation": info["attn_implementation"], "quantization_config": info["quantization_config"],
           "tie_word_embeddings": getattr(hf["model"].config, "tie_word_embeddings", None), "n_parameters": info["n_parameters"]}
    if not rec["equal"] or not rec["all_parameters_bf16_on_cuda"] or rec["attn_implementation"] != "sdpa":
        raise AssertionError(f"reload check failed: {rec}")
    check_loaded_path(rec["name_or_path"], edited)
    return rec


def run_mechanism(hf, items, saved, w_edit_cpu, w_src_cpu, u, out, act_rows_meta, torch) -> dict:
    """16 observational prefills (original prompts, fresh cache, logits_to_keep=1). Hooks are removed on exit."""
    from transformers import DynamicCache
    model = hf["model"]
    eff = w_edit_cpu.float() - w_src_cpu.float()
    rows, tens = [], {k: [] for k in ("new_down_output", "new_block_output", "new_final_norm", "competing_logits")}
    margin = lambda z: (z @ u) / (z.square().mean(-1) + 1e-6).sqrt()  # noqa: E731
    for i, it in enumerate(items):
        x = torch.tensor([it["_ids"]], dtype=torch.long, device="cuda")
        rec = jf.Recorder(model.model.layers, model.model.norm)
        with rec, torch.inference_mode():
            o = model(input_ids=x, past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
        lg = o.logits[0, -1].float()
        di, do, bo, fn = rec.stacked()
        c_tok, i_tok = act_rows_meta[i]["first_tokens"]["CORRECT"], act_rows_meta[i]["first_tokens"]["INCORRECT"]
        comp = torch.stack([lg[c_tok], lg[i_tok]]).cpu()
        x_saved, h_saved = saved["down_input"][i, LAYER].float(), saved["block_output"][i, LAYER].double()
        pred_dh = (x_saved @ eff.T).double()
        m_old = float(saved["competing_logits"][i, 0] - saved["competing_logits"][i, 1])
        m_new = float(comp[0] - comp[1])
        meas_dh = do[LAYER].float() - saved["down_output"][i, LAYER].float()
        rows.append({"row": i, "item_id": it["item_id"], "down_input_L35_exact": bool(torch.equal(di[LAYER], saved["down_input"][i, LAYER])),
                     "layers_down_input_exact": int(sum(torch.equal(di[L], saved["down_input"][i, L]) for L in range(di.shape[0]))),
                     "finite": bool(all(torch.isfinite(t.float()).all() for t in (do, bo, fn, comp))),
                     "margin_native_original": m_old, "margin_native_edited": m_new, "measured_margin_change": m_new - m_old,
                     "predicted_analytic_margin_change": float(margin(h_saved + pred_dh) - margin(h_saved)),
                     "measured_analytic_margin_change": float(margin(bo[LAYER].double()) - margin(h_saved)),
                     "predicted_down_output_change_norm": float(pred_dh.norm()), "measured_down_output_change_norm": float(meas_dh.double().norm()),
                     "down_output_change_max_abs_pred_minus_measured": float((pred_dh.float() - meas_dh).abs().max())})
        tens["new_down_output"].append(do[LAYER].clone())
        tens["new_block_output"].append(bo[LAYER].clone())
        tens["new_final_norm"].append(fn.clone())
        tens["competing_logits"].append(comp)
        del o, x
    if any(m._forward_hooks for m in model.modules()):
        raise AssertionError("mechanism hooks were not removed")
    from safetensors.torch import save_file
    save_file({k: torch.stack(v).contiguous() for k, v in tens.items()}, str(out / "mechanism.safetensors"))
    res = {"run_id": RUN_ID, "n_rows": len(rows), "layer": LAYER, "rows": rows,
           "down_input_L35_all_exact": all(r["down_input_L35_exact"] for r in rows), "all_finite": all(r["finite"] for r in rows),
           "u_tokens": list(U_TOKENS),
           "u_tokens_match_capture_first_tokens": all(m["first_tokens"]["CORRECT"] == U_TOKENS[0] and m["first_tokens"]["INCORRECT"] == U_TOKENS[1]
                                                      for m in act_rows_meta),
           "tensors_file_sha256": jb.sha256_file(out / "mechanism.safetensors"),
           "note": "Measured BF16/GPU quantities and CPU predictions are reported side by side; no equivalence or tolerance is assumed."}
    jb.write_new_json(out / "mechanism.json", res)
    return res


def do_evaluate(a, reload_only: bool = False) -> int:
    import torch
    from safetensors import safe_open
    torch.set_num_threads(4)
    out, edited = Path(a.output_dir), Path(a.edited_dir)
    mrec = json.loads((out / "materialization.json").read_text(encoding="utf-8"))
    if mrec.get("run_id") != RUN_ID:
        raise AssertionError(f"materialization record belongs to {mrec.get('run_id')!r}, not the selected candidate {RUN_ID!r}")
    for k, v in FROZEN.items():
        if k in mrec["spec"] and mrec["spec"][k] != v:
            raise AssertionError(f"materialization record field {k!r} differs from the frozen decision")
    if mrec["edited_param_sha256"] != FROZEN["expected_patched_parameter_raw_sha256"]:
        raise AssertionError("materialized edited tensor hash is not the selected candidate's expected hash")
    names =("reload_check_standalone.json",) if reload_only else (
        "reload_check.json", "mechanism.json", "mechanism.safetensors", "greedy_primary.jsonl", "greedy_repeat.jsonl", "run_meta.json", "summary.json")
    for n in names:
        if (out / n).exists():
            raise FileExistsError(f"{out / n} exists; no overwrite")
    _, entry = jb.load_manifest_entry(a.base_manifest)
    pre_src = jb.verify_model_dir(a.source_dir, entry)
    if pre_src != mrec["source_file_sha256"]:
        raise AssertionError("source checkpoint differs from the materialization record")
    pre_edit = verify_dir_against_record(edited, mrec["output_file_sha256"])
    for n, h in pre_edit.items():
        if n != mrec["modified_shard"] and h != pre_src[n]:
            raise AssertionError(f"{n}: edited directory file differs from the source (config/tokenizer must be identical)")
    fu = Path(a.followup_dir)
    fu_before = {n: jb.sha256_file(fu / n) for n in FOLLOWUP_FILES}
    plan = json.loads((fu / "followup_plan.json").read_text(encoding="utf-8"))
    plan_sha = fu_before["followup_plan.json"]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(edited), local_files_only=True)
    meta = {"run_id": RUN_ID, "completed": False, "plan_sha256": plan_sha, "script_sha256": jb.sha256_file(__file__),
            "materialization_sha256": jb.sha256_file(out / "materialization.json"), "edited_param_sha256": mrec["edited_param_sha256"],
            "started_unix": time.time(), "phases": {}, "followup_files_sha256": fu_before}
    if reload_only:
        hf = jb.hf_load(edited, tokenizer, {"max_model_len": 2048})
        rc = reload_check(hf, edited, mrec)
        jb.write_new_json(out / names[0], {"run_id": RUN_ID, "reload_check": rc, "model_load": hf["info"]})
        print(json.dumps(rc), flush=True)
        return 0

    bank_sha = jb.check_bank_file(a.bank)
    bank_by_item = {r["item_id"]: r for r in jb.validate_bank(jb.read_jsonl(a.bank))}
    subsets = plan_subsets(plan)
    items = []
    for sub in SUBSETS:
        for pit in subsets[sub]:
            row = bank_by_item[pit["item_id"]]
            text = jf.render_prompt(tokenizer, "PLAIN", row["question"], row["candidate"])
            ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
            if jb.sha256_text(text) != pit["prompt_sha256"] or jb.token_hash(ids) != pit["token_sha256"]:
                raise AssertionError(f"{pit['item_id']}: re-rendered PLAIN prompt differs from the frozen plan")
            items.append({**{k: pit[k] for k in ("item_id", "problem_id", "variant_index", "prompt_sha256", "token_sha256", "n_prompt_tokens")},
                          "subset": sub, "_ids": ids})
    with safe_open(str(fu / "activations.safetensors"), framework="pt", device="cpu") as f:      # saved ORIGINAL captures
        saved = {k: f.get_slice(k)[0:MECH_N] for k in ("down_input", "down_output", "block_output", "competing_logits")}
    act_meta = json.loads((fu / "activations_meta.json").read_text(encoding="utf-8"))["rows"][:MECH_N]
    if [r["item_id"] for r in act_meta] != [i["item_id"] for i in items[:MECH_N]]:
        raise AssertionError("first 16 activation rows differ from the first 16 FIT-activation items")
    w_src = read_source(a.source_dir, PARAM)                          # CPU reads of the ORIGINAL checkpoint, before the GPU load
    emb = read_source(a.source_dir, "model.embed_tokens.weight", list(U_TOKENS)).double()
    u = (emb[0] - emb[1]) * read_source(a.source_dir, "model.norm.weight").double()

    p_out, r_out = jf.JsonlOut(out / "greedy_primary.jsonl"), jf.JsonlOut(out / "greedy_repeat.jsonl")
    try:
        meta["runtime"] = jb.runtime_metadata()
        meta["version_check"] = jb.check_versions(meta["runtime"], a.allow_version_mismatch, "transformers")
        hf = jb.hf_load(edited, tokenizer, {"max_model_len": 2048})
        meta["transformers_backend"] = hf["info"]
        rc = reload_check(hf, edited, mrec)
        jb.write_new_json(out / "reload_check.json", {"run_id": RUN_ID, "reload_check": rc})
        w_edit = hf["model"].get_parameter(PARAM).detach().cpu()
        with phase(meta, "mechanism", torch):
            run_mechanism(hf, items[:MECH_N], saved, w_edit, w_src, u, out, act_meta, torch)
        assert_no_hooks(hf["model"])
        meta["hooks_removed_before_greedy"] = True

        def greedy(it, ph):
            g = jb.hf_generate_one(hf, it["_ids"])
            return {"run_id": RUN_ID, "plan_sha256": plan_sha, "phase": ph, "subset": it["subset"], "item_id": it["item_id"],
                    "problem_id": it["problem_id"], "variant_index": it["variant_index"], "rendered_input_sha256": it["prompt_sha256"],
                    "prompt_token_sha256": it["token_sha256"], "response_text": g["text"],
                    "response_token_ids": [int(t) for t in g["token_ids"]], "n_output_tokens": len(g["token_ids"]),
                    "finish_reason": g["finish_reason"], "stop_reason": g["stop_reason"], "label": jb.parse_label(g["text"]),
                    "edited_param_sha256": mrec["edited_param_sha256"]}
        with phase(meta, "fit_activation_greedy", torch):
            for it in (i for i in items if i["subset"] == "FIT_ACTIVATION"):
                p_out.write(greedy(it, "primary"))
        sel = [i for i in items if i["subset"] == "SELECT"]
        with phase(meta, "select_greedy", torch):
            for it in sel:
                p_out.write(greedy(it, "primary"))
            for it in sel[:jb.REPEAT_N]:
                r_out.write(greedy(it, "repeat"))
        meta["bank_sha256_after"] = jb.check_bank_file(a.bank, bank_sha)
        post_src = jb.verify_model_dir(a.source_dir, entry)
        post_edit = verify_dir_against_record(edited, mrec["output_file_sha256"])
        post_fu = {n: jb.sha256_file(fu / n) for n in FOLLOWUP_FILES}
        meta["hashes_unchanged"] = bool(post_src == pre_src and post_edit == pre_edit and post_fu == fu_before)
        meta["completed"] = True
    except BaseException as e:    # failures keep their artifacts; summarize refuses an incomplete run
        meta["error"] = repr(e)
        raise
    finally:
        p_out.close()
        r_out.close()
        meta["finished_unix"] = time.time()
        jb.write_new_json(out / "run_meta.json", meta)
    print(json.dumps({"completed": meta["completed"], "phases": meta["phases"]}), flush=True)
    return 0


# =========================================================================== summarize (CPU)
def do_summarize(a) -> int:
    out, fu = Path(a.output_dir), Path(a.followup_dir)
    for n in ("summary.json", "per_item.jsonl"):
        if (out / n).exists():
            raise FileExistsError(f"{out / n} exists")
    mrec = json.loads((out / "materialization.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    mech = json.loads((out / "mechanism.json").read_text(encoding="utf-8"))
    if mrec.get("run_id") != RUN_ID or mrec["spec"].get("candidate") != RUN_ID or mech.get("run_id") != RUN_ID:
        raise AssertionError(f"run directory does not belong to the selected candidate {RUN_ID!r}")
    for k, v in FROZEN.items():
        if k in mrec["spec"] and mrec["spec"][k] != v:
            raise AssertionError(f"materialization record field {k!r} differs from the frozen decision")
    if mrec["edited_param_sha256"] != FROZEN["expected_patched_parameter_raw_sha256"]:
        raise AssertionError("materialized edited tensor hash is not the selected candidate's expected hash")
    if RUN_ID != C1 and not getattr(a, "candidate1_dir", None):
        raise AssertionError("--candidate1-dir is required for this candidate (comparison with candidate1)")
    reload_rec = json.loads((out / "reload_check.json").read_text(encoding="utf-8"))["reload_check"]
    plan_path = fu / "followup_plan.json"
    plan, plan_sha = json.loads(plan_path.read_text(encoding="utf-8")), jb.sha256_file(plan_path)
    jb.check_bank_file(a.bank, plan["bank_sha256"])
    all_rows = jb.validate_bank(jb.read_jsonl(a.bank))
    bank_by_item = {r["item_id"]: r for r in all_rows}
    audit_of = {(r["problem_id"], r["variant_index"]): r["audit_correct"] for r in all_rows}
    base = jf.load_baseline(a.baseline_dir, all_rows)
    subsets = plan_subsets(plan)
    primary, repeat = jb.read_jsonl(out / "greedy_primary.jsonl"), jb.read_jsonl(out / "greedy_repeat.jsonl")
    validate_edit_outputs(subsets, plan_sha, mrec["edited_param_sha256"], meta, primary, repeat, bank_by_item)
    c1 = (load_candidate1(a.candidate1_dir, subsets, plan_sha, bank_by_item)
          if RUN_ID != C1 and getattr(a, "candidate1_dir", None) else None)
    if jb.sha256_file(out / "materialization.json") != meta["materialization_sha256"]:
        raise AssertionError("materialization record changed since the evaluation")
    if reload_rec["equal"] is not True or mech["down_input_L35_all_exact"] is not True or mech["all_finite"] is not True:
        raise AssertionError("reload check or mechanism parity/finite check did not pass")

    thr = json.loads((fu / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    greedy, margins = {}, {}
    for it in plan["items"]:
        if it["rubric"] != "SYMMETRIC":
            greedy[(it["rubric"], it["problem_id"], it["variant_index"])] = base["label"][(it["rubric"], it["item_id"])]
    for r in jb.read_jsonl(fu / "greedy_symmetric.jsonl"):
        greedy[("SYMMETRIC", r["problem_id"], r["variant_index"])] = r["label"]
    for r in jb.read_jsonl(fu / "scores.jsonl"):
        margins[(r["rubric"], r["problem_id"], r["variant_index"])] = r["margin"]
    edited = {sub: {} for sub in SUBSETS}
    for r in primary:
        edited[r["subset"]][(r["problem_id"], r["variant_index"])] = r["label"]
    rep = {r["item_id"]: r for r in repeat}
    prim_by_id = {r["item_id"]: r for r in primary}
    repeat_mismatch = [i for i, r in rep.items() if r["response_token_ids"] != prim_by_id[i]["response_token_ids"]]

    summary = {"run_id": RUN_ID, "candidate": mrec["spec"]["candidate"], "parameter": PARAM,
               "edited_param_sha256": mrec["edited_param_sha256"], "plan_sha256": plan_sha,
               "exposure_note": "FIT/SELECT/AUDIT are historical-exposure access boundaries, not fresh held-out data. No AUDIT group was evaluated.",
               "integrity": {"repeat_n": len(rep), "repeat_token_id_mismatches": repeat_mismatch, "repeat_all_exact": not repeat_mismatch,
                             "mechanism_down_input_L35_exact": mech["down_input_L35_all_exact"], "reload_hash_equal": reload_rec["equal"],
                             "hooks_removed_before_greedy": meta["hooks_removed_before_greedy"], "hashes_unchanged": meta["hashes_unchanged"],
                             "counts": {"primary": len(primary), "repeat": len(repeat)}},
               "materialization": {"stats": mrec["stats"], "changed_tensors": mrec["changed_tensors"], "output_file_sha256": mrec["output_file_sha256"],
                                   "hashes": mrec["hashes"]},
               "mechanism_16_rows": {"rows": mech["rows"], "note": mech["note"]},
               "resources": {"phases": meta["phases"]}, "subsets": {}}
    if c1 is not None:
        summary["candidate1_comparison"] = {"candidate1_run_id": C1, "dir": str(a.candidate1_dir),
                                            "files_sha256": {n: jb.sha256_file(Path(a.candidate1_dir) / n) for n in
                                                             ("materialization.json", "run_meta.json", "greedy_primary.jsonl", "greedy_repeat.jsonl")}}
    per_item = []
    controls =[(rb, rl) for rb in jf.RUBRICS for rl in jf.RULES]
    for sub in SUBSETS:
        keys = [(i["problem_id"], i["variant_index"]) for i in subsets[sub]]
        audit = {k: audit_of[k] for k in keys}
        lab = {c: control_labels(c[1], c[0], keys, greedy, margins, thr) for c in controls}
        plain = lab[("PLAIN", "greedy")]
        block = {"label": ("FIT activation subset (64 of 150 FIT groups, variants 1,2,3,8): TRAINING evaluation, not held-out"
                           if sub == "FIT_ACTIVATION" else "SELECT: all 50 groups x 8 variants"),
                 "edited_metrics": subset_metrics(keys, edited[sub], audit), "original_plain_metrics": subset_metrics(keys, plain, audit),
                 "edited_vs_original_plain": pair_items(plain, edited[sub], audit, keys), "controls": {}}
        for c, cl in lab.items():
            block["controls"][f"{c[0]}/{c[1]}"] = {"metrics": subset_metrics(keys, cl, audit),
                                                   "edited_vs_control": {k: v for k, v in pair_items(cl, edited[sub], audit, keys).items()
                                                                          if k in ("gains", "losses", "net", "by_class")}}
        if sub == "SELECT":
            block["gate"] = select_gate(keys, plain, edited[sub], audit)
        if c1 is not None:     # candidate1's measured outcomes (read-only); every gain/loss vs original AND vs candidate1 is retained
            block["candidate1"] = {"metrics": subset_metrics(keys, c1[sub], audit), "vs_original_plain": pair_items(plain, c1[sub], audit, keys)}
            if sub == "SELECT":
                block["candidate1"]["gate"] = select_gate(keys, plain, c1[sub], audit)
            block["edited_vs_candidate1"] = pair_items(c1[sub], edited[sub], audit, keys)
        summary["subsets"][sub] = block
        for k in keys:
            rec = {"subset": sub, "problem_id": k[0], "variant_index": k[1], "audit_correct": audit[k], "edited": edited[sub][k],
                   "controls": {f"{c[0]}/{c[1]}": cl[k] for c, cl in lab.items()}}
            if c1 is not None:
                rec["candidate1"] = c1[sub][k]
            per_item.append(rec)
    integrity_ok = bool(summary["integrity"]["repeat_all_exact"] and summary["integrity"]["hashes_unchanged"]
                        and summary["integrity"]["hooks_removed_before_greedy"])
    gate = summary["subsets"]["SELECT"]["gate"]
    summary["verdict"] = {"numeric_gate_passed": gate["numeric_gate_passed"], "integrity_ok": integrity_ok,
                          "gate_and_integrity_passed": bool(gate["numeric_gate_passed"] and integrity_ok),
                          "meaning": "A pass permits Astra to freeze the candidate for the separate one-time prospective AUDIT; it is not a general "
                                     "capability claim. AUDIT is never opened automatically. The candidate is retained either way.",
                          "uncertainty": "Analytical CPU margins differ from native BF16 logits (up to 0.1988 on the FIT panel); only the measured "
                                         "greedy results and the 16-row mechanism measurements are evidence."}
    jb.write_new_json(out / "summary.json", summary)
    with open(out / "per_item.jsonl", "x", encoding="utf-8") as f:
        for rec in per_item:
            f.write(json.dumps(rec) + "\n")
    print(json.dumps({"summary": str(out / "summary.json"), "verdict": summary["verdict"]["gate_and_integrity_passed"],
                      "gate": {k: v["pass"] for k, v in gate["criteria"].items()}, "repeat_all_exact": not repeat_mismatch}, indent=1), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("materialize")
    for arg in ("source-dir", "edited-dir", "base-manifest", "factors", "edit-manifest", "output-dir"):
        m.add_argument("--" + arg, required=True)
    e = sub.add_parser("evaluate")
    for arg in ("edited-dir", "source-dir", "base-manifest", "bank", "followup-dir", "output-dir"):
        e.add_argument("--" + arg, required=True)
    e.add_argument("--reload-only", action="store_true", help="stop after the fresh-load hash check (writes reload_check_standalone.json)")
    e.add_argument("--allow-version-mismatch", action="store_true")
    s = sub.add_parser("summarize")
    for arg in ("bank", "baseline-dir", "followup-dir", "output-dir"):
        s.add_argument("--" + arg, required=True)
    s.add_argument("--candidate1-dir", help="candidate1's run directory (read-only); required for candidate2")
    for p in (m, e, s):     # closed choice of the two approved candidates; default keeps the original candidate1 behaviour
        p.add_argument("--candidate", choices=sorted(CANDIDATES), default=C1)
    a = ap.parse_args(argv)
    set_candidate(a.candidate)
    if a.cmd == "materialize":
        return do_materialize(a)
    if a.cmd == "evaluate":
        return do_evaluate(a, reload_only=a.reload_only)
    return do_summarize(a)


if __name__ == "__main__":
    sys.exit(main())
