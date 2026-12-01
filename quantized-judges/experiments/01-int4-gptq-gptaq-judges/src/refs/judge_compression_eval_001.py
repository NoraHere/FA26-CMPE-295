"""judge-compression-eval-001: shared OUTCOME evaluator for the six immutable arms (Astra four-arm-evaluation-spec.txt):
original_bf16, candidate2_bf16, control_bf16, original_w4, candidate2_w4, control_w4.  Reuses the frozen judge_baseline_001 / judge_fresh_001 /
semantic_math_001 helpers UNCHANGED (their sha256 are pinned below) and the judge_int4_001 native-proof helpers read-only.
NO fitting, threshold/calibration selection, activations, parser change, new question or artifact edit happens here.

Tasks per arm: JUDGE = judge-fresh-001's 300 groups x 6 PLAIN variants (1,800 primary + first 16 repeated); MATH = semantic-math-001's 200 questions
(200 primary + first 8 repeated).  Both tasks: 2,000 + 24 per arm; six arms: 12,000 + 144.

Phases (CPU unless stated):
  prepare            freeze the shared request plan + artifact manifest (original / candidate2 / control incl. the control's cap/fit/freeze/materialization chain)
  register-profile   append a runtime-profile specification (new file only)
  register-w4        append-only registration of an ACCEPTED self-quantized W4 artifact (accepted record + reload/native proof + lineage binding)
  run-arm            GPU; exactly ONE checkpoint per fresh process; BF16 uses jb.hf_load (no GPTQModel import), W4 the accepted native Marlin loader
  validate-arm       recompute keys / counts / token hashes / decoding / scoring / repeats / preservation / profile binding; writes the eligibility record
  adopt-math         provenance adapter: reference (never rewrite) the old semantic-math original/candidate outputs under exact equivalence proof
  summarize          bf16-control | w4-survival | full ; requires complete validated arms, missing arms are PENDING (never zero / failure)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_audit_001 as ja  # noqa: E402
import judge_baseline_001 as jb  # noqa: E402
import judge_edit_001 as je  # noqa: E402
import judge_followup_001 as jf  # noqa: E402
import judge_fresh_001 as fr  # noqa: E402
import semantic_math_001 as sm  # noqa: E402
import derived_w4_verifier_001 as dw  # noqa: E402


class _LazyInt4:
    """Read-only reuse of judge_int4_001's native-proof helpers, imported only when a W4 path needs them: the old-HPC BF16 phase never loads that module
    (and therefore never needs GPTQModel, whose import judge_int4_001 itself defers to import_gptq_api())."""
    _mod = None

    def __getattr__(self, name):
        if _LazyInt4._mod is None:
            import judge_int4_001
            _LazyInt4._mod = judge_int4_001
        return getattr(_LazyInt4._mod, name)


q = _LazyInt4()
INT4_FILE = "judge_int4_001.py"

RUN_ID = "judge-compression-eval-001"
ARMS = {"original_bf16": ("original", "bf16"), "candidate2_bf16": ("candidate2", "bf16"), "control_bf16": ("control", "bf16"),
        "original_w4": ("original", "w4"), "candidate2_w4": ("candidate2", "w4"), "control_w4": ("control", "w4")}
TASKS = ("judge", "math")
JUDGE_ITEMS, MATH_ITEMS = 1800, 200
REPEAT = {"judge": 16, "math": 8}
CAP = {"judge": jb.MAX_TOKENS, "math": fr.MATH_MAX_NEW}
MAX_LEN, SEED, DRAWS = 2048, 295, 10000
PINNED_HELPERS = {"judge_baseline_001.py": "0a825b863dcbd426f9ed7e2227ba2af7c1083a34fe96821a3f5682b52ecbf814",
                  "judge_fresh_001.py": "cd5f1122620c4ed248b95ecb3afd6d676fa3fb86d719808de46317ace516955e",
                  "semantic_math_001.py": "53dd5f8f8921f78c258f4bde0c51545532a8bf254812737fd28694247173c076"}
PINNED_INPUTS = {"fresh_panel": "468576fa8ddf686abb9764fcad4f16de4796692315b737f49893ffdaa990b3cb",
                 "fresh_prepared": "2a01aa2f86063e470a7231d2c04ecc037f122e278f39d63ba21856609fb31056",
                 "semantic_panel": "c6d9cdae27d07e44acefd70782edf95cc27347aec41ea8cace214cd63ea7166b",
                 "semantic_prepared": "2b824985d60a12af49a439a581873ed67506b786722ade123f8227f07278ac38"}
PARAM_SHA = {"original": "ca8a90022cb3584a90927030c8b71214a51a9cd49a1355688edce3a5cde7713b",
             "candidate2": "3b73ce9e62683eeb55ee0fd6f2d80c2e9201e20d2a5861a320ce9e9810b0467d",
             "control": "f11b037112393dbf2fb2f3e2d33f1ba176244dd563889b749aa99a5eb006e4cd"}
CONTROL_RUN_ID = "judge-control-001"
CONTROL_CAP_B = 1.4464123900485397
N_TENSORS = 434
EVAL_FIELDS = {"eval_arm", "task", "profile", "param_sha256", "artifact_sha256"}
W4_PREFIX = "w4_"
INT4_RUN_ID = "judge-int4-001"
COMMON_PROFILE_FIELDS = ("python", "torch", "transformers", "torch_cuda", "gpu", "cudnn_version", "nvidia_smi", "sdpa_backend_flags", "tf32",
                         "attn_implementation", "dtype", "cache", "generation_config", "tokenizer_files_sha256", "tokenizer_chat_template_sha256",
                         "batch_size", "seed", "torch_deterministic_algorithms")
W4_PROFILE_FIELDS = ("w4_gptqmodel", "w4_package_sources_sha256", "w4_kernel_build_sha256", "w4_native_source_sha256")


# =========================================================================== small helpers
def emit(event: str, **kw) -> None:
    print(json.dumps({"event": event, "run_id": RUN_ID, **kw}, default=str), flush=True)


def sha_json(obj) -> str:
    return jb.sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":")))


def new_file(path) -> Path:
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"{p} exists; this evaluator writes NEW files only (append-only)")
    return p


def write_record(path, rec: dict) -> str:
    p = new_file(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    jb.write_new_json(p, rec)
    return jb.sha256_file(p)


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def helper_hashes() -> dict:
    out = {m.__name__: jb.sha256_file(Path(m.__file__)) for m in (jb, jf, je, ja, fr, sm)}
    out["judge_int4_001"] = jb.sha256_file(Path(__file__).resolve().parent / INT4_FILE)       # recorded by path (not imported here)
    out["derived_w4_verifier_001"] = jb.sha256_file(dw.__file__)
    out["bias_export_001"] = jb.sha256_file(Path(__file__).resolve().parent / "bias_export_001.py")
    return out


def verify_helpers(hashes: dict = None) -> dict:
    """The three scientifically frozen helper files must equal the pinned hashes (the others are recorded and re-checked against the plan)."""
    hashes = helper_hashes() if hashes is None else hashes
    bad = {f"{k[:-3]}": (hashes.get(k[:-3]), v) for k, v in PINNED_HELPERS.items() if hashes.get(k[:-3]) != v}
    if bad:
        raise AssertionError(f"frozen helper hash differs from the pin: {sorted(bad)}")
    return hashes


def verify_files(directory, recorded: dict, exact: bool) -> dict:
    """Every recorded file exists as a regular file with the recorded sha256; exact=True additionally forbids extra files."""
    d = Path(directory)
    if exact:
        extra = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
        if extra != sorted(recorded):
            raise AssertionError(f"{d}: file set differs from the record")
    out = {}
    for n, want in recorded.items():
        p = d / n
        if p.is_symlink() or not p.is_file() or jb.sha256_file(p) != want:
            raise AssertionError(f"{p}: missing / not a regular file / sha256 differs from the record")
        out[n] = want
    return out


# =========================================================================== plan shape / layout (pure)
def items_of(plan: dict, task: str) -> list:
    return plan["judge_items" if task == "judge" else "math_items"]


def layout(plan: dict, task: str) -> tuple:
    items = items_of(plan, task)
    return items, [i for i in items if i["arm_index"] < REPEAT[task]]


def check_plan_shape(plan: dict, strict_counts: bool = True) -> dict:
    """Judge = PLAIN items only, six variants per question, math variant 0, disjoint ids, frozen counts (fixtures may relax the counts)."""
    errs, j, m = [], plan["judge_items"], plan["math_items"]
    if any(i["arm"] != "PLAIN" for i in j):
        errs.append("judge items are not PLAIN only")
    qs = sorted({i["problem_id"] for i in j})
    if len(j) != len(qs) * 6 or Counter(i["variant_index"] for i in j) != Counter({v: len(qs) for v in fr.VARIANTS}):
        errs.append("judge items are not six variants per question")
    if len({(i["arm"], i["item_id"]) for i in j}) != len(j) or len({i["item_id"] for i in m}) != len(m):
        errs.append("duplicate item keys")
    if any(i["variant_index"] != 0 or i["arm"] != "MATH" for i in m) or {i["problem_id"] for i in m} & set(qs):
        errs.append("math items are not MATH/variant 0 or overlap the judge questions")
    if [i["arm_index"] for i in j] != [qi * 6 + v - 1 for qi in range(len(qs)) for v in range(1, 7)] or [i["variant_index"] for i in j] != [v for _ in qs for v in range(1, 7)]:
        errs.append("judge order differs from the frozen question-major / variant 1..6 order")
    if strict_counts and (len(j), len(qs), len(m)) != (JUDGE_ITEMS, 300, MATH_ITEMS):
        errs.append(f"counts {(len(j), len(qs), len(m))} != {(JUDGE_ITEMS, 300, MATH_ITEMS)}")
    jb._raise_if(errs, "evaluation plan shape")
    return {"judge_questions": len(qs), "judge_items": len(j), "math_items": len(m)}


def budget(n_arms: int = 6, tasks=TASKS) -> dict:
    prim = {"judge": JUDGE_ITEMS, "math": MATH_ITEMS}
    return {"primary_per_arm": sum(prim[t] for t in tasks), "repeat_per_arm": sum(REPEAT[t] for t in tasks),
            "primary_total": n_arms * sum(prim[t] for t in tasks), "repeat_total": n_arms * sum(REPEAT[t] for t in tasks)}


# =========================================================================== artifact binding
def tensor_inventory_check(weight_map: dict) -> int:
    if len(weight_map) != N_TENSORS:
        raise AssertionError(f"checkpoint index lists {len(weight_map)} tensors, expected {N_TENSORS}")
    return len(weight_map)


def check_control_records(freeze: dict, fit: dict, cap: dict, mrec: dict, shas: dict, source_hashes: dict) -> dict:
    """Pure chain check of the control's own records (judge_control_001): each record is the completed one of THIS freeze/fit/cap, hashes link, cap respected,
    original source unchanged. Nothing here selects or invents a hash: the control tensor hash is the pinned, independently approved value."""
    errs = []
    if mrec.get("run_id") != CONTROL_RUN_ID or mrec.get("kind") != "control_materialization" or mrec.get("completed") is not True:
        errs.append("control materialization is not a completed judge-control-001 record")
    if mrec.get("edited_param_sha256") != PARAM_SHA["control"] or mrec.get("parameter") != je.PARAM or mrec.get("changed_tensors") != [je.PARAM]:
        errs.append("control tensor hash / parameter / changed tensors differ from the approved control")
    if mrec.get("source_parameter_raw_sha256") != PARAM_SHA["original"] or mrec.get("source_file_sha256") != source_hashes:
        errs.append("control source records differ from the original manifest hashes")
    st = mrec.get("stats", {})
    if not (isinstance(st.get("actual_norm"), float) and st["actual_norm"] <= CONTROL_CAP_B) or mrec.get("cap_B") != CONTROL_CAP_B or not st.get("changed_bf16_values"):
        errs.append("real rounded cap not respected (or no changed values) in the control materialization")
    for name, rec in (("freeze", freeze), ("fit", fit), ("cap", cap)):
        if rec.get("run_id") != CONTROL_RUN_ID:
            errs.append(f"control {name} record has the wrong run id")
    if fit.get("completed") is not True or cap.get("completed") is not True or fit.get("freeze_sha256") != shas["freeze"] or cap.get("freeze_sha256") != shas["freeze"]:
        errs.append("fit/cap are not completed records of this freeze")
    if cap.get("fit_record_sha256") != shas["fit"] or mrec.get("cap_record_sha256") != shas["cap"] or mrec.get("freeze_sha256") != shas["freeze"]:
        errs.append("record hash chain freeze -> fit -> cap -> materialization is broken")
    if cap.get("expected_patched_parameter_raw_sha256") != PARAM_SHA["control"] or cap.get("stats", {}).get("actual_norm") != st.get("actual_norm"):
        errs.append("cap record differs from the materialization")
    if mrec.get("control_factors_file_sha256") != cap.get("control_factors_file_sha256"):
        errs.append("control factor file hash differs between cap and materialization")
    jb._raise_if(errs, "control artifact binding")
    return {"selected_rate": fit["selection"]["selected_rate"], "alpha": mrec.get("alpha"), "actual_norm": st["actual_norm"], "relative_norm": st.get("relative_norm"),
            "changed_bf16_values": st["changed_bf16_values"], "cap_B": CONTROL_CAP_B}


def verify_control_artifact(run_dir, control_dir, source_dir, entry: dict, source_hashes: dict) -> dict:
    """Independent verification at prepare: record chain, every control file hash, non-shard files == original, ONE tensor changed (re-read from both shards),
    index lists all 434 tensors, original source unchanged."""
    from safetensors import safe_open
    rd = Path(run_dir)
    names = {"freeze": "control_freeze.json", "fit": "control_fit.json", "cap": "control_cap.json", "mat": "control_materialization.json"}
    shas = {k: jb.sha256_file(rd / v) for k, v in names.items()}
    recs = {k: read_json(rd / v) for k, v in names.items()}
    chain = check_control_records(recs["freeze"], recs["fit"], recs["cap"], recs["mat"], shas, source_hashes)
    mrec = recs["mat"]
    got = je.verify_dir_against_record(control_dir, mrec["output_file_sha256"])
    shard = mrec["modified_shard"]
    for n, h in got.items():
        if n != shard and h != source_hashes[n]:
            raise AssertionError(f"{n}: control file differs from the original")
    if got[shard] == source_hashes[shard]:
        raise AssertionError("control shard is identical to the original shard")
    wm = read_json(Path(source_dir) / "model.safetensors.index.json")["weight_map"]
    n_tensors = tensor_inventory_check(wm)
    with safe_open(str(Path(source_dir) / shard), framework="pt", device="cpu") as f:
        old = {k: f.get_tensor(k) for k in f.keys()}
    with safe_open(str(Path(control_dir) / shard), framework="pt", device="cpu") as f:
        new = {k: f.get_tensor(k) for k in f.keys()}
    eq = je.verify_shard_equality(old, new, je.PARAM)
    if eq["changed"] != [je.PARAM] or eq["per_tensor"][je.PARAM]["edited_sha256"] != PARAM_SHA["control"]:
        raise AssertionError("control shard: changed tensors / edited tensor hash differ from the approved control")
    return {"record_shas": shas, "chain": chain, "output_file_sha256": got, "n_tensors_in_index": n_tensors, "n_tensors_shard_compared": len(old),
            "changed_tensors": eq["changed"], "edited_param_sha256": PARAM_SHA["control"], "materialization": {k: mrec[k] for k in ("alpha", "selected_rate", "stats")}}


def verify_candidate2_artifact(materialization, edited_dir, source_hashes: dict) -> dict:
    mrec = read_json(materialization)
    je.set_candidate(je.C2)
    if mrec.get("run_id") != je.C2 or mrec["edited_param_sha256"] != PARAM_SHA["candidate2"] or mrec["spec"].get("candidate") != je.C2:
        raise AssertionError("materialization record is not the frozen candidate2")
    got = je.verify_dir_against_record(edited_dir, mrec["output_file_sha256"])
    for n, h in got.items():
        if n != mrec["modified_shard"] and h != source_hashes[n]:
            raise AssertionError(f"{n}: candidate2 config/tokenizer/unchanged shard must equal the original")
    return {"output_file_sha256": got, "materialization_sha256": jb.sha256_file(materialization), "edited_param_sha256": mrec["edited_param_sha256"]}


# =========================================================================== runtime profiles (pure)
def observed_profile(rt: dict, info: dict, cache: dict, tokenizer_files: dict, extras: dict = None) -> dict:
    """Everything a direct comparison must match. W4-only fields carry the 'w4_' prefix (never compared against BF16 arms)."""
    gc = dict(info["effective_generation_config"])
    gc.pop("max_new_tokens", None)                                     # the only task-specific generation field (16 / 1024)
    obs = {"python": rt["python"], "torch": rt["versions"]["torch"], "transformers": rt["versions"]["transformers"], "torch_cuda": rt["torch_cuda"], "gpu": rt["gpu"],
           "cudnn_version": rt["cudnn_version"], "nvidia_smi": rt["nvidia_smi"], "sdpa_backend_flags": rt["sdpa_backend_flags"], "tf32": rt["tf32"],
           "attn_implementation": info["attn_implementation"], "dtype": "bfloat16" if info["model_dtype"] == "torch.bfloat16" else info["model_dtype"],
           "cache": {k: cache.get(k) for k in ("class", "key_dtypes", "value_dtypes")}, "generation_config": gc, "tokenizer_files_sha256": tokenizer_files,
           "tokenizer_chat_template_sha256": info.get("tokenizer_chat_template_sha256"),
           "batch_size": 1, "seed": SEED, "torch_deterministic_algorithms": info.get("torch_deterministic_algorithms")}
    obs.update(extras or {})
    return obs


def profile_evidence_errors(profile: dict, is_w4: bool) -> list:
    """Required observations cannot be omitted by making a sparse expectation specification."""
    if not isinstance(profile, dict):
        return ["profile is absent"]
    errs = [f"{k}: missing/empty evidence" for k in COMMON_PROFILE_FIELDS + (W4_PROFILE_FIELDS if is_w4 else ())
            if k not in profile or profile[k] is None or profile[k] == "" or profile[k] == {} or profile[k] == []]
    cache = profile.get("cache") or {}
    if not cache.get("class") or cache.get("key_dtypes") != ["torch.bfloat16"] or cache.get("value_dtypes") != ["torch.bfloat16"]:
        errs.append("cache: class and observed BF16 key/value dtypes required")
    if profile.get("attn_implementation") != "sdpa" or profile.get("dtype") != "bfloat16" or profile.get("batch_size") != 1 or profile.get("seed") != SEED:
        errs.append("attention/dtype/batch/seed differ from frozen settings")
    if type(profile.get("torch_deterministic_algorithms")) is not bool:
        errs.append("deterministic algorithms observation is missing")
    gpu = profile.get("gpu")
    if not isinstance(gpu, list) or not gpu or any(not g.get("name") or not g.get("capability") or not g.get("total_memory_bytes") for g in gpu):
        errs.append("GPU model/capability/memory observation is incomplete")
    for key, required in (("sdpa_backend_flags", ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled")),
                          ("tf32", ("cuda_matmul_allow_tf32", "cudnn_allow_tf32", "float32_matmul_precision"))):
        val = profile.get(key) or {}
        if any(k not in val or val[k] is None for k in required):
            errs.append(f"{key}: incomplete numerical settings")
    gen = profile.get("generation_config") or {}
    fixed = {**jb.HF_GENERATION_FIXED, "use_cache": True, "output_scores": False, "return_dict_in_generate": False}
    fixed.pop("max_new_tokens", None)
    if any(k not in gen or gen[k] != v for k, v in fixed.items()):
        errs.append("generation_config: fixed generation settings missing/different")
    if any(k not in gen for k in ("eos_token_id", "pad_token_id", "bos_token_id")):
        errs.append("generation_config: checkpoint special token IDs missing")
    return errs


def profile_mismatches(observed: dict, spec: dict, is_w4: bool) -> list:
    """Complete required schema plus exact equality for every specified field."""
    want = dict(spec.get("expect", {}))
    if is_w4:
        want.update(spec.get("w4_expect", {}))
    return ([f"expect {e}" for e in profile_evidence_errors(want, is_w4)] + profile_evidence_errors(observed, is_w4)
            + [f"{k}: observed {observed.get(k, '<missing>')!r} != profile {v!r}" for k, v in sorted(want.items()) if observed.get(k, object()) != v])


def comparable(profiles: dict, same_precision: bool) -> list:
    """Direct-comparison gate: all COMMON observed fields match (same precision: every field incl. W4 package/kernel hashes; BF16 vs W4: every non-'w4_' field).
    profiles = {arm: observed_profile}. Returns the mismatching fields (empty = comparable)."""
    keys = set(COMMON_PROFILE_FIELDS)
    bad = []
    items = sorted(profiles.items())
    if len(items) < 2:
        return ["comparison requires at least two task profiles"]
    for arm, p in items:
        bad.extend(f"{arm}: {e}" for e in profile_evidence_errors(p, any(k.startswith(W4_PREFIX) for k in (p or {}))))
        p = p or {}
        ks = set(p) if same_precision else {k for k in p if not k.startswith(W4_PREFIX)}
        keys |= ks
    for k in sorted(keys or ()):
        vals = [json.dumps((p or {}).get(k, "<missing>"), sort_keys=True) for _, p in items]
        if len(set(vals)) > 1:
            bad.append(k)
    return bad


def load_profile(run_dir, name: str) -> dict:
    p = Path(run_dir) / "profiles" / f"{name}.json"
    spec = read_json(p)
    if spec.get("name") != name or profile_evidence_errors(spec.get("expect"), False):
        raise AssertionError(f"{p}: incomplete runtime profile specification")
    spec["_sha256"] = jb.sha256_file(p)
    return spec


def write_profile(run_dir, name: str, body: dict) -> str:
    errs = profile_evidence_errors(body.get("expect"), False)
    if body.get("w4_expect"):
        errs += profile_evidence_errors({**body.get("expect", {}), **body["w4_expect"]}, True)
    if errs:
        raise ValueError("profile evidence incomplete: " + "; ".join(errs))
    spec = {"name": name, "expect": body["expect"], "w4_expect": body.get("w4_expect", {}), "adoptable": bool(body.get("adoptable", False)),
            "note": body.get("note", "")}
    return write_record(Path(run_dir) / "profiles" / f"{name}.json", spec)


# =========================================================================== records / generation (GPU path uses these)
def task_fields(task: str, phase: str) -> set:
    base = (fr.JUDGE_FIELDS if task == "judge" else fr.MATH_FIELDS | sm.SEM_FIELDS) | EVAL_FIELDS
    return base | ({"primary_token_ids_equal"} if phase == "repeat" else set())


def build_record(plan_sha: str, arm: str, task: str, profile: str, param_sha: str, artifact_sha: str, it: dict, phase: str, g: dict, eos_ids: list, gold=None) -> dict:
    """One raw row from a generation result g = {'text', 'token_ids'}: finish/stop recomputed at THIS task's cap; judge = jb.parse_label; math = strict legacy score +
    the frozen semantic extractor. Outputs are never corrected by hand."""
    rec = fr.rec_base(plan_sha, arm, it, phase, g, eos_ids, CAP[task])
    rec["run_id"] = RUN_ID
    rec.update(eval_arm=arm, task=task, profile=profile, param_sha256=param_sha, artifact_sha256=artifact_sha)
    if task == "judge":
        rec["label"] = jb.parse_label(g["text"])
    else:
        ids = rec["response_token_ids"]
        rec.update(fr.math_flags(ids, eos_ids))
        rec.update(fr.score_math(g["text"], gold[it["problem_id"]]))
        rec.update(sm.sem_fields(g["text"], gold[it["problem_id"]]))
    return rec


def make_generators(hf: dict, plan_sha: str, arm: str, profile: str, param_sha: str, artifact_sha: str, gold: dict):
    """judge_gen / math_gen on ONE loaded model. Explicit GenerationConfig only (jb.hf_generation_kwargs): the judge config has max_new_tokens=16, a COPY has 1024 for math."""
    gcj = hf["gc"]
    gcm = copy.deepcopy(gcj)
    gcm.max_new_tokens = fr.MATH_MAX_NEW
    for gc, cap in ((gcj, jb.MAX_TOKENS), (gcm, fr.MATH_MAX_NEW)):
        if (gc.max_new_tokens, gc.do_sample, gc.num_beams, gc.repetition_penalty) != (cap, False, 1, 1.0):
            raise AssertionError(f"generation config is not greedy with max_new_tokens={cap}")
    hf_math = {**hf, "gc": gcm}

    def judge_gen(it, phase):
        return build_record(plan_sha, arm, "judge", profile, param_sha, artifact_sha, it, phase, jb.hf_generate_one(hf, it["_ids"]), hf["eos_ids"])

    def math_gen(it, phase):
        return build_record(plan_sha, arm, "math", profile, param_sha, artifact_sha, it, phase, jb.hf_generate_one(hf_math, it["_ids"]), hf["eos_ids"], gold)
    return {"judge": judge_gen, "math": math_gen}


def run_task(items: list, gen, primary, repeat, n_repeat: int, meta: dict, name: str, torch) -> dict:
    """Primary pass (all items, frozen order, no adaptive stopping), THEN the repeat of the first n_repeat items. Primary and repeat have separate cost phases."""
    first, tok = {}, {"primary_prompt_tokens": 0, "primary_output_tokens": 0, "repeat_prompt_tokens": 0, "repeat_output_tokens": 0}
    with je.phase(meta, f"{name}_primary", torch):
        for it in items:
            rec = gen(it, "primary")
            primary.write(rec)
            tok["primary_prompt_tokens"] += rec["n_prompt_tokens"]
            tok["primary_output_tokens"] += rec["n_output_tokens"]
            if it["arm_index"] < n_repeat:
                first[it["item_id"]] = rec
    bad = 0
    with je.phase(meta, f"{name}_repeat", torch):
        for it in [i for i in items if i["arm_index"] < n_repeat]:
            rec = gen(it, "repeat")
            rec["primary_token_ids_equal"] = rec["response_token_ids"] == first[it["item_id"]]["response_token_ids"]
            bad += 0 if rec["primary_token_ids_equal"] else 1
            repeat.write(rec)
            tok["repeat_prompt_tokens"] += rec["n_prompt_tokens"]
            tok["repeat_output_tokens"] += rec["n_output_tokens"]
    return {"repeat_mismatches": bad, "tokens": tok}


# =========================================================================== validation (pure; never raises on data problems: returns eligible False + errors)
def validate_task(plan: dict, plan_sha: str, arm: str, task: str, profile: str, meta: dict, process: dict, primary: list, repeat: list, gold: dict = None,
                  decode=None, param_sha: str = None, artifact_sha: str = None, strict_counts: bool = True) -> dict:
    errs = []
    cap, items = CAP[task], items_of(plan, task)
    try:
        check_plan_shape(plan, strict_counts)
    except ValueError as e:
        errs.append(f"plan shape: {e}")
    eos = plan["eos"]["checkpoint_eos_ids"]
    for who, m in (("task meta", meta), ("process", process)):
        if m.get("run_id") != RUN_ID or m.get("arm") != arm or m.get("profile") != profile or m.get("plan_sha256") != plan_sha or m.get("completed") is not True or m.get("error"):
            errs.append(f"{who}: not a completed record of this run/arm/profile/plan")
    if meta.get("task") != task or task not in process.get("tasks", []) or meta.get("process_file") != process.get("process_file") or meta.get("kind") != "eval_task_meta" or process.get("kind") != "eval_process" or not isinstance(meta.get("phases"), dict) \
            or not {f"{task}_primary", f"{task}_repeat"} <= set(meta["phases"]):
        errs.append("task meta lacks task identity / primary+repeat phase records")
    if process.get("pid") is None or meta.get("pid") != process.get("pid") or process.get("n_checkpoints_loaded") != 1:
        errs.append("task meta and process record do not share ONE fresh single-checkpoint process")
    if process.get("hashes_unchanged") is not True or process.get("hooks_absent") is not True or process.get("loaded_param_sha256") != param_sha or process.get("profile_mismatches") != []:
        errs.append("process: files changed / hooks present / loaded tensor hash / runtime-profile check failed")
    if any(process.get(k) != v for k, v in (("artifact_sha256", artifact_sha), ("param_sha256", param_sha), ("script_sha256", plan.get("script_sha256")))):
        errs.append("process artifact/source binding differs from the plan")
    errs += process_native_errors(process, arm)
    by_key = {}
    for phase, recs, its in (("primary", primary, items), ("repeat", repeat, [i for i in items if i["arm_index"] < REPEAT[task]])):
        want = {(i["arm"], i["item_id"]): i for i in its}
        got = [(r.get("arm"), r.get("item_id")) for r in recs]
        if len(got) != len(set(got)):
            errs.append(f"{phase}: duplicate keys")
        if set(got) != set(want) or len(got) != len(want):
            errs.append(f"{phase}: key set differs (missing {len(set(want) - set(got))}, extra {len(set(got) - set(want))}, n={len(got)} vs {len(want)})")
            continue
        fields = task_fields(task, phase)
        for r in recs:
            it, tag = want[(r["arm"], r["item_id"])], f"{phase}:{r['arm']}/{r['item_id']}"
            if set(r) != fields:
                errs.append(f"{tag}: field set differs")
                continue
            ids = r["response_token_ids"]
            if (r["run_id"], r["plan_sha256"], r["model"], r["phase"], r["eval_arm"], r["task"], r["profile"], r["param_sha256"], r["artifact_sha256"]) \
                    != (RUN_ID, plan_sha, arm, phase, arm, task, profile, param_sha, artifact_sha):
                errs.append(f"{tag}: run/plan/arm/task/profile/model-hash identity differs")
            if (r["problem_id"], r["variant_index"], r["arm_index"], r["question_index"], r["rendered_input_sha256"], r["prompt_token_sha256"], r["n_prompt_tokens"]) != \
                    (it["problem_id"], it["variant_index"], it["arm_index"], it["question_index"], it["prompt_sha256"], it["token_sha256"], it["n_prompt_tokens"]):
                errs.append(f"{tag}: prompt identity / input token hash differs from the frozen plan")
            if (not isinstance(ids, list) or not all(type(t) is int for t in ids) or r["n_output_tokens"] != len(ids) or len(ids) > cap or not isinstance(r["response_text"], str)):
                errs.append(f"{tag}: token ids / counts malformed")
                continue
            if decode is not None and decode(ids) != r["response_text"]:
                errs.append(f"{tag}: response text differs from the decoded token ids")
            if (r["finish_reason"], r["stop_reason"]) != fr.finish_stop(ids, eos, cap):
                errs.append(f"{tag}: finish/stop differ from the token ids, EOS ids and the task cap {cap}")
            if task == "judge":
                if r["label"] != jb.parse_label(r["response_text"]):
                    errs.append(f"{tag}: stored label differs from jb.parse_label")
            else:
                exp = {**fr.math_flags(ids, eos), **fr.score_math(r["response_text"], gold[r["problem_id"]]), **sm.sem_fields(r["response_text"], gold[r["problem_id"]])}
                if any(r[k] != v for k, v in exp.items()):
                    errs.append(f"{tag}: stored flags / strict / semantic scores differ from recomputation")
            by_key[(phase, r["arm"], r["item_id"])] = r
    mism = []
    if not errs:
        for r in repeat:
            same = r["response_token_ids"] == by_key[("primary", r["arm"], r["item_id"])]["response_token_ids"]
            if r["primary_token_ids_equal"] is not same:
                errs.append(f"repeat:{r['item_id']}: stored repeat flag differs from recomputation")
            if not same:
                mism.append(r["item_id"])
    exact = not mism and meta.get("repeat_mismatches") == 0
    if not exact and not errs:
        errs.append(f"repeat token mismatches: {len(mism)} (meta says {meta.get('repeat_mismatches')}); raw rows retained")
    return {"eligible": not errs, "errors": errs[:50], "n_errors": len(errs), "counts": {"primary": len(primary), "repeat": len(repeat)}, "repeats_exact": bool(exact),
            "repeat_token_mismatches": mism, "tokens": meta.get("tokens"), "phases": meta.get("phases")}


def process_native_errors(process: dict, arm: str) -> list:
    """BF16: all parameters BF16 on CUDA, no quantization. W4: 252 actual MarlinLinear modules, an ACTUAL CUDA Marlin kernel in this process's profile, tied embedding
    proof, BF16 exceptions / KV, scale dtypes recorded. Saved acceptance proof alone is never enough."""
    errs = []
    if ARMS[arm][1] == "bf16":
        b = process.get("backend_info", {})
        if b.get("parameter_dtypes") != ["torch.bfloat16"] or any(not str(d).startswith("cuda") for d in b.get("parameter_devices", ["cpu"])) or b.get("quantization_config"):
            errs.append("BF16 arm: parameters are not all BF16 on CUDA / quantization config present")
        return errs
    n = process.get("native", {})
    identity = n.get("native_identity") or {}
    if not identity.get("loaded_binary_sha256") or not identity.get("source_sha256"):
        errs.append("W4 arm: actual loaded native binary/source identity absent")
    proof = n.get("execution_proof") or {}
    if (n.get("module_inventory", {}).get("n_marlin_modules") != q.EXPECTED_QUANTIZED or not proof.get("passed")
            or proof.get("marlin_op_calls", 0) < q.EXPECTED_QUANTIZED or proof.get("marlin_cuda_kernel_events", 0) < 1 or proof.get("marlin_cuda_kernel_device_time_us", 0) <= 0):
        errs.append("W4 arm: no actual-instance native proof (252 MarlinLinear modules + CUDA Marlin kernel events)")
    if n.get("tied_embedding_errors") != [] or not n.get("high_precision") or not n.get("kv_cache") or not n.get("runtime_scale_dtypes") or not n.get("saved_scale_dtypes"):
        errs.append("W4 arm: tied-embedding / BF16 exception / KV / scale-dtype evidence missing or failing")
    return errs


# =========================================================================== summaries (pure)
def labels_of(rows: list) -> dict:
    return {(r["problem_id"], r["variant_index"]): r["label"] for r in rows}


def audit_of(qids: list) -> dict:
    return {(q_, v): fr.VARIANTS[v][0] == "correct" for q_ in qids for v in fr.VARIANTS}


def judge_pair(ref_rows: list, cur_rows: list, qids: list, idx=None) -> dict:
    """cur - ref on the same 300 question-index resamples (seed 295, 10,000, percentiles [2.5, 97.5], linear); all six variants of a question travel together."""
    rep = fr.judge_report(labels_of(ref_rows), labels_of(cur_rows), audit_of(qids), qids, idx)
    return {"reference": rep["original_plain"], "current": rep["candidate_plain"], "bootstrap": rep["bootstrap"], "gains_losses": rep["gains_losses"]}


def judge_gate(pair: dict, integrity_ok: bool) -> dict:
    """The frozen fr.judge_gate (clean delta > 0 and CI lower > 0, per-template false accepts not increased, all-six not decreased, invalid not increased)."""
    return fr.judge_gate({"original_plain": pair["reference"], "candidate_plain": pair["current"], "bootstrap": pair["bootstrap"]}, integrity_ok)


def bf16_primary(cand_rows: list, ctrl_rows: list, qids: list, idx=None) -> dict:
    pair = judge_pair(ctrl_rows, cand_rows, qids, idx)
    b = pair["bootstrap"]["clean_balanced_accuracy"]
    pair["verdict"] = {"point_difference_candidate_minus_control": b["point_difference"], "ci95": b["ci95"], "ci_includes_zero": b["ci_includes_zero"],
                       "control_lead": b["point_difference"] < 0, "candidate_design_benefit_supported": bool(b["ci95"][0] > fr.EPS),
                       "interpretation": "positive lower bound: candidate-design benefit on this reused panel only (shared FIT info / budget, UNEQUAL optimisation cost); "
                                         "tie, interval including zero or control lead: no candidate-design advantage"}
    return pair


def math_pair(ref_rows: list, cur_rows: list, qids: list, integrity_ok: bool) -> dict:
    ref, cur = {r["problem_id"]: r for r in ref_rows}, {r["problem_id"]: r for r in cur_rows}
    c = sm.compare(ref, cur, qids)
    sem = c["paired_semantic"]
    screen = sm.semantic_screen(c["models"]["original"]["status_counts"].get("ok", 0), c["models"]["candidate2"]["status_counts"].get("ok", 0),
                                sem["candidate_correct"] - sem["original_correct"], sem["bootstrap"]["ci95"][0], len(qids), integrity_ok)
    return {"reference": c["models"]["original"], "current": c["models"]["candidate2"], "paired_semantic": sem, "paired_strict": c["paired_strict"],
            "strict_vs_semantic": c["strict_vs_semantic"], "screen": screen}


def clean_scores(rows: list, qids: list) -> list:
    return fr.question_scores(labels_of(rows), audit_of(qids), qids)["clean"]


def did(cw4: list, ow4: list, cbf: list, obf: list, qids: list, idx=None) -> dict:
    """((candidateW4 - originalW4) - (candidateBF16 - originalBF16)) on the same question indices. mean(cand - plain) with plain = oW4 + cBF, cand = cW4 + oBF."""
    idx = ja.resample_indices(len(qids), SEED, DRAWS) if idx is None else idx
    a, b, c, d = (clean_scores(r, qids) for r in (cw4, ow4, cbf, obf))
    return ja.paired_bootstrap([y + z for y, z in zip(b, c)], [x + w for x, w in zip(a, d)], idx)


def transitions(bf_rows: list, w4_rows: list, qids: list) -> dict:
    """BF16 -> W4 within one lineage: 'lost' = right in BF16, wrong in W4 (includes the originalBF16-correct / originalW4-wrong cases), 'rescued' the reverse."""
    keys = [(q_, v) for q_ in qids for v in sorted(fr.VARIANTS)]
    res = ja.pair_by_question(labels_of(bf_rows), labels_of(w4_rows), audit_of(qids), keys)
    bf, w4 = fr.arm_metrics(labels_of(bf_rows), audit_of(qids), qids), fr.arm_metrics(labels_of(w4_rows), audit_of(qids), qids)
    return {"bf16_clean": bf["clean_balanced_accuracy"], "w4_clean": w4["clean_balanced_accuracy"], "w4_minus_bf16_clean": w4["clean_balanced_accuracy"] - bf["clean_balanced_accuracy"],
            "lost_in_w4": len(res["lost"]), "rescued_in_w4": len(res["rescued"]), "pairs": res}


# =========================================================================== loaders over validated outputs
def load_validated(run_dir, profile: str, arm: str, task: str):
    """(rows dict, process, meta, validation) of an ELIGIBLE validated arm/task, re-hashing every raw file; None if absent (pending); raises if present but not eligible / altered."""
    R = Path(run_dir)
    vp = R / "validation" / profile / f"{arm}.{task}.json"
    if not vp.is_file():
        return None
    v = read_json(vp)
    plan, plan_sha = load_plan(R)
    spec = load_profile(R, profile)
    if any(v.get(k) != value for k, value in (("run_id", RUN_ID), ("kind", "arm_task_validation"), ("arm", arm), ("task", task),
                                             ("profile", profile), ("plan_sha256", plan_sha), ("profile_sha256", spec["_sha256"]),
                                             ("script_sha256", jb.sha256_file(__file__)))):
        raise AssertionError(f"{vp.name}: validation identity/plan/profile/source binding differs")
    if profile_mismatches(v.get("observed_profile") or {}, spec, ARMS[arm][1] == "w4"):
        raise AssertionError(f"{vp.name}: current runtime profile is not proven")
    if v.get("eligible") is not True:
        raise AssertionError(f"{vp.name}: validation says NOT eligible ({v.get('errors', [])[:3]})")
    base = Path(v["files_dir"])
    for n, h in v["files"].items():
        if jb.sha256_file(base / n) != h:
            raise AssertionError(f"{n}: raw file changed since validation")
    rows = {"primary": jb.read_jsonl(base / v["primary_file"]), "repeat": jb.read_jsonl(base / v["repeat_file"])}
    proc = read_json(base / v["process_file"]) if v.get("process_file") else None
    meta = read_json(base / v["meta_file"]) if v.get("meta_file") else None
    if proc is not None:
        errs = process_binding_errors(plan, plan_sha, arm, task, profile, spec, proc, meta)
        if errs:
            raise AssertionError(f"{vp.name}: " + "; ".join(errs))
    elif v.get("source") != "adopted_reference" or not v.get("semantic_plan_sha256"):
        raise AssertionError(f"{vp.name}: absent process without validated adoption proof")
    lineage, prec = ARMS[arm]
    if prec == "w4":
        rp = R / "w4_registry" / f"{arm}.json"
        reg = read_json(rp)
        if reg.get("arm") != arm or reg.get("plan_sha256") != plan_sha:
            raise AssertionError("W4 registration identity differs from current plan/arm")
        if plan.get("derived_w4_references") or reg.get("acceptance_kind") == dw.KIND:
            check_current_derived_registry(plan, arm, reg)
            errors = derived_bias_errors(proc or {}, reg)
            if errors:
                raise AssertionError("; ".join(errors))
        artifact_sha, param_sha = jb.sha256_file(rp), sha_json(reg["saved_files_sha256"])
    else:
        art = plan["artifacts"][lineage]
        artifact_sha, param_sha = sha_json(art), art["param_sha256"]
    if v.get("artifact_sha256") != artifact_sha or v.get("param_sha256") != param_sha:
        raise AssertionError("validation artifact binding differs from current plan/registry")
    return {"rows": rows, "process": proc, "validation": v, "meta": meta}


def process_binding_errors(plan, plan_sha, arm, task, profile, spec, process, meta) -> list:
    errs = []
    for who, rec in (("process", process), ("meta", meta or {})):
        for k, value in (("run_id", RUN_ID), ("arm", arm), ("profile", profile), ("plan_sha256", plan_sha),
                         ("profile_sha256", spec["_sha256"]), ("script_sha256", plan["script_sha256"])):
            if rec.get(k) != value:
                errs.append(f"{who}: {k} differs from current plan/profile/source")
    if task not in process.get("tasks", []) or (meta or {}).get("task") != task or (meta or {}).get("process_file") != process.get("process_file"):
        errs.append("process/task invocation binding differs")
    errs += profile_mismatches(process.get("observed_profile") or {}, spec, ARMS[arm][1] == "w4")
    return errs


# =========================================================================== phases: prepare
def read_panel(path, sha: str, name: str) -> list:
    if jb.sha256_file(path) != sha:
        raise AssertionError(f"{name} panel sha256 differs from the pin")
    return jb.read_jsonl(path)


def tokenizer_files(entry: dict) -> dict:
    return {n: v["sha256"] for n, v in sorted(entry["files"].items()) if not n.endswith(".safetensors")}


def build_shared_items(tokenizer, fresh_panel: list, sem_panel: list, fresh_plan: dict, sem_plan: dict, max_len: int = MAX_LEN) -> tuple:
    """Rebuild prompts/tokens from the sealed panels with the frozen helpers and require EXACT equality with both frozen plans (no rebuilding of variants, no resampling).
    Returns (judge PLAIN items, math items) in frozen form."""
    judge_all, _ = fr.build_items(tokenizer, fresh_panel, max_len)
    plain = fr.frozen([i for i in judge_all if i["arm"] == "PLAIN"])
    if plain != [i for i in fresh_plan["items"] if i["arm"] == "PLAIN"]:
        raise AssertionError("re-rendered judge PLAIN prompts / token ids differ from judge-fresh-001's frozen plan")
    _, math = fr.build_items(tokenizer, sem_panel, max_len)
    if fr.frozen(math) != sem_plan["math_items"]:
        raise AssertionError("re-rendered math prompts / token ids differ from semantic-math-001's frozen plan")
    return plain, fr.frozen(math)


def do_prepare(a, tokenizer=None) -> int:
    R = Path(a.run_dir)
    if R.exists():
        raise FileExistsError(f"{R} exists; prepare writes a NEW run directory")
    hashes = verify_helpers()
    derived_refs = parse_derived_references(getattr(a, "derived_reference", None) or [])
    if derived_refs and (hashes["bias_export_001"] != dw.BIAS_SHA or hashes["judge_int4_001"] != dw.HELPER_SHA):
        raise AssertionError("NEW derived plan requires exact approved companion/native helper sources")
    F, S = Path(a.fresh_dir), Path(a.semantic_dir)
    fresh_panel = read_panel(F / "panel.jsonl", PINNED_INPUTS["fresh_panel"], "judge-fresh-001")
    sem_panel = read_panel(S / "panel.jsonl", PINNED_INPUTS["semantic_panel"], "semantic-math-001")
    if jb.sha256_file(F / "prepared.json") != PINNED_INPUTS["fresh_prepared"] or jb.sha256_file(S / "prepared.json") != PINNED_INPUTS["semantic_prepared"]:
        raise AssertionError("prepared.json of judge-fresh-001 / semantic-math-001 differs from the pin")
    fplan, splan = read_json(F / "prepared.json"), read_json(S / "prepared.json")
    if fplan.get("run_id") != fr.RUN_ID or splan.get("run_id") != sm.RUN_ID or fplan["panel_sha256"] != PINNED_INPUTS["fresh_panel"] or splan["panel_sha256"] != PINNED_INPUTS["semantic_panel"]:
        raise AssertionError("plans are not the frozen judge-fresh-001 / semantic-math-001 preparations")
    fr.validate_panel(fresh_panel)
    fr.validate_panel(sem_panel, 0, sm.N_SEM)
    if fplan["settings"]["max_model_len"] != MAX_LEN or splan["settings"]["max_model_len"] != MAX_LEN or fplan["eos"] != splan["eos"]:
        raise AssertionError("context cap / EOS ids of the two frozen plans differ from the evaluation settings")
    bm, entry = jb.load_manifest_entry(a.base_manifest)
    source_hashes = jb.verify_model_dir(a.model_dir, entry)
    if source_hashes != fplan["original_model"]["file_sha256"] or source_hashes != splan["original_model"]["file_sha256"]:
        raise AssertionError("original checkpoint differs from the frozen plans")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(a.model_dir), local_files_only=True)
    eos_ids = ja.eos_ids_of(a.model_dir)
    if eos_ids != fplan["eos"]["checkpoint_eos_ids"] or int(tokenizer.eos_token_id) not in eos_ids:
        raise AssertionError("checkpoint EOS ids differ from the frozen plan")
    judge, math = build_shared_items(tokenizer, fresh_panel, sem_panel, fplan, splan)
    cand = verify_candidate2_artifact(a.cand_materialization, a.cand_dir, source_hashes)
    control = verify_control_artifact(a.control_run_dir, a.control_dir, a.model_dir, entry, source_hashes)
    cm = read_json(Path(a.control_run_dir) / "control_materialization.json")
    artifacts = {"original": {"param_sha256": PARAM_SHA["original"], "file_sha256": source_hashes, "exact_file_set": False, "dir_hint": str(a.model_dir),
                              "manifest_sha256": jb.sha256_file(a.base_manifest)},
                 "candidate2": {"param_sha256": PARAM_SHA["candidate2"], "file_sha256": cand["output_file_sha256"], "exact_file_set": True, "dir_hint": str(a.cand_dir),
                                "materialization_sha256": cand["materialization_sha256"]},
                 "control": {"param_sha256": PARAM_SHA["control"], "file_sha256": control["output_file_sha256"], "exact_file_set": True, "dir_hint": str(a.control_dir),
                             "run_records_sha256": control["record_shas"], "verification": {k: control[k] for k in ("chain", "n_tensors_in_index", "n_tensors_shard_compared", "changed_tensors")},
                             "materialization_stats": cm["stats"], "alpha": cm["alpha"], "selected_rate": cm["selected_rate"],
                             "independent_verification_sha256": jb.sha256_file(a.control_verification) if a.control_verification else None}}
    plan = {"run_id": RUN_ID, "kind": "eval_plan", "created_unix": time.time(), "script_sha256": jb.sha256_file(__file__), "module_sha256": hashes, "pinned_helpers": PINNED_HELPERS,
            "inputs": {**{k: v for k, v in PINNED_INPUTS.items()}, "fresh_plan_sha256": jb.sha256_file(F / "prepared.json"), "semantic_plan_sha256": jb.sha256_file(S / "prepared.json")},
            "settings": {"backend": "transformers", "attn_implementation": "sdpa", "dtype": "bfloat16", "batch_size": 1, "seed": SEED, "greedy": True, "max_model_len": MAX_LEN,
                         "judge_max_new_tokens": CAP["judge"], "math_max_new_tokens": CAP["math"], "judge_repeat": REPEAT["judge"], "math_repeat": REPEAT["math"],
                         "generation": jb.HF_GENERATION_FIXED, "bootstrap": {"seed": SEED, "draws": DRAWS, "percentiles": [2.5, 97.5], "method": "linear", "unit": "question"}},
            "eos": fplan["eos"], "special_token_ids": {k: v for k, v in jb.hf_generation_kwargs(**{k: read_json(Path(a.model_dir) / "generation_config.json").get(k) for k in ("eos_token_id", "pad_token_id", "bos_token_id")}).items()
                                                      if k in ("eos_token_id", "pad_token_id", "bos_token_id")},
            "tokenizer": {"files_sha256": tokenizer_files(entry)}, "artifacts": artifacts, "arms": {k: list(v) for k, v in ARMS.items()},
            "expected": {**budget(), "judge_per_arm": [JUDGE_ITEMS, REPEAT["judge"]], "math_per_arm": [MATH_ITEMS, REPEAT["math"]]},
            "profile_fields": list(COMMON_PROFILE_FIELDS + W4_PROFILE_FIELDS),
            "derived_w4_references": derived_refs, "derived_w4_policy": dw.POLICY if derived_refs else None,
            "profiles": {}, "judge_items": judge, "math_items": math}
    check_plan_shape(plan)
    R.mkdir(parents=True)
    for spec in a.profile or []:
        name, _, path = spec.partition("=")
        plan["profiles"][name] = write_profile(R, name, read_json(path))
    sha = write_record(R / "eval_plan.json", plan)
    emit("prepared", run_dir=str(R), plan_sha256=sha, expected=plan["expected"], control_chain=control["chain"])
    return 0


def load_plan(run_dir, expect_sha: str = None) -> tuple:
    p = Path(run_dir) / "eval_plan.json"
    sha = jb.sha256_file(p)
    if expect_sha is not None and sha != expect_sha:
        raise AssertionError(f"eval_plan.json sha256 {sha} != the root-sealed {expect_sha}")
    plan = read_json(p)
    if plan.get("run_id") != RUN_ID or plan.get("kind") != "eval_plan":
        raise AssertionError("not a judge-compression-eval-001 plan")
    now = helper_hashes()
    verify_helpers(now)
    if now != plan["module_sha256"] or jb.sha256_file(__file__) != plan["script_sha256"]:
        raise AssertionError("evaluator / helper source differs from the prepare-time freeze")
    return plan, sha


def do_register_profile(a) -> int:
    R = Path(a.run_dir)
    load_plan(R, a.expect_plan_sha256)
    sha = write_profile(R, a.name, read_json(a.spec))
    emit("profile_registered", name=a.name, sha256=sha)
    return 0


# =========================================================================== W4 registration (append-only)
def check_w4_registration(arm: str, plan: dict, accepted: dict, qrec: dict, freeze: dict, reload: dict, saved_now: dict, shas: dict) -> dict:
    """Pure binding of an ACCEPTED self-quantized artifact: accepted quantization + saved files + lineage + same 252 modules / exception precision + completed bound reload
    proof. An official INT4 checkpoint has none of these records and cannot satisfy this check."""
    errs, lineage = [], ARMS[arm][0]
    if ARMS[arm][1] != "w4":
        raise ValueError(f"{arm} is not a W4 arm")
    if freeze.get("run_id") != INT4_RUN_ID or freeze.get("kind") != "quantize_freeze" or qrec.get("kind") != "quantize_record" or accepted.get("run_id") != INT4_RUN_ID:
        errs.append("not a judge-int4-001 self-quantization (official INT4 is not a matched arm)")
    if accepted.get("accepted") is not True or accepted.get("freeze_sha256") != shas["freeze"] or qrec.get("freeze_sha256") != shas["freeze"] or qrec.get("completed") is not True:
        errs.append("accepted record / quantize record are not the completed, accepted ones of this freeze")
    if accepted.get("saved_files_sha256") != saved_now or qrec.get("saved_files_sha256") != saved_now:
        errs.append("saved W4 files differ from the accepted record")
    if freeze.get("source", {}).get("file_sha256") != plan["artifacts"][lineage]["file_sha256"]:
        errs.append(f"the quantization source is not the {lineage} artifact of the plan")
    if lineage in ("candidate2", "control") and freeze["source"].get("edited_param_sha256") != PARAM_SHA[lineage]:
        errs.append(f"{lineage} quantization source tensor hash differs")
    if freeze.get("parent") != lineage or freeze.get("source", {}).get("parent") != lineage:
        errs.append("quantization parent lineage identity differs")
    if qrec.get("quantized_module_names") != sorted(q.expected_quantized_names()) or qrec.get("inventory", {}).get("high_precision_dtypes") != ["BF16"]:
        errs.append("not the same 252 quantized modules / BF16 exception precision")
    if not accepted.get("source_embedding_sha256") or qrec.get("saved_embedding_sha256") != accepted.get("source_embedding_sha256"):
        errs.append("tied-embedding source equivalence missing")
    if reload.get("run_id") != INT4_RUN_ID or reload.get("kind") != "reload_proof" or reload.get("completed") is not True or reload.get("files_sha256_before") != saved_now \
            or reload.get("files_sha256_after") != saved_now or reload.get("tied_embedding_errors") != [] or "tied_embedding" not in reload:
        errs.append("fresh bound reload proof missing / incomplete / on different files / tied-embedding errors")
    if not reload.get("native_execution_proof", {}).get("passed") or reload.get("mathematical_parity", {}).get("status") != "passed" \
            or reload.get("module_inventory", {}).get("n_marlin_modules") != q.EXPECTED_QUANTIZED:
        errs.append("reload proof lacks passed native execution (252 Marlin modules) / passed canonical parity")
    native_identity = reload.get("native_identity") or {}
    if not native_identity.get("loaded_binary_sha256") or not native_identity.get("source_sha256"):
        errs.append("reload proof lacks actual loaded native binary/source hashes")
    for key in ("effective_config", "runtime", "versions", "package", "solver_env", "quantize_kwargs", "tie_api_sources"):
        if not freeze.get(key):
            errs.append(f"accepted quantization lacks {key} evidence")
    if not qrec.get("inventory", {}).get("scale_dtypes"):
        errs.append("accepted quantization lacks scale dtype evidence")
    precision = {"dense_loader_kwargs": (freeze.get("load_kwargs") or {}).get("dense_loader_kwargs"), "loaded_param_dtypes": qrec.get("loaded", {}).get("param_dtypes"),
                 "attn_implementation": qrec.get("loaded", {}).get("attn_implementation")}
    if not precision["dense_loader_kwargs"] or precision["loaded_param_dtypes"] != ["torch.bfloat16"] or precision["attn_implementation"] != "sdpa":
        errs.append("accepted quantization lacks observed BF16/SDPA precision evidence")
    jb._raise_if(errs, f"W4 registration of {arm}")
    return {"arm": arm, "lineage": lineage, "record_sha256": shas, "saved_files_sha256": saved_now, "source_embedding_sha256": accepted["source_embedding_sha256"],
            "common_lineage": {"proposed_config_sha256": freeze.get("proposed_config_sha256"), "calibration_rows_sha256": freeze.get("calibration_rows_sha256"),
                               "calibration_rows_file_sha256": freeze.get("calibration_rows_file_sha256"), "effective_config": scientific_w4_config(freeze.get("effective_config")),
                               "package": {k: v["sha256"] for k, v in freeze.get("package", {}).get("files", {}).items()}, "versions": freeze.get("versions"),
                               "solver_env": freeze.get("solver_env"), "inventory_dtypes": qrec["inventory"]["high_precision_dtypes"],
                               "scale_dtypes": qrec["inventory"].get("scale_dtypes"), "quantize_kwargs": freeze.get("quantize_kwargs"), "quantization_runtime": quantization_runtime(freeze["runtime"]),
                               "quantization_precision": precision,
                               "tie_api_sources": {k: v["sha256"] for k, v in freeze["tie_api_sources"].items()},
                               "native_identity": canonical_native_identity(native_identity)},
            "full_effective_config": freeze["effective_config"], "full_quantization_runtime": freeze["runtime"], "full_native_identity": native_identity,
            "storage": {"saved_file_bytes": qrec.get("saved_file_bytes"), "byte_accounting": qrec.get("byte_accounting")},
            "quantization_cost": {k: qrec.get(k) for k in ("quantize_seconds", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "peak_rss_bytes")}}


def scientific_w4_config(config: dict) -> dict:
    """Normalize only the operational scratch paths; retain device, precision and every algorithm/metadata field."""
    result = copy.deepcopy(config)
    if not isinstance(result, dict):
        raise ValueError("effective configuration missing")
    for section in (result.get("dataclass", {}), (result.get("export_config", {}).get("meta") or {})):
        for k in ("offload_to_disk_path", "_offload_temp_dir"):
            if k in section:
                section[k] = "<ARM_OPERATIONAL_SCRATCH>"
    return result


def quantization_runtime(runtime: dict) -> dict:
    # Hostnames, scheduler IDs and allocation ordinals are operational, numerical settings are retained.
    keys = ("python", "versions", "torch_cuda", "gpu", "cudnn_version", "nvidia_smi", "sdpa_backend_flags", "tf32")
    if any(not runtime.get(k) for k in keys):
        raise ValueError("quantization runtime evidence incomplete")
    return {k: runtime[k] for k in keys}


def canonical_native_identity(identity: dict) -> dict:
    # Build locations may differ, build content may not. Full loaded paths remain in the registration.
    if not identity.get("loaded_binary_sha256") or not identity.get("source_sha256"):
        raise ValueError("native binary/source identity missing")
    return {"loaded_binary_sha256": sorted(identity["loaded_binary_sha256"].values()), "source_sha256": identity["source_sha256"]}


def do_register_w4(a) -> int:
    R = Path(a.run_dir)
    plan, plan_sha = load_plan(R, a.expect_plan_sha256)
    if plan.get("derived_w4_references"):
        raise AssertionError("derived plan requires register-derived-w4; ordinary registration remains separate")
    qd, rd = Path(a.quantize_dir), Path(a.reload_dir)
    saved_now = {p.name: jb.sha256_file(p) for p in sorted((qd / "w4_model").iterdir()) if p.is_file()}
    shas = {"freeze": jb.sha256_file(qd / "quantize_freeze.json"), "record": jb.sha256_file(qd / "quantize_record.json"),
            "accepted": jb.sha256_file(qd / "quantize_accepted.json"), "reload": jb.sha256_file(rd / "reload_proof.json")}
    body = check_w4_registration(a.arm, plan, read_json(qd / "quantize_accepted.json"), read_json(qd / "quantize_record.json"), read_json(qd / "quantize_freeze.json"),
                                 read_json(rd / "reload_proof.json"), saved_now, shas)
    body.update(run_id=RUN_ID, kind="w4_registration", plan_sha256=plan_sha, model_dir_hint=str(qd / "w4_model"), created_unix=time.time())
    sha = write_record(R / "w4_registry" / f"{a.arm}.json", body)
    emit("w4_registered", arm=a.arm, sha256=sha)
    return 0


def w4_common_mismatches(entries: dict) -> list:
    """All W4 arms must share the accepted recipe: config, calibration rows, package/source hashes, versions, solver env, exception + scale dtypes."""
    bad = []
    if len(entries) < 2:
        return ["at least two accepted W4 registrations required"]
    for k in ("proposed_config_sha256", "calibration_rows_sha256", "calibration_rows_file_sha256", "effective_config", "package", "versions", "solver_env", "inventory_dtypes",
              "quantize_kwargs", "scale_dtypes", "quantization_runtime", "quantization_precision", "native_identity", "tie_api_sources"):
        values = [e.get("common_lineage", {}).get(k) for e in entries.values()]
        if any(v is None or v == {} or v == [] or v == "" for v in values) or len({json.dumps(v, sort_keys=True) for v in values}) > 1:
            bad.append(k)
    policies = [entry.get("common_lineage", {}).get("bias_export_policy") for entry in entries.values()]
    if any(p is not None for p in policies) and (any(p != dw.POLICY for p in policies)):
        bad.append("bias_export_policy")
    if any(p is not None for p in policies):
        values = [entry.get("common_lineage", {}).get("quantization_tie_api_sources") for entry in entries.values()]
        if any(not v for v in values) or len({json.dumps(v, sort_keys=True) for v in values}) != 1:
            bad.append("quantization_tie_api_sources")
    return bad


def parse_derived_references(values):
    result = {}
    for value in values:
        arm, sep, tail = value.partition("=")
        path, sep2, digest = tail.rpartition("@")
        if not sep or not sep2 or arm not in dw.ARMS or arm in result:
            raise ValueError("--derived-reference requires unique ARM=PATH@EXPECTED_SHA256")
        ref = dw.read_reference(path, digest)
        if ref["arm"] != arm:
            raise AssertionError("reference arm mismatch")
        result[arm] = {"path": str(Path(path).resolve()), "sha256": digest}
    if result and set(result) != set(dw.ARMS):
        raise AssertionError("derived plan must bind explicit references for all three own-parent artifacts")
    return result


def check_current_derived_registry(plan, arm, reg):
    sealed = plan.get("derived_w4_references", {}).get(arm)
    if not sealed or plan.get("derived_w4_policy") != dw.POLICY or reg.get("acceptance_kind") != dw.KIND or reg.get("reference") != sealed:
        raise AssertionError("derived registration not bound to current plan/reference/policy")
    ref = dw.read_reference(sealed["path"], sealed["sha256"])
    if ref["arm"] != arm or reg.get("common_lineage", {}).get("bias_export_policy") != dw.POLICY or reg.get("proof_references") != ref:
        raise AssertionError("derived registry current proof references/policy changed")
    exported, accepted, tensors = (dw.read_ref(ref[k]) for k in ("export", "acceptance", "tensor"))
    replacements = [{"name": row["name"], "source": row["source"]} for row in tensors["replacements"]]
    if (reg.get("bias_replacements") != replacements or reg.get("derived_files") != exported["derived_files"]
            or reg.get("saved_files_sha256") != {n: v["sha256"] for n, v in exported["derived_files"].items()}
            or Path(reg.get("model_dir_hint", "")).resolve() != Path(ref["model_dir"]).resolve()
            or accepted.get("kind") != dw.KIND or accepted.get("accepted") is not True or accepted.get("status") != "DERIVED_EXPORT_ACCEPTED"
            or accepted.get("arm") != ARMS[arm][0] or accepted.get("source", {}).get("file_sha256") != plan["artifacts"][ARMS[arm][0]]["file_sha256"]
            or accepted.get("bias_layout_policy") != dw.POLICY["bias_observer"] or reg.get("bias_layout_policy") != dw.POLICY["bias_observer"]
            or dw.read_ref(ref["native"]).get("bias_layout_policy") != dw.POLICY["bias_observer"]):
        raise AssertionError("registry bias/model/source identity differs from sealed actual derived proofs")
    return ref


def verify_derived_subprocess(reference, expected_wrapper_sha):
    import subprocess
    wrapper = Path(dw.__file__).resolve()
    if jb.sha256_file(wrapper) != expected_wrapper_sha:
        raise AssertionError("fresh CPU verifier source differs from current plan")
    before = dw.read_reference(reference["path"], reference["sha256"])
    proc = subprocess.run([sys.executable, str(wrapper), "--reference", reference["path"], "--expect-reference-sha256", reference["sha256"]],
                          capture_output=True, text=True, check=False, timeout=1800)
    if proc.returncode != 0:
        raise AssertionError("fresh derived verifier failed: " + proc.stderr[-2000:])
    try:
        result = json.loads(proc.stdout)
    except (ValueError, TypeError) as exc:
        raise AssertionError("fresh derived verifier output incomplete/malformed") from exc
    if result.get("kind") != "verified_derived_w4_payload" or result.get("complete") is not True or result.get("reference_sha256") != reference["sha256"] \
            or result.get("verifier_sha256") != expected_wrapper_sha or result.get("references") != before or dw.read_reference(reference["path"], reference["sha256"]) != before:
        raise AssertionError("fresh verifier payload/source/reference binding mismatch")
    return result


def check_derived_registration(arm, plan, reference, payload):
    ref = dw.read_reference(reference["path"], reference["sha256"])
    if plan.get("derived_w4_policy") != dw.POLICY or plan.get("derived_w4_references", {}).get(arm) != reference or ref["arm"] != arm:
        raise AssertionError("derived reference is not the current plan/arm")
    if payload.get("kind") != "verified_derived_w4_payload" or payload.get("complete") is not True or payload.get("policy") != dw.POLICY or payload.get("arm") != arm or payload.get("reference_sha256") != reference["sha256"] or payload.get("references") != ref:
        raise AssertionError("derived verifier result is incomplete or belongs to another arm/policy")
    freeze, raw, accepted = payload["freeze"], payload["raw_record"], payload["acceptance"]
    lineage, artifact = ARMS[arm][0], plan["artifacts"][ARMS[arm][0]]
    if accepted.get("kind") != dw.KIND or accepted.get("accepted") is not True or accepted.get("status") != "DERIVED_EXPORT_ACCEPTED" or accepted.get("arm") != lineage or raw.get("completed") is not False:
        raise AssertionError("derived acceptance/failed-parent state mismatch")
    if accepted.get("bias_layout_policy") != dw.POLICY["bias_observer"] or payload.get("native_bias_layout_policy") != dw.POLICY["bias_observer"]:
        raise AssertionError("derived acceptance/native observer policy is legacy/missing")
    if freeze.get("parent") != lineage or freeze.get("source", {}).get("parent") != lineage or payload["source_file_sha256"] != artifact["file_sha256"] \
            or freeze["source"]["file_sha256"] != artifact["file_sha256"] or accepted["source"]["file_sha256"] != artifact["file_sha256"]:
        raise AssertionError("derived own-source complete file mapping differs from this plan arm")
    if lineage in ("candidate2", "control") and accepted["source"].get("edited_param_sha256") != PARAM_SHA[lineage]:
        raise AssertionError("derived candidate/control source tensor differs")
    if lineage == "candidate2" and accepted["source"].get("materialization_sha256") != artifact["materialization_sha256"]:
        raise AssertionError("candidate2 materialization differs from plan")
    if lineage == "control":
        chain = accepted["source"].get("control_chain", {}).get("record_sha256", {})
        if any(chain.get(k) != artifact["run_records_sha256"][v] for k, v in (("freeze", "freeze"), ("fit", "fit"), ("cap", "cap"), ("materialization", "mat"))):
            raise AssertionError("control freeze/fit/cap/materialization differs from plan")
    model = Path(ref["export"]["path"]).resolve().parent / "model"
    if Path(payload["model_dir"]).resolve() != model or Path(ref["model_dir"]).resolve() != model:
        raise AssertionError("registry must point to corrected derived model, never raw parent")
    inv, files = payload["inventory"], payload["derived_files"]
    if inv.get("n_quantized_modules") != 252 or inv.get("n_high_precision_tensors") != 182 or inv.get("high_precision_dtypes") != ["BF16"] or not inv.get("layer35_down_quantized") or not inv.get("scale_dtypes"):
        raise AssertionError("derived actual full inventory is incomplete")
    if accepted.get("derived_files") != files or accepted.get("inventory") != inv or accepted.get("storage") != payload["storage"] or not files:
        raise AssertionError("derived file/inventory/storage joins differ")
    if payload.get("source_file_map_sha256") != dw.sha_json(artifact["file_sha256"]) or payload.get("derived_file_map_sha256") != dw.sha_json(files):
        raise AssertionError("verifier source/derived content-map hash mismatch")
    replacements = payload["bias_replacements"]
    names = {f"model.layers.{i}.self_attn.{p}_proj.bias" for i in range(36) for p in ("q", "k", "v")}
    if len(replacements) != 108 or {r["name"] for r in replacements} != names or any(r["source"]["dtype"] != "torch.bfloat16" for r in replacements):
        raise AssertionError("source-exact108 own bias facts missing")
    precision = {"dense_loader_kwargs": freeze["load_kwargs"]["dense_loader_kwargs"], "loaded_param_dtypes": raw["loaded"]["param_dtypes"], "attn_implementation": raw["loaded"]["attn_implementation"]}
    package_sources = {k: v["sha256"] for k, v in freeze["package"]["files"].items()}
    audited = payload["quantization_package_sources"]
    if not audited or any(name in package_sources and package_sources[name] != digest for name, digest in audited.items()) or not freeze.get("tie_api_sources"):
        raise AssertionError("complete quantization replay/export/package/API source evidence missing or inconsistent")
    package_sources.update(audited)
    common = {"proposed_config_sha256": freeze["proposed_config_sha256"], "calibration_rows_sha256": freeze["calibration_rows_sha256"],
              "calibration_rows_file_sha256": freeze["calibration_rows_file_sha256"], "effective_config": scientific_w4_config(freeze["effective_config"]),
              "package": package_sources, "versions": freeze["versions"], "solver_env": freeze["solver_env"],
              "inventory_dtypes": inv["high_precision_dtypes"], "scale_dtypes": inv["scale_dtypes"], "quantize_kwargs": freeze["quantize_kwargs"],
              "quantization_runtime": quantization_runtime(freeze["runtime"]), "quantization_precision": precision,
              "tie_api_sources": {k: v["sha256"] for k, v in payload["native_tie_api_sources"].items()},
              "quantization_tie_api_sources": {k: v["sha256"] for k, v in freeze["tie_api_sources"].items()},
              "native_identity": canonical_native_identity(payload["native_identity"]), "bias_export_policy": dw.POLICY}
    return {"arm": arm, "lineage": lineage, "acceptance_kind": dw.KIND, "reference": reference, "proof_references": ref, "saved_files_sha256": {n: d["sha256"] for n, d in files.items()},
            "derived_files": files, "source_embedding_sha256": accepted["source_embedding_sha256"], "common_lineage": common, "bias_replacements": replacements,
            "bias_layout_policy": accepted["bias_layout_policy"],
            "full_effective_config": freeze["effective_config"], "full_quantization_runtime": freeze["runtime"], "full_native_identity": payload["native_identity"],
            "storage": {"saved_file_bytes": {n: d["bytes"] for n, d in files.items()}, "byte_accounting": payload["storage"]}, "model_dir_hint": str(model),
            "quantization_cost": accepted["original_solve_cost"], "deterministic_export_cost": accepted["deterministic_export_cost"], "native_proof_cost": accepted["native_cost"],
            "raw_parent": accepted["raw_parent"], "description": accepted["description"], "verified_payload_sha256": sha_json(payload)}


def do_register_derived_w4(a):
    root = Path(a.run_dir)
    plan, plan_sha = load_plan(root, a.expect_plan_sha256)
    reference = plan.get("derived_w4_references", {}).get(a.arm)
    if reference != {"path": str(Path(a.reference).resolve()), "sha256": a.expect_reference_sha256}:
        raise AssertionError("supplied registration reference differs from prepare-time plan")
    payload = verify_derived_subprocess(reference, plan["module_sha256"]["derived_w4_verifier_001"])
    body = check_derived_registration(a.arm, plan, reference, payload)
    verify_files(body["model_dir_hint"], body["saved_files_sha256"], True)
    body.update(run_id=RUN_ID, kind="w4_registration", plan_sha256=plan_sha, created_unix=time.time())
    write_record(root / "w4_registry" / f"{a.arm}.json", body)
    return 0


def require_all_derived_registrations(root, plan, plan_sha):
    if not plan.get("derived_w4_references"):
        return
    entries = {}
    for arm in dw.ARMS:
        reg = read_json(Path(root) / "w4_registry" / f"{arm}.json")
        if reg.get("kind") != "w4_registration" or reg.get("run_id") != RUN_ID or reg.get("plan_sha256") != plan_sha or reg.get("arm") != arm:
            raise AssertionError("all three derived artifacts must be registered to this NEW plan before W4 quality requests")
        check_current_derived_registry(plan, arm, reg)
        entries[arm] = reg
    if w4_common_mismatches(entries):
        raise AssertionError("all three derived scientific lineages/policies must match before any W4 quality request")


def approved_bias_module():
    companion = Path(__file__).resolve().parent / "bias_export_001.py"
    if jb.sha256_file(companion) != dw.BIAS_SHA:
        raise AssertionError("approved pure bias observer bytes changed")
    import bias_export_001 as b
    if Path(b.__file__).resolve() != companion:
        raise AssertionError("unexpected pure bias observer module")
    if b.bias_layout_policy() != dw.POLICY["bias_observer"]:
        raise AssertionError("exact canonical bias observation policy changed")
    return b


def approved_bias_observer(hf, reg):
    return approved_bias_module().observe_biases(hf, reg["bias_replacements"])


def derived_bias_errors(process, reg):
    native, expected = process.get("native") or {}, {r["name"]: r["source"] for r in reg.get("bias_replacements", [])}
    errors = []
    if len(expected) != 108 or native.get("bias_acceptance_kind") != dw.KIND or native.get("bias_reference_sha256") != reg["reference"]["sha256"]:
        errors.append("evaluation bias proof does not bind current derived registry/reference")
    if reg.get("bias_layout_policy") != dw.POLICY["bias_observer"] or native.get("bias_layout_policy") != dw.POLICY["bias_observer"]:
        errors.append("evaluation/native registry has legacy or missing canonical bias layout policy")
    b = approved_bias_module()
    for phase in ("bias_before", "bias_after"):
        rows = native.get(phase, [])
        if len(rows) != 108 or len({r.get("name") for r in rows}) != 108 or {r.get("name") for r in rows} != set(expected):
            errors.append(f"{phase}: exact108 source bias facts missing")
            continue
        try:
            b.check_bias_observation_records(rows, reg["bias_replacements"])
            b.recheck_bias_layout_files(rows)
        except (AssertionError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{phase}: canonical/runtime bias observation rejected: {exc}")
    if native.get("bias_before") != native.get("bias_after"):
        errors.append("loaded biases changed after primary/repeat requests")
    return errors


def finish_derived_bias_observation(hf, native, entry):
    native["bias_after"] = approved_bias_observer(hf, entry)
    problems = derived_bias_errors({"native": native}, entry)
    if problems:
        raise AssertionError("; ".join(problems))


def check_derived_execution_identity(extras, entry):
    accepted_native = entry["common_lineage"]["native_identity"]
    if extras.get("w4_kernel_build_sha256") != accepted_native["loaded_binary_sha256"] or extras.get("w4_native_source_sha256") != accepted_native["source_sha256"]:
        raise AssertionError("evaluation loaded native binary/source identity differs from registered derived proof")


# =========================================================================== phase: run-arm (GPU)
def load_w4(model_dir, tokenizer, entry: dict, torch):
    """Accepted native Marlin loader (same call as judge_int4_001.do_native). Returns (hf-like dict, native facts known before generation)."""
    torch.manual_seed(SEED)
    from transformers import GenerationConfig
    api = q.import_gptq_api()
    t0 = time.monotonic()
    model = api.GPTQModel.load(str(model_dir), backend=api.BACKEND.GPTQ_MARLIN, device="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=False,
                               local_files_only=True)
    m = model.model
    m.eval()
    derived_bias_before = approved_bias_observer(m, entry) if entry.get("acceptance_kind") == dw.KIND else None
    cfg = read_json(Path(model_dir) / "config.json")
    infos, qparams = [], set()
    for n, mod in m.named_modules():
        isq = isinstance(mod, api.BaseQuantLinear)
        if isq or type(mod).__name__ == "MarlinLinear":
            qparams |= {f"{n}.{pn}" for pn, _ in mod.named_parameters()}
            infos.append({"name": n, "cls": type(mod).__name__, "is_quant_linear": isq, "qweight_dtype": str(mod.qweight.dtype), "bits": getattr(mod, "bits", None),
                          "group_size": getattr(mod, "group_size", None), "scales_dtype": str(getattr(mod, "scales", torch.empty(0)).dtype)})
    gen = GenerationConfig.from_pretrained(str(model_dir), local_files_only=True)
    kw = jb.hf_generation_kwargs(gen.eos_token_id, gen.pad_token_id, gen.bos_token_id)
    gc = GenerationConfig(**kw)
    m.generation_config = gc
    tie = q.reload_tie_facts(m)
    native = {"module_inventory": q.check_module_inventory(infos, q.expected_quantized_names()),
              "high_precision": q.check_high_precision([{"name": n, "dtype": str(p.dtype), "device": str(p.device)} for n, p in m.named_parameters() if n not in qparams]),
              "tied_embedding": tie, "tied_embedding_errors": q.check_reload_tie(tie, entry["source_embedding_sha256"], cfg["vocab_size"], cfg["hidden_size"]),
              "runtime_scale_dtypes": sorted({i["scales_dtype"] for i in infos}), "class_counts": dict(Counter(type(x).__name__ for x in m.modules()))}
    if derived_bias_before is not None:
        native.update(bias_before=derived_bias_before, bias_acceptance_kind=dw.KIND, bias_reference_sha256=entry["reference"]["sha256"], bias_layout_policy=dw.POLICY["bias_observer"])
    info = {"attn_implementation": getattr(m.config, "_attn_implementation", None), "model_dtype": "torch.bfloat16" if {str(p.dtype) for p in m.parameters()} <= {"torch.bfloat16", "torch.int32"} else "mixed",
            "effective_generation_config": gc.to_dict(), "load_total_seconds": time.monotonic() - t0, "model_class": type(model).__name__}
    if info["attn_implementation"] != "sdpa" or native["tied_embedding_errors"]:
        raise AssertionError(f"W4 instance: attention {info['attn_implementation']!r} / tied-embedding errors {native['tied_embedding_errors']}")
    return {"model": m, "gc": gc, "eos_ids": list(kw["eos_token_id"]), "tokenizer": tokenizer, "info": info, "torch": torch, "w4_model": model}, native


def w4_package_fingerprint() -> dict:
    """W4-only profile fields: GPTQModel version, reviewed source hashes of the installed package and the hashes of any built Marlin extension libraries found."""
    import importlib.metadata as md
    root = q.find_package_root()
    identity = canonical_native_identity(q.loaded_native_identity())
    return {"w4_gptqmodel": md.version("gptqmodel"), "w4_package_sources_sha256": {k: v["sha256"] for k, v in q.verify_package_sources(root, True)["files"].items()},
            "w4_kernel_build_sha256": identity["loaded_binary_sha256"], "w4_native_source_sha256": identity["source_sha256"]}


def native_wrap(gen, torch, native: dict):
    """Profile the FIRST primary request of the process (already required; no added request) with the existing native-proof helpers."""
    state = {"done": False}

    def wrapped(it, phase):
        if state["done"] or phase != "primary":
            return gen(it, phase)
        state["done"] = True
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            rec = gen(it, phase)
            torch.cuda.synchronize()
        events = q.aggregate_profile_events(q.raw_profile_events(prof))
        native["execution_proof"] = q.analyze_profile(events)
        native["native_identity"] = q.loaded_native_identity()
        native["profiled_item"] = it["item_id"]
        if not native["execution_proof"]["passed"]:
            raise AssertionError(f"no genuine native Marlin execution in the evaluation process: {native['execution_proof']}")
        return rec
    return wrapped


def do_run_arm(a) -> int:
    R = Path(a.run_dir)
    arm = a.arm
    lineage, prec = ARMS[arm]
    tasks = TASKS if a.task == "both" else (a.task,)
    if prec == "w4":
        q.enforce_offline_env()                                           # before any transformers import in this process
    import torch
    plan, plan_sha = load_plan(R, a.expect_plan_sha256)
    spec = load_profile(R, a.runtime_profile)
    art = plan["artifacts"][lineage]
    entry = None
    if prec == "w4":
        require_all_derived_registrations(R, plan, plan_sha)
        entry = read_json(R / "w4_registry" / f"{arm}.json")
        if entry.get("kind") != "w4_registration" or entry.get("plan_sha256") != plan_sha:
            raise AssertionError("W4 registry entry is not bound to this plan")
        files, exact, artifact_sha = entry["saved_files_sha256"], True, jb.sha256_file(R / "w4_registry" / f"{arm}.json")
        param_sha = sha_json(files)                       # W4 canonical artifact identity (no dense tensor exists); same value validate-arm uses
    else:
        files, exact, artifact_sha = art["file_sha256"], art["exact_file_set"], sha_json(art)
        param_sha = art["param_sha256"]
    out = R / "runs" / a.runtime_profile / arm
    out.mkdir(parents=True, exist_ok=True)
    process_file = f"{arm}.{a.task}.process.json"
    names = [process_file] + [f"{arm}.{t}.{k}" for t in tasks for k in ("primary.jsonl", "repeat.jsonl", "meta.json")]
    ja.check_new(out, names)
    model_dir = Path(a.model_dir)
    if prec == "w4" and entry.get("acceptance_kind") == dw.KIND and model_dir.resolve() != Path(entry["model_dir_hint"]).resolve():
        raise AssertionError("derived evaluation must load the exact registered derived model directory")
    pre = verify_files(model_dir, files, exact)
    tok_dir = Path(a.tokenizer_dir)
    if tokenizer_files_of(tok_dir, plan) != plan["tokenizer"]["files_sha256"]:
        raise AssertionError("tokenizer files differ from the plan")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    judge_items, math_items, gold = rebuild_items(tokenizer, plan, tasks, a)
    proc = {"run_id": RUN_ID, "kind": "eval_process", "arm": arm, "profile": a.runtime_profile, "plan_sha256": plan_sha, "pid": os.getpid(), "n_checkpoints_loaded": 1,
            "completed": False, "script_sha256": jb.sha256_file(__file__), "started_unix": time.time(), "profile_sha256": spec["_sha256"], "model_dir": str(model_dir),
            "artifact_sha256": artifact_sha, "param_sha256": param_sha, "profile_mismatches": None, "tasks": list(tasks), "process_file": process_file}
    metas = {t: {"run_id": RUN_ID, "kind": "eval_task_meta", "arm": arm, "task": t, "profile": a.runtime_profile, "plan_sha256": plan_sha, "pid": os.getpid(), "completed": False,
                 "phases": {}, "repeat_mismatches": None, "tokens": None, "started_unix": time.time(), "process_file": process_file,
                 "profile_sha256": spec["_sha256"], "script_sha256": plan["script_sha256"]} for t in tasks}
    streams = {(t, k): fr.Stream(out / f"{arm}.{t}.{k}.jsonl", 100 if t == "judge" else 10) for t in tasks for k in ("primary", "repeat")}
    native = {}
    try:
        rt = jb.runtime_metadata()
        proc["runtime"] = rt
        if not rt.get("gpu"):
            raise RuntimeError("no CUDA device visible")
        if prec == "bf16":
            hf = jb.hf_load(model_dir, tokenizer, {"max_model_len": MAX_LEN})
            je.check_loaded_path(str(hf["model"].config._name_or_path), model_dir)
            je.assert_no_hooks(hf["model"])
            loaded = je.tensor_sha(hf["model"].get_parameter(je.PARAM).detach().cpu())
        else:
            hf, native = load_w4(model_dir, tokenizer, entry, torch)
            je.assert_no_hooks(hf["model"])
            loaded = None                                      # W4 identity = verified saved-file hashes (checked after the run); set below
        hf["info"]["torch_deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
        hf["info"]["tokenizer_chat_template_sha256"] = sha_json(tokenizer.chat_template)
        effective_gc = hf["info"]["effective_generation_config"]
        if hf["eos_ids"] != plan["eos"]["checkpoint_eos_ids"] or any(effective_gc.get(k) != v for k, v in plan["special_token_ids"].items()):
            raise AssertionError("effective EOS ids differ from the plan")
        proc["backend_info"] = hf["info"]
        proc["hooks_absent"], proc["loaded_param_sha256"] = True, loaded
        first_it = (judge_items or math_items)[0]
        cache = observe_cache(hf, first_it["_ids"], torch)
        if native:
            native["kv_cache"] = cache
        extras = w4_package_fingerprint() if prec == "w4" else {}
        if prec == "w4" and entry.get("acceptance_kind") == dw.KIND:
            check_derived_execution_identity(extras, entry)
        proc["observed_profile"] = observed_profile(rt, hf["info"], cache, plan["tokenizer"]["files_sha256"], extras)
        proc["profile_mismatches"] = profile_mismatches(proc["observed_profile"], spec, prec == "w4")
        if proc["profile_mismatches"]:
            raise AssertionError(f"runtime differs from profile {a.runtime_profile}: {proc['profile_mismatches'][:5]}")
        if prec == "bf16" and loaded != param_sha:
            raise AssertionError("loaded tensor hash differs from the artifact's approved hash")
        gens = make_generators(hf, plan_sha, arm, a.runtime_profile, param_sha, artifact_sha, gold)
        first = True
        for t in tasks:
            gen = gens[t]
            if prec == "w4" and first:
                gen = native_wrap(gen, torch, native)
            first = False
            res = run_task(judge_items if t == "judge" else math_items, gen, streams[(t, "primary")], streams[(t, "repeat")], REPEAT[t], metas[t], t, torch)
            metas[t].update(repeat_mismatches=res["repeat_mismatches"], tokens=res["tokens"])
        if prec == "w4" and entry.get("acceptance_kind") == dw.KIND:
            finish_derived_bias_observation(hf["model"], native, entry)
        post = verify_files(model_dir, files, exact)
        proc["hashes_unchanged"] = bool(post == pre and jb.sha256_file(R / "eval_plan.json") == plan_sha)
        if prec == "w4":
            proc["loaded_param_sha256"] = sha_json(post) if proc["hashes_unchanged"] else None
        if native:
            proc["native"] = {**native, "saved_scale_dtypes": entry["common_lineage"].get("scale_dtypes")}
        for t in tasks:
            metas[t]["completed"] = True
        proc["completed"] = True
    except BaseException as e:
        proc["error"] = repr(e)
        for m in metas.values():
            m["error"] = repr(e)
        if native:
            proc["native"] = native
        raise
    finally:
        for s in streams.values():
            s.close()
        for t, m in metas.items():
            m["finished_unix"] = time.time()
            jb.write_new_json(out / f"{arm}.{t}.meta.json", m)
        proc["finished_unix"] = time.time()
        jb.write_new_json(out / process_file, proc)
    emit("arm_run_done", arm=arm, profile=a.runtime_profile, tasks=list(tasks), repeat_mismatches={t: metas[t]["repeat_mismatches"] for t in tasks})
    return 0


def tokenizer_files_of(tok_dir, plan: dict) -> dict:
    d = Path(tok_dir)
    return {n: jb.sha256_file(d / n) for n in sorted(plan["tokenizer"]["files_sha256"]) if (d / n).is_file()}


def rebuild_items(tokenizer, plan: dict, tasks, a) -> tuple:
    """Re-render prompts from the sealed private panels (root supplies the paths at RUN time) and require equality with the frozen plan, as the frozen helpers do."""
    judge = math = gold = None
    if "judge" in tasks:
        panel = read_panel(Path(a.fresh_dir) / "panel.jsonl", PINNED_INPUTS["fresh_panel"], "judge-fresh-001")
        fr.validate_panel(panel)
        allj, _ = fr.build_items(tokenizer, panel, MAX_LEN)
        judge = [i for i in allj if i["arm"] == "PLAIN"]
        if fr.frozen(judge) != plan["judge_items"]:
            raise AssertionError("re-rendered judge prompts / token ids differ from the frozen plan")
    if "math" in tasks:
        panel = read_panel(Path(a.semantic_dir) / "panel.jsonl", PINNED_INPUTS["semantic_panel"], "semantic-math-001")
        fr.validate_panel(panel, 0, sm.N_SEM)
        _, math = fr.build_items(tokenizer, panel, MAX_LEN)
        if fr.frozen(math) != plan["math_items"]:
            raise AssertionError("re-rendered math prompts / token ids differ from the frozen plan")
        gold = {r["problem_id"]: fr.parse_numeric(r["gold"])[0] for r in panel}
    return judge, math, gold


CACHE_RANK, CACHE_BATCH, BF16_NAME = 4, 1, "torch.bfloat16"


def _check_cache_tensor(t, what: str) -> tuple:
    """Duck-typed tensor check (torch is not needed): dtype/shape/device present, not a callable (a dict-like layer's .keys is a method), rank 4, batch 1, non-empty."""
    if t is None or callable(t) or not all(hasattr(t, a) for a in ("dtype", "shape", "device")):
        raise TypeError(f"{what} is not a tensor")
    shape = tuple(int(n) for n in t.shape)
    if len(shape) != CACHE_RANK or shape[0] != CACHE_BATCH or any(n <= 0 for n in shape):
        raise ValueError(f"{what} shape {shape} is not rank-4, batch-1 and non-empty")
    return shape


def cache_layer_tensors(pkv) -> tuple:
    """(keys, values, source) read from the returned cache WITHOUT casting, moving, updating or copying anything.
    A cache that HAS a layers attribute is read ONLY through it (layer.keys / layer.values, in order; an uninitialised layer is an error):
    a malformed layers representation never falls back to another view. Only a cache WITHOUT layers uses the legacy key_cache/value_cache lists
    or a callable to_legacy_cache(). Nothing is filtered: absent entries stay in the lists and fail the per-layer checks."""
    if hasattr(pkv, "layers"):
        layers = pkv.layers
        if not isinstance(layers, (list, tuple)):
            raise TypeError("cache.layers is not a list of layers")
        keys, vals = [], []
        for i, layer in enumerate(layers):
            if getattr(layer, "is_initialized", True) is not True:
                raise ValueError(f"cache layer {i} is not initialised")
            keys.append(getattr(layer, "keys", None))
            vals.append(getattr(layer, "values", None))
        return keys, vals, "layers"
    kc, vc = getattr(pkv, "key_cache", None), getattr(pkv, "value_cache", None)
    if kc is not None or vc is not None:
        if not isinstance(kc, (list, tuple)) or not isinstance(vc, (list, tuple)):
            raise TypeError("key_cache / value_cache are not both lists")
        return list(kc), list(vc), "key_value_cache"
    fn = getattr(pkv, "to_legacy_cache", None)
    if callable(fn):
        legacy = fn()
        if not isinstance(legacy, (list, tuple)) or any(not isinstance(e, (list, tuple)) or len(e) < 2 for e in legacy):
            raise TypeError("to_legacy_cache() did not return per-layer (key, value, ...) entries")
        return [e[0] for e in legacy], [e[1] for e in legacy], "to_legacy_cache"
    raise TypeError("unknown cache object: no layers, key_cache/value_cache or to_legacy_cache")


def observe_cache_tensors(pkv, expected_layers: int) -> dict:
    """Pure, CPU-testable observation of actual returned cache tensors. Keeps the historical fields (class, n_layers, key_dtypes, value_dtypes,
    key_shape_layer0, and 'error' instead of raising) and adds key_devices / value_devices / source as diagnostics outside the profile keys.
    Requires exactly expected_layers complete layers, key and value of every layer present with equal rank-4 batch-1 non-empty shapes."""
    info = {"class": type(pkv).__name__}
    try:
        if type(expected_layers) is not int or expected_layers <= 0:
            raise ValueError("expected layer count must be a positive int")
        keys, vals, source = cache_layer_tensors(pkv)
        if not keys or not vals:
            raise ValueError("cache holds no layers")
        if len(keys) != len(vals):
            raise ValueError(f"{len(keys)} key entries != {len(vals)} value entries")
        if len(keys) != expected_layers:
            raise ValueError(f"cache holds {len(keys)} layers, the model has {expected_layers}")
        for i, (k, v) in enumerate(zip(keys, vals)):
            ks, vs = _check_cache_tensor(k, f"layer {i} key"), _check_cache_tensor(v, f"layer {i} value")
            if ks != vs:
                raise ValueError(f"layer {i}: key shape {ks} != value shape {vs}")
        info.update(n_layers=len(keys), key_dtypes=sorted({str(k.dtype) for k in keys}), value_dtypes=sorted({str(v.dtype) for v in vals}),
                    key_shape_layer0=[int(n) for n in keys[0].shape], key_devices=sorted({str(k.device) for k in keys}),
                    value_devices=sorted({str(v.device) for v in vals}), source=source)
    except Exception as exc:   # noqa: BLE001 -- recorded, never guessed; the live guard rejects any error
        info["error"] = repr(exc)
    return info


def check_live_bf16_cuda(info: dict) -> None:
    """Live boundary: every key and value tensor is exactly BF16 and on a CUDA device (observed values, never inferred from the model dtype)."""
    devices = list(info.get("key_devices") or []) + list(info.get("value_devices") or [])
    if (info.get("error") or info.get("key_dtypes") != [BF16_NAME] or info.get("value_dtypes") != [BF16_NAME]
            or not devices or any(str(d).split(":")[0] != "cuda" for d in devices)):
        raise AssertionError(f"BF16 KV observation failed: {info}")


def observe_cache(hf: dict, ids: list, torch) -> dict:
    """One prefill forward on the first frozen prompt (not an evaluation request, no output recorded); the returned cache is only read."""
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        out = hf["model"](input_ids=x, attention_mask=torch.ones_like(x), use_cache=True)
    info = observe_cache_tensors(getattr(out, "past_key_values", None), int(hf["model"].config.num_hidden_layers))
    check_live_bf16_cuda(info)
    return info


# =========================================================================== phase: validate-arm
def do_validate_arm(a) -> int:
    R = Path(a.run_dir)
    plan, plan_sha = load_plan(R, a.expect_plan_sha256)
    spec = load_profile(R, a.runtime_profile)
    arm = a.arm
    lineage, prec = ARMS[arm]
    tasks = TASKS if a.task == "both" else (a.task,)
    base = R / "runs" / a.runtime_profile / arm
    art = plan["artifacts"][lineage]
    if prec == "w4":
        reg = read_json(R / "w4_registry" / f"{arm}.json")
        if plan.get("derived_w4_references") or reg.get("acceptance_kind") == dw.KIND:
            check_current_derived_registry(plan, arm, reg)
        artifact_sha, param_sha = jb.sha256_file(R / "w4_registry" / f"{arm}.json"), sha_json(reg["saved_files_sha256"])
    else:
        artifact_sha, param_sha = sha_json(art), art["param_sha256"]
    from transformers import AutoTokenizer
    tok_dir = Path(a.tokenizer_dir)
    if tokenizer_files_of(tok_dir, plan) != plan["tokenizer"]["files_sha256"]:
        raise AssertionError("tokenizer files differ from the plan")
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)  # noqa: E731
    gold = None
    if "math" in tasks:
        gold = {r["problem_id"]: fr.parse_numeric(r["gold"])[0] for r in read_panel(Path(a.semantic_dir) / "panel.jsonl", PINNED_INPUTS["semantic_panel"], "semantic-math-001")}
    worst = 0
    for t in tasks:
        names = {k: f"{arm}.{t}.{k}" for k in ("primary.jsonl", "repeat.jsonl", "meta.json")}
        meta = read_json(base / names["meta.json"])
        process_file = meta.get("process_file")
        if process_file not in (f"{arm}.{t}.process.json", f"{arm}.both.process.json"):
            raise AssertionError("task metadata does not bind a valid immutable process manifest")
        proc_path = base / process_file
        process = read_json(proc_path)
        binding = process_binding_errors(plan, plan_sha, arm, t, a.runtime_profile, spec, process, meta)
        if prec == "w4" and reg.get("acceptance_kind") == dw.KIND:
            binding += derived_bias_errors(process, reg)
        v = validate_task(plan, plan_sha, arm, t, a.runtime_profile, meta, process, jb.read_jsonl(base / names["primary.jsonl"]),
                          jb.read_jsonl(base / names["repeat.jsonl"]), gold, decode, param_sha, artifact_sha)
        v["errors"] = (binding + v["errors"])[:50]
        v["n_errors"] += len(binding)
        v["eligible"] = bool(v["eligible"] and not binding)
        v.update(run_id=RUN_ID, kind="arm_task_validation", arm=arm, task=t, profile=a.runtime_profile, plan_sha256=plan_sha, profile_sha256=spec["_sha256"], files_dir=str(base),
                 primary_file=names["primary.jsonl"], repeat_file=names["repeat.jsonl"], meta_file=names["meta.json"], process_file=proc_path.name,
                 files={n: jb.sha256_file(base / n) for n in (*names.values(), proc_path.name)}, observed_profile=process.get("observed_profile"),
                 artifact_sha256=artifact_sha, param_sha256=param_sha, script_sha256=jb.sha256_file(__file__), created_unix=time.time(), source="own")
        write_record(R / "validation" / a.runtime_profile / f"{arm}.{t}.json", v)
        emit("arm_task_validated", arm=arm, task=t, eligible=v["eligible"], repeats_exact=v["repeats_exact"], n_errors=v["n_errors"])
        worst = max(worst, 0 if v["eligible"] else 2)
    return worst


# =========================================================================== adoption of the old semantic-math outputs (provenance adapter; creates references only)
def derive_old_profile(splan: dict, meta: dict, plan: dict) -> dict:
    """The observed-profile fields that an OLD semantic-math run record can PROVE (nothing is assumed for the rest)."""
    rt, info = meta["runtime"], meta["transformers_backend"]
    gc = dict(info["effective_generation_config"])
    gc.pop("max_new_tokens", None)
    return {"python": rt["python"], "torch": rt["versions"]["torch"], "transformers": rt["versions"]["transformers"], "torch_cuda": rt["torch_cuda"], "gpu": rt["gpu"],
            "cudnn_version": rt["cudnn_version"], "nvidia_smi": rt["nvidia_smi"], "sdpa_backend_flags": rt["sdpa_backend_flags"], "tf32": rt["tf32"],
            "attn_implementation": info["attn_implementation"], "dtype": "bfloat16" if info["model_dtype"] == "torch.bfloat16" else info["model_dtype"],
            "generation_config": gc, "batch_size": splan["settings"]["batch_size"], "seed": splan["settings"]["seed"],
            "tokenizer_files_sha256": {n: h for n, h in splan["original_model"]["file_sha256"].items() if not n.endswith(".safetensors")}}


def adoption_errors(plan: dict, splan: dict, metas: dict, spec: dict) -> list:
    """Exact equivalence of an old semantic pair with THIS evaluation's math task: same frozen items, EOS, settings, artifact hashes and every profile field."""
    errs = []
    if splan["math_items"] != plan["math_items"]:
        errs.append("math items differ from the semantic plan")
    if splan["eos"] != plan["eos"] or splan["original_model"]["file_sha256"] != plan["artifacts"]["original"]["file_sha256"] \
            or splan["candidate2"]["output_file_sha256"] != plan["artifacts"]["candidate2"]["file_sha256"] or splan["candidate2"]["edited_param_sha256"] != PARAM_SHA["candidate2"]:
        errs.append("EOS ids / model / candidate2 artifact hashes differ")
    s = splan["settings"]
    if (s["backend"], s["attn_implementation"], s["dtype"], s["batch_size"], s["seed"], s["greedy"], s["math_max_new_tokens"], s["max_model_len"], s["math_repeat"]) \
            != ("transformers", "sdpa", "bfloat16", 1, SEED, True, CAP["math"], MAX_LEN, REPEAT["math"]):
        errs.append("generation / runtime settings differ")
    if spec.get("adoptable") is not True:
        errs.append("the runtime profile is not declared adoptable by root")
    derived = [derive_old_profile(splan, metas[k], plan) for k in ("original", "candidate")]
    if sm.runtime_fingerprint(metas["original"]["runtime"]) != sm.runtime_fingerprint(metas["candidate"]["runtime"]):
        errs.append("old original / candidate runtimes differ")
    for d in derived:
        errs += profile_mismatches(d, spec, False)
    # Historical files without observed cache and deterministic settings cannot be made eligible by sparse expectations.
    return errs


def do_adopt_math(a) -> int:
    R, S = Path(a.run_dir), Path(a.semantic_dir)
    plan, plan_sha = load_plan(R, a.expect_plan_sha256)
    if plan.get("derived_w4_references"):
        raise AssertionError("NEW derived W4 plan requires matched-profile BF16 replay; historical adoption is disabled")
    spec = load_profile(R, a.runtime_profile)
    splan = read_json(S / "prepared.json")
    if jb.sha256_file(S / "prepared.json") != PINNED_INPUTS["semantic_prepared"] or jb.sha256_file(S / "panel.jsonl") != PINNED_INPUTS["semantic_panel"]:
        raise AssertionError("semantic run directory differs from the pins")
    panel = jb.read_jsonl(S / "panel.jsonl")
    gold = {r["problem_id"]: fr.parse_numeric(r["gold"])[0] for r in panel}
    metas = {"original": read_json(S / "original_meta.json"), "candidate": read_json(S / "candidate_meta.json")}
    files = {n: jb.read_jsonl(S / n) for n in sm.MATH_FILES}
    integrity = sm.validate_outputs(splan, jb.sha256_file(S / "prepared.json"), metas, files, gold, splan["candidate2"]["edited_param_sha256"])   # strict raw validation
    errs = adoption_errors(plan, splan, metas, spec) + ([] if integrity["integrity_passed"] else ["old outputs failed integrity / exact repeats"])
    jb._raise_if(errs, "adoption of the semantic-math outputs")
    for arm, prefix in (("original_bf16", "original"), ("candidate2_bf16", "candidate")):
        names = {"primary_file": f"{prefix}_math.jsonl", "repeat_file": f"{prefix}_math_repeat.jsonl", "meta_file": f"{prefix}_meta.json"}
        rec = {"run_id": RUN_ID, "kind": "arm_task_validation", "source": "adopted_reference", "arm": arm, "task": "math", "profile": a.runtime_profile, "plan_sha256": plan_sha,
               "eligible": True, "errors": [], "files_dir": str(S), **names, "process_file": None,
               "files": {n: jb.sha256_file(S / n) for n in set(sm.MATH_FILES) | {"prepared.json", "panel.jsonl", "original_meta.json", "candidate_meta.json"}},
               "profile_sha256": spec["_sha256"], "script_sha256": jb.sha256_file(__file__),
               "artifact_sha256": sha_json(plan["artifacts"][ARMS[arm][0]]), "param_sha256": plan["artifacts"][ARMS[arm][0]]["param_sha256"],
               "semantic_plan_sha256": jb.sha256_file(S / "prepared.json"), "integrity": integrity, "runtime_fingerprint": sm.runtime_fingerprint(metas[prefix]["runtime"]),
               "observed_profile": derive_old_profile(splan, metas[prefix], plan), "repeats_exact": True, "counts": {k: len(files[names[k]]) for k in ("primary_file", "repeat_file")},
               "note": "reference to the original semantic-math-001 records; complete current runtime evidence is required; absent evidence requires replay",
               "created_unix": time.time()}
        write_record(R / "validation" / a.runtime_profile / f"{arm}.math.json", rec)
    emit("math_adopted", profile=a.runtime_profile, arms=["original_bf16", "candidate2_bf16"])
    return 0


# =========================================================================== phase: summarize
def need(run_dir, profile, arms, tasks) -> tuple:
    got, pending = {}, []
    for arm in arms:
        for t in tasks:
            v = load_validated(run_dir, profile, arm, t)
            if v is None:
                pending.append(f"{arm}:{t}")
            else:
                got[(arm, t)] = v
    return got, pending


def cost_of(v: dict) -> dict:
    m, p = v.get("meta"), v.get("process")
    if not m:
        return {"source": "adopted reference: costs live in the original semantic-math-001 meta"}
    return {"phases": m.get("phases"), "tokens": m.get("tokens"), "load_seconds": (p or {}).get("backend_info", {}).get("load_total_seconds"),
            "note": "repeat / profiler / cache-observation overhead are separate phases or one-off; no speed claim from bit width or incomparable profiles"}


def runtime_gate(got: dict, arms: list, same_precision: bool, tasks=TASKS) -> list:
    # Separate math processes must not be hidden behind judge observations.
    profs, missing = {}, []
    for arm in arms:
        for task in tasks:
            value = got.get((arm, task))
            if not value or not value["validation"].get("observed_profile"):
                missing.append(f"{arm}:{task}")
            else:
                profs[f"{arm}:{task}"] = value["validation"]["observed_profile"]
                missing.extend(f"{arm}:{task}: {e}" for e in profile_evidence_errors(profs[f"{arm}:{task}"], ARMS[arm][1] == "w4"))
    return [f"missing/incomplete observed profile: {m}" for m in missing] + comparable(profs, same_precision)


def gated_section(got, arms, tasks, same_precision, calculate, lineage=None):
    mism = runtime_gate(got, arms, same_precision, tasks)
    if mism:
        return {"status": "RUNTIME_MISMATCH", "runtime_mismatches": mism}
    if lineage:
        return {"status": "LINEAGE_MISMATCH", "lineage_mismatches": lineage}
    return {"status": "COMPLETE", **calculate()}


def section_complete(value):
    if isinstance(value, dict):
        if "pending" in value or value.get("status") in ("PENDING", "RUNTIME_MISMATCH", "LINEAGE_MISMATCH"):
            return False
        return all(section_complete(v) for v in value.values())
    if isinstance(value, list):
        return all(section_complete(v) for v in value)
    return True


def finalize_summary(out):
    ready = out.get("primary", {}).get("status") == "COMPLETE"
    complete = ready and all(section_complete(out.get(k, {})) for k in ("original_context", "control_w4", "bf16_to_w4", "control_compression", "math"))
    out.update(primary_ready=ready, full_complete=complete,
               status="COMPLETE" if complete else "PRIMARY_READY" if ready else out.get("primary", {}).get("status", "PENDING"))
    return out


def summarize_bf16_control(run_dir, profile: str, qids_j: list, qids_m: list) -> dict:
    arms = ["candidate2_bf16", "control_bf16"]
    got, pending = need(run_dir, profile, arms, ("judge",))
    out = {"comparison": "bf16-control", "profile": profile,
           "caveats": ["reused evaluation panels", "unequal optimisation cost (ridge search vs 17-fit/3,400-step control)",
                       "a control training/implementation failure is inconclusive, never a zero comparator"]}
    if pending:
        return {**out, "status": "PENDING", "pending": pending, "primary_ready": False, "full_complete": False}
    idx = ja.resample_indices(len(qids_j), SEED, DRAWS)
    rows = lambda data, arm, task="judge": data[(arm, task)]["rows"]["primary"]
    out["primary"] = gated_section(got, arms, ("judge",), True,
        lambda: {"candidate2_minus_control": bf16_primary(rows(got, arms[0]), rows(got, arms[1]), qids_j, idx)})
    context, pending = need(run_dir, profile, ("original_bf16",), ("judge",))
    out["original_context"] = {"status": "PENDING", "pending": pending} if pending else gated_section({**context, **got}, ["original_bf16"] + arms, ("judge",), True,
        lambda: {"candidate2_minus_original": judge_pair(rows(context, "original_bf16"), rows(got, arms[0]), qids_j, idx),
                 "control_minus_original": judge_pair(rows(context, "original_bf16"), rows(got, arms[1]), qids_j, idx)})
    ma = ["original_bf16"] + arms
    gm, pending = need(run_dir, profile, ma, ("math",))
    out["math"] = {"status": "PENDING", "pending": pending} if pending else gated_section(gm, ma, ("math",), True,
        lambda: {"candidate2_vs_original": math_pair(rows(gm, ma[0], "math"), rows(gm, ma[1], "math"), qids_m, True),
                 "control_vs_original": math_pair(rows(gm, ma[0], "math"), rows(gm, ma[2], "math"), qids_m, True),
                 "candidate2_vs_control_secondary": math_pair(rows(gm, ma[2], "math"), rows(gm, ma[1], "math"), qids_m, True)})
    out["costs"] = {f"{k[0]}:{k[1]}": cost_of(v) for k, v in {**got, **context, **gm}.items()}
    return finalize_summary(out)


def summarize_w4(run_dir, profile: str, qids_j: list, qids_m: list) -> dict:
    arms = ["original_w4", "candidate2_w4"]
    out = {"comparison": "w4-survival", "profile": profile,
           "caveats": ["BF16 outcomes of other runtime profiles are never subtracted from these W4 outcomes", "not a speed claim; effective storage from accepted quantization manifests"]}
    got, pending = need(run_dir, profile, arms, ("judge",))
    if pending:
        return {**out, "status": "PENDING", "pending": pending, "primary_ready": False, "full_complete": False}
    reg = {arm: read_json(Path(run_dir) / "w4_registry" / f"{arm}.json") for arm in ("original_w4", "candidate2_w4", "control_w4")
           if (Path(run_dir) / "w4_registry" / f"{arm}.json").is_file()}
    lineage = lambda selected: w4_common_mismatches({arm: reg[arm] for arm in selected if arm in reg})
    idx = ja.resample_indices(len(qids_j), SEED, DRAWS)
    rows = lambda data, arm, task="judge": data[(arm, task)]["rows"]["primary"]
    def primary():
        pair = judge_pair(rows(got, arms[0]), rows(got, arms[1]), qids_j, idx)
        return {"candidate2_w4_minus_original_w4": {**pair, "gate": judge_gate(pair, True)}}
    out["primary"] = gated_section(got, arms, ("judge",), True, primary, lineage(arms))
    cg, pending = need(run_dir, profile, ("control_w4",), ("judge",))
    out["control_w4"] = {"status": "PENDING", "pending": pending} if pending else gated_section({**got, **cg}, arms + ["control_w4"], ("judge",), True,
        lambda: {"candidate2_vs_control": judge_pair(rows(cg, "control_w4"), rows(got, arms[1]), qids_j, idx),
                 "control_vs_original": judge_pair(rows(got, arms[0]), rows(cg, "control_w4"), qids_j, idx)}, lineage(arms + ["control_w4"]))
    ba = ["original_bf16", "candidate2_bf16"]
    bf, pending = need(run_dir, profile, ba, ("judge",))
    out["bf16_to_w4"] = {"status": "PENDING", "pending": pending} if pending else gated_section({**got, **bf}, arms + ba, ("judge",), False,
        lambda: {"original": transitions(rows(bf, ba[0]), rows(got, arms[0]), qids_j),
                 "candidate2": transitions(rows(bf, ba[1]), rows(got, arms[1]), qids_j),
                 "difference_in_differences": did(rows(got, arms[1]), rows(got, arms[0]), rows(bf, ba[1]), rows(bf, ba[0]), qids_j, idx)}, lineage(arms))
    ca = ["original_bf16", "control_bf16", "original_w4", "control_w4"]
    control, pending = need(run_dir, profile, ca, ("judge",))
    out["control_compression"] = {"status": "PENDING", "pending": pending} if pending else gated_section(control, ca, ("judge",), False,
        lambda: {"original": transitions(rows(control, ca[0]), rows(control, ca[2]), qids_j),
                 "control": transitions(rows(control, ca[1]), rows(control, ca[3]), qids_j),
                 "control_difference_in_differences": did(rows(control, ca[3]), rows(control, ca[2]), rows(control, ca[1]), rows(control, ca[0]), qids_j, idx)}, lineage(["original_w4", "control_w4"]))
    ma = arms + ["control_w4"]
    gm, pending = need(run_dir, profile, ma, ("math",))
    out["math"] = {"status": "PENDING", "pending": pending} if pending else gated_section(gm, ma, ("math",), True,
        lambda: {"candidate2_vs_original": math_pair(rows(gm, ma[0], "math"), rows(gm, ma[1], "math"), qids_m, True),
                 "control_vs_original": math_pair(rows(gm, ma[0], "math"), rows(gm, ma[2], "math"), qids_m, True),
                 "candidate2_vs_control_secondary": math_pair(rows(gm, ma[2], "math"), rows(gm, ma[1], "math"), qids_m, True)}, lineage(ma))
    out["storage"] = {k: v["storage"] for k, v in reg.items()}
    out["costs"] = {f"{k[0]}:{k[1]}": cost_of(v) for k, v in {**got, **cg, **bf, **control, **gm}.items()}
    return finalize_summary(out)

def question_ids(plan: dict) -> tuple:
    return (sorted({i["problem_id"] for i in plan["judge_items"]}, key=[i["problem_id"] for i in plan["judge_items"]].index),
            [i["problem_id"] for i in plan["math_items"]])


def do_summarize(a) -> int:
    R = Path(a.run_dir)
    plan, plan_sha = load_plan(R, a.expect_plan_sha256)
    qj, qm = question_ids(plan)
    parts = {}
    if a.comparison in ("bf16-control", "full"):
        parts["bf16_control"] = summarize_bf16_control(R, a.control_profile or a.profile, qj, qm)
    if a.comparison in ("w4-survival", "full"):
        parts["w4_survival"] = summarize_w4(R, a.profile, qj, qm)
    summary = {"run_id": RUN_ID, "kind": "eval_summary", "comparison": a.comparison, "plan_sha256": plan_sha, "created_unix": time.time(), **parts,
               "primary_ready": all(v.get("primary_ready") for v in parts.values()), "full_complete": all(v.get("full_complete") for v in parts.values()),
               "status": "COMPLETE" if all(v.get("full_complete") for v in parts.values()) else "PRIMARY_READY" if all(v.get("primary_ready") for v in parts.values()) else "PENDING_OR_MISMATCH",
               "note": "outcomes only: no fitting, threshold selection, parser change or artifact edit; root independently recomputes counts, joins, bootstrap and gates"}
    sha = write_record(R / "summaries" / f"{a.comparison}.{a.profile}.json", summary)
    emit("summarized", comparison=a.comparison, sha256=sha, status={k: v.get("status") for k, v in parts.items()})
    return 0


# =========================================================================== CLI
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    for n in ("fresh-dir", "semantic-dir", "base-manifest", "model-dir", "cand-materialization", "cand-dir", "control-run-dir", "control-dir", "run-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--control-verification", help="root's independent verification record (hash is bound; the prepare step also verifies the control itself)")
    s.add_argument("--profile", action="append", help="NAME=profile.json (repeatable)")
    s.add_argument("--derived-reference", action="append", help="ARM=PATH@EXPECTED_SHA256; supply all three corrected arm references for a NEW derived plan")
    s = sub.add_parser("register-profile")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--spec", required=True)
    s.add_argument("--expect-plan-sha256")
    s = sub.add_parser("register-derived-w4")
    for n in ("run-dir", "arm", "reference", "expect-reference-sha256", "expect-plan-sha256"):
        s.add_argument("--" + n, required=True)
    s = sub.add_parser("register-w4")
    for n in ("run-dir", "arm", "quantize-dir", "reload-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--expect-plan-sha256")
    s = sub.add_parser("run-arm")
    for n in ("run-dir", "arm", "runtime-profile", "model-dir", "tokenizer-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--task", choices=("judge", "math", "both"), required=True)
    s.add_argument("--fresh-dir", help="sealed judge-fresh-001 run dir (needed for the judge task)")
    s.add_argument("--semantic-dir", help="sealed semantic-math-001 run dir (needed for the math task)")
    s.add_argument("--expect-plan-sha256")
    s = sub.add_parser("validate-arm")
    for n in ("run-dir", "arm", "runtime-profile", "tokenizer-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--task", choices=("judge", "math", "both"), required=True)
    s.add_argument("--semantic-dir", help="needed to validate the math task (exact gold)")
    s.add_argument("--expect-plan-sha256")
    s = sub.add_parser("adopt-math")
    for n in ("run-dir", "runtime-profile", "semantic-dir"):
        s.add_argument("--" + n, required=True)
    s.add_argument("--expect-plan-sha256")
    s = sub.add_parser("summarize")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--comparison", choices=("bf16-control", "w4-survival", "full"), required=True)
    s.add_argument("--profile", required=True, help="runtime profile of the W4 comparison (and of bf16-control unless --control-profile)")
    s.add_argument("--control-profile", help="profile of the BF16-control comparison (e.g. the old HPC profile) when it differs")
    s.add_argument("--expect-plan-sha256")
    a = p.parse_args(argv)
    if a.cmd == "run-arm":
        if a.arm not in ARMS:
            p.error(f"--arm must be one of {sorted(ARMS)}")
        if a.task in ("judge", "both") and not a.fresh_dir or a.task in ("math", "both") and not a.semantic_dir:
            p.error("--fresh-dir is required for the judge task and --semantic-dir for the math task")
    if a.cmd in ("validate-arm", "register-w4", "register-derived-w4") and a.arm not in ARMS:
        p.error(f"--arm must be one of {sorted(ARMS)}")
    if a.cmd == "validate-arm" and a.task in ("math", "both") and not a.semantic_dir:
        p.error("--semantic-dir is required to validate the math task")
    return {"prepare": do_prepare, "register-profile": do_register_profile, "register-w4": do_register_w4, "run-arm": do_run_arm, "validate-arm": do_validate_arm,
            "register-derived-w4": do_register_derived_w4, "adopt-math": do_adopt_math, "summarize": do_summarize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
