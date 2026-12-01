"""causal-restoration-001: does restoring ONE late down_proj's BF16 weights, for ONE token row, at the SAME student
input, restore a wrong next-token decision beyond a matched dense-kernel control? (Astra spec; oracle-style diagnosis.)

No checkpoint is modified or serialized; no adapter/state is added; hooks live only for one request each.
Subcommands (all inputs explicit; run-dir files are written with 'x', never overwritten):
  prepare    CPU. Freeze probes.json (20 probes, full original token ids, comparators) BEFORE any outcome.
  student    INT4 native engine: NATIVE / SHAM / DENSE_Q / RESTORE_BF16 per probe x layer 24..35 (+ 2nd target pass).
  bf16       SEPARATE process, BF16 engine: the same 20 full-sequence probes once, unchanged.
  summarize  CPU. Join request logs and apply the frozen go/no-go rules.
Usage sketch (--run-dir is created by `prepare`):
  python causal_restoration_001.py prepare --plan plan.json --int4-logprobs cap_int4/logprobs.json --run-dir RUN
  python causal_restoration_001.py student --evaluate-src-dir SRC --manifest M --probes RUN/probes.json --run-dir RUN \
      --int4-dir INT4 --bf16-dir BF16 --int4-verification-report v4.json --bf16-verification-report v16.json
  python causal_restoration_001.py bf16 --evaluate-src-dir SRC --manifest M --probes RUN/probes.json --run-dir RUN \
      --bf16-verification-report v16.json
  python causal_restoration_001.py summarize --probes RUN/probes.json --run-dir RUN
UNRESOLVED API CHECKS (documented, not assumed verified): vLLM 0.8.5 V0 forward-hook output convention for down_proj
((tensor, bias) tuple vs tensor; handled both, bias asserted None); prompt_logprobs Logprob.rank semantics; whether
cuBLAS/Marlin results for a row are independent of other rows' values (the comparator-query consistency check measures
this); bf16 F.linear on a [1,K] row vs the engine's batched GEMM (DENSE_Q/RESTORE share the identical op, by design).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canonical_gptq as cg  # noqa: E402
import diagnostic_001 as d1  # noqa: E402
from common import (env_info, load_preserved_evaluate, require_new_dir, sha256_bytes, sha256_file,  # noqa: E402
                    sha256_ids, sha256_text, to_jsonable, write_new_json)

RUN_ID = "causal-restoration-001"
PLAN_SHA = "e32f23647496be5fa0c6f7425695e935cd86d3ed5e2cbac04763ecfa31dc4c7b"
TARGET_SPEC = {3217: 364, 556: 358, 6211: 358, 4289: 337}   # example number -> frozen target_position (correct token '3')
GUARD_NUMBERS = [3307, 1945, 926, 3628, 1657, 4315]
LAYERS = list(range(24, 36))
ARMS = ("SHAM", "DENSE_Q", "RESTORE_BF16")
MAX_SEQ_TOKENS = 440
SEED = 295
TOP_K = 10


# =========================================================================== pure helpers (CPU-testable)
def row_sha(t) -> str:
    return sha256_bytes(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())


def entry_digest(entry) -> str:
    """Exact digest of a returned prompt_logprobs entry {token_id: Logprob}: ids, bit-exact logprobs, ranks."""
    items = sorted((int(t), float(lp.logprob).hex(), (None if lp.rank is None else int(lp.rank))) for t, lp in entry.items())
    return sha256_text(json.dumps(items))


def comparator_sequence(ids, p: int, comparator: int) -> list:
    """Clone of the FULL sequence with ONLY token p replaced (length, prefix[:p] and later tokens unchanged)."""
    if not (0 <= p < len(ids)):
        raise ValueError("position outside sequence")
    if int(comparator) == int(ids[p]):
        raise ValueError("comparator equals the teacher token")
    out = list(ids)
    out[p] = int(comparator)
    return out


def runtime_bf16_weight(codes_kn, scales_fp16, zeros, g_idx):
    """Canonical codes/zeros/g_idx decoded with the stored scales cast to runtime BF16; product in FP32; matrix cast to BF16."""
    sc = cg.scales_as_float32(scales_fp16, cg.SCALE_BF16)
    return cg.dequantize_oj(codes_kn, sc, zeros, g_idx).to(torch.bfloat16)


def rebuild_output(output, new):
    """Same container convention as the module returned (tuple with trailing bias slot, list, or bare tensor)."""
    if isinstance(output, tuple):
        return (new,) + tuple(output[1:])
    if isinstance(output, list):
        return [new] + list(output[1:])
    return new


def apply_arm(x, out, row: int, arm: str, weight=None):
    """x: down_proj input [T,K] (bf16); out: native output [T,N]. Returns (output tensor to use, info).
    NATIVE: unchanged. SHAM: clone + reinsert the SAME native row (no recompute). DENSE_Q/RESTORE_BF16: replace exactly
    one row with F.linear(x[row], weight) in BF16 (weight differs between the two arms and nothing else does)."""
    info = {"x_sha256": row_sha(x[row]), "y_native_sha256": row_sha(out[row])}
    if arm == "NATIVE":
        return out, info
    new = out.clone()
    if arm == "SHAM":
        new[row] = out[row].clone()
    elif arm in ("DENSE_Q", "RESTORE_BF16"):
        xr = x[row].detach().unsqueeze(0)
        if not (xr.dtype == weight.dtype == out.dtype == torch.bfloat16):
            raise AssertionError(f"F.linear dtypes must all be bf16: x {xr.dtype}, w {weight.dtype}, out {out.dtype}")
        y = torch.nn.functional.linear(xr, weight)
        if y.dtype != torch.bfloat16 or tuple(y.shape) != (1, out.shape[1]):
            raise AssertionError(f"unexpected F.linear result {y.dtype} {tuple(y.shape)}")
        new[row] = y[0]
    else:
        raise ValueError(arm)
    if not (torch.equal(new[:row], out[:row]) and torch.equal(new[row + 1:], out[row + 1:])):
        raise AssertionError("an output row other than the selected one changed")
    info.update(y_new_sha256=row_sha(new[row]), row_changed=not torch.equal(new[row], out[row]), other_rows_identical=True)
    return new, info


def make_row_hook(state: dict, row: int, n_tokens: int, arm: str, weight=None):
    """Forward hook for ONE down_proj and ONE request. Asserts bias None, exactly the expected prefill, one call."""
    def hook(module, args, output):
        state["calls"] += 1
        if state["calls"] != 1:
            return None
        x = args[0]
        out = output[0] if isinstance(output, (tuple, list)) else output
        if getattr(module, "bias", None) is not None or (isinstance(output, (tuple, list)) and len(output) > 1
                                                         and output[1] is not None):
            raise AssertionError("down_proj bias present: refusing to drop it")
        if x.shape[0] != n_tokens or out.shape[0] != n_tokens:
            raise AssertionError(f"hook saw {x.shape[0]}/{out.shape[0]} rows, expected one unchunked prefill of {n_tokens}")
        new, info = apply_arm(x, out, row, arm, weight)
        state["rec"] = info
        return None if arm == "NATIVE" else rebuild_output(output, new)
    return hook


def pick_guard_comparator(lp_record: dict, teacher: int) -> dict:
    """Highest-logprob NON-correct token in the ORIGINAL stored INT4 packet (tie: smaller token id)."""
    cands = [c for c in lp_record["top10"] if c["token_id"] != teacher]
    if not cands:
        raise ValueError("no non-correct candidate in stored top10")
    best = min(cands, key=lambda c: (-c["logprob"], c["token_id"]))
    return {"token_id": int(best["token_id"]), "logprob_int4_stored": best["logprob"]}


def build_probes(plan: dict, int4_lp: dict, targets=TARGET_SPEC, guard_numbers=GUARD_NUMBERS, expect_guard_rows=16,
                 teacher_text="3", max_tokens=MAX_SEQ_TOKENS) -> dict:
    """Freeze the probe manifest from the existing plan and stored INT4 packet. No outcome is consulted."""
    ex = {e["id"]: e for e in plan["examples"]}
    probes = []
    for n, pos in targets.items():
        ident = d1.eid(n)
        rows = [r for r in plan["rows"] if r["example_id"] == ident and r["kind"] == "numeric" and r["target_position"] == pos]
        if len(rows) != 1:
            raise AssertionError(f"{ident}: expected exactly one numeric row at target_position {pos}, found {len(rows)}")
        r, e, w = rows[0], ex[ident], rows[0].get("wrong_token") or {}
        if e["group"] != "T" or r["teacher_token"] != teacher_text or r["predictor_position"] != pos - 1:
            raise AssertionError(f"{ident}: target row does not match the frozen spec")
        if w.get("status") != "aligned_comparator" or w.get("wrong_token_id") is None or w["common_prefix_tokens"] < pos:
            raise AssertionError(f"{ident}: no aligned first-divergence comparator with agreeing prefix[:{pos}]")
        if e["token_ids"][pos] != r["teacher_token_id"] or w["wrong_token_id"] == r["teacher_token_id"]:
            raise AssertionError(f"{ident}: teacher/comparator ids inconsistent")
        probes.append({"probe_id": f"{n}:{pos}", "example_id": ident, "group": "T", "row": r["row"],
                       "target_position": pos, "predictor_position": pos - 1, "teacher_token_id": r["teacher_token_id"],
                       "teacher_token": r["teacher_token"], "comparator_token_id": int(w["wrong_token_id"]),
                       "comparator_source": "plan_original_wrong_token", "prefix_agreement_tokens": w["common_prefix_tokens"]})
    n_guard = 0
    for n in guard_numbers:
        ident = d1.eid(n)
        for r in plan["rows"]:
            if r["example_id"] != ident or r["kind"] != "numeric":
                continue
            rec = int4_lp["records"][r["row"]]
            if rec["row"] != r["row"] or rec["teacher_token_id"] != r["teacher_token_id"]:
                raise AssertionError(f"{ident}: stored INT4 packet row mismatch")
            c = pick_guard_comparator(rec, r["teacher_token_id"])
            if ex[ident]["group"] != "G" or ex[ident]["token_ids"][r["target_position"]] != r["teacher_token_id"]:
                raise AssertionError(f"{ident}: guard row inconsistent with plan")
            probes.append({"probe_id": f"{n}:{r['target_position']}", "example_id": ident, "group": "G", "row": r["row"],
                           "target_position": r["target_position"], "predictor_position": r["predictor_position"],
                           "teacher_token_id": r["teacher_token_id"], "teacher_token": r["teacher_token"],
                           "comparator_token_id": c["token_id"], "comparator_source": "int4_stored_top_non_correct",
                           "comparator_int4_stored_logprob": c["logprob_int4_stored"]})
            n_guard += 1
    if n_guard != expect_guard_rows:
        raise AssertionError(f"expected {expect_guard_rows} guard numeric rows, found {n_guard}")
    seqs = {}
    for ident in sorted({p["example_id"] for p in probes}):
        ids = [int(t) for t in ex[ident]["token_ids"]]
        if sha256_ids(ids) != ex[ident]["token_ids_sha256"]:
            raise AssertionError(f"{ident}: token id hash mismatch")
        if len(ids) > max_tokens:
            raise AssertionError(f"{ident}: {len(ids)} tokens > {max_tokens}")
        seqs[ident] = {"token_ids": ids, "token_ids_sha256": ex[ident]["token_ids_sha256"], "n_tokens": len(ids)}
    return {"run_id": RUN_ID, "probes": probes, "sequences": seqs, "layers": LAYERS, "arms": list(ARMS),
            "max_sequence_tokens_observed": max(s["n_tokens"] for s in seqs.values()),
            "frozen_note": "positions/comparators frozen from plan + stored INT4 packet before any intervention outcome"}


# ---- decision views and the frozen go/no-go rules --------------------------------------------------------------
def view(rec: dict) -> dict:
    """Decision summary of a main request record (uses actual returned top10 and vocabulary ranks only)."""
    d, teacher = rec["decision"], rec["teacher_token_id"]
    top = d["top10"]
    top1 = top[0]["token_id"] if top else None
    correct_top1 = top1 == teacher
    unique = bool(correct_top1 and (len(top) < 2 or top[1]["logprob"] < top[0]["logprob"]))
    alts = [c for c in top if c["token_id"] != teacher]
    best_alt = min(alts, key=lambda c: (-c["logprob"], c["token_id"])) if alts else None
    comp = rec.get("comparator") or {}
    measured = comp.get("logprob") is not None and comp.get("source") != "unmeasured" and comp.get("query_consistent") is not False
    return {"teacher_logprob": d["teacher_logprob"], "teacher_rank_vocab": d["teacher_rank_vocab"], "top1_id": top1,
            "correct_top1": correct_top1, "correct_unique_top1": unique,
            "margin_vs_alt": (d["teacher_logprob"] - best_alt["logprob"]) if best_alt else None,
            "strongest_alt_id": best_alt["token_id"] if best_alt else None,
            "margin_vs_comparator": (d["teacher_logprob"] - comp["logprob"]) if measured else None,
            "comparator_source": comp.get("source"), "digest": rec["entry_digest"]}


def _idx(records):
    return {(r["pass"], r["probe_id"], r["arm"], r["layer"]): r for r in records if r["kind"] == "main"}


def repeat_signature(rec: dict, query: dict = None) -> tuple:
    """Everything that must repeat across passes: the main entry digest, the actually measured fixed comparator
    (logprob, vocab rank, source, query consistency), the resulting margin, and -- when the comparator was measured by an
    extra request -- that comparator_query record's own entry digest (joined by the main key; main records do not carry it)."""
    c = rec.get("comparator") or {}
    return (rec["entry_digest"], c.get("source"), c.get("logprob"), c.get("rank_vocab"), c.get("query_consistent"),
            view(rec)["margin_vs_comparator"], None if query is None else query["entry_digest"])


def expected_main_keys(probes: dict, layers=LAYERS):
    """Exact MAIN request keys: student pass 1 (all probes) + pass 2 (targets): NATIVE per probe, 3 arms x layers per probe;
    BF16: one per probe."""
    student = set()
    for pass_no, only_group in ((1, None), (2, "T")):
        for p in probes["probes"]:
            if only_group and p["group"] != only_group:
                continue
            student.add((pass_no, p["probe_id"], "NATIVE", None))
            student.update((pass_no, p["probe_id"], arm, L) for L in layers for arm in ARMS)
    return student, {p["probe_id"] for p in probes["probes"]}


def validate_run_integrity(probes, student, bf16, smeta, bmeta, probes_sha, layers=LAYERS) -> dict:
    """Refuse to summarize an incomplete/duplicated/mixed run. Raises ValueError listing every problem."""
    from collections import Counter
    bad = []
    for name, m in (("student_meta", smeta), ("bf16_meta", bmeta)):
        if m.get("completed") is not True:
            bad.append(f"{name}.completed is not true")
        if m.get("probes_sha256") != probes_sha:
            bad.append(f"{name}.probes_sha256 != actual probes file")
        if m.get("run_id") != RUN_ID:
            bad.append(f"{name}.run_id != {RUN_ID}")
    for name, recs, phase in (("student", student, "student"), ("bf16", bf16, "bf16")):
        for r in recs:
            if r.get("phase") != phase or r.get("run_id") != RUN_ID or r.get("kind") not in ("main", "comparator_query"):
                bad.append(f"{name} log contains a record with phase/run_id/kind {r.get('phase')}/{r.get('run_id')}/{r.get('kind')}")
                break
    exp_s, exp_b = expected_main_keys(probes, layers)
    keyed = lambda recs, kind: [(r["pass"], r["probe_id"], r["arm"], r["layer"]) for r in recs if r.get("kind") == kind]  # noqa: E731
    s_main, s_query = keyed(student, "main"), keyed(student, "comparator_query")
    b_main = [k[1] for k in keyed(bf16, "main")]
    b_query = [k[1] for k in keyed(bf16, "comparator_query")]
    for label, got, exp in (("student", s_main, exp_s), ("bf16", b_main, exp_b)):
        cnt = Counter(got)
        dup, missing, extra = [k for k, c in cnt.items() if c > 1], sorted(exp - set(cnt), key=str), sorted(set(cnt) - exp, key=str)
        for what, items in (("duplicate", dup), ("missing", missing), ("extra", extra)):
            if items:
                bad.append(f"{label} {what} main keys ({len(items)}): {items[:3]}")
    if any(c > 1 for c in Counter(s_query).values()) or any(c > 1 for c in Counter(b_query).values()):
        bad.append("duplicate comparator_query records")
    if set(s_query) - set(s_main) or set(b_query) - set(b_main):
        bad.append("comparator_query record without a main request")
    # same code identity for both captures: nonempty and equal script / evaluate.py hashes
    for field in ("script_sha256", "evaluate_py_sha256"):
        sv, bv = smeta.get(field), bmeta.get(field)
        if not sv or not bv or sv != bv:
            bad.append(f"{field} empty or different between student_meta and bf16_meta")
    # recorded resource counters must match the records actually present (main vs extra query requests)
    for name, m, n_main, n_query in (("student_meta", smeta, len(s_main), len(s_query)),
                                     ("bf16_meta", bmeta, len(b_main), len(b_query))):
        res = m.get("resources") or {}
        if res.get("student_requests") != n_main:
            bad.append(f"{name}.resources.student_requests {res.get('student_requests')} != {n_main} main records")
        if res.get("comparator_query_requests") != n_query:
            bad.append(f"{name}.resources.comparator_query_requests {res.get('comparator_query_requests')} != {n_query} query records")
    # partner rule: a main whose comparator source is comparator_query has exactly one query at its key, and conversely
    b_query_keys = keyed(bf16, "comparator_query")   # full (pass, probe_id, arm, layer) keys; b_query above is probe ids only
    for name, recs, queries in (("student", student, s_query), ("bf16", bf16, b_query_keys)):
        want = Counter((r["pass"], r["probe_id"], r["arm"], r["layer"]) for r in recs
                       if r.get("kind") == "main" and (r.get("comparator") or {}).get("source") == "comparator_query")
        have = Counter(queries)
        if want != have:
            lacking, orphan = sorted((want - have).keys(), key=str), sorted((have - want).keys(), key=str)
            if lacking:
                bad.append(f"{name}: {len(lacking)} main record(s) with comparator.source=comparator_query lack their single query partner: {lacking[:3]}")
            if orphan:
                bad.append(f"{name}: {len(orphan)} comparator_query record(s) whose main is not comparator_query-sourced: {orphan[:3]}")
    if bad:
        raise ValueError("run integrity check failed: " + "; ".join(bad))
    return {"student_main": len(s_main), "bf16_main": len(b_main), "student_comparator_queries": len(s_query),
            "bf16_comparator_queries": len(b_query), "expected_student_main": len(exp_s), "expected_bf16_main": len(exp_b)}


def eval_arm_set(I, pass_no, probe_id, L, Q=None):
    """Evaluate one probe x layer in one pass. Returns dict of flags/views or None if any record is missing.
    Q: comparator_query records keyed like I (joined into the repeat signature)."""
    Q = Q or {}
    keys = {"native": (pass_no, probe_id, "NATIVE", None), "sham": (pass_no, probe_id, "SHAM", L),
            "dense": (pass_no, probe_id, "DENSE_Q", L), "restore": (pass_no, probe_id, "RESTORE_BF16", L)}
    if any(k not in I for k in keys.values()):
        return None
    R = {n: I[k] for n, k in keys.items()}
    V = {n: view(r) for n, r in R.items()}
    nat_loc = R["native"]["locality"][str(L)]
    inputs_equal = all(R[n]["locality"][str(L)]["x_sha256"] == nat_loc["x_sha256"]
                       and R[n]["locality"][str(L)]["y_native_sha256"] == nat_loc["y_native_sha256"]
                       for n in ("sham", "dense", "restore"))
    comp_ok = all((R[n].get("comparator") or {}).get("query_consistent") is not False for n in R)
    locality_ok = all(R[n]["locality"][str(L)].get("other_rows_identical") for n in ("sham", "dense", "restore"))
    sham_ok = bool(V["sham"]["digest"] == V["native"]["digest"] and R["sham"]["locality"][str(L)]["y_new_sha256"] == nat_loc["y_native_sha256"])
    return {"views": V, "inputs_equal": inputs_equal, "locality_ok": locality_ok, "sham_ok": sham_ok,
            "comparator_queries_consistent": comp_ok,
            "digests": {n: V[n]["digest"] for n in V},
            "signatures": {n: repeat_signature(R[n], Q.get(keys[n])) for n in R},
            "comparators": {n: repeat_signature(R[n], Q.get(keys[n]))[1:] for n in R}}


def rescue_flags(E, bf16_view):
    V = E["views"]
    mc, ma = V["restore"]["margin_vs_comparator"], V["restore"]["margin_vs_alt"]
    # unique top1 AND strictly positive MEASURED margins vs the comparator and the strongest returned alternative
    restore_rescue = bool(V["restore"]["correct_unique_top1"] and mc is not None and mc > 0 and ma is not None and ma > 0)
    dense_wrong = not V["dense"]["correct_top1"]
    native_wrong = not V["native"]["correct_top1"]
    bf16_correct = bool(bf16_view and bf16_view["correct_top1"])
    valid = bool(native_wrong and bf16_correct and E["sham_ok"] and E["inputs_equal"] and E["locality_ok"]
                 and E["comparator_queries_consistent"] and restore_rescue and dense_wrong)
    return {"native_wrong": native_wrong, "bf16_correct": bf16_correct, "restore_rescue": restore_rescue,
            "dense_wrong": dense_wrong, "kernel_rounding_confounded": bool(restore_rescue and not dense_wrong),
            "valid": valid}


def build_summary(probes: dict, student: list, bf16: list, layers=LAYERS) -> dict:
    I, B = _idx(student), {r["probe_id"]: r for r in bf16 if r["kind"] == "main"}
    Q = {(r["pass"], r["probe_id"], r["arm"], r["layer"]): r for r in student if r["kind"] == "comparator_query"}
    targets = [p for p in probes["probes"] if p["group"] == "T"]
    guards = [p for p in probes["probes"] if p["group"] == "G"]
    out_targets, comps = {}, {L: {"valid_reproduced_rescues": 0, "rescued_targets": [], "guards_lost_correct_top1": [],
                                   "guards_unverified": [], "guards_native_now_wrong": [], "dense_control_changes": [],
                                   "targets": {}} for L in layers}
    for t in targets:
        pid = t["probe_id"]
        bv = view(B[pid]) if pid in B else None
        nat1 = I.get((1, pid, "NATIVE", None))
        out_targets[pid] = {"bf16": bv, "native_pass1": view(nat1) if nat1 else None,
                            "bf16_valid_for_go": bool(bv and bv["correct_top1"])}
        for L in layers:
            e1, e2 = eval_arm_set(I, 1, pid, L, Q), eval_arm_set(I, 2, pid, L, Q)
            if e1 is None or e2 is None:
                comps[L]["targets"][pid] = {"missing_records": True}
                continue
            f1, f2 = rescue_flags(e1, bv), rescue_flags(e2, bv)
            identical = e1["signatures"] == e2["signatures"]   # entry digest + measured comparator logprob/margin/consistency
            reproduced = bool(f1["valid"] and f2["valid"] and identical)
            comps[L]["targets"][pid] = {
                "pass1": f1, "pass2": f2, "probability_identical_across_passes": identical,
                "entry_digests_identical_across_passes": e1["digests"] == e2["digests"],
                "comparator_identical_across_passes": e1["comparators"] == e2["comparators"],
                "valid_reproduced_rescue": reproduced,
                "label": ("valid_reproduced_local_rescue" if reproduced else
                          "kernel_rounding_confounded" if f1["kernel_rounding_confounded"] else
                          "nonreproducible_or_invalid"),
                "teacher_logprob": {n: e1["views"][n]["teacher_logprob"] for n in e1["views"]},
                "margin_vs_comparator_pass1": {n: e1["views"][n]["margin_vs_comparator"] for n in e1["views"]}}
            if reproduced:
                comps[L]["valid_reproduced_rescues"] += 1
                comps[L]["rescued_targets"].append(pid)
    guard_rows = {}
    for L in layers:
        worst = None
        for g in guards:
            E = eval_arm_set(I, 1, g["probe_id"], L, Q)
            if E is None:
                comps[L]["guards_unverified"].append(g["probe_id"])
                continue
            V = E["views"]
            if not V["native"]["correct_top1"]:   # all 16 guards were correct in the original packet: now-wrong => baseline unverified
                comps[L]["guards_native_now_wrong"].append(g["probe_id"])
            lost = bool(V["native"]["correct_top1"] and not V["restore"]["correct_top1"])
            dense_lost = bool(V["native"]["correct_top1"] and not V["dense"]["correct_top1"])
            if not (E["inputs_equal"] and E["locality_ok"] and E["sham_ok"] and E["comparator_queries_consistent"]):
                comps[L]["guards_unverified"].append(g["probe_id"])
            if lost:
                comps[L]["guards_lost_correct_top1"].append(g["probe_id"])
            if dense_lost:
                comps[L]["dense_control_changes"].append(g["probe_id"])
            if V["restore"]["margin_vs_alt"] is not None and (worst is None or V["restore"]["margin_vs_alt"] < worst):
                worst = V["restore"]["margin_vs_alt"]
            guard_rows[f"{L}/{g['probe_id']}"] = {
                n: {"teacher_logprob": V[n]["teacher_logprob"], "correct_top1": V[n]["correct_top1"],
                    "margin_vs_alt": V[n]["margin_vs_alt"]} for n in ("native", "dense", "restore")} | {
                "restore_minus_native_teacher_logprob": V["restore"]["teacher_logprob"] - V["native"]["teacher_logprob"],
                "dense_minus_native_teacher_logprob": V["dense"]["teacher_logprob"] - V["native"]["teacher_logprob"]}
        comps[L]["worst_guard_restore_margin_vs_alt"] = worst
        c = comps[L]
        c["guard_baseline_unverified"] = bool(c["guards_native_now_wrong"])   # NOT "successful preservation"; guards never replaced
        c["eligible_for_next_stage"] = bool(c["valid_reproduced_rescues"] >= 1 and not c["guards_lost_correct_top1"]
                                            and not c["guards_unverified"] and not c["guards_native_now_wrong"]
                                            and len(guards) > 0)
    return {"run_id": RUN_ID, "targets": out_targets, "components": comps, "guards": guard_rows,
            "eligible_layers": [L for L in layers if comps[L]["eligible_for_next_stage"]],
            "selection_note": ("Astra chooses at most one: most valid rescues, then worst guard correct-vs-alternative margin, "
                               "then lower layer. No packed edit is authorized. No eligible layer => no evidence for an "
                               "independently repairable late-down_proj bottleneck under this test (not a disproof of "
                               "joint/earlier-component repair)."),
            "guard_baseline_note": ("All 16 fresh NATIVE guard decisions were correct in the original packet. A guard whose NATIVE "
                                    "decision is now wrong (guards_native_now_wrong) means that component's guard baseline is "
                                    "UNVERIFIED -- not successful preservation -- and blocks eligibility; guards are never replaced."),
            "interpretation_limit": "local next-token decision only; says nothing about full-answer rescue or free generation"}


# =========================================================================== engine-facing code
def run_request(llm, sp, tok, mods, ids, pr, arm, layer, weight, query_token=None):
    """One student/BF16 request. arm None => no hooks (BF16 engine). Returns (decision record, digest, locality, n_tokens)."""
    p, row = pr["target_position"], pr["predictor_position"]
    send = list(ids) if query_token is None else comparator_sequence(ids, p, query_token)
    teacher = int(ids[p]) if query_token is None else int(query_token)
    states, handles = {}, []
    try:
        if arm is not None:
            for L in (LAYERS if arm == "NATIVE" else [layer]):
                states[L] = {"calls": 0, "rec": None}
                handles.append(mods[L].register_forward_hook(make_row_hook(states[L], row, len(send), arm, weight)))
        res = llm.generate([{"prompt_token_ids": send}], sp, use_tqdm=False)[0]
    finally:
        for h in handles:
            h.remove()   # remove immediately after the request
    if list(res.prompt_token_ids) != send:
        raise AssertionError("engine altered the prompt token ids")
    for L, st in states.items():
        if st["calls"] != 1 or st["rec"] is None:
            raise AssertionError(f"layer {L}: hook calls={st['calls']} (expected exactly one prefill call)")
    entry = res.prompt_logprobs[p]
    rowd = {"row": pr["row"], "example_id": pr["example_id"], "kind": "numeric", "predictor_position": row,
            "target_position": p, "teacher_token_id": teacher,
            "wrong_token": {"status": "aligned_comparator", "wrong_token_id": int(pr["comparator_token_id"]),
                            "original_token_text": None}}
    dec = d1.extract_logprob_record(entry, rowd, tok, k=TOP_K)
    return dec, entry_digest(entry), {str(L): st["rec"] for L, st in states.items()}, len(send)


def process_probe(emit, llm, sp, tok, mods, probes, pr, arm, layer, weight, pass_no, phase, counters):
    ids = probes["sequences"][pr["example_id"]]["token_ids"]
    comp = int(pr["comparator_token_id"])
    base = {"run_id": RUN_ID, "phase": phase, "pass": pass_no, "probe_id": pr["probe_id"], "example_id": pr["example_id"],
            "group": pr["group"], "arm": arm or "BF16_NATIVE", "layer": layer, "predictor_position": pr["predictor_position"],
            "target_position": pr["target_position"], "teacher_token_id": pr["teacher_token_id"],
            "comparator_token_id": comp}
    dec, dig, loc, n = run_request(llm, sp, tok, mods, ids, pr, arm, layer, weight)
    counters["requests"] += 1
    counters["tokens"] += n
    w = dec["wrong_token"]
    comparator = {"token_id": comp, "source": "main_entry", "logprob": w["logprob"], "rank_vocab": w["rank_vocab"],
                  "query_consistent": None}
    query_rec = None
    if w["absent_from_returned_top10"]:   # ONE extra request: same full sequence, only token p changed
        qdec, qdig, qloc, qn = run_request(llm, sp, tok, mods, ids, pr, arm, layer, weight, query_token=comp)
        counters["query_requests"] += 1
        counters["tokens"] += qn
        a = {c["token_id"]: c["logprob"] for c in dec["top10"]} | {dec["teacher_token_id"]: dec["teacher_logprob"]}
        b = {c["token_id"]: c["logprob"] for c in qdec["top10"]} | {qdec["teacher_token_id"]: qdec["teacher_logprob"]}
        shared = a.keys() & b.keys()
        consistent = bool(shared) and all(a[t] == b[t] for t in shared) and \
            {k: v["x_sha256"] for k, v in loc.items()} == {k: v["x_sha256"] for k, v in qloc.items()}
        comparator.update(source="comparator_query", logprob=qdec["teacher_logprob"], rank_vocab=qdec["teacher_rank_vocab"],
                          query_consistent=consistent, shared_tokens=len(shared))
        query_rec = {**base, "kind": "comparator_query", "decision": qdec, "entry_digest": qdig, "locality": qloc,
                     "n_tokens": qn, "query_token_id": comp}
    emit({**base, "kind": "main", "decision": dec, "entry_digest": dig, "locality": loc, "n_tokens": n,
          "comparator": comparator})
    if query_rec:
        emit(query_rec)


def _open_log(path):
    f = open(path, "x", encoding="utf-8")

    def emit(rec):
        f.write(json.dumps(to_jsonable(rec), sort_keys=True) + "\n")
        f.flush()
    return f, emit


def _load_probes(path):
    probes = json.loads(Path(path).read_text())
    if probes["run_id"] != RUN_ID or len(probes["probes"]) != 20:
        raise AssertionError("unexpected probe manifest")
    return probes


def _resources(counters, t0):
    import resource
    return {"wall_seconds": time.perf_counter() - t0, "forward_tokens": counters["tokens"],
            "student_requests": counters["requests"], "comparator_query_requests": counters["query_requests"],
            "host_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "gpu_max_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "gpu_max_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None}


def cmd_prepare(a) -> int:
    if sha256_file(a.plan) != PLAN_SHA:
        raise AssertionError("plan.json hash differs from the frozen diagnostic-001 plan")
    plan = json.loads(Path(a.plan).read_text())
    lp = json.loads(Path(a.int4_logprobs).read_text())
    probes = build_probes(plan, lp)
    probes.update(plan_sha256=PLAN_SHA, int4_logprobs_sha256=sha256_file(a.int4_logprobs), script_sha256=sha256_file(__file__))
    run_dir = require_new_dir(a.run_dir)
    write_new_json(run_dir / "probes.json", probes)
    print(json.dumps({"probes": len(probes["probes"]), "max_tokens": probes["max_sequence_tokens_observed"]}))
    return 0


def cmd_student(a) -> int:
    from vllm import SamplingParams
    ev, ev_sha = load_preserved_evaluate(a.evaluate_src_dir)
    probes = _load_probes(a.probes)
    manifest = json.loads(Path(a.manifest).read_text())
    ver = {"int4": cg.load_verification_report(a.int4_verification_report, a.manifest, "int4"),
           "bf16": cg.load_verification_report(a.bf16_verification_report, a.manifest, "bf16")}
    for role, d in (("int4", manifest["models"]["int4"]["path"]), ("bf16", a.bf16_dir)):
        if Path(ver[role]["model_dir"]).resolve() != Path(d).resolve():
            raise AssertionError(f"{role} verification report is for a different directory")
    if Path(ver["int4"]["model_dir"]).resolve() != Path(a.int4_dir).resolve():
        raise AssertionError("--int4-dir differs from the verified/engine INT4 directory")
    qcfg = cg.read_quant_config(Path(a.int4_dir) / "config.json")
    fmt = cg.assert_supported_format(qcfg, Path(a.loader_evidence).read_text() if a.loader_evidence else None)
    run_dir = Path(a.run_dir)
    t0, counters = time.perf_counter(), {"requests": 0, "query_requests": 0, "tokens": 0}
    llm = ev.load_engine("int4", copy.deepcopy(manifest), memory=a.memory)
    native = ev.get_native_model(llm)
    kernels = sorted({type(m.quant_method.kernel).__name__ for m in native.modules()
                      if getattr(getattr(m, "quant_method", None), "kernel", None) is not None})
    assert any("Marlin" in k for k in kernels), kernels
    mods = {L: native.model.layers[L].mlp.down_proj for L in LAYERS}
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0, max_tokens=1, seed=SEED, prompt_logprobs=TOP_K)
    log, emit = _open_log(run_dir / "requests_student.jsonl")
    weight_hashes, completed = {}, False
    try:
        for pass_no, plist in ((1, probes["probes"]), (2, [p for p in probes["probes"] if p["group"] == "T"])):
            for pr in plist:
                process_probe(emit, llm, sp, tok, mods, probes, pr, "NATIVE", None, None, pass_no, "student", counters)
            for L in LAYERS:   # one layer's two dense matrices at a time
                name = f"model.layers.{L}.mlp.down_proj"
                mod = cg.load_module(Path(a.int4_dir) / "model.safetensors", name)
                facts = cg.module_facts(mod, qcfg)
                cg.validate_marlin_sym_canonical(facts)
                zeros = cg.decode_zeros(cg.unpack_qzeros_stored(mod.qzeros), fmt["zero_offset"])
                wq = runtime_bf16_weight(cg.unpack_qweight(mod.qweight), mod.scales, zeros, mod.g_idx)
                wb = d1.load_bf16_weight(a.bf16_dir, L)
                if wb.dtype != torch.bfloat16 or wb.shape != wq.shape:
                    raise AssertionError(f"{name}: BF16 weight {wb.dtype} {tuple(wb.shape)} vs {tuple(wq.shape)}")
                weight_hashes[f"{pass_no}/{L}"] = {"wq_runtime_bf16_sha256": cg.tensor_sha256(wq),
                                                   "wb_bf16_sha256": cg.tensor_sha256(wb)}
                dev = torch.device("cuda")
                weights = {"DENSE_Q": wq.to(dev), "RESTORE_BF16": wb.to(dev), "SHAM": None}
                for pr in plist:
                    for arm in ARMS:
                        process_probe(emit, llm, sp, tok, mods, probes, pr, arm, L, weights[arm], pass_no, "student", counters)
                del weights, wq, wb
                torch.cuda.empty_cache()
            print(json.dumps({"pass": pass_no, "requests": counters["requests"]}), flush=True)
        completed = True
    finally:
        log.close()
        meta = {"run_id": RUN_ID, "completed": completed, "resources": _resources(counters, t0), "kernels": kernels,
                "probes_sha256": sha256_file(a.probes), "verification_reports": ver, "weight_hashes": weight_hashes,
                "format_gate": fmt, "expected_main_requests": 888, "expected_comparator_query_upper_bound": 1776,
                "evaluate_py_sha256": ev_sha, "script_sha256": sha256_file(__file__), "env": env_info()}
        write_new_json(run_dir / "student_meta.json", meta)
    return 0


def cmd_bf16(a) -> int:
    from vllm import SamplingParams
    ev, ev_sha = load_preserved_evaluate(a.evaluate_src_dir)
    probes = _load_probes(a.probes)
    manifest = json.loads(Path(a.manifest).read_text())
    ver = cg.load_verification_report(a.bf16_verification_report, a.manifest, "bf16")
    if Path(ver["model_dir"]).resolve() != Path(manifest["models"]["bf16"]["path"]).resolve():
        raise AssertionError("verification report is for a different BF16 directory")
    t0, counters = time.perf_counter(), {"requests": 0, "query_requests": 0, "tokens": 0}
    llm = ev.load_engine("bf16", copy.deepcopy(manifest), memory=a.memory)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0, max_tokens=1, seed=SEED, prompt_logprobs=TOP_K)
    log, emit = _open_log(Path(a.run_dir) / "requests_bf16.jsonl")
    completed = False
    try:
        for pr in probes["probes"]:
            process_probe(emit, llm, sp, tok, {}, probes, pr, None, None, None, 1, "bf16", counters)
        completed = True
    finally:
        log.close()
        write_new_json(Path(a.run_dir) / "bf16_meta.json", {
            "run_id": RUN_ID, "completed": completed, "resources": _resources(counters, t0), "probes_sha256": sha256_file(a.probes),
            "verification_report": ver, "expected_main_requests": 20, "evaluate_py_sha256": ev_sha,
            "script_sha256": sha256_file(__file__), "env": env_info()})
    return 0


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def cmd_summarize(a) -> int:
    probes = _load_probes(a.probes)
    run_dir = Path(a.run_dir)
    student, bf16 = _read_jsonl(run_dir / "requests_student.jsonl"), _read_jsonl(run_dir / "requests_bf16.jsonl")
    smeta = json.loads((run_dir / "student_meta.json").read_text())
    bmeta = json.loads((run_dir / "bf16_meta.json").read_text())
    integrity = validate_run_integrity(probes, student, bf16, smeta, bmeta, sha256_file(a.probes))
    if (integrity["expected_student_main"], integrity["expected_bf16_main"]) != (888, 20):
        raise ValueError(f"probe manifest does not yield the frozen 888/20 request design: {integrity}")
    summ = build_summary(probes, student, bf16)
    summ["integrity"] = integrity
    summ["request_counts"] = {"student_main": sum(r["kind"] == "main" for r in student),
                              "student_comparator_queries": sum(r["kind"] == "comparator_query" for r in student),
                              "bf16_main": sum(r["kind"] == "main" for r in bf16),
                              "bf16_comparator_queries": sum(r["kind"] == "comparator_query" for r in bf16),
                              "student_main_matches_spec_888": sum(r["kind"] == "main" for r in student) == 888}
    summ["resources_student"] = smeta["resources"]
    summ["hashes"] = {"probes_sha256": sha256_file(a.probes), "requests_student_sha256": sha256_file(run_dir / "requests_student.jsonl"),
                      "requests_bf16_sha256": sha256_file(run_dir / "requests_bf16.jsonl"), "plan_sha256": probes["plan_sha256"],
                      "script_sha256": sha256_file(__file__)}
    write_new_json(run_dir / "summary.json", summ)
    print(json.dumps({"eligible_layers": summ["eligible_layers"], "counts": summ["request_counts"]}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--plan", required=True)
    p.add_argument("--int4-logprobs", required=True, help="diagnostic-001 INT4 capture logprobs.json")
    p.add_argument("--run-dir", required=True, help="NEW directory")
    p.set_defaults(fn=cmd_prepare)
    for name, fn in (("student", cmd_student), ("bf16", cmd_bf16)):
        s = sub.add_parser(name)
        s.add_argument("--evaluate-src-dir", required=True)
        s.add_argument("--manifest", required=True)
        s.add_argument("--probes", required=True)
        s.add_argument("--run-dir", required=True)
        s.add_argument("--bf16-verification-report", required=True)
        s.add_argument("--memory", type=float, default=0.65)
        if name == "student":
            s.add_argument("--int4-dir", required=True)
            s.add_argument("--bf16-dir", required=True)
            s.add_argument("--int4-verification-report", required=True)
            s.add_argument("--loader-evidence")
        s.set_defaults(fn=fn)
    z = sub.add_parser("summarize")
    z.add_argument("--probes", required=True)
    z.add_argument("--run-dir", required=True)
    z.set_defaults(fn=cmd_summarize)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
