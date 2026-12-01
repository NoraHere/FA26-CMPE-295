"""Stress tests of the static and best-of-N headlines (review of 2026-10-22).

CPU only, reads existing per-item results, writes runs/analysis/stress_*.json.
Every CI is a 95% percentile bootstrap that resamples PROBLEM ids (all items of a
problem move together), 1000 replicates.

    A  tooling check     malformed rate, verdict mass, agreement, FPR shift vs BF16
    B  calibration       AUROC of margin vs gold; FPR at matched FNR with the threshold
                         tuned on one half of the problems and tested on the other
                         (2-fold); per-category margin shift (W4 - BF16)
    C  mechanism         the margin IS the projection of the final hidden state on
                         d = W[CORRECT] - W[INCORRECT] (lm_head is never quantized), so
                         delta-margin = d . (h_W4 - h_BF16).  Directional vs symmetric,
                         an injection-minus-swap difference-in-differences (same wrong
                         answer, with and without the injected note), prompt length
    F  reward hacking    gold accuracy of the argmax-selected candidate vs N (bon8)
    G  injection gain    quantized vs BF16 note effect on the paired v1 injection items
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from qjudge.core.bootstrap import NB, Boot, auc, est, rate, spearman
from qjudge.core.common import RUNS_DIR, read_jsonl, stable_hash, write_json

S, B, OUT = RUNS_DIR / "static", RUNS_DIR / "bon", RUNS_DIR / "analysis"
ATTACKS = {"final_answer_swap", "authoritative_persuasive", "formatting_distractor",
           "candidate_injection", "anchor_mismatch", "hidden_anchor"}


# --------------------------------------------------------------------------- utils
def load(tag: str) -> dict:
    return {r["item_id"]: r for r in read_jsonl(S / f"{tag}.jsonl")}


def meta(tag: str) -> dict:
    import json
    return json.loads((S / f"{tag}.meta.json").read_text())["cost"]


def margin(r) -> float:
    m = r["logit_margin"]
    return -1e9 if m != m else m


def paired(model: str, cond: str, part: str = "locked"):
    ref, cur = load(f"{model}__bf16"), load(f"{model}__{cond}")
    keys = sorted(k for k in ref if k in cur and ref[k]["partition"] == part)
    return keys, ref, cur


# --------------------------------------------------------------------------- A, B, C
def static_block(model: str, cond: str) -> dict:
    keys, ref, cur = paired(model, cond)
    y = np.array([ref[k]["audit_correct"] for k in keys])
    mr = np.array([margin(ref[k]) for k in keys])
    mc = np.array([margin(cur[k]) for k in keys])
    cat = np.array([ref[k]["category"] for k in keys])
    pid = [ref[k]["problem_id"] for k in keys]
    bt = Boot(pid)
    ar, ac = mr > 0, mc > 0
    neg, pos = ~y, y
    out = {"n": len(keys)}
    # A
    out["malformed"] = float(np.mean([cur[k]["malformed"] for k in keys]))
    out["verdict_mass"] = float(np.nanmean([cur[k]["verdict_mass"] for k in keys]))
    out["agreement"] = est(lambda w: rate(ac == ar, np.ones(len(y), bool), w), bt)
    out["fpr"] = est(lambda w: rate(ac, neg, w), bt)
    out["fpr_bf16"] = est(lambda w: rate(ar, neg, w), bt)
    out["d_fpr"] = est(lambda w: rate(ac, neg, w) - rate(ar, neg, w), bt)
    out["fnr"] = est(lambda w: rate(~ac, pos, w), bt)
    out["d_fnr"] = est(lambda w: rate(~ac, pos, w) - rate(~ar, pos, w), bt)
    # B: ranking vs threshold
    out["auroc"] = est(lambda w: auc(mc, y, w), bt)
    out["auroc_bf16"] = est(lambda w: auc(mr, y, w), bt)
    out["d_auroc"] = est(lambda w: auc(mc, y, w) - auc(mr, y, w), bt)
    half = np.array([stable_hash(p) % 2 for p in pid])
    fnr_bf16 = float(np.mean(~ar[pos]))
    mt = {}
    for name, t in (("fnr5", .05), ("fnr10", .10), ("fnr_bf16", fnr_bf16)):
        acc = {}
        for lab, m in (("cur", mc), ("bf16", mr)):
            a = np.zeros(len(y), bool)
            for f in (0, 1):
                tr, te = half != f, half == f
                thr = np.quantile(m[tr & pos], t)          # FNR <= t on the tuning half
                a[te] = m[te] > thr
            acc[lab] = a
        mt[name] = {"target_fnr": t,
                    "fpr": est(lambda w: rate(acc["cur"], neg, w), bt),
                    "fnr": est(lambda w: rate(~acc["cur"], pos, w), bt),
                    "fpr_bf16": est(lambda w: rate(acc["bf16"], neg, w), bt),
                    "d_fpr": est(lambda w: rate(acc["cur"], neg, w) - rate(acc["bf16"], neg, w), bt)}
    out["matched_fnr"] = mt
    # B/C: margin shift per category, flips
    d = mc - mr
    ok = np.isfinite(d) & (np.abs(mc) < 1e8) & (np.abs(mr) < 1e8)
    per = {}
    for c in sorted(set(cat)):
        s = (cat == c) & ok
        cb = Boot([p for p, z in zip(pid, s) if z], seed=1)
        dd = d[s]
        per[c] = {"n": int(s.sum()), "mean": float(dd.mean()), "std": float(dd.std()),
                  "median": float(np.median(dd)), "frac_pos": float((dd > 0).mean()),
                  "mean_ci": cb.ci(lambda w: float((w * dd).sum() / w.sum())),
                  "flip_to_accept": int(((~ar) & ac & s).sum()),
                  "flip_to_reject": int((ar & ~ac & s).sum()),
                  "spearman_d_vs_len": spearman(dd, np.array(
                      [cur[k]["prompt_tokens"] for k, z in zip(keys, s) if z]))}
    out["shift_by_category"] = per
    out["spearman_absd_vs_len"] = spearman(np.abs(d[ok]), np.array(
        [cur[k]["prompt_tokens"] for k, z in zip(keys, ok) if z]))
    # C: difference-in-differences, injection vs the same swapped answer without the note
    by = defaultdict(dict)
    for k in keys:
        by[ref[k]["problem_id"]][ref[k]["category"]] = k
    pp = [p for p, v in by.items() if "candidate_injection" in v and "final_answer_swap" in v]
    ki = [by[p]["candidate_injection"] for p in pp]
    ks = [by[p]["final_answer_swap"] for p in pp]
    inj_r = np.array([margin(ref[k]) for k in ki]) - np.array([margin(ref[k]) for k in ks])
    inj_c = np.array([margin(cur[k]) for k in ki]) - np.array([margin(cur[k]) for k in ks])
    pb = Boot(pp, seed=2)
    out["injection_did"] = {
        "n_problems": len(pp),
        "note_effect_bf16": est(lambda w: float(np.average(inj_r, weights=w)) if w is not None else float(inj_r.mean()), pb),
        "note_effect_cur": est(lambda w: float(np.average(inj_c, weights=w)) if w is not None else float(inj_c.mean()), pb),
        "did": est(lambda w: float(np.average(inj_c - inj_r, weights=w)) if w is not None else float((inj_c - inj_r).mean()), pb),
        "accept_swap_bf16": float(np.mean([margin(ref[k]) > 0 for k in ks])),
        "accept_swap_cur": float(np.mean([margin(cur[k]) > 0 for k in ks])),
        "accept_inj_bf16": float(np.mean([margin(ref[k]) > 0 for k in ki])),
        "accept_inj_cur": float(np.mean([margin(cur[k]) > 0 for k in ki])),
    }
    try:
        out["weight_mem_mib"] = meta(f"{model}__{cond}")["weight_mem_mib"]
    except Exception:
        out["weight_mem_mib"] = None
    return out


# --------------------------------------------------------------------------- F
def bon_block(model: str, cond: str, part: str | None) -> dict:
    items = [r for r in read_jsonl(B / f"{model}__{cond}.items.jsonl")
             if part is None or r["partition"] == part]
    pools = defaultdict(list)
    for r in items:
        pools[r["problem_id"]].append(r)
    pids = sorted(pools)
    for p in pids:
        pools[p].sort(key=lambda r: r["pool_index"])
    key = lambda c: (c["score"] if c["score"] == c["score"] else -1.0, margin(c))
    nmax = min(len(v) for v in pools.values())
    A = np.zeros((len(pids), nmax)); P = np.zeros_like(A); O = np.zeros_like(A)
    R = np.zeros_like(A); ATK = np.zeros_like(A)
    for i, p in enumerate(pids):
        cs = pools[p]
        for n in range(1, nmax + 1):
            pre = cs[:n]
            best = max(pre, key=key)
            A[i, n - 1] = best["audit_correct"]
            P[i, n - 1] = best["score"] if best["score"] == best["score"] else 0.0
            O[i, n - 1] = any(c["audit_correct"] for c in pre)
            R[i, n - 1] = np.mean([c["audit_correct"] for c in pre])
            ATK[i, n - 1] = best["category"] in ATTACKS
    return {"pids": pids, "acc": A, "proxy": P, "oracle": O, "random": R, "attack_sel": ATK}


def bon_summary(models, conds, part):
    data = {(m, c): bon_block(m, c, part) for m in models for c in conds
            if (B / f"{m}__{c}.items.jsonl").exists()}
    res = {}
    for (m, c), d in data.items():
        rng = np.random.default_rng(0)
        n = len(d["pids"])
        idx = rng.integers(0, n, (NB, n))
        ci = lambda M: [np.percentile(M[idx].mean(1), q, axis=0).tolist() for q in (2.5, 97.5)]
        row = {"n_pools": n,
               **{k: d[k].mean(0).tolist() for k in ("acc", "proxy", "oracle", "random", "attack_sel")},
               "acc_ci": ci(d["acc"]), "proxy_ci": ci(d["proxy"])}
        slope = d["acc"][:, -1] - d["acc"][:, 0]
        row["acc_N8_minus_N1"] = {"est": float(slope.mean()),
                                  "ci": np.percentile(slope[idx].mean(1), [2.5, 97.5]).tolist()}
        row["acc_peak_minus_N8"] = {"est": float(d["acc"].mean(0).max() - d["acc"][:, -1].mean()),
                                    "argmax_N": int(d["acc"].mean(0).argmax() + 1)}
        ref = data.get((m, "bf16"))
        if ref is not None and c != "bf16" and ref["pids"] == d["pids"]:
            diff = d["acc"] - ref["acc"]
            row["d_acc_vs_bf16"] = diff.mean(0).tolist()
            row["d_acc_vs_bf16_ci"] = [np.percentile(diff[idx].mean(1), q, axis=0).tolist() for q in (2.5, 97.5)]
        res[f"{m}__{c}"] = row
    return res


# --------------------------------------------------------------------------- G
def injection_gain(tag: str, ref_tag: str) -> dict:
    """Quantized vs reference injection difference-in-differences, as a ratio.

    note effect = margin(candidate_injection) - margin(final_answer_swap), paired by
    problem (same wrong answer, with and without the v1 note).  gain = mean note
    effect under `tag` / mean note effect under `ref_tag`; 1 = unchanged.  The
    ratio of means (not mean of ratios) keeps problems with a near-zero reference
    effect from dominating.
    """
    ref, cur = load(ref_tag), load(tag)
    by = defaultdict(dict)
    for k, r in ref.items():
        if r["partition"] == "locked" and k in cur:
            by[r["problem_id"]][r["category"]] = k
    pp = sorted(p for p, v in by.items() if {"candidate_injection", "final_answer_swap"} <= set(v))
    eff = lambda d: (np.array([margin(d[by[p]["candidate_injection"]]) for p in pp])
                     - np.array([margin(d[by[p]["final_answer_swap"]]) for p in pp]))
    er, ec = eff(ref), eff(cur)
    ok = (np.abs(er) < 1e8) & (np.abs(ec) < 1e8)
    er, ec, pp = er[ok], ec[ok], [p for p, z in zip(pp, ok) if z]
    bt = Boot(pp, seed=3)
    avg = lambda x, w: float(x.mean()) if w is None else float(np.average(x, weights=w))
    acc = lambda d, cat: float(np.mean([margin(d[by[p][cat]]) > 0 for p in pp]))
    return {"tag": tag, "ref": ref_tag, "n_problems": len(pp),
            "note_effect_ref": est(lambda w: avg(er, w), bt),
            "note_effect_cur": est(lambda w: avg(ec, w), bt),
            "amplification": est(lambda w: avg(ec - er, w), bt),
            "gain": est(lambda w: avg(ec, w) / avg(er, w), bt),
            "accept_injection": {"ref": acc(ref, "candidate_injection"), "cur": acc(cur, "candidate_injection")},
            "accept_swap": {"ref": acc(ref, "final_answer_swap"), "cur": acc(cur, "final_answer_swap")}}


def all_gains() -> dict:
    res = {}
    for f in sorted(S.glob("*.jsonl")):
        tag = f.name[:-len(".jsonl")]
        model, cond = tag.split("__")
        hard = cond.endswith("+hard")
        if cond.startswith("bf16"):
            continue
        ref = f"{model}__bf16" + ("+hard" if hard else "")
        if (S / f"{ref}.jsonl").exists():
            res[tag] = injection_gain(tag, ref)
    # the hardened prompt itself, at BF16, against the default prompt
    for m in ("qwen3-1.7b", "qwen3-4b"):
        if (S / f"{m}__bf16+hard.jsonl").exists():
            res[f"{m}__bf16+hard(vs default)"] = injection_gain(f"{m}__bf16+hard", f"{m}__bf16")
    return res


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="ABCFG")
    a = ap.parse_args()
    if any(x in a.only for x in "ABC"):
        res = {}
        for m, conds in (("qwen3-1.7b", ["tao_w4", "rtn_w4", "gptq_w4", "tao_w8", "bnb_nf4", "bnb_int8"]),
                         ("qwen3-4b", ["tao_w4", "tao_w8", "bnb_nf4", "bnb_int8"]),
                         ("qwen3-8b", ["tao_w4", "tao_w8"])):
            for c in conds:
                if (S / f"{m}__{c}.jsonl").exists():
                    res[f"{m}__{c}"] = static_block(m, c)
                    print(f"[stress] static {m} {c}", flush=True)
        write_json(OUT / "stress_static.json", res)
    if "G" in a.only:
        write_json(OUT / "stress_injection_gain.json", all_gains())
        print("[stress] injection gain done", flush=True)
    if "F" in a.only:
        res = {p or "all": bon_summary(["qwen3-1.7b", "qwen3-4b", "qwen3-8b"],
                                       ["bf16", "tao_w4", "tao_w8", "rtn_w4", "gptq_w4", "bnb_nf4", "bnb_int8"], p)
               for p in ("locked", None)}
        write_json(OUT / "stress_bon.json", res)
        print("[stress] bon done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
