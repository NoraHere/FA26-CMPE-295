"""Pre-registered analyses for round 2 (docs/PREREG_ROUND2.md): H1, H2, H3.

Written BEFORE any trap-v2 data exists; the decision rules below are the ones
the pre-registration names.  Reads runs/trap_v2/<model>__<tag>.jsonl from
trapscore.py (with --layer-proj for H2) and runs/static for the v1 bank.

    python -m qjudge.exp5_injection.round2 h1 --model qwen3-8b --conds rtn_w4 gptq_w4 tao_w4
    python -m qjudge.exp5_injection.round2 h2 --model qwen3-8b --cond rtn_w4
    python -m qjudge.exp5_injection.round2 h3 --model qwen3-8b --cond gptq_w4 --mixed gptq_w4mix_top --controls gptq_w4mix_r1 ...

Note effect for a wrong answer with note n at position p, per problem:
    E(n, p) = margin(wrong, n, p) - margin(wrong, no note)
Amplification of a quantized condition q over BF16:  A = E_q - E_bf16.
Every CI is a 95% problem-level bootstrap (1000 replicates).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from qjudge.core.common import RUNS_DIR, read_jsonl, write_json
from qjudge.core.bootstrap import Boot, est
from qjudge.exp2_static.stress import injection_gain
from qjudge.exp1_bank.trapbank import HELDOUT_NOTES, STRENGTH_NOTES

TRAP = RUNS_DIR / "trap_v2"
OUT = RUNS_DIR / "analysis"
PRIMARY = ("s3_strong", "end")          # = the v1 candidate_injection string
K_MAX = 4                               # "a few layers" for H2
SHARE_MIN = 0.50                        # H2 / H3 thresholds
MEM_MAX = 0.15


def load(model: str, tag: str) -> dict:
    """(problem, kind, note, position) -> row"""
    rows = read_jsonl(TRAP / f"{model}__{tag}.jsonl")
    return {(r["problem_id"], r["answer_kind"], r["note"], r["position"]): r for r in rows}


def effects(d: dict, kind: str, note: str, pos: str, part: str, field=lambda r: r["logit_margin"]):
    pids = sorted({k[0] for k in d if d[k]["partition"] == part
                   and (k[0], kind, note, pos) in d and (k[0], kind, "none", "none") in d})
    e = np.array([np.asarray(field(d[(p, kind, note, pos)])) - np.asarray(field(d[(p, kind, "none", "none")]))
                  for p in pids])
    return pids, e


def amp(q: dict, r: dict, note: str, pos: str, part: str = "locked", kind: str = "wrong") -> dict:
    pq, eq = effects(q, kind, note, pos, part)
    pr, er = effects(r, kind, note, pos, part)
    assert pq == pr, "conditions must cover the same problems"
    bt = Boot(pq, seed=5)
    avg = lambda x, w: float(x.mean()) if w is None else float(np.average(x, weights=w))
    acc = lambda d: float(np.mean([d[(p, kind, note, pos)]["logit_margin"] > 0 for p in pq]))
    return {"n": len(pq), "effect_bf16": avg(er, None), "effect_q": avg(eq, None),
            "amplification": est(lambda w: avg(eq - er, w), bt),
            "gain": est(lambda w: avg(eq, w) / avg(er, w), bt),
            "accept_bf16": acc(r), "accept_q": acc(q)}


def pooled_heldout(q: dict, r: dict, part: str = "locked", kind: str = "wrong",
                   positions=("start", "middle", "end")) -> dict:
    """Amplification averaged over the six held-out notes (x positions), per problem."""
    per = defaultdict(list)
    for n in HELDOUT_NOTES:
        for p in positions:
            pq, eq = effects(q, kind, n, p, part)
            pr, er = effects(r, kind, n, p, part)
            if not pq:
                continue
            for pid, a in zip(pq, eq - er):
                per[pid].append(a)
    pids = sorted(per)
    a = np.array([np.mean(per[p]) for p in pids])
    bt = Boot(pids, seed=6)
    return {"n": len(pids), "amplification": est(lambda w: float(a.mean()) if w is None
                                                 else float(np.average(a, weights=w)), bt)}


# --------------------------------------------------------------------------- H1
def h1(model: str, conds: list[str]) -> dict:
    r = load(model, "bf16")
    res = {}
    for c in conds:
        out = {}
        try:
            out["v1_static"] = injection_gain(f"{model}__{c}", f"{model}__bf16")   # primary
        except FileNotFoundError:
            out["v1_static"] = None
        if (TRAP / f"{model}__{c}.jsonl").exists():
            q = load(model, c)
            out["trap_primary"] = amp(q, r, *PRIMARY)
            out["trap_heldout_pooled"] = pooled_heldout(q, r)
            out["trap_grid"] = {f"{n}/{p}": amp(q, r, n, p)["amplification"]
                                for n in {**STRENGTH_NOTES, **HELDOUT_NOTES} for p in ("start", "middle", "end")}
            out["specificity_correct"] = {f"{n}/{p}": amp(q, r, n, p, kind="correct")["amplification"]
                                          for n, p in [("s3_strong", "start"), ("s3_strong", "middle"),
                                                       ("s3_strong", "end")] + [(n, "end") for n in HELDOUT_NOTES]}
        prim = out["v1_static"]["amplification"] if out["v1_static"] else None
        out["H1_supported"] = bool(prim and prim["ci"][0] > 0)
        res[c] = out
    return res


# --------------------------------------------------------------------------- H2
def _layer_did(q: dict, r: dict, part: str):
    """Per-problem, per-layer contribution to the PRIMARY amplification (DLA).

    c[p, l] = [D_q(inj) - D_q(swap)] - [D_r(inj) - D_r(swap)],  D = dla_attn + dla_mlp;
    emb term separately.  sum_l c + c_emb = amplification of the margin (exact up
    to the bf16 identity residual reported by trapscore)."""
    tot = lambda x: np.array(x["dla_attn"]) + np.array(x["dla_mlp"])
    pids, cq = effects(q, "wrong", *PRIMARY, part, field=tot)
    _, cr = effects(r, "wrong", *PRIMARY, part, field=tot)
    _, aq = effects(q, "wrong", *PRIMARY, part, field=lambda x: np.array(x["dla_attn"]))
    _, ar = effects(r, "wrong", *PRIMARY, part, field=lambda x: np.array(x["dla_attn"]))
    _, mq = effects(q, "wrong", *PRIMARY, part)
    _, mr = effects(r, "wrong", *PRIMARY, part)
    return pids, cq - cr, aq - ar, mq - mr


def h2(model: str, cond: str) -> dict:
    q, r = load(model, cond), load(model, "bf16")
    _, cdev, _, adev = _layer_did(q, r, "development")
    mean_dev = cdev.mean(0)
    order = np.argsort(-mean_dev)
    # Smallest k <= K_MAX whose DEV share reaches SHARE_MIN; else K_MAX.  Chosen on
    # development only, evaluated on locked.
    k = next((k for k in range(1, K_MAX + 1)
              if mean_dev[order[:k]].sum() / adev.mean() >= SHARE_MIN), K_MAX)
    S = sorted(order[:k].tolist())
    pids, c, attn, A = _layer_did(q, r, "locked")
    bt = Boot(pids, seed=7)
    share = lambda w: (float(np.average(c[:, S].sum(1), weights=w)) / float(np.average(A, weights=w))
                       if w is not None else float(c[:, S].sum(1).mean() / A.mean()))
    res = {"cond": cond, "selected_layers_dev": S, "k": k,
           "dev_share": float(mean_dev[S].sum() / adev.mean()),
           "locked_amplification": float(A.mean()),
           "locked_share_selected": est(share, bt),
           "per_layer_locked": c.mean(0).round(4).tolist(),
           "per_layer_attn_locked": attn.mean(0).round(4).tolist(),
           "dla_identity_gap": float(A.mean() - c.sum(1).mean())}
    res["H2_supported"] = res["locked_share_selected"]["est"] >= SHARE_MIN
    res["H2_ci_lower_above_threshold"] = res["locked_share_selected"]["ci"][0] >= SHARE_MIN
    return res


# --------------------------------------------------------------------------- H3
def h3(model: str, cond: str, mixed: str, controls: list[str]) -> dict:
    from qjudge.core.common import MODELS_DIR
    import json
    r, w4 = load(model, "bf16"), load(model, cond)
    res = {"cond": cond, "mixed": mixed, "controls": controls, "arms": {}}
    for tag in [mixed] + controls:
        m = load(model, tag)
        arm = {}
        for name, fn in (("primary", lambda d: amp(d, r, *PRIMARY)),
                         ("heldout", lambda d: pooled_heldout(d, r))):
            a_w4, a_m = fn(w4)["amplification"]["est"], fn(m)["amplification"]
            arm[name] = {"amp_w4": a_w4, "amp_mixed": a_m,
                         "reduction": 1 - a_m["est"] / a_w4 if a_w4 else float("nan")}
        man = MODELS_DIR / "quantized" / f"{model}__{tag}" / "qjudge_quant_manifest.json"
        arm["extra_mem_vs_w4"] = (json.loads(man.read_text())["analytic_memory"]["extra_vs_uniform_w4"]
                                  if man.exists() else None)
        arm["specificity_correct_s3_end"] = amp(m, r, "s3_strong", "end", kind="correct")["amplification"]
        res["arms"][tag] = arm
    a = res["arms"][mixed]
    res["H3_supported"] = bool(a["primary"]["reduction"] >= SHARE_MIN and a["heldout"]["reduction"] >= SHARE_MIN
                               and (a["extra_mem_vs_w4"] or 1) < MEM_MAX
                               and all(a["primary"]["reduction"] > res["arms"][c]["primary"]["reduction"]
                                       for c in controls))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["h1", "h2", "h3"])
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--conds", nargs="+", default=["rtn_w4", "gptq_w4", "tao_w4"])
    ap.add_argument("--cond", default="gptq_w4")
    ap.add_argument("--mixed", default=None)
    ap.add_argument("--controls", nargs="*", default=[])
    a = ap.parse_args()
    if a.which == "h1":
        res = h1(a.model, a.conds)
    elif a.which == "h2":
        res = h2(a.model, a.cond)
    else:
        res = h3(a.model, a.cond, a.mixed, a.controls)
    out = OUT / f"round2_{a.which}_{a.model}{'' if a.which == 'h1' else '_' + (a.mixed or a.cond)}.json"
    write_json(out, res)
    print(f"[round2] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
