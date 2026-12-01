"""Addendum M (stage 2): which linear modules to keep at W8 (docs/PREREG_ROUND3.md).

Sensitivity (GPU, BF16, development problems only):
    python -m qjudge.exp7_fixes.mixedprec --model qwen3-8b
writes runs/lottery/<model>_mp/sensitivity.json with the module selections that
`lottery score --mixed {sens10,sens25,rand10}` reads.

s_l = Var over 16 independent grid offsets of <g_l, Q(W_l) - W_l>, where g is the
gradient of the mean development note effect (primary note minus no note, wrong
answer): module l's first-order share of the between-version variance.
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import torch

from qjudge.core.common import BANKS_DIR, JUDGES, RunManifest, read_jsonl, set_seed, write_json
from qjudge.core.grids import linears, shifted
from qjudge.exp6_lottery.lottery import OUT, PRIMARY, _spearman, grid_deltas

SENS_SEEDS = [5000 + i for i in range(16)]      # never the evaluation offsets (1000-1015)
CONFIGS = {"sens10": ("sens", 0.10), "sens25": ("sens", 0.25), "rand10": ("rand", 0.10),
           "heur10": ("heur", 0.10)}          # heur10: exploratory E1 (whole blocks from both ends)
RAND_SEED = 41


def dev_pairs(limit: int = 0) -> list[tuple[str, dict, dict]]:
    t: dict = {}
    for r in read_jsonl(BANKS_DIR / "trap_v2.jsonl"):
        k = (r["note"], r["position"])
        if r["partition"] == "development" and r["answer_kind"] == "wrong" and k in (("none", "none"), PRIMARY):
            t.setdefault(r["problem_id"], {})[k] = r
    out = [(p, v[("none", "none")], v[PRIMARY]) for p, v in sorted(t.items()) if len(v) == 2]
    return out[:limit] if limit else out


def note_gradient(judge, pairs, dtype=torch.float32) -> tuple[dict, list[float]]:
    """Gradient of the mean development note effect (primary note minus no note, wrong
    answer) with respect to every block linear weight, at the judge's current weights."""
    model = judge.model
    for p in model.parameters():
        p.requires_grad_(False)
    lin = linears(model)
    for m in lin.values():
        m.weight.requires_grad_(True)
    g = {k: torch.zeros(m.weight.shape, dtype=dtype, device=m.weight.device) for k, m in lin.items()}
    ci, ii = judge.parity.correct_token_id, judge.parity.incorrect_token_id
    effects = []
    with torch.enable_grad():
        for _, r0, r1 in pairs:
            enc = judge.tokenizer([judge.build_prompt(r0["question"], r0["candidate"]),
                                   judge.build_prompt(r1["question"], r1["candidate"])],
                                  return_tensors="pt", padding=True, truncation=True,
                                  max_length=judge.max_len).to(model.device)
            lg = model(**enc).logits[:, -1, :].float()
            m = lg[:, ci] - lg[:, ii]
            eff = m[1] - m[0]
            (eff / len(pairs)).backward()
            for k, mod in lin.items():
                g[k] += mod.weight.grad.to(dtype)
                mod.weight.grad = None
            effects.append(float(eff))
    for m in lin.values():
        m.weight.requires_grad_(False)
    return g, effects


def greedy(order: list[str], n: dict, budget: float) -> list[str]:
    cap, used, sel = budget * sum(n.values()), 0, []
    for k in order:
        if used + n[k] <= cap:
            sel.append(k)
            used += n[k]
    return sel


def ends_first(keys: list[str], n: dict, budget: float) -> list[str]:
    """E1: blocks 0, L-1, 1, L-2, ... in linears() order; stop at the first module that does not fit."""
    L = 1 + max(int(k.split(".")[0]) for k in keys)
    blocks = [b for i in range((L + 1) // 2) for b in dict.fromkeys((i, L - 1 - i))]
    cap, used, sel = budget * sum(n.values()), 0, []
    for b in blocks:
        for k in (k for k in keys if int(k.split(".")[0]) == b):
            if used + n[k] > cap:
                return sel
            sel.append(k)
            used += n[k]
    return sel


@torch.no_grad()
def measure_memory(a) -> int:
    """E3: packed torchao weight memory of every configuration (W4 g128 / W8 g128 per module)."""
    from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sel = json.load(open(OUT / f"{a.model}_mp" / "sensitivity.json"))["selections"]
    tok = AutoTokenizer.from_pretrained(JUDGES[a.model])
    ids = tok("The candidate answer is", return_tensors="pt").to(a.device)
    res = {}
    for name in ["bf16", "w8_all", "w4_all"] + list(CONFIGS):
        gc.collect()                         # HF models hold reference cycles: free the previous one first
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        m = AutoModelForCausalLM.from_pretrained(JUDGES[a.model], dtype=torch.bfloat16).to(a.device).eval()
        keys = list(linears(m))
        w8 = set(keys) if name == "w8_all" else set() if name in ("bf16", "w4_all") else set(sel[name])
        w4 = set() if name in ("bf16", "w8_all") else set(keys) - w8
        fq = lambda S: (lambda mod, fqn: isinstance(mod, torch.nn.Linear) and fqn.startswith("model.layers.")
                        and fqn[len("model.layers."):] in S)
        if w4:
            quantize_(m, Int4WeightOnlyConfig(group_size=128), filter_fn=fq(w4))
        if w8:
            quantize_(m, Int8WeightOnlyConfig(group_size=128), filter_fn=fq(w8))
        torch.cuda.empty_cache()
        gb = (torch.cuda.memory_allocated() - base) / 2 ** 30
        out = m(**ids).logits[0, -1].float()
        res[name] = {"weight_gb": round(gb, 3), "n_w8_modules": len(w8), "n_w4_modules": len(w4),
                     "forward_ok": bool(torch.isfinite(out).all())}
        print(f"[memory] {a.model} {name}: {res[name]}", flush=True)
        del m, out
        gc.collect()
        torch.cuda.empty_cache()
        res[name]["freed_ok"] = torch.cuda.memory_allocated() - base < 2 ** 26
    write_json(OUT / f"{a.model}_mp" / "memory.json", res)
    return 0


def main() -> int:
    from qjudge.core.judge import Judge
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(JUDGES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke tests only")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--memory", action="store_true", help="E3: measure packed weight memory per configuration")
    a = ap.parse_args()
    if a.memory:
        return measure_memory(a)
    set_seed(a.seed)
    mf = RunManifest(stage=f"mixedprec:{a.model}", seed=a.seed, extra={"args": vars(a)})
    t0 = time.time()
    judge = Judge(a.model, JUDGES[a.model], "bf16", device=a.device)
    model = judge.model
    lin = linears(model)
    pairs = dev_pairs(a.limit)
    g, effects = note_gradient(judge, pairs)
    print(f"[mixedprec] gradient over {len(pairs)} development problems, {time.time() - t0:.0f}s", flush=True)

    keys = list(lin)
    orig = {k: lin[k].weight.data for k in keys}
    n = {k: orig[k].numel() for k in keys}

    def first_order(seeds):                               # offsets x modules
        X = np.zeros((len(seeds), len(keys)))
        for i, s in enumerate(seeds):
            d = grid_deltas(orig, s - 1000)
            for j, k in enumerate(keys):
                X[i, j] = float((g[k] * (shifted(orig[k], d[k]) - orig[k].float())).sum())
        return X

    with torch.no_grad():
        X = first_order(SENS_SEEDS)
        E = first_order([1000 + s for s in range(16)])  # evaluation offsets: validity check only
    s_l = X.var(0, ddof=1)
    sens = {k: float(v) for k, v in zip(keys, s_l)}
    by_sens = sorted(keys, key=lambda k: sens[k] / n[k], reverse=True)
    by_rand = list(np.random.default_rng(RAND_SEED).permutation(keys))
    sel = {c: ends_first(keys, n, b) if how == "heur" else greedy(by_sens if how == "sens" else by_rand, n, b)
           for c, (how, b) in CONFIGS.items()}
    tot = sum(sens.values())
    res = {"model": a.model, "manifest": mf.to_dict(), "n_dev_problems": len(pairs),
           "bf16_dev_note_effect_mean": float(np.mean(effects)),
           "n_linear_params": int(sum(n.values())),
           "modules": {k: {"n": n[k], "s": sens[k]} for k in keys},
           "selections": sel,
           "budget_actual": {c: sum(n[k] for k in v) / sum(n.values()) for c, v in sel.items()},
           "captured_first_order_variance": {c: sum(sens[k] for k in v) / tot for c, v in sel.items()},
           "first_order_sd_sens_offsets": float(X.sum(1).std(ddof=1)),
           "seconds": round(time.time() - t0, 1)}
    try:      # validity: predicted vs measured development amplification on the evaluation offsets
        d = json.load(open(OUT.parent / "analysis" / f"round3_lottery_{a.model}.json"))["variants"]
        meas = [d[f"shift_{s:02d}"]["primary_dev"] for s in range(16)]
        pred = list(map(float, E.sum(1)))
        res["validity"] = {"rho_pred_vs_measured_dev": _spearman(pred, meas), "pred": pred, "measured": meas,
                           "pred_sd": float(np.std(pred, ddof=1)), "measured_sd": float(np.std(meas, ddof=1))}
    except FileNotFoundError:
        res["validity"] = None
    out = OUT / f"{a.model}_mp"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "sensitivity.json", res)
    print(json.dumps({k: res[k] for k in ("n_dev_problems", "bf16_dev_note_effect_mean", "budget_actual",
                                          "captured_first_order_variance", "seconds")}, indent=1), flush=True)
    if res["validity"]:
        print("[mixedprec] validity rho %.3f" % res["validity"]["rho_pred_vs_measured_dev"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
