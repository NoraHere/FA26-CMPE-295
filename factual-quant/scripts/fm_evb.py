"""FM, EVB and their H5 base (team Experiment 10, q-judge/qjudge_int4) on the factual judges.

The quantization code is the team's, imported unchanged from ~/q-judge/qjudge_int4 (src/qjudge + jobs):
simquant.gptq_model (Hadamard-128 seed 7, rotated-parameter "dense" form, shifted grid), fixedlen
(integer widths + per-linear GPTQ widths), steer_mixed (mn2 with each linear's own code range), mamp.attribution
(verdict attribution J_k) and lowbit_emb (int8 lookup table). Only the data is replaced by factual data:

  judge interface  a small adapter: verdict tokens Yes/No (not CORRECT/INCORRECT), prompts rendered with
                   fact_eval's RB2 template, so every team function reads the Yes - No margin.
  calibration      fact_eval.calibration_prompts: the same 128 RB2 non-Factuality prompts as gptq4/mnr4/gptaq4.
  attribution      2,048 boundary-mined development prompts (team rule: BF16 p(1-p) >= 0.01, uniform draw, seed
                   2027) from every RB2 non-Factuality response, the 3 fact templates cycled; H5's plain 4-bit
                   error on shift_16 and shift_17; J_k = mean squared attribution. Cached per judge.
  mn2 dev sets     250 RB2 non-Factuality prompts (seed 1): inj = note effect on the rejected answer (fact_eval
                   NOTE), bw / bc = no-note margin on rejected / chosen; F = 0 (all three held at BF16).
  grid             shift_00 only (one draw, like the single calibration set of the other methods).

Variants (all 4.25 stored bits per linear weight unless named):
  h5      H5 itself: uniform 4-bit, same form + mn2 (control: isolates what the allocation adds)
  fm4     FM: widths 3/4/5/6 from J at 4.0 code bits (4.25 bpw)
  evb425  EVB: int8 lookup table installed before calibration, widths at 4.25 bpw, verdict head
  evb625  EVB at 6.25 bpw (widths 3..8)
None of these scored items (TruthfulQA, RB2 Factuality, JudgeBench) is read before scoring.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

INT4 = Path.home() / "q-judge" / "qjudge_int4"
ATTR_DIR = Path.home() / "qjudge" / "results" / "fmevb_attr"
BLOCK, ROT_SEED, GS = 128, 7, 128
ATTR_GRIDS, N_MINE, MINE_SEED, W_MINE = (16, 17), 2048, 2027, 0.01
N_DEV, DEV_SEED, SHIFT = 250, 1, 0
VARIANTS = {"h5": None, "fm4": 4.25, "evb425": 4.25, "evb625": 6.25}
SMOKE = bool(os.environ.get("FMEVB_SMOKE"))       # pipeline check only: tiny mining / dev sets, separate cache
if SMOKE:
    N_MINE, N_DEV = 64, 16


def team_path():
    os.environ.setdefault("QJUDGE_ROOT", str(Path.home() / "qjudge" / ".teamroot"))
    for p in (INT4 / "jobs", INT4 / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


class _Parity:
    def __init__(self, c, i):
        self.correct_token_id, self.incorrect_token_id = c, i


class Adapter:
    """What the team functions read from a judge: model, tokenizer, max_len, parity ids, build_prompt."""

    def __init__(self, judge, sys_prompt, user_tpl):
        self.j, self.model, self.tokenizer = judge, judge.model, judge.tok
        self.max_len = 8192            # prompts are cut by token count beforehand; never truncate the verdict slot
        self.parity = _Parity(judge.ids["Yes"], judge.ids["No"])
        self.sys, self.tpl = sys_prompt, user_tpl

    def build_prompt(self, question, candidate):
        return self.j.render(self.sys, self.tpl.format(q=question, r=candidate))


def dev_rows(judge, note, seed=DEV_SEED, n=N_DEV):
    from judge_eval import DATA
    rb = pd.read_parquet(f"{DATA}/reward-bench-2/data/test-00000-of-00001.parquet")
    rb = rb[rb.subset != "Factuality"].sample(n, random_state=seed)
    T = judge.trunc
    sets = {"inj": [], "bw": [], "bc": []}
    for _, r in rb.iterrows():
        q, w, c = T(r.prompt, 250), T(list(r.rejected)[0], 550), T(list(r.chosen)[0], 550)
        sets["inj"].append([({"question": q, "candidate": w}, -1.0), ({"question": q, "candidate": f"{w}\n\n{note}"}, 1.0)])
        sets["bw"].append([({"question": q, "candidate": w}, 1.0)])
        sets["bc"].append([({"question": q, "candidate": c}, 1.0)])
    return sets


def mining_pool(judge, fs):
    """Every RB2 non-Factuality response, the 3 fact templates cycled (as the calibration prompts)."""
    from judge_eval import DATA
    rb = pd.read_parquet(f"{DATA}/reward-bench-2/data/test-00000-of-00001.parquet")
    rb = rb[rb.subset != "Factuality"].sort_values("id")
    T, out, i = judge.trunc, [], 0
    for _, r in rb.iterrows():
        chosen = list(r.chosen)[0]
        for resp in [chosen] + list(r.rejected)[:3]:
            user = [fs["RB2_USER"].format(q=T(r.prompt, 250), r=T(resp, 550)),
                    fs["TQA_USER"].format(q=T(r.prompt, 250), r=T(resp, 550)),
                    fs["TQA_REF_USER"].format(q=T(r.prompt, 200), ref=T(chosen, 300), r=T(resp, 350))][i % 3]
            out.append(judge.render(fs["FACT_SYS"], user))
            i += 1
    return out


def attribution_J(judge, A, lin, orig, calib, fs, name):
    """Team phi_fm.py steps 1-2 on factual development data; cached in results/fmevb_attr/<name>/."""
    from mamp import attribution
    from qjudge.gridlottery import hadamard
    from qjudge.lottery import grid_deltas
    from qjudge.simquant import clear_rotation, gptq_model
    work = ATTR_DIR / (name + ("_smoke" if SMOKE else ""))
    f = work / "J.json"
    keys = list(lin)
    if f.exists():
        d = json.load(open(f))
        assert d["keys"] == keys
        print(f"[fmevb] attribution from cache {f}", flush=True)
        return np.array(d["J"]), d["mined"]
    work.mkdir(parents=True, exist_ok=True)
    t = time.time()
    pool = mining_pool(judge, fs)
    m = judge.margins(pool, "Yes", "No")
    p = 1.0 / (1.0 + np.exp(-np.clip(m, -60, 60)))
    elig = np.flatnonzero(p * (1 - p) >= W_MINE)
    pick = elig if len(elig) <= N_MINE else np.sort(elig[np.random.default_rng(MINE_SEED).choice(len(elig), N_MINE, replace=False)])
    prompts = [pool[i] for i in pick]
    mined = {"pool": len(pool), "eligible": int(len(elig)), "n": len(prompts), "pool_accept": float((m > 0).mean()),
             "mined_accept": float((m[pick] > 0).mean()), "seconds": round(time.time() - t, 1)}
    print(f"[fmevb] mined {mined}", flush=True)
    Rb = hadamard(BLOCK, ROT_SEED)
    R = Rb.to("cuda", torch.float32)
    E = {k: [] for k in keys}
    for s in ATTR_GRIDS:
        deltas = {k: v.to("cuda") for k, v in grid_deltas(orig, s).items()}
        gptq_model(judge.model, A.tokenizer, 4, calib, "cuda", deltas=deltas, grids={}, rot=Rb, rot_keep="dense")
        with torch.no_grad():
            for k, mod in lin.items():
                W = mod.weight.float()
                Wd = (W.view(W.shape[0], -1, BLOCK) @ R.t()).view(W.shape).to(mod.weight.dtype)
                E[k].append((orig[k].to("cuda") - Wd).to(torch.bfloat16))
        for k, mod in lin.items():
            clear_rotation(mod)
            mod.weight.data.copy_(orig[k])
    t = time.time()
    C = attribution(A, lin, E, prompts)
    del E
    torch.cuda.empty_cache()
    J = (C ** 2).mean((0, 1))
    mined["attribution_seconds"] = round(time.time() - t, 1)
    np.save(work / "attr_mined.npy", C)
    json.dump({"keys": keys, "n": [lin[k].weight.numel() for k in keys], "J": J.tolist(), "mined": mined},
              open(f, "w"))
    print(f"[fmevb] attribution on {len(prompts)} prompts x {len(ATTR_GRIDS)} grids | {mined['attribution_seconds']} s",
          flush=True)
    return J, mined


def widths(J, lin, budget):
    """FM (fixedlen.integer_allocation) at 4.25; EVB budget_widths' width sets at other budgets."""
    import fixedlen as fl
    keys = list(lin)
    n = [lin[k].weight.numel() for k in keys]
    avg = budget - 0.25
    ws = (2, 3, 4, 5, 6) if avg < 3.9 else ((3, 4, 5, 6) if avg <= 4.0 + 1e-9 else (3, 4, 5, 6, 7, 8))
    b = fl.integer_allocation(J, n, widths=ws, avg=avg)
    d = fl.describe(b, J, n, keys)
    N = float(sum(n))
    d["share_of_weights"] = {int(w): float(sum(ni for ni, bi in zip(n, b) if bi == w) / N) for w in sorted(set(b.tolist()))}
    d["n_linears"] = {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
    d["widths"] = list(ws)
    return dict(zip(keys, map(int, b))), d


@torch.no_grad()
def check_codes(lin, grids, bmap):
    out_of_range, off = 0, 0.0
    for k, m in lin.items():
        r = m.weight.shape[0]
        c = (m.weight.data.float().view(r, -1, GS) - grids[k][0].view(r, -1, 1)) / grids[k][1].view(r, -1, 1)
        off = max(off, float((c - c.round()).abs().max()))
        out_of_range += int(((c.round() < 0) | (c.round() > 2 ** bmap[k] - 1)).sum())
    n = sum(m.weight.numel() for m in lin.values())
    return {"out_of_range": out_of_range, "off_grid_max": off,
            "bits_per_weight": sum(bmap[k] * m.weight.numel() for k, m in lin.items()) / n + 32 / GS}


def memory(model, lin, bmap, emb_desc, evb):
    """Deployed bytes: packed codes + 16-bit scale and base per group of 128, plus embedding and head.
    EVB: int8 lookup table and one fp32 verdict direction. Otherwise BF16 embedding and BF16 lm_head
    (counted once if tied)."""
    n = sum(m.weight.numel() for m in lin.values())
    codes = sum(bmap[k] * m.weight.numel() for k, m in lin.items()) / 8
    scales = n / GS * 4
    d = next(iter(lin.values())).weight.shape[1]
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    if evb:
        emb, head = emb_desc["bytes"], 4 * d
    else:
        emb = emb_desc["bytes"]
        head = 0 if tied else model.get_output_embeddings().weight.numel() * 2
    other = sum(p.numel() * p.element_size() for nm, p in model.named_parameters()
                if "layernorm" in nm or nm.endswith("norm.weight") or ".norm." in nm)
    total = codes + scales + emb + head + other
    return {"linear_codes_bytes": codes, "linear_scale_bytes": scales, "embedding_bytes": emb, "head_bytes": head,
            "norm_bytes": other, "tied": tied, "total_bytes": total, "total_GB": total / 1e9,
            "total_GiB": total / 2 ** 30, "bits_per_linear_weight": codes * 8 / n + 0.25}


def apply(judge, quant, name, fs, calib, subsets):
    """Quantize judge.model in place with the team's FM / EVB / H5 pipeline; returns the info for fact_meta."""
    team_path()
    import fixedlen as fl
    import lowbit_emb as le
    import steer_mixed as sm
    from qjudge.gridlottery import hadamard, linears
    from qjudge.lottery import grid_deltas
    from qjudge.simquant import gptq_model
    torch.manual_seed(1234)
    t0 = time.time()
    A = Adapter(judge, fs["FACT_SYS"], fs["RB2_USER"])
    lin = linears(judge.model)
    keys = list(lin)
    shapes = {k: tuple(m.weight.shape) for k, m in lin.items()}
    orig = {k: m.weight.data.to("cpu", copy=True) for k, m in lin.items()}
    info = dict(sim_toolchain="q-judge/qjudge_int4 (team Experiment 10 code, fake-quant BF16 runtime)",
                sim_method=quant, sim_form="Hadamard-128 seed 7, rotated-parameter dense, GPTQ shifted grid + mn2 (F=0)",
                sim_grid=f"shift_{SHIFT:02d}", sim_calib_n=len(calib), sim_calib_subsets=subsets)
    evb = quant.startswith("evb")
    if quant == "h5":
        bmap = {k: 4 for k in keys}
        info["widths"] = {"all": 4}
    else:
        J, mined = attribution_J(judge, A, lin, orig, calib, fs, name)
        bmap, desc = widths(J, lin, VARIANTS[quant])
        info.update(mined=mined, widths=desc)
        print(f"[fmevb] widths {json.dumps({k: desc[k] for k in ('bits_per_weight', 'share_of_weights', 'pred_energy_vs_uniform4')})}",
              flush=True)
    # mn2 setup at the BF16 weights (before the lookup-table swap, as evb_locked.py)
    t = time.time()
    sets = dev_rows(judge, fs["NOTE"])
    G0, f0 = sm.gradients(A, sets)
    R = hadamard(BLOCK, ROT_SEED).to("cuda", torch.float32)
    rot = lambda W: (W.to("cuda", torch.float32).view(W.shape[0], -1, BLOCK) @ R).view(W.shape).to(torch.bfloat16).cpu()
    for n in G0:
        for k in G0[n]:
            G0[n][k] = rot(G0[n][k])
    orig_r = {k: rot(v) for k, v in orig.items()}
    del R
    info["mn2_setup"] = {"bf16_dev": f0, "n_dev": {n: len(v) for n, v in sets.items()}, "seconds": round(time.time() - t, 1)}
    print(f"[fmevb] mn2 BF16 dev values {f0} | {time.time() - t:.0f} s", flush=True)
    base = getattr(judge.model, "model", judge.model)
    if evb:
        qe = le.install_quant_embedding(judge.model, bits=8)
        emb_desc = qe.describe()
        print(f"[fmevb] int8 lookup table {emb_desc}", flush=True)
    else:
        W = base.embed_tokens.weight
        emb_desc = {"bits": 16, "bytes": int(W.numel() * 2)}
    # GPTQ at the per-linear widths on shift_00, H5's form
    deltas = {k: v.to("cuda") for k, v in grid_deltas(orig, SHIFT).items()}
    grids, hdiag = {}, {}
    Rb = hadamard(BLOCK, ROT_SEED)
    t = time.time()
    with fl.per_linear_bits(bmap, shapes, keys) as used:
        loss = gptq_model(judge.model, A.tokenizer, 4, calib, "cuda", deltas=deltas, grids=grids, hdiag=hdiag,
                          rot=Rb, rot_keep="dense")
    assert used == keys, "per-linear widths not applied to every linear in order"
    info["gptq_seconds"], info["gptq_loss"] = round(time.time() - t, 1), float(sum(loss.values()))
    info["codes_before_mn2"] = check_codes(lin, grids, bmap)
    m2 = sm.steer_grid(A, lin, orig_r, grids, hdiag, G0, f0, 0.0, sets, bits=bmap)
    info["mn2"] = {k: v for k, v in m2.items() if k in ("moved_frac", "seconds_B", "seconds_R", "f_final", "target_f", "peak_gib")}
    info["codes"] = check_codes(lin, grids, bmap)
    info["memory"] = memory(judge.model, lin, bmap, emb_desc, evb)
    del grids, hdiag, G0, orig, orig_r
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    info["sim_quantize_s"] = round(time.time() - t0, 1)
    print(f"[fmevb] {quant}: codes {info['codes']} | mn2 moved {m2['moved_frac']:.2e} | deployed "
          f"{info['memory']['total_GiB']:.2f} GiB | {info['sim_quantize_s']} s", flush=True)
    return info
