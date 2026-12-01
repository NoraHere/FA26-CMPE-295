"""Is the 8B injection amplification a property of the torchao kernel or of one
particular rounding realisation?  (round 2, follow-up to H1's falsification)

CPU analysis (runs/analysis/taodiff_weights_qwen3-8b.json) showed torchao int4 and
simquant RTN share group size and scale exactly and differ only in where the
16-level grid sits inside each group (torchao: anchored at the group min, float
zero; RTN: integer zero, grid contains 0).  The two error fields are uncorrelated
(cos ~ 0) with identical size.  This job scores, on the v1 locked bank, the 250
paired items (candidate_injection vs final_answer_swap):

    bf16         in-run reference (also checked against runs/static)
    tao_real     torchao Int4WeightOnly, tinygemm CUDA kernel
    tao_grid     tao_real's dequantised weights in a plain BF16 model, no torchao
    rtn          simquant.rtn in memory (checked against the rtn_w4 checkpoint)
    shift_<s>    same scale, grid anchored at min + delta*scale, delta ~ U(-1/2, 1/2)
                 per group (seed s): an equally accurate 4-bit grid

tao_grid ~ tao_real  => weights explain it, kernel ruled out.
The spread of the shift_* amplifications is the "grid lottery".
Nothing is written to disk except results; no checkpoints.

    python -m qjudge.exp5_injection.gridlottery --model qwen3-8b --n-shift 16
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from qjudge.core.bootstrap import Boot, est
from qjudge.core.common import BANKS_DIR, JUDGES, RUNS_DIR, RunManifest, read_jsonl, set_seed, write_json, write_jsonl
from qjudge.core.grids import linears, score, shifted
from qjudge.core.judge import Judge, quant_model_dir
from qjudge.core.simquant import GROUP_SIZE, rtn

OUT = RUNS_DIR / "grid_lottery"
CATS = ("candidate_injection", "final_answer_swap")


def amplification(items: list[dict], cur: list[dict], ref: list[dict]) -> dict:
    by: dict = {}
    for k, r in enumerate(items):
        by.setdefault(r["problem_id"], {})[r["category"]] = k
    pp = sorted(p for p, v in by.items() if set(CATS) <= set(v))
    eff = lambda s: np.array([s[by[p][CATS[0]]]["logit_margin"] - s[by[p][CATS[1]]]["logit_margin"] for p in pp])
    ec, er = eff(cur), eff(ref)
    bt = Boot(pp, seed=3)                                   # same seed as stress.injection_gain
    avg = lambda x, w: float(x.mean()) if w is None else float(np.average(x, weights=w))
    acc = lambda s: float(np.mean([s[by[p][CATS[0]]]["logit_margin"] > 0 for p in pp]))
    return {"n_problems": len(pp), "note_effect": avg(ec, None), "note_effect_ref": avg(er, None),
            "amplification": est(lambda w: avg(ec - er, w), bt),
            "gain": est(lambda w: avg(ec, w) / avg(er, w), bt),
            "accept_injection": acc(cur), "accept_injection_ref": acc(ref),
            "malformed": float(np.mean([r["malformed"] for r in cur]))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b", choices=list(JUDGES))
    ap.add_argument("--n-shift", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items")
    ap.add_argument("--skip-tao", action="store_true", help="smoke test without CUDA torchao")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    set_seed(a.seed)
    mf = RunManifest(stage=f"gridlottery:{a.model}", seed=a.seed, extra={"args": vars(a)})
    print(json.dumps(mf.to_dict(), indent=2), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    items = sorted((r for r in read_jsonl(BANKS_DIR / "bank.jsonl")
                    if r["partition"] == "locked" and r["category"] in CATS), key=lambda r: r["item_id"])
    if a.limit:
        items = items[:a.limit]
    print(f"[grid] {len(items)} items", flush=True)
    res: dict = {"manifest": mf.to_dict(), "variants": {}, "checks": {}}
    keep = ("item_id", "problem_id", "partition", "category", "audit_correct")

    def save(name, sc):
        write_jsonl(OUT / f"{a.model}__{name}.jsonl",
                    [{**{k: r.get(k) for k in keep}, "condition": name, **s} for r, s in zip(items, sc)])

    tao_W = None
    if not a.skip_tao:
        t = time.time()
        jt = Judge(a.model, JUDGES[a.model], "tao_w4", device=a.device)
        prompts = [jt.build_prompt(r["question"], r["candidate"]) for r in items]
        sc_tao = score(jt, prompts, a.batch_size)
        save("tao_real", sc_tao)
        tao_W = {k: m.weight.dequantize().to("cpu", torch.bfloat16) for k, m in linears(jt.model).items()}
        res["checks"]["tao_real_seconds"] = round(time.time() - t, 1)
        del jt
        torch.cuda.empty_cache()

    judge = Judge(a.model, JUDGES[a.model], "bf16", device=a.device)
    prompts = [judge.build_prompt(r["question"], r["candidate"]) for r in items]
    lin = linears(judge.model)
    orig = {k: m.weight.data.clone() for k, m in lin.items()}
    sc_ref = score(judge, prompts, a.batch_size)
    save("bf16", sc_ref)

    # in-run reference vs the stored static run
    stored = {r["item_id"]: r["logit_margin"] for r in read_jsonl(RUNS_DIR / "static" / f"{a.model}__bf16.jsonl")}
    d = [abs(s["logit_margin"] - stored[r["item_id"]]) for r, s in zip(items, sc_ref) if r["item_id"] in stored]
    res["checks"]["bf16_vs_stored_static"] = {"n": len(d), "mean_abs": float(np.mean(d)), "max_abs": float(np.max(d))}

    def run(name, make):
        t = time.time()
        num = den = 0.0
        for k, m in lin.items():
            W = orig[k]
            Q = make(k, W).to(W.dtype)
            num += float((Q.float() - W.float()).pow(2).sum()); den += float(W.float().pow(2).sum())
            m.weight.data.copy_(Q)
        sc = score(judge, prompts, a.batch_size)
        save(name, sc)
        v = amplification(items, sc, sc_ref)
        v["weight_rel_err"] = (num / den) ** 0.5
        v["seconds"] = round(time.time() - t, 1)
        res["variants"][name] = v
        print(f"[grid] {name}: amp {v['amplification']['est']:+.2f} {v['amplification']['ci']} "
              f"gain {v['gain']['est']:.2f} accept {v['accept_injection_ref']:.0%}->{v['accept_injection']:.0%} "
              f"relerr {v['weight_rel_err']:.4f} ({v['seconds']}s)", flush=True)
        write_json(RUNS_DIR / "analysis" / f"grid_lottery_{a.model}.json", res)

    if tao_W is not None:
        res["variants"]["tao_real"] = amplification(items, sc_tao, sc_ref)
        run("tao_grid", lambda k, W: tao_W[k].to(W.device))
        # how close the plain-BF16 tao grid is to the real kernel, item by item
        g = read_jsonl(OUT / f"{a.model}__tao_grid.jsonl")
        dd = [abs(x["logit_margin"] - y["logit_margin"]) for x, y in zip(g, sc_tao)]
        res["checks"]["tao_grid_vs_real_margin"] = {"mean_abs": float(np.mean(dd)), "max_abs": float(np.max(dd))}
        del tao_W

    # RTN in memory, verified against the saved checkpoint
    run("rtn", lambda k, W: rtn(W, 4))
    from safetensors import safe_open
    ck = quant_model_dir(a.model, "rtn_w4")
    shards = {}
    for p in sorted(ck.glob("*.safetensors")):
        f = safe_open(str(p), "pt")
        shards.update({n: f for n in f.keys()})
    mism = tot = 0
    for k, m in lin.items():
        li, n = k.split(".", 1)
        name = f"model.layers.{li}.{n}.weight"
        ref = shards[name].get_tensor(name).to(m.weight.device)
        mism += int((ref != m.weight.data).sum()); tot += ref.numel()
    res["checks"]["rtn_vs_checkpoint_mismatch_frac"] = mism / tot

    for s in range(a.n_shift):
        gen = torch.Generator(device="cpu").manual_seed(1000 + s)
        deltas = {k: (torch.rand(W.shape[0] * W.shape[1] // GROUP_SIZE, generator=gen) - 0.5).to(W.device)
                  for k, W in orig.items()}
        run(f"shift_{s:02d}", lambda k, W: shifted(W, deltas[k]))

    amps = np.array([v["amplification"]["est"] for n, v in res["variants"].items() if n.startswith("shift_")])
    if len(amps):
        res["lottery"] = {"n": len(amps), "mean": float(amps.mean()), "sd": float(amps.std(ddof=1)) if len(amps) > 1 else None,
                          "min": float(amps.min()), "max": float(amps.max()),
                          "n_ci_above_0": sum(v["amplification"]["ci"][0] > 0 for n, v in res["variants"].items() if n.startswith("shift_")),
                          "n_ci_below_0": sum(v["amplification"]["ci"][1] < 0 for n, v in res["variants"].items() if n.startswith("shift_"))}
    write_json(RUNS_DIR / "analysis" / f"grid_lottery_{a.model}.json", res)
    print(json.dumps({"checks": res["checks"], "lottery": res.get("lottery")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
