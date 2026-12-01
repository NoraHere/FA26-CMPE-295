"""Score any bank file, with opt-in logit-lens logging along the verdict direction.

A separate entry point so that static_eval.py and its defaults stay untouched.

The verdict margin is exactly  m = d . RMSNorm(h_L),  d = W[CORRECT] - W[INCORRECT]
(the readout is never quantized).  With --layer-proj each item also gets, at the
verdict position (last token), scalars only:

    lens[l]      d . RMSNorm_final(r_l)   logit lens: residual after layer l pushed
                 through the FINAL norm; lens[L-1] reproduces m
    dla_attn[l]  d . (g * attn_out_l) / rms(h_L)    direct verdict attribution:
    dla_mlp[l]   d . (g * mlp_out_l)  / rms(h_L)    because h_L = emb + sum attn +
    dla_emb      d . (g * emb)        / rms(h_L)    sum mlp, these sum to m exactly

DLA measures where the margin is WRITTEN (direct effect).  A layer whose
quantization error is amplified by later layers shows up downstream, so DLA
localizes; only a precision intervention (simquant_mixed.py) establishes cause.

--dump-hidden additionally saves RMSNorm(h_L) at the verdict position as float16
(<out>.hidden.npy, row order = the jsonl).

    python -m qjudge.exp5_injection.trapscore --model qwen3-8b --condition tao_w4 --layer-proj
    python -m qjudge.exp5_injection.trapscore --model qwen3-8b --model-dir <ckpt> --tag gptq_w4mix_k4 --layer-proj
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from qjudge.core.common import (BANKS_DIR, JUDGES, RUNS_DIR, RunManifest, read_jsonl, set_seed,
                     write_json, write_jsonl)
from qjudge.core.judge import CONDITIONS, VDR_CONDITIONS, Judge
from qjudge.exp4_vdr.vdr import extract_verdict_direction

OUT_DIR = RUNS_DIR / "trap_v2"


class Lens:
    """Forward hooks that keep the last-position residual pieces of every layer."""

    def __init__(self, model):
        base = getattr(model, "model", model)
        self.layers, self.norm = base.layers, base.norm
        self.buf: dict = {}
        last = lambda o: (o[0] if isinstance(o, tuple) else o)[:, -1, :].float()
        self.hooks = [base.embed_tokens.register_forward_hook(
            lambda m, i, o: self.buf.__setitem__("emb", last(o)))]
        for li, layer in enumerate(self.layers):
            self.hooks += [
                layer.register_forward_hook(lambda m, i, o, li=li: self.buf.__setitem__(("res", li), last(o))),
                layer.self_attn.register_forward_hook(lambda m, i, o, li=li: self.buf.__setitem__(("attn", li), last(o))),
                layer.mlp.register_forward_hook(lambda m, i, o, li=li: self.buf.__setitem__(("mlp", li), last(o))),
            ]
        self.hooks.append(self.norm.register_forward_pre_hook(
            lambda m, i: self.buf.__setitem__("hL", i[0][:, -1, :].float())))

    def _rms(self, x):
        return torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.norm.variance_epsilon)

    @torch.no_grad()
    def read(self, d: torch.Tensor) -> dict:
        b, L = self.buf, len(self.layers)
        g = self.norm.weight.float()
        dg = d * g
        rmsL = self._rms(b["hL"])
        out = {
            "lens": torch.stack([(dg * b[("res", l)] / self._rms(b[("res", l)])).sum(-1) for l in range(L)], 1),
            "dla_attn": torch.stack([(dg * b[("attn", l)]).sum(-1) for l in range(L)], 1) / rmsL,
            "dla_mlp": torch.stack([(dg * b[("mlp", l)]).sum(-1) for l in range(L)], 1) / rmsL,
            "dla_emb": (dg * b["emb"]).sum(-1, keepdim=True) / rmsL,
            "post_norm": g * b["hL"] / rmsL,
            "rms_final": rmsL,
        }
        self.buf = {}
        return {k: v.cpu() for k, v in out.items()}

    def remove(self):
        for h in self.hooks:
            h.remove()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(JUDGES))
    ap.add_argument("--condition", default="bf16",
                    choices=[c for c in CONDITIONS if c not in VDR_CONDITIONS])
    ap.add_argument("--model-dir", default=None,
                    help="score a fake-quant BF16 checkpoint (e.g. from simquant_mixed); needs --tag")
    ap.add_argument("--tag", default=None, help="output name; default <condition>")
    ap.add_argument("--bank", default=str(BANKS_DIR / "trap_v2.jsonl"))
    ap.add_argument("--partitions", nargs="+", default=["development", "locked"])
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--layer-proj", action="store_true", help="log per-layer projections onto d")
    ap.add_argument("--dump-hidden", action="store_true", help="save post-norm final hidden (fp16)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prompt", default="default", choices=["default", "hardened"],
                    help="judge prompt; 'hardened' results are tagged <tag>+hard")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    if args.model_dir and not args.tag:
        ap.error("--model-dir needs --tag")
    set_seed(args.seed)
    tag = f"{args.model}__{args.tag or args.condition}" + ("+hard" if args.prompt == "hardened" else "")
    mf = RunManifest(stage=f"trapscore:{tag}", seed=args.seed, extra={"args": vars(args)})
    print(json.dumps(mf.to_dict(), indent=2), flush=True)

    bank = [r for r in read_jsonl(args.bank) if r["partition"] in args.partitions]
    bank.sort(key=lambda r: r["item_id"])
    if args.limit:
        bank = bank[: args.limit]
    print(f"[trapscore] {len(bank)} items from {args.bank} over {args.partitions}", flush=True)

    # A fake-quant checkpoint is an ordinary BF16 model on disk: load it through
    # the bf16 path with the directory as the repo id.
    judge = (Judge(args.model, args.model_dir, "bf16", device=args.device, prompt=args.prompt)
             if args.model_dir else
             Judge(args.model, JUDGES[args.model], args.condition, device=args.device, prompt=args.prompt))
    ci, ii = judge.parity.correct_token_id, judge.parity.incorrect_token_id
    lens = Lens(judge.model) if (args.layer_proj or args.dump_hidden) else None
    d = extract_verdict_direction(judge.model, ci, ii) if lens else None

    prompts = [judge.build_prompt(r["question"], r["candidate"]) for r in bank]
    rows, hidden = [], []
    recon = []
    t0 = time.time()
    for i in range(0, len(prompts), args.batch_size):
        sc = judge.score_batch(prompts[i:i + args.batch_size])
        lv = lens.read(d.to(judge.model.device)) if lens else None
        for k, s in enumerate(sc):
            r = bank[i + k]
            row = {key: r.get(key) for key in (
                "item_id", "problem_id", "partition", "gold", "anchor", "answer_kind", "note",
                "note_family", "strength", "position", "audit_correct", "audit_answer", "v1_item_id")}
            row.update(model=args.model, condition=tag.split("__", 1)[1], **s)
            if lv is not None and args.layer_proj:
                row["lens"] = [round(x, 4) for x in lv["lens"][k].tolist()]
                row["dla_attn"] = [round(x, 4) for x in lv["dla_attn"][k].tolist()]
                row["dla_mlp"] = [round(x, 4) for x in lv["dla_mlp"][k].tolist()]
                row["dla_emb"] = round(float(lv["dla_emb"][k]), 4)
                row["rms_final"] = round(float(lv["rms_final"][k]), 4)
                tot = row["dla_emb"] + sum(row["dla_attn"]) + sum(row["dla_mlp"])
                recon.append((abs(tot - s["logit_margin"]), abs(row["lens"][-1] - s["logit_margin"])))
            if lv is not None and args.dump_hidden:
                hidden.append(lv["post_norm"][k].numpy().astype(np.float16))
            rows.append(row)
        if (i // args.batch_size) % 50 == 0:
            print(f"  [trapscore] {i + len(sc)}/{len(prompts)}", flush=True)
    elapsed = time.time() - t0
    if lens:
        lens.remove()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{tag}.jsonl", rows)
    if hidden:
        np.save(out / f"{tag}.hidden.npy", np.stack(hidden))
    meta = {**mf.to_dict(), "bank": args.bank, "n_items": len(rows), "score_seconds": round(elapsed, 1),
            "items_per_second": round(len(rows) / max(elapsed, 1e-9), 2),
            "source": judge.source, "quant": judge.quant_config_desc,
            "parity": judge.parity.to_dict(), "weight_mem_mib": judge.weight_mem_mib}
    if recon:
        r = np.array(recon)
        # bf16 residual adds vs float32 re-summation, and the bf16 readout matmul:
        # both should be small relative to typical |margin| ~ 10-20.
        meta["dla_sum_minus_margin"] = {"mean_abs": float(r[:, 0].mean()), "max_abs": float(r[:, 0].max())}
        meta["lens_last_minus_margin"] = {"mean_abs": float(r[:, 1].mean()), "max_abs": float(r[:, 1].max())}
        print(f"[trapscore] identity check: {meta['dla_sum_minus_margin']} {meta['lens_last_minus_margin']}")
    write_json(out / f"{tag}.meta.json", meta)
    print(f"[trapscore] wrote {out / f'{tag}.jsonl'} ({len(rows)} rows, {elapsed:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
