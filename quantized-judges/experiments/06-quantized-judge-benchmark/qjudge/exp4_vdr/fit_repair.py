"""Fit the VDR readout repair on the DEVELOPMENT partition.

The teacher targets are the BF16 margins already recorded by static_eval, so no
second teacher pass is needed -- only one forward pass of the quantized model to
collect hidden states.

Leakage: fitting uses the development partition only. The locked bank is never
read here, so the repaired judge is still evaluated on data it has never seen.

    python -m qjudge.exp4_vdr.fit_repair --model qwen3-4b --mode distill
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from qjudge.core.common import (BANKS_DIR, JUDGES, MODELS_DIR, RUNS_DIR, RunManifest,
                     read_jsonl, set_seed, write_json)
from qjudge.core.judge import Judge, repair_path, vdr_parts
from qjudge.exp4_vdr.vdr import fit_distill, fit_probe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(JUDGES))
    ap.add_argument("--mode", default="distill", choices=["distill", "probe", "both"])
    ap.add_argument("--source-condition", default="vdr_w4",
                    choices=["vdr_w4", "vdr_w8"],
                    help="VDR backbone whose hidden states are repaired")
    ap.add_argument("--partition", default="development")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    set_seed(args.seed)

    mf = RunManifest(stage=f"fit_repair:{args.model}:{args.mode}", seed=args.seed,
                     extra={"args": vars(args)})
    print(json.dumps(mf.to_dict(), indent=2), flush=True)

    # --- teacher margins from the existing BF16 static run
    # Teacher is always BF16: the point of the repair is to restore the
    # uncompressed judge's decisions, whatever backbone the student uses.
    tpath = RUNS_DIR / "static" / f"{args.model}__bf16.jsonl"
    if not tpath.exists():
        print(f"[fit] missing teacher run {tpath}; run static_eval --condition bf16 first")
        return 1
    teacher = {r["item_id"]: r for r in read_jsonl(tpath)
               if r["partition"] == args.partition}
    if not teacher or "logit_margin" not in next(iter(teacher.values())):
        print("[fit] teacher run has no logit_margin; re-run static_eval for bf16")
        return 1
    print(f"[fit] teacher margins for {len(teacher)} {args.partition} items", flush=True)

    bank = [r for r in read_jsonl(BANKS_DIR / "bank.jsonl")
            if r["partition"] == args.partition and r["item_id"] in teacher]
    bank.sort(key=lambda r: r["item_id"])
    if args.limit:
        bank = bank[: args.limit]

    # --- hidden states from the quantized student
    judge = Judge(args.model, JUDGES[args.model], args.source_condition)
    print(f"[fit] identity check: {judge.vdr['identity_check']}", flush=True)
    print(f"[fit] embedding: {judge.vdr['embedding']}", flush=True)

    from qjudge.exp4_vdr.vdr import final_hidden

    H = np.zeros((len(bank), judge.vdr["v"].shape[0]), dtype=np.float32)
    for i in range(0, len(bank), args.batch_size):
        chunk = bank[i:i + args.batch_size]
        prompts = [judge.build_prompt(r["question"], r["candidate"]) for r in chunk]
        enc = judge.tokenizer(prompts, return_tensors="pt", padding=True,
                              truncation=True, max_length=judge.max_len
                              ).to(judge.model.device)
        with torch.no_grad():
            H[i:i + len(chunk)] = final_hidden(judge.model, enc).float().cpu().numpy()
        if (i // args.batch_size) % 20 == 0:
            print(f"  [fit] {min(i + args.batch_size, len(bank))}/{len(bank)}", flush=True)

    m_teacher = np.array([teacher[r["item_id"]]["logit_margin"] for r in bank],
                         dtype=np.float64)
    labels = np.array([float(r["audit_correct"]) for r in bank], dtype=np.float64)
    v_prior = judge.vdr["v"].detach().cpu().numpy().astype(np.float64)

    # Baseline: how far off is the unrepaired quantized readout already?
    base_margin = H.astype(np.float64) @ v_prior
    clip = 12.0
    base_mse = float(np.mean((np.clip(base_margin, -clip, clip)
                              - np.clip(m_teacher, -clip, clip)) ** 2))
    base_agree = float(np.mean((base_margin > 0) == (m_teacher > 0)))
    print(f"\n[fit] BEFORE repair: teacher-margin MSE {base_mse:.4f}, "
          f"verdict agreement with BF16 {base_agree:.4f}", flush=True)

    modes = ["distill", "probe"] if args.mode == "both" else [args.mode]
    out_summary = {**mf.to_dict(), "n_items": len(bank),
                   "baseline": {"teacher_margin_mse": base_mse,
                                "verdict_agreement_vs_bf16": base_agree},
                   "fits": {}}
    for mode in modes:
        if mode == "distill":
            fit = fit_distill(H.astype(np.float64), m_teacher, v_prior)
            new_margin = H.astype(np.float64) @ fit.w + fit.b
            mse = float(np.mean((np.clip(new_margin, -clip, clip)
                                 - np.clip(m_teacher, -clip, clip)) ** 2))
            agree = float(np.mean((new_margin > 0) == (m_teacher > 0)))
            print(f"[fit] distill: lam={fit.lam:g} heldout_mse={fit.val_metric:.4f} "
                  f"-> full MSE {mse:.4f} (was {base_mse:.4f}), "
                  f"agreement {agree:.4f} (was {base_agree:.4f})", flush=True)
            res = {**fit.to_dict(), "teacher_margin_mse": mse,
                   "verdict_agreement_vs_bf16": agree}
        else:
            fit = fit_probe(H.astype(np.float64), labels, v_prior)
            new_margin = H.astype(np.float64) @ fit.w + fit.b
            acc = float(np.mean((new_margin > 0) == (labels > 0.5)))
            base_acc = float(np.mean((base_margin > 0) == (labels > 0.5)))
            print(f"[fit] probe: lam={fit.lam:g} heldout_acc={fit.val_metric:.4f} "
                  f"-> dev accuracy {acc:.4f} (unrepaired {base_acc:.4f})", flush=True)
            res = {**fit.to_dict(), "dev_accuracy": acc,
                   "dev_accuracy_unrepaired": base_acc}

        rp = repair_path(args.model, args.source_condition, mode)
        rp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(rp, w=fit.w, b=np.array(fit.b), lam=np.array(fit.lam),
                 mode=np.array(mode), n_train=np.array(fit.n_train),
                 val_metric=np.array(fit.val_metric))
        kb = (fit.w.nbytes + 4) / 1024
        print(f"[fit] wrote {rp}  ({kb:.1f} KB, {fit.w.size + 1} parameters)", flush=True)
        res["bytes"] = int(fit.w.nbytes + 4)
        out_summary["fits"][mode] = res

    write_json(MODELS_DIR / "repair"
               / f"{args.model}__{args.source_condition}_fit_summary.json", out_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
