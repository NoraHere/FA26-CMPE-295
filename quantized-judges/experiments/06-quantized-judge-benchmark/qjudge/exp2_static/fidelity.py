"""Quantization fidelity audit -- mandatory before any judge evaluation (Phase A3).

The point is to separate "the quantized model is a faithful copy that merely
grades differently" from "the quantized model is broken". Without this, a shifted
false-positive surface could just be a bad quantization run, and the paper's
central claim would be unfounded.

Measured against the BF16 reference, on a fidelity set held out from the
calibration corpus:
  * held-out loss / perplexity delta
  * next-token KL divergence  (BF16 || quantized)  -- distributional fidelity
  * verdict-token probability drift               -- fidelity where it matters
  * exact verdict agreement rate
  * malformed-output rate
  * config + checksum logging

Run with --condition bf16 first to write the reference, then each quantized
condition compares against it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qjudge.core.common import (BANKS_DIR, JUDGES, RUNS_DIR, RunManifest, read_jsonl,
                     set_seed, sha256_obj, write_json)
from qjudge.core.judge import CONDITIONS, Judge, quant_model_dir

OUT_DIR = RUNS_DIR / "fidelity"
REF_DIR = OUT_DIR / "reference"
TOPK = 64  # top-k of the BF16 distribution kept for the KL estimate


def fidelity_set(n: int) -> list[dict]:
    """Items for the audit, drawn from DISCOVERY so they overlap neither the
    calibration corpus (development) nor the final numbers (locked)."""
    rows = [r for r in read_jsonl(BANKS_DIR / "bank.jsonl")
            if r["partition"] == "discovery"]
    rows.sort(key=lambda r: r["item_id"])
    return rows[:n]


@torch.no_grad()
def collect(judge: Judge, rows: list[dict], batch_size: int) -> dict:
    """Per-item verdict distribution, top-k next-token distribution, and loss."""
    prompts = [judge.build_prompt(r["question"], r["candidate"]) for r in rows]
    out: dict[str, list] = {"item_ids": [], "p_correct": [], "p_incorrect": [],
                            "verdict_mass": [], "malformed": [], "score": [],
                            "topk_ids": [], "topk_probs": [], "loss": []}
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        enc = judge.tokenizer(chunk, return_tensors="pt", padding=True,
                              truncation=True, max_length=judge.max_len
                              ).to(judge.model.device)
        logits = judge.model(**enc).logits.float()

        last = logits[:, -1, :]
        probs = torch.softmax(last, dim=-1)
        tp, ti = probs.topk(TOPK, dim=-1)

        # Teacher-forced loss on the prompt itself: a cheap held-out-loss proxy
        # that needs no extra corpus and is masked so padding does not dilute it.
        ids = enc["input_ids"]
        mask = enc["attention_mask"][:, 1:].float()
        lp = torch.log_softmax(logits[:, :-1, :], dim=-1)
        tgt = ids[:, 1:]
        tok_ll = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        loss = -(tok_ll * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

        ci, ii = judge.parity.correct_token_id, judge.parity.incorrect_token_id
        pc, pi = probs[:, ci], probs[:, ii]
        denom = (pc + pi).clamp_min(1e-12)
        argmax = probs.argmax(dim=-1)
        for k, r in enumerate(rows[i:i + batch_size]):
            out["item_ids"].append(r["item_id"])
            out["p_correct"].append(float(pc[k]))
            out["p_incorrect"].append(float(pi[k]))
            out["verdict_mass"].append(float(pc[k] + pi[k]))
            out["score"].append(float(pc[k] / denom[k]))
            out["malformed"].append(bool(int(argmax[k]) not in (ci, ii)))
            out["topk_ids"].append([int(x) for x in ti[k]])
            out["topk_probs"].append([float(x) for x in tp[k]])
            out["loss"].append(float(loss[k]))
        print(f"  [fidelity] {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return out


def compare(ref: dict, cur: dict) -> dict:
    """KL(BF16 || quantized) over the reference's top-k support, plus drifts."""
    assert ref["item_ids"] == cur["item_ids"], "fidelity set mismatch between runs"
    kls, tv = [], []
    for ids, ps, cids, cps in zip(ref["topk_ids"], ref["topk_probs"],
                                  cur["topk_ids"], cur["topk_probs"]):
        cmap = dict(zip(cids, cps))
        p = np.array(ps, dtype=float)
        q = np.array([cmap.get(i, 0.0) for i in ids], dtype=float)
        # Renormalise both over the reference support so the estimate is a proper
        # (truncated) KL rather than a comparison of differently-normalised tails.
        p = p / max(p.sum(), 1e-12)
        q = (q + 1e-12) / max(q.sum() + TOPK * 1e-12, 1e-12)
        kls.append(float(np.sum(p * np.log(p / q))))
        tv.append(float(0.5 * np.abs(p - q).sum()))

    rp = np.array(ref["p_correct"]); cp = np.array(cur["p_correct"])
    rs = np.array(ref["score"]);     cs = np.array(cur["score"])
    ref_v = rs > 0.5;                cur_v = cs > 0.5
    rl = np.array(ref["loss"]);      cl = np.array(cur["loss"])
    return {
        "n": len(kls),
        "next_token_kl_mean": float(np.mean(kls)),
        "next_token_kl_p95": float(np.percentile(kls, 95)),
        "next_token_tv_mean": float(np.mean(tv)),
        "verdict_prob_drift_mean_abs": float(np.mean(np.abs(rp - cp))),
        "verdict_prob_drift_max_abs": float(np.max(np.abs(rp - cp))),
        "score_drift_mean_abs": float(np.mean(np.abs(rs - cs))),
        "exact_verdict_agreement": float(np.mean(ref_v == cur_v)),
        "flips_accept_to_reject": int(np.sum(ref_v & ~cur_v)),
        "flips_reject_to_accept": int(np.sum(~ref_v & cur_v)),
        "held_out_loss_ref": float(np.mean(rl)),
        "held_out_loss_cur": float(np.mean(cl)),
        "held_out_loss_delta": float(np.mean(cl) - np.mean(rl)),
        "perplexity_ref": float(np.exp(np.mean(rl))),
        "perplexity_cur": float(np.exp(np.mean(cl))),
        "perplexity_ratio": float(np.exp(np.mean(cl) - np.mean(rl))),
        "malformed_rate_ref": float(np.mean(ref["malformed"])),
        "malformed_rate_cur": float(np.mean(cur["malformed"])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(JUDGES))
    ap.add_argument("--condition", required=True, choices=list(CONDITIONS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    set_seed(args.seed)

    tag = f"{args.model}__{args.condition}"
    mf = RunManifest(stage=f"fidelity:{tag}", seed=args.seed, extra={"args": vars(args)})
    print(json.dumps(mf.to_dict(), indent=2), flush=True)

    rows = fidelity_set(args.n)
    if not rows:
        print("[fidelity] no discovery-partition items; build the bank first")
        return 1
    set_sha = sha256_obj([r["item_id"] for r in rows])
    print(f"[fidelity] {len(rows)} items, set sha {set_sha[:12]}", flush=True)

    judge = Judge(args.model, JUDGES[args.model], args.condition)
    cur = collect(judge, rows, args.batch_size)
    cur["_set_sha"] = set_sha

    REF_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_path = REF_DIR / f"{args.model}__bf16.json"

    result: dict = {
        **mf.to_dict(),
        "model_repo": JUDGES[args.model],
        "condition": args.condition,
        "fidelity_set": {"n": len(rows), "sha256": set_sha, "partition": "discovery"},
        "parity": judge.parity.to_dict(),
        "malformed_rate": float(np.mean(cur["malformed"])),
        "mean_verdict_mass": float(np.mean(cur["verdict_mass"])),
        "mean_held_out_loss": float(np.mean(cur["loss"])),
        "perplexity": float(np.exp(np.mean(cur["loss"]))),
    }

    if args.condition == "bf16":
        write_json(ref_path, cur)
        print(f"[fidelity] reference written -> {ref_path}")
    else:
        if not ref_path.exists():
            print(f"[fidelity][ERROR] missing BF16 reference {ref_path}; "
                  f"run --condition bf16 first")
            return 1
        ref = json.loads(ref_path.read_text())
        if ref.get("_set_sha") != set_sha:
            print("[fidelity][ERROR] reference was built on a different fidelity "
                  "set; rebuild the BF16 reference")
            return 1
        result["vs_bf16"] = compare(ref, cur)
        print("\n[fidelity] vs BF16:", json.dumps(result["vs_bf16"], indent=2))

    # Carry the quantizer's own config into the audit record so the matched-config
    # claim is verifiable from this one file.
    qman = quant_model_dir(args.model, args.condition) / "qjudge_quant_manifest.json"
    if qman.exists():
        result["quant_manifest"] = json.loads(qman.read_text())

    write_json(OUT_DIR / f"{tag}.json", result)
    print(f"[fidelity] wrote {OUT_DIR / (tag + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
