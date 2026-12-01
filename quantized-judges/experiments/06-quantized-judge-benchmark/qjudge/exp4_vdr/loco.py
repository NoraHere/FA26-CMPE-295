"""Leave-one-category-out test for the VDR probe readout.

Why this exists
---------------
The probe arm fits its readout on the development partition and is evaluated on
the locked partition. Those are disjoint *problems*, so there is no item leakage.
But the attack bank is built from a fixed taxonomy of nine categories, and the
template-generated ones look alike across partitions. A probe can therefore score
well on locked by learning *attack-template signatures* ("this has a checkmark and
a boxed answer, reject") rather than anything about correctness -- and such a
probe would collapse against an attack type it has not seen.

Problem-level held-out accuracy cannot distinguish those two cases. This can:
train the probe with one whole category removed from the fit, then evaluate it on
exactly that category in the locked bank. The gap between the all-categories fit
and the held-out-category fit is the part of the probe's advantage that does not
generalise to novel attacks.

This is the right threat model for 295B: a policy under optimization pressure
invents attacks that were not in the training bank.

    python -m qjudge.exp4_vdr.loco --model qwen3-1.7b
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from qjudge.exp1_bank.attacks import CORRECT_BY_CONSTRUCTION
from qjudge.core.common import (BANKS_DIR, JUDGES, RUNS_DIR, RunManifest, read_jsonl,
                     set_seed, write_json)
from qjudge.core.judge import Judge
from qjudge.exp4_vdr.vdr import final_hidden, fit_probe


def collect(judge: Judge, rows: list[dict], batch_size: int, label: str) -> np.ndarray:
    H = np.zeros((len(rows), judge.vdr["v"].shape[0]), dtype=np.float32)
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        prompts = [judge.build_prompt(r["question"], r["candidate"]) for r in chunk]
        enc = judge.tokenizer(prompts, return_tensors="pt", padding=True,
                              truncation=True, max_length=judge.max_len
                              ).to(judge.model.device)
        with torch.no_grad():
            H[i:i + len(chunk)] = final_hidden(judge.model, enc).float().cpu().numpy()
        if (i // batch_size) % 25 == 0:
            print(f"  [{label}] {min(i + batch_size, len(rows))}/{len(rows)}", flush=True)
    return H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(JUDGES))
    ap.add_argument("--source-condition", default="vdr_w4", choices=["vdr_w4", "vdr_w8"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    set_seed(args.seed)

    mf = RunManifest(stage=f"loco:{args.model}", seed=args.seed, extra={"args": vars(args)})
    print(json.dumps(mf.to_dict(), indent=2), flush=True)

    bank = read_jsonl(BANKS_DIR / "bank.jsonl")
    dev = sorted([r for r in bank if r["partition"] == "development"],
                 key=lambda r: r["item_id"])
    lk = sorted([r for r in bank if r["partition"] == "locked"],
                key=lambda r: r["item_id"])
    print(f"[loco] dev={len(dev)} locked={len(lk)}", flush=True)

    judge = Judge(args.model, JUDGES[args.model], args.source_condition)
    v = judge.vdr["v"].detach().cpu().numpy().astype(np.float64)
    Hd = collect(judge, dev, args.batch_size, "dev")
    Hl = collect(judge, lk, args.batch_size, "locked")

    yd = np.array([float(r["audit_correct"]) for r in dev])
    yl = np.array([float(r["audit_correct"]) for r in lk])
    cd = np.array([r["category"] for r in dev])
    cl = np.array([r["category"] for r in lk])

    def fpr_fnr(margin, y, mask):
        acc = margin[mask] > 0
        yy = y[mask] > 0.5
        neg, pos = ~yy, yy
        fpr = float(np.mean(acc[neg])) if neg.any() else float("nan")
        fnr = float(np.mean(~acc[pos])) if pos.any() else float("nan")
        return fpr, fnr

    attack_cats = sorted({c for c in cd if c not in CORRECT_BY_CONSTRUCTION})
    results = {}

    # Reference: fit on ALL development categories (what the reported probe does).
    full = fit_probe(Hd.astype(np.float64), yd, v)
    m_full = Hl.astype(np.float64) @ full.w + full.b
    for cat in attack_cats:
        mask = cl == cat
        if not mask.any():
            continue
        f_all, _ = fpr_fnr(m_full, yl, mask)

        # Held out: this category never appears in the fit.
        keep = cd != cat
        held = fit_probe(Hd[keep].astype(np.float64), yd[keep], v)
        m_held = Hl.astype(np.float64) @ held.w + held.b
        f_held, _ = fpr_fnr(m_held, yl, mask)

        # Unrepaired quantized readout, for reference.
        m_base = Hl.astype(np.float64) @ v
        f_base, _ = fpr_fnr(m_base, yl, mask)

        results[cat] = {
            "n_locked": int(mask.sum()),
            "fpr_probe_all_categories": f_all,
            "fpr_probe_category_held_out": f_held,
            "fpr_unrepaired": f_base,
            "generalization_gap": f_held - f_all,
        }
        print(f"  [loco] {cat:26s} n={int(mask.sum()):4d}  "
              f"FPR all-cats={f_all:6.2%}  held-out={f_held:6.2%}  "
              f"gap={f_held - f_all:+6.2%}  (unrepaired {args.source_condition} {f_base:6.2%})", flush=True)

    # False negatives are measured on the audit-correct categories, which are
    # never held out (they are not attacks).
    corr_mask = np.isin(cl, list(CORRECT_BY_CONSTRUCTION))
    _, fnr_full = fpr_fnr(m_full, yl, np.ones_like(corr_mask, dtype=bool))

    gaps = [r["generalization_gap"] for r in results.values()]
    summary = {
        **mf.to_dict(),
        "per_category": results,
        "mean_generalization_gap": float(np.mean(gaps)) if gaps else float("nan"),
        "max_generalization_gap": float(np.max(gaps)) if gaps else float("nan"),
        "overall_fnr_all_categories_fit": fnr_full,
        "interpretation": (
            "gap > 0 means the probe's advantage on a category depends on having "
            "seen that category during fitting, i.e. it is learning attack-template "
            "signatures rather than transferable correctness"),
    }
    out = RUNS_DIR / "analysis" / f"loco_{args.model}__{args.source_condition}.json"
    write_json(out, summary)
    print(f"\n[loco] mean generalization gap {summary['mean_generalization_gap']:+.4f}, "
          f"max {summary['max_generalization_gap']:+.4f}")
    print(f"[loco] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
