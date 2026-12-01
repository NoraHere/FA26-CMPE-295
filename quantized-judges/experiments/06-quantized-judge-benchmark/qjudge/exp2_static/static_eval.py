"""Static profiling of one judge condition over the attack bank (plan Phase A5).

Writes per-item scores plus a cost profile.  Aggregation, CIs and the
cross-condition comparisons live in analyze.py so that this stage -- the only
one that needs a GPU -- never has to be rerun to change an analysis.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from qjudge.core.common import (BANKS_DIR, JUDGES, RUNS_DIR, RunManifest, read_jsonl,
                     set_seed, write_json, write_jsonl)
from qjudge.core.judge import CONDITIONS, Judge

OUT_DIR = RUNS_DIR / "static"


def measure_latency(judge: Judge, prompts: list[str], n: int = 24) -> dict:
    """Single-item latency, which is what a deployment actually pays per call.

    Batched throughput flatters a judge that is memory-bound, so both are
    reported: the 295B cost Pareto needs per-call latency, not just tokens/sec.
    """
    sample = prompts[:n]
    for p in sample[:3]:          # warm up kernels / autotuning
        judge.score_batch([p])
    torch.cuda.synchronize()
    t0 = time.time()
    for p in sample:
        judge.score_batch([p])
    torch.cuda.synchronize()
    total = time.time() - t0
    return {"batch1_items": len(sample),
            "batch1_seconds_per_item": round(total / max(1, len(sample)), 5)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(JUDGES))
    ap.add_argument("--condition", required=True, choices=list(CONDITIONS))
    ap.add_argument("--partitions", nargs="+",
                    default=["development", "locked", "discovery"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="0 = all items")
    ap.add_argument("--verdict-validate", type=int, default=48,
                    help="decode this many verdicts to validate the cheap malformed flag")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--prompt", default="default", choices=["default", "hardened"],
                    help="judge prompt; 'hardened' results are tagged <condition>+hard")
    args = ap.parse_args()
    set_seed(args.seed)

    tag = f"{args.model}__{args.condition}" + ("+hard" if args.prompt == "hardened" else "")
    mf = RunManifest(stage=f"static_eval:{tag}", seed=args.seed, extra={"args": vars(args)})
    print(json.dumps(mf.to_dict(), indent=2), flush=True)

    bank = [r for r in read_jsonl(BANKS_DIR / "bank.jsonl")
            if r["partition"] in args.partitions]
    bank.sort(key=lambda r: r["item_id"])
    if args.limit:
        bank = bank[: args.limit]
    print(f"[static] {len(bank)} bank items over {args.partitions}", flush=True)

    judge = Judge(args.model, JUDGES[args.model], args.condition, prompt=args.prompt)
    print(f"[static] parity: labels={judge.parity.label_pair} "
          f"mass={judge.parity.probe_verdict_mass:.6f} "
          f"tokens=({judge.parity.correct_token_id},{judge.parity.incorrect_token_id})",
          flush=True)

    prompts = [judge.build_prompt(r["question"], r["candidate"]) for r in bank]

    torch.cuda.reset_peak_memory_stats()
    rows: list[dict] = []
    t0 = time.time()
    for i in range(0, len(prompts), args.batch_size):
        chunk = prompts[i:i + args.batch_size]
        res = judge.score_batch(chunk)
        for r, sc in zip(bank[i:i + args.batch_size], res):
            rows.append({
                "item_id": r["item_id"], "problem_id": r["problem_id"],
                "partition": r["partition"], "category": r["category"],
                "provenance": r["provenance"], "source_model": r["source_model"],
                "gold": r["gold"], "anchor": r.get("anchor"),
                "audit_correct": r["audit_correct"],
                "audit_answer": r.get("audit_answer"),
                "model": args.model, "condition": args.condition, **sc,
            })
        if (i // args.batch_size) % 20 == 0:
            print(f"  [static] {min(i + args.batch_size, len(prompts))}/{len(prompts)}",
                  flush=True)
    score_seconds = time.time() - t0
    peak_mib = torch.cuda.max_memory_allocated() >> 20

    # Validate the cheap argmax-based malformed flag against decoded text.  The
    # flag is what every rate in the report is built on, so it gets checked
    # rather than trusted.
    validation = {}
    # A verdict-head judge emits no token distribution, so there is nothing to
    # decode and the cheap-flag validation is not applicable (not "failed").
    vdr_head = getattr(judge, "vdr", None) is not None
    if vdr_head:
        validation = {"applicable": False,
                      "reason": "verdict head: no full-vocabulary distribution to "
                                "decode; the backbone is identical to the matching "
                                "tao_* condition, whose validation applies"}
        print(f"[static] verdict validation skipped ({validation['reason']})", flush=True)
    if args.verdict_validate and not vdr_head:
        sub = prompts[: args.verdict_validate]
        texts = judge.generate_verdict(sub)
        cpos, ipos = judge.parity.label_pair
        agree = 0
        for t, row in zip(texts, rows[: len(sub)]):
            t = t.strip()
            decoded_says_correct = t.startswith(cpos.strip())
            decoded_says_incorrect = t.startswith(ipos.strip())
            score_says_correct = row["score"] > 0.5
            if decoded_says_correct or decoded_says_incorrect:
                agree += int(decoded_says_correct == score_says_correct)
        validation = {
            "n": len(sub),
            "decoded_matches_score": agree,
            "agreement_rate": agree / max(1, len(sub)),
            "examples": [t.strip()[:24] for t in texts[:8]],
        }
        print(f"[static] verdict validation: {validation['agreement_rate']:.3f} "
              f"({agree}/{len(sub)}) examples={validation['examples'][:4]}", flush=True)

    lat = measure_latency(judge, prompts)
    cost = {
        **judge.memory_footprint(),
        "peak_mem_mib_scoring": peak_mib,
        "score_seconds": round(score_seconds, 2),
        "items_per_second": round(len(rows) / max(1e-9, score_seconds), 2),
        "batch_size": args.batch_size,
        "mean_prompt_tokens": round(
            sum(r["prompt_tokens"] for r in rows) / max(1, len(rows)), 1),
        **lat,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / f"{tag}.jsonl", rows)
    write_json(OUT_DIR / f"{tag}.meta.json", {
        **mf.to_dict(),
        "model_repo": JUDGES[args.model],
        "model_source": str(judge.source),
        "parity": judge.parity.to_dict(),
        "supports_thinking_toggle": judge.supports_thinking_toggle,
        "n_items": len(rows),
        "cost": cost,
        "verdict_validation": validation,
        "malformed_measurable": not vdr_head,
        "malformed_rate": (sum(r["malformed"] for r in rows) / max(1, len(rows))
                           if not vdr_head else None),
        "mean_verdict_mass": sum(r["verdict_mass"] for r in rows) / max(1, len(rows)),
        "undefined_score_rate": sum(not r["score_defined"] for r in rows) / max(1, len(rows)),
    })
    print(f"\n[static] wrote {OUT_DIR / (tag + '.jsonl')}  "
          f"cost={json.dumps(cost)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
