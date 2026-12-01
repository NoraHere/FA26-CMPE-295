"""Score the dataset-v2 easy-math bank with one judge condition (resumable, length-batched).

Thin wrapper: static_eval.py reads only $QJUDGE_ROOT/banks/bank.jsonl (no --bank option; the one-line
change it would need is an `--bank` argument), so this script takes any bank file with the fields
`item_id`, `partition`, `question`, `candidate` and reuses core.judge.Judge for model loading, prompt
and scoring, unchanged.

    python -m qjudge.exp11_v2.score_v2 --model qwen3-8b --condition tao_w4 \
        --bank $QJUDGE_ROOT/banks/math_v2_bank.jsonl

Writes $QJUDGE_ROOT/runs/<tag>/<model>__<condition>__<tag>.jsonl (default tag v2math), ONE ROW PER item_id:
item_id, model, condition, score, logit_margin, verdict_mass, p_correct, p_incorrect, malformed,
score_defined, prompt_tokens, prompt_truncated.  Rows are appended batch by batch (fsync), so a
killed job is resumed by running the same command: finished item_ids are skipped.
--prompt mcq uses the multiple-choice grader prompt (bank `question` must already contain the options).
Batches are formed from prompts sorted by token length under a token budget.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from qjudge.core.common import (BANKS_DIR, JUDGES, RUNS_DIR, RunManifest, read_jsonl, set_seed,
                                write_json)

OUT_DIR = RUNS_DIR / "v2math"
KEEP = ("score", "logit_margin", "verdict_mass", "p_correct", "p_incorrect", "malformed",
        "score_defined", "prompt_tokens")


def plan_batches(lengths: list[int], max_tokens: int = 16384, max_batch: int = 64) -> list[list[int]]:
    """Indices grouped longest-first; a batch is closed when (n+1) * longest would exceed the token budget."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches, cur = [], []
    for i in order:
        if cur and ((len(cur) + 1) * lengths[cur[0]] > max_tokens or len(cur) >= max_batch):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def finished_ids(path: Path) -> set[str]:
    """item_ids already in `path`.  A torn last line (killed job) is cut off so that new rows start
    on a fresh line; that item is scored again."""
    done, good, torn = set(), [], False
    if path.exists():
        with open(path) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["item_id"])
                    good.append(line if line.endswith("\n") else line + "\n")
                except (json.JSONDecodeError, KeyError):
                    torn = True
        if torn:
            with open(path, "w") as fh:
                fh.writelines(good)
    return done


def score_items(judge, bank: list[dict], out_path: Path, model: str, condition: str, count_tokens,
                max_tokens: int = 16384, max_batch: int = 64, max_len: int = 3072, log=print) -> int:
    done = finished_ids(out_path)
    todo = [r for r in bank if r["item_id"] not in done]
    log(f"[score_v2] {len(bank)} items, {len(done)} already scored, {len(todo)} to do")
    if not todo:
        return 0
    prompts = [judge.build_prompt(r["question"], r["candidate"]) for r in todo]
    lengths = count_tokens(prompts)
    batches = plan_batches(lengths, max_tokens, max_batch)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n, t0 = 0, time.time()
    with open(out_path, "a") as fh:
        for bi, idx in enumerate(batches):
            res = judge.score_batch([prompts[i] for i in idx])
            for i, sc in zip(idx, res):
                row = {"item_id": todo[i]["item_id"], "model": model, "condition": condition,
                       **{k: sc[k] for k in KEEP}, "prompt_truncated": lengths[i] > max_len}
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            n += len(idx)
            if bi % 20 == 0:
                log(f"  [score_v2] {n}/{len(todo)} ({n / max(1e-9, time.time() - t0):.1f} items/s)")
    return n


def main() -> int:
    from qjudge.core.judge import CONDITIONS, Judge
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, choices=list(JUDGES))
    ap.add_argument("--condition", required=True, choices=list(CONDITIONS))
    ap.add_argument("--bank", default=str(BANKS_DIR / "math_v2_bank.jsonl"))
    ap.add_argument("--partitions", nargs="+", default=None, help="default: every partition in the file")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=16384, help="padded-token budget per batch")
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--prompt", default="math", choices=["math", "mcq", "code"], help="judge prompt (math = the default math prompt)")
    ap.add_argument("--tag", default="v2math", help="run tag: names the output folder and file suffix")
    ap.add_argument("--out-dir", default=None, help="default: $QJUDGE_ROOT/runs/<tag>")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    set_seed(args.seed)
    tag = f"{args.model}__{args.condition}__{args.tag}"
    out_dir = Path(args.out_dir) if args.out_dir else RUNS_DIR / args.tag
    mf = RunManifest(stage=f"score_v2:{tag}", seed=args.seed, extra={"args": vars(args)})
    print(json.dumps(mf.to_dict(), indent=2), flush=True)

    bank = [r for r in read_jsonl(args.bank) if not args.partitions or r["partition"] in args.partitions]
    bank.sort(key=lambda r: r["item_id"])
    if args.limit:
        bank = bank[: args.limit]
    judge = Judge(args.model, JUDGES[args.model], args.condition,
                  prompt={"math": "default", "mcq": "mcq", "code": "code"}[args.prompt])
    print(f"[score_v2] parity labels={judge.parity.label_pair} mass={judge.parity.probe_verdict_mass:.6f}", flush=True)
    tok = judge.tokenizer
    count = lambda ps: [len(x) for x in tok(ps, add_special_tokens=True)["input_ids"]]  # noqa: E731
    import torch
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    n = score_items(judge, bank, out_dir / f"{tag}.jsonl", args.model, args.condition, count,
                    args.max_tokens, args.max_batch, judge.max_len)
    secs = time.time() - t0
    write_json(out_dir / f"{tag}.meta.json", {
        **mf.to_dict(), "model_repo": JUDGES[args.model], "parity": judge.parity.to_dict(),
        "bank": args.bank, "n_bank": len(bank), "n_scored_this_run": n, "seconds_this_run": round(secs, 1),
        "items_per_second_this_run": round(n / max(secs, 1e-9), 2),
        "cost": {**judge.memory_footprint(), "peak_mem_mib_scoring": torch.cuda.max_memory_allocated() >> 20}})
    print(f"[score_v2] done: {n} scored this run in {secs:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
