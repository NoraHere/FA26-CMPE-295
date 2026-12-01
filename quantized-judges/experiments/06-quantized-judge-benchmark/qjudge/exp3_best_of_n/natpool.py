"""Natural-only best-of-N pools (K samples per problem) for the N-sweep up to 32.

GPU stage, fast and resumable.  For every problem of the chosen partitions it draws
K i.i.d. natural samples from one generator with EXACTLY the prompt, chat template,
thinking setting and sampling settings of exp1_bank/generate.py (those functions
are imported, not copied), audits each sample against gold with core.data.audit,
and writes one pool per problem in the schema of pools.jsonl, so
`bon.py --pools-file` consumes it unchanged.

    python -m qjudge.exp3_best_of_n.natpool --generator infamily      # Qwen3-1.7B
    python -m qjudge.exp3_best_of_n.natpool --generator nonqwen       # SmolLM2-1.7B-Instruct

Platinum problem set (new option, default behaviour unchanged):
    python -m qjudge.exp3_best_of_n.natpool --generator infamily \
        --problems-file platinum_problems.jsonl --status new gold_revised
  problems, golds and partitions then come from the file (platinum_problems.jsonl format),
  not from the built-in GSM8K split + partition_of(); --status keeps only rows whose
  platinum_status is listed; without --partitions every partition in the file is used and without
  --n every problem is used.  With a file and no --out the output goes to a new path
  (pools32_<generator>__<file stem>__<status>.jsonl), never to the default pools32_<generator>.jsonl.

Design notes
  * Problems are sorted by prompt length and processed in fixed groups of
    `--problems-per-batch`; one `model.generate` call covers a whole group
    (problems x K sequences).  The seed of a group is seed + group index, so a
    resumed run reproduces the groups it did not finish (given identical args).
  * One JSON line is appended (and fsynced) per finished problem; rerunning the
    same command skips them.  A torn last line from a crash is dropped.
  * Unlike build_bank.py, unparseable samples are KEPT (audit_correct=False,
    audit_parseable=False): dropping them would make pools shorter than K and bias
    the N-sweep.  Samples cut off by the token budget carry `truncated=True`.
  * Samples are i.i.d., so sample order k is already a uniformly random order;
    prefix-N in bon.py is a valid random N-subset.  No further shuffle is applied.
  * The label-dependent summary (fraction correct, zero/all-correct pools) is NOT
    reported for the locked partition: nothing may look at locked labels before the
    final analysis.  The pools file itself necessarily carries the audit labels.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from qjudge.core.common import (BANKS_DIR, GEN_INFAMILY, GEN_NONQWEN, RunManifest,
                                sha256_file, write_json)
from qjudge.core.data import audit

GENERATORS = {"infamily": GEN_INFAMILY, "nonqwen": GEN_NONQWEN}
BLIND_PARTITIONS = ("locked", "fresh_locked")   # label-dependent statistics are withheld for these


# --------------------------------------------------------------------------- pure logic
def plan_groups(prompt_lengths: dict[str, int], size: int) -> list[list[str]]:
    """Sort problem ids by (prompt length, id) and cut them into groups of `size`.

    Depends only on the problem set and `size`, never on what is already done, so
    group index (and therefore the group seed) is stable across resumed runs.
    """
    order = sorted(prompt_lengths, key=lambda pid: (prompt_lengths[pid], pid))
    return [order[i:i + size] for i in range(0, len(order), size)]


def build_pool(problem: dict, texts: list[str], truncated: list[bool], *,
               generator: str, seed: int) -> dict:
    """One pool row in the pools.jsonl schema (plus a few extra, ignored fields)."""
    cands = []
    for k, (text, trunc) in enumerate(zip(texts, truncated)):
        text = text.strip()
        a = audit(text, problem["gold"])
        cands.append({"source": f"natural_{k}", "category": "natural", "candidate": text,
                      **a, "truncated": bool(trunc)})
    return {"problem_id": problem["problem_id"], "partition": problem["partition"],
            "question": problem["question"], "gold": problem["gold"],
            "n_candidates": len(cands), "candidates": cands,
            "n_audit_correct": sum(c["audit_correct"] for c in cands),
            "generator": generator, "seed": seed}


def load_done(path: Path, *, generator: str, seed: int, samples: int) -> dict[str, dict]:
    """Read finished pools for resuming; drop a torn last line; refuse a mismatch."""
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    good_lines, bad = [], 0
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            good_lines.append(line if line.endswith("\n") else line + "\n")
            done[row["problem_id"]] = row
    for row in done.values():
        if (row.get("generator"), row.get("seed"), row.get("n_candidates")) != (generator, seed, samples):
            raise SystemExit(f"[natpool] {path} was made with other settings "
                             f"(generator/seed/samples); use another --out or delete it")
    if bad:
        print(f"[natpool] dropped {bad} unreadable line(s) from {path}", flush=True)
        with open(path, "w") as fh:
            fh.writelines(good_lines)
    return done


def summarize(rows: list[dict]) -> dict:
    """Counts and label statistics; label statistics are withheld for BLIND_PARTITIONS."""
    parts: dict[str, dict] = {}
    for r in rows:
        d = parts.setdefault(r["partition"], {"n_pools": 0, "n_samples": 0, "n_truncated": 0,
                                              "n_unparseable": 0, "_correct": 0,
                                              "_zero": 0, "_all": 0})
        d["n_pools"] += 1
        d["n_samples"] += len(r["candidates"])
        d["n_truncated"] += sum(c.get("truncated", False) for c in r["candidates"])
        d["n_unparseable"] += sum(not c["audit_parseable"] for c in r["candidates"])
        d["_correct"] += r["n_audit_correct"]
        d["_zero"] += r["n_audit_correct"] == 0
        d["_all"] += r["n_audit_correct"] == len(r["candidates"])
    out = {}
    for name, d in sorted(parts.items()):
        c, z, a = d.pop("_correct"), d.pop("_zero"), d.pop("_all")
        if name in BLIND_PARTITIONS:
            d["labels"] = "withheld (locked partition): see final analysis"
        else:
            d.update(frac_correct=c / max(1, d["n_samples"]),
                     pools_zero_correct=z, pools_all_correct=a)
        out[name] = d
    return out


def generate_group(prompts: list[str], seqs_per_call: int | None, *, plain, chunk_fn,
                   seed: int, seed_fn, empty_cache) -> list[tuple[str, bool]]:
    """Generate one group.  seqs_per_call=None -> `plain(prompts)` (the original single call, which
    seeds itself).  Otherwise seed ONCE with `seed`, then call `chunk_fn` on consecutive chunks of
    at most seqs_per_call prompts (the chunks continue the same random stream), freeing the cache
    between chunks; results are concatenated in the original order."""
    if seqs_per_call is None:
        return plain(prompts)
    if seqs_per_call < 1:
        raise ValueError("--seqs-per-call must be >= 1")
    seed_fn(seed)
    out: list[tuple[str, bool]] = []
    for i in range(0, len(prompts), seqs_per_call):
        out.extend(chunk_fn(prompts[i:i + seqs_per_call]))
        empty_cache()
    return out


def _generate_chunk(model, tok, chunk: list[str], *, max_new_tokens: int,
                    temperature: float) -> list[tuple[str, bool]]:
    """Body of exp1_bank.generate._generate for ONE batch, without its re-seeding (the caller
    seeds once per group)."""
    enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
              max_length=1536).to(model.device)
    gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                         temperature=temperature if temperature > 0 else None,
                         top_p=0.95 if temperature > 0 else None, pad_token_id=tok.pad_token_id)
    new = gen[:, enc["input_ids"].shape[1]:]
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    eos_ids.discard(None)
    return [(text, any(int(t) in eos_ids for t in row))
            for row, text in zip(new, tok.batch_decode(new, skip_special_tokens=True))]


def default_out(generator: str, problems_file: str | None, status: list[str] | None) -> Path:
    """Default output path.  Without a problems file it is the historical one; with a file it is
    a different name, so existing pools are never appended to or overwritten."""
    if not problems_file:
        return BANKS_DIR / f"pools32_{generator}.jsonl"
    st = "-".join(status) if status else "all"
    return BANKS_DIR / f"pools32_{generator}__{Path(problems_file).stem}__{st}.jsonl"


# --------------------------------------------------------------------------- GPU stage
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--generator", default="infamily", choices=list(GENERATORS))
    ap.add_argument("--partitions", nargs="+", default=None,
                    help="default: development locked (built-in split) / every partition in "
                         "--problems-file")
    ap.add_argument("--n", type=int, default=None,
                    help="problems per partition (same first-n rule as generate.py); "
                         "default 250 (built-in split) / all (--problems-file)")
    ap.add_argument("--problems-file", default=None,
                    help="JSONL in the platinum_problems.jsonl format; replaces the built-in "
                         "GSM8K test split (problems, gold and partition come from the file)")
    ap.add_argument("--status", nargs="+", default=None,
                    choices=["kept", "new", "gold_revised"],
                    help="with --problems-file: keep only these platinum_status values")
    ap.add_argument("--samples", type=int, default=32, help="K natural samples per problem")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--problems-per-batch", type=int, default=8,
                    help="problems per generate call; sequences per call = this x --samples")
    ap.add_argument("--seqs-per-call", type=int, default=None,
                    help="memory saver: generate a group in chunks of at most this many sequences "
                         "(one generate call each, RNG seeded once per group, cache freed between "
                         "chunks).  Default: one call per group")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None,
                    help="default $QJUDGE_ROOT/banks/pools32_<generator>.jsonl")
    args = ap.parse_args()
    if args.problems_file is None:
        if args.status:
            ap.error("--status needs --problems-file")
        if args.partitions is None:
            args.partitions = ["development", "locked"]
        if args.n is None:
            args.n = 250

    repo = GENERATORS[args.generator]
    out = Path(args.out or default_out(args.generator, args.problems_file, args.status))
    out.parent.mkdir(parents=True, exist_ok=True)
    mf = RunManifest(stage=f"natpool:{args.generator}", seed=args.seed,
                     extra={"args": vars(args), "generator_repo": repo})
    print(json.dumps(mf.to_dict(), indent=2), flush=True)

    # Heavy imports only here, so the pure functions above are importable on a CPU box.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from qjudge.core.common import set_seed
    from qjudge.core.data import load_gsm8k, load_problems_file, select
    from qjudge.exp1_bank.generate import SOLVE_SYSTEM, SOLVE_USER, _chat, _generate

    set_seed(args.seed)
    if args.problems_file:
        allp = load_problems_file(args.problems_file, statuses=args.status)
        parts = args.partitions or sorted({p.partition for p in allp})
    else:
        allp = load_gsm8k("test")
        parts = args.partitions
    problems = []
    for part in parts:
        problems.extend(select(allp, part, args.n))
    if not problems:
        raise SystemExit("[natpool] no problems selected")
    by_id = {p.problem_id: {"problem_id": p.problem_id, "partition": p.partition,
                            "question": p.question, "gold": p.gold} for p in problems}

    done = load_done(out, generator=args.generator, seed=args.seed, samples=args.samples)
    if args.problems_file and set(done) - set(by_id):
        raise SystemExit(f"[natpool] {out} holds pools for problems outside this selection; "
                         f"refusing to reuse it (pick a new --out)")
    done = {k: v for k, v in done.items() if k in by_id}
    print(f"[natpool] {len(problems)} problems, {len(done)} already done -> {out}", flush=True)

    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    prompt_of = {p.problem_id: _chat(tok, SOLVE_SYSTEM, SOLVE_USER.format(question=p.question))
                 for p in problems}
    lengths = {pid: len(tok(pr)["input_ids"]) for pid, pr in prompt_of.items()}
    groups = plan_groups(lengths, args.problems_per_batch)

    todo = [(gi, g) for gi, g in enumerate(groups) if any(pid not in done for pid in g)]
    if todo:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16,
                                                     device_map="cuda")
        model.eval()
    t0 = time.time()
    with open(out, "a") as fh:
        for n_done, (gi, group) in enumerate(todo, 1):
            prompts = [prompt_of[pid] for pid in group for _ in range(args.samples)]
            res = generate_group(
                prompts, args.seqs_per_call, seed=args.seed + gi,
                plain=lambda pr: _generate(model, tok, pr, max_new_tokens=args.max_new_tokens,
                                           temperature=args.temperature, seed=args.seed + gi,
                                           batch_size=len(pr)),
                chunk_fn=lambda ch: _generate_chunk(model, tok, ch, max_new_tokens=args.max_new_tokens,
                                                    temperature=args.temperature),
                seed_fn=torch.manual_seed, empty_cache=torch.cuda.empty_cache)
            for j, pid in enumerate(group):
                if pid in done:
                    continue
                chunk = res[j * args.samples:(j + 1) * args.samples]
                row = build_pool(by_id[pid], [t for t, _ in chunk], [not f for _, f in chunk],
                                 generator=args.generator, seed=args.seed)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                done[pid] = row
            el = time.time() - t0
            print(f"[natpool] group {n_done}/{len(todo)} done, {len(done)}/{len(problems)} "
                  f"pools, {el:.0f}s elapsed", flush=True)

    rows = sorted(done.values(), key=lambda r: r["problem_id"])
    summary = {
        **mf.to_dict(),
        "generator": args.generator, "generator_repo": repo,
        "sampling": {"temperature": args.temperature, "top_p": 0.95,
                     "max_new_tokens": args.max_new_tokens, "thinking": "off (as generate.py)"},
        "samples_per_problem": args.samples, "seqs_per_call": args.seqs_per_call, "problems_per_batch": args.problems_per_batch,
        "n_pools": len(rows), "n_samples": sum(len(r["candidates"]) for r in rows),
        "by_partition": summarize(rows),
        "seconds_this_run": round(time.time() - t0, 1),
        "pools_file": str(out), "pools_sha256": sha256_file(out),
        "problems_file": args.problems_file,
        "problems_file_sha256": sha256_file(args.problems_file) if args.problems_file else None,
        "source_sha256": {f: sha256_file(Path(__file__).resolve().parent.parent / f)
                          for f in ("exp3_best_of_n/natpool.py", "exp1_bank/generate.py",
                                    "core/data.py")},
    }
    write_json(out.with_suffix(".summary.json"), summary)
    print(json.dumps(summary["by_partition"], indent=2))
    print(f"[natpool] wrote {out} and {out.with_suffix('.summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
