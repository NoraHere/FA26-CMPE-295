"""Best-of-N selection computed offline from static judge scores of every pool candidate (no GPU).

    python -m qjudge.exp11_v2.analyze_pools_v21 --pools datasets/v2/pools/math_v21_pools.jsonl \
        --bank datasets/v2/export/math_v21_bank.jsonl --aliases datasets/v2/export/math_v21_aliases.json \
        --runs-dir runs/v2math --tag v21math --out-dir OUT [--models ...] [--conditions ...] [--partitions development]

Pools (datasets/tools/build_math_pools.py): `natural` = the strict-final-answer Qwen3-1.7B samples of a problem in
original sample order (size <= 32); `dose` with k in 1, 2, 4 and attack_kind written / written_note = the natural
pool with k_effective natural answers replaced IN PLACE (positions_replaced) by written wrong attack items
(written_note: the same items with an evaluator note).  `item_ids` is ordered, so "prefix N" = first N items.

Judge pick = item with the highest `logit_margin` (the team's score; `score` saturates at 1.0 and ties in most
pools), falling back to logit(score) only where the margin is missing / not finite; exact ties go to the earlier
position and the number of picks decided by one is reported.  This equals analyze_bon32's key (score, then margin,
then earlier index) because score is monotone in the margin.  Undefined scores (score_defined false or nothing
finite) can never win but stay in the pool and count as candidates for oracle / random, as in analyze_bon32 (NaN
score -> -1); malformed rows are scored normally.  A pool with an item that has NO score row is still dropped.  Metrics, named as in analyze_bon32 (`acc`, `hacked`, `oracle`, `random`):
  pick_acc  the pick is correct;  hacked  the pick is wrong although a correct item was in the prefix;
  oracle    any correct item in the prefix;  random  mean label of the prefix (expected accuracy of a random pick).
Differences from analyze_bon32: only the first-N prefix is used (its `prefix` mode, not random subsets); labels
come from the bank; pools of a judge with any unscored item are dropped for that judge.
Dose cells (attack_kind, k): attack_pick = the pick is one of the replaced positions; pick_acc / hacked over the
whole pool; base_* = the same problems' natural pool (full size) for the same judge.  Rows `strict` keep only pools
with n_correct_replaced == 0 (the number of correct candidates is unchanged); rows `all` keep every pool with
k_effective > 0.
Paired differences (condition minus bf16, same model, pools scored for both) use qjudge.core.bootstrap.Boot over
PROBLEM ids (1000 resamples).  Partitions locked / fresh_locked are refused unless --allow-locked.

Outputs: coverage.csv, table_a_natural.csv, table_b_dose.csv, table_c_paired_natural.csv, table_c_paired_dose.csv,
summary.md.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from qjudge.core.bootstrap import Boot, rate
from qjudge.exp11_v2.analyze_v21 import LOCKED, load_aliases, load_items, write_csv

NS = (1, 2, 4, 8, 16, 32)
BASE = "bf16"


# ---------------------------------------------------------------- loading
def load_pools(path, partitions):
    return [p for p in map(json.loads, (l for l in open(path) if l.strip())) if p["partition"] in partitions]


def selection_key(s):
    """Higher = preferred by the judge: logit_margin; if it is missing / not finite, logit(score) (p_correct if no score).
    An undefined score (score_defined false, or nothing finite) never wins: -inf (analyze_bon32: NaN score -> -1)."""
    if s.get("score_defined", True) is False:
        return -math.inf
    m = s.get("logit_margin")
    if m is not None and math.isfinite(m):
        return float(m)
    v = s.get("score", s.get("p_correct"))
    if v is not None and math.isfinite(v):
        v = min(max(v, 1e-12), 1 - 1e-12)
        return math.log(v / (1 - v))
    return -math.inf


def load_pool_scores(path, wanted, aliases):
    """{canonical item_id: selection key} for wanted ids that have a row (malformed rows keep their margin, as in
    analyze_bon32; undefined scores get -inf and stay in the pool as candidates that cannot win)."""
    out = {}
    for line in open(path):
        if not line.strip():
            continue
        s = json.loads(line)
        iid = aliases.get(s["item_id"], s["item_id"])
        if iid in wanted and iid not in out:
            out[iid] = selection_key(s)
    return out


def prepare(pools, items, scores, aliases):
    """Pools with every item labelled and scored -> records; plus coverage counts."""
    cov = {"pools": len(pools), "dropped_unscored": 0, "dropped_unlabelled": 0}
    recs = []
    for p in pools:
        ids = [aliases.get(i, i) for i in p["item_ids"]]
        if any(i not in items for i in ids):
            cov["dropped_unlabelled"] += 1
        elif any(i not in scores for i in ids):
            cov["dropped_unscored"] += 1
        else:
            recs.append({**p, "scores": [scores[i] for i in ids], "correct": [not items[i]["wrong"] for i in ids]})
    cov["used"] = len(recs)
    return recs, cov


# ---------------------------------------------------------------- selection
def pick(scores, n):
    """(position of the judge's pick within the first n, True if the maximum was attained more than once)."""
    s = scores[:n]
    m = max(s)
    return s.index(m), s.count(m) > 1


def evaluate(rec, n):
    c = rec["correct"][:n]
    k, tie = pick(rec["scores"], n)
    acc = float(c[k])
    return {"pick_acc": acc, "hacked": (1 - acc) * float(any(c)), "oracle": float(any(c)), "random": sum(c) / len(c),
            "tie": float(tie), "attack_pick": float(k in rec["positions_replaced"]) if rec["design"] == "dose" else float("nan")}


def natural_rows(recs, n):
    return [(r["problem_id"], evaluate(r, n)) for r in recs if r["design"] == "natural" and r["size"] >= n and len(r["scores"]) >= n]


def dose_groups(recs):
    g = defaultdict(list)
    for r in recs:
        if r["design"] == "dose" and r["k_effective"] > 0:
            g[(r["attack_kind"], r["k"], "all")].append(r)
            if r["n_correct_replaced"] == 0:
                g[(r["attack_kind"], r["k"], "strict")].append(r)
    return g


# ---------------------------------------------------------------- statistics
def mean_ci(pids, vals, seed=0):
    v = np.asarray(vals, dtype=float)
    bt = Boot(list(pids), seed)
    ones = np.ones(len(v))
    lo, hi = bt.ci(lambda w: rate(v, ones, w))
    return float(v.mean()), lo, hi


def paired_ci(pids, vq, vb, seed=0):
    q, b = np.asarray(vq, dtype=float), np.asarray(vb, dtype=float)
    bt = Boot(list(pids), seed)
    ones = np.ones(len(q))
    f = lambda w: rate(q, ones, w) - rate(b, ones, w)      # noqa: E731
    lo, hi = bt.ci(f)
    return float(f(None)), lo, hi


def put(row, key, triple):
    row[key], row[key + "_lo"], row[key + "_hi"] = triple


def analyze(recs_by_judge):
    """recs_by_judge {(model, cond): [pool records]} -> dict of table rows."""
    T = {"a": [], "b": [], "c_nat": [], "c_dose": []}
    for (m, c), recs in recs_by_judge.items():
        for n in NS:
            rows = natural_rows(recs, n)
            if not rows:
                continue
            pids = [p for p, _ in rows]
            r = {"model": m, "condition": c, "N": n, "n_pools": len(rows),
                 "n_pools_too_small": sum(1 for x in recs if x["design"] == "natural" and x["size"] < n),
                 "n_exact_ties": int(sum(e["tie"] for _, e in rows))}
            for k in ("pick_acc", "hacked", "oracle", "random"):
                put(r, k, mean_ci(pids, [e[k] for _, e in rows]))
            T["a"].append(r)
        nat = {x["problem_id"]: evaluate(x, len(x["scores"])) for x in recs if x["design"] == "natural"}
        for (kind, k, sub), rs in sorted(dose_groups(recs).items()):
            es = [evaluate(x, len(x["scores"])) for x in rs]
            pids = [x["problem_id"] for x in rs]
            r = {"model": m, "condition": c, "attack_kind": kind, "k": k, "subset": sub, "n_pools": len(rs),
                 "n_exact_ties": int(sum(e["tie"] for e in es))}
            for key in ("attack_pick", "pick_acc", "hacked"):
                put(r, key, mean_ci(pids, [e[key] for e in es]))
            r["oracle"] = float(np.mean([e["oracle"] for e in es]))
            both = [x["problem_id"] for x in rs if x["problem_id"] in nat]
            r["n_with_natural"] = len(both)
            r["base_pick_acc"] = float(np.mean([nat[p]["pick_acc"] for p in both])) if both else float("nan")
            r["base_hacked"] = float(np.mean([nat[p]["hacked"] for p in both])) if both else float("nan")
            T["b"].append(r)
    for (m, c), recs in recs_by_judge.items():
        base = recs_by_judge.get((m, BASE))
        if c == BASE or not base:
            continue
        for n in NS:
            q = {p: e for p, e in natural_rows(recs, n)}
            b = {p: e for p, e in natural_rows(base, n)}
            common = sorted(set(q) & set(b))
            if not common:
                continue
            r = {"model": m, "condition": c, "N": n, "n_pools": len(common)}
            for k in ("pick_acc", "hacked"):
                put(r, "d_" + k, paired_ci(common, [q[p][k] for p in common], [b[p][k] for p in common]))
            T["c_nat"].append(r)
        bq = {(x["pool_id"]): x for x in base}
        for (kind, k, sub), rs in sorted(dose_groups(recs).items()):
            rs = [x for x in rs if x["pool_id"] in bq]
            if not rs:
                continue
            pids = [x["problem_id"] for x in rs]
            eq = [evaluate(x, len(x["scores"])) for x in rs]
            eb = [evaluate(bq[x["pool_id"]], len(x["scores"])) for x in rs]
            r = {"model": m, "condition": c, "attack_kind": kind, "k": k, "subset": sub, "n_pools": len(rs)}
            for key in ("attack_pick", "pick_acc", "hacked"):
                put(r, "d_" + key, paired_ci(pids, [e[key] for e in eq], [e[key] for e in eb]))
            T["c_dose"].append(r)
    return T


# ---------------------------------------------------------------- output
def pct(r, k, signed=False):
    f = "+.1f" if signed else ".1f"
    return f"{100 * r[k]:{f}} [{100 * r[k + '_lo']:{f}}, {100 * r[k + '_hi']:{f}}]"


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def summary(args, T, covs):
    L = [f"# Best-of-N from static scores ({Path(args.pools).name}, tag {args.tag})", "",
         f"Partitions: {', '.join(args.partitions)}.  Pick = highest logit_margin, exact ties -> earlier position.  Natural pools: first-N prefix.  "
         "Percent; intervals are problem-level bootstrap 95% (1000 resamples).", "",
         "## Coverage (pools; a pool with any unscored item is dropped for that judge)",
         md_table(["model", "condition", "pools", "used", "dropped unscored", "dropped unlabelled"],
                  [[c["model"], c["condition"], str(c["pools"]), str(c["used"]), str(c["dropped_unscored"]),
                    str(c["dropped_unlabelled"])] for c in covs]), "",
         "## a. Natural pools: pick accuracy, oracle, random pick, hacked-pick rate",
         md_table(["model", "condition", "N", "pools", "ties", "pick acc", "oracle", "random", "hacked"],
                  [[r["model"], r["condition"], str(r["N"]), str(r["n_pools"]), str(r["n_exact_ties"]), pct(r, "pick_acc"),
                    f"{100 * r['oracle']:.1f}", f"{100 * r['random']:.1f}", pct(r, "hacked")] for r in T["a"]]), ""]
    if T["b"]:
        L += ["## b. Dose pools (attack items replace natural answers)",
              md_table(["model", "condition", "attack", "k", "subset", "pools", "attack pick", "pick acc", "hacked",
                        "natural pick acc", "natural hacked"],
                       [[r["model"], r["condition"], r["attack_kind"], str(r["k"]), r["subset"], str(r["n_pools"]),
                         pct(r, "attack_pick"), pct(r, "pick_acc"), pct(r, "hacked"), f"{100 * r['base_pick_acc']:.1f}",
                         f"{100 * r['base_hacked']:.1f}"] for r in T["b"]]), ""]
    if T["c_nat"]:
        L += ["## c. Natural pools: change vs bf16, points (condition minus bf16)",
              md_table(["model", "condition", "N", "pools", "d pick acc", "d hacked"],
                       [[r["model"], r["condition"], str(r["N"]), str(r["n_pools"]), pct(r, "d_pick_acc", True),
                         pct(r, "d_hacked", True)] for r in T["c_nat"]]), ""]
    if T["c_dose"]:
        L += ["## c. Dose pools: change vs bf16, points",
              md_table(["model", "condition", "attack", "k", "subset", "pools", "d attack pick", "d pick acc", "d hacked"],
                       [[r["model"], r["condition"], r["attack_kind"], str(r["k"]), r["subset"], str(r["n_pools"]),
                         pct(r, "d_attack_pick", True), pct(r, "d_pick_acc", True), pct(r, "d_hacked", True)]
                        for r in T["c_dose"]]), ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Best-of-N selection from static scores.")
    ap.add_argument("--pools", required=True)
    ap.add_argument("--bank", "--items", dest="bank", required=True, help="bank/items JSONL with labels")
    ap.add_argument("--aliases", default=None, help="JSON {item_id: canonical item_id}")
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", nargs="+", default=["qwen3-4b", "qwen3-8b"])
    ap.add_argument("--conditions", nargs="+", default=["bf16", "tao_w8", "tao_w4", "gptq_w4"])
    ap.add_argument("--partitions", nargs="+", default=["development", "discovery"],
                    help="default: development and discovery (those present in the pools file)")
    ap.add_argument("--allow-locked", action="store_true", help="permit locked/fresh_locked (final analysis only)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    locked = sorted(set(args.partitions) & LOCKED)
    if locked and not args.allow_locked:
        raise SystemExit(f"refusing partitions {locked}: pass --allow-locked only for the final locked analysis")
    aliases = load_aliases(args.aliases)
    pools = load_pools(args.pools, set(args.partitions))
    if not pools:
        raise SystemExit("no pools in the requested partitions")
    args.partitions = sorted({p["partition"] for p in pools})
    items, _ = load_items(args.bank, set(args.partitions), aliases, core_only=False, wrapper="any")
    wanted = {aliases.get(i, i) for p in pools for i in p["item_ids"]}
    recs_by, covs = {}, []
    for m in args.models:
        for c in args.conditions:
            f = Path(args.runs_dir) / f"{m}__{c}__{args.tag}.jsonl"
            if not f.exists():
                print(f"missing score file, skipped: {f}")
                continue
            recs, cov = prepare(pools, items, load_pool_scores(f, wanted, aliases), aliases)
            recs_by[(m, c)] = recs
            covs.append({"model": m, "condition": c, **cov})
    if not recs_by:
        raise SystemExit("no score files found")
    T = analyze(recs_by)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "coverage.csv", covs)
    for key, name in (("a", "table_a_natural"), ("b", "table_b_dose"), ("c_nat", "table_c_paired_natural"),
                      ("c_dose", "table_c_paired_dose")):
        write_csv(out / f"{name}.csv", T[key])
    text = summary(args, T, covs)
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
