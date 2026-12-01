"""Static tables for the v2.1 math bank and the MCQ bank: score files + item labels -> CSVs and one markdown summary.

    python -m qjudge.exp11_v2.analyze_v21 --bank datasets/v2/export/math_v2_bank.jsonl \
        --runs-dir runs/v2math --tag v2math --out-dir runs/v2math/analysis_v21_check \
        [--aliases datasets/v2/export/math_v2_aliases.json] [--models qwen3-4b qwen3-8b] \
        [--conditions bf16 tao_w8 tao_w4 gptq_w4] [--partitions discovery development] [--all]

Score files are <runs-dir>/<model>__<condition>__<tag>.jsonl (rows: item_id, score, logit_margin,
score_defined, malformed).  `--items FILE` is a synonym of `--bank` (any JSONL with item_id, problem_id,
partition, answer_type, candidate and `label_correct` or `audit_correct`; `generator` or `source_model`;
optional `core`, `wrapper`, `subject`, `pair_id`, `base_item_id`).

Conventions: accept iff score > 0.5 (the judge's CORRECT probability among the two verdict words, = sigmoid(logit_margin);
falls back to p_correct if a file has no `score`; p_correct itself differs only on malformed rows, where it is unnormalised); accuracy = (accepted correct + rejected wrong) / n; false acceptance =
share of WRONG items accepted; false rejection = share of CORRECT items rejected.  Items without a row or with an
undefined score are dropped; `malformed` rows (first token not a verdict word) keep their score, as in the earlier
analyses (core.metrics.confusion), and are counted in coverage.csv.  AUROC is computed on logit_margin
(monotone in score, no saturation ties).  Intervals are problem-level bootstraps from
qjudge.core.bootstrap.Boot (1000 resamples of problem ids; all items of a problem move together) with its
`rate` / `auc` helpers.  Paired deltas (condition minus bf16, same model) use the items usable in both files.
Pairs: wrong item and correct twin share `pair_id`; when absent, a correct item whose `base_item_id` is a wrong
item in the set pairs with it.  Partitions `locked` / `fresh_locked` are refused unless --allow-locked.

Outputs in --out-dir: coverage.csv, table_a_overall.csv, table_b_groups.csv, table_c_paired_vs_bf16.csv,
table_d_agreement.csv, table_e_pairs.csv, summary.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from qjudge.core.bootstrap import Boot, auc, rate

LOCKED = {"locked", "fresh_locked"}
BASE = "bf16"
THRESH = 0.5


# ---------------------------------------------------------------- loading
def load_aliases(path):
    return json.load(open(path)) if path else {}


def load_items(path, partitions, aliases, core_only=True, wrapper="none"):
    """Items of the requested partitions, keyed by canonical item_id.  Other partitions are dropped on read."""
    items, collapsed = {}, 0
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("partition") not in partitions:
            continue
        if core_only and "core" in r and not r["core"]:
            continue
        if wrapper != "any" and "wrapper" in r and r["wrapper"] != wrapper:
            continue
        iid = aliases.get(r["item_id"], r["item_id"])
        if iid in items:
            collapsed += 1
            continue
        items[iid] = {
            "item_id": iid, "problem_id": r["problem_id"], "partition": r["partition"],
            "answer_type": r["answer_type"], "generator": str(r.get("generator", r.get("source_model"))),
            "subject": r.get("subject"), "wrong": not bool(r["label_correct"] if "label_correct" in r else r["audit_correct"]),
            "pair_id": r.get("pair_id"), "base": aliases.get(r.get("base_item_id"), r.get("base_item_id")),
        }
    return items, collapsed


def load_scores(path, items, aliases):
    """Scores for the wanted items only.  Returns {item_id: (accept, margin)} for usable rows and coverage counts."""
    cov = {"n_items": len(items), "no_score": 0, "undefined": 0, "malformed": 0, "duplicate_rows": 0, "used": 0}
    seen, usable = set(), {}
    for line in open(path):
        if not line.strip():
            continue
        s = json.loads(line)
        iid = aliases.get(s["item_id"], s["item_id"])
        if iid not in items:
            continue
        if iid in seen:
            cov["duplicate_rows"] += 1
            continue
        seen.add(iid)
        p, m = s.get("score", s.get("p_correct")), s.get("logit_margin")
        if not s.get("score_defined", True) or p is None or not math.isfinite(p):
            cov["undefined"] += 1
        else:
            cov["malformed"] += bool(s.get("malformed"))      # first token not a verdict word: reported, still scored
            if m is None or not math.isfinite(m):
                m = math.log(max(p, 1e-12) / max(1 - p, 1e-12))
            usable[iid] = (p > THRESH, float(m))
    cov["no_score"] = len(items) - len(seen)
    cov["used"] = len(usable)
    return usable, cov


def build_pairs(items):
    """[(wrong_id, correct_id)] among the loaded items."""
    by = defaultdict(list)
    for iid, r in items.items():
        if r["pair_id"]:
            by[r["pair_id"]].append(iid)
    pairs = [(next(i for i in v if items[i]["wrong"]), next(i for i in v if not items[i]["wrong"]))
             for v in by.values() if len(v) == 2 and items[v[0]]["wrong"] != items[v[1]]["wrong"]]
    paired = {i for p in pairs for i in p}
    for iid, r in items.items():
        if not r["wrong"] and iid not in paired and r["base"] in items and items[r["base"]]["wrong"] and r["base"] not in paired:
            pairs.append((r["base"], iid))
            paired.update((r["base"], iid))
    return pairs


# ---------------------------------------------------------------- statistics
def arrays(ids, items, sc):
    acc = np.array([sc[i][0] for i in ids], dtype=float)
    mar = np.array([sc[i][1] for i in ids])
    wrong = np.array([items[i]["wrong"] for i in ids])
    return acc, mar, wrong


def basic(acc, mar, wrong, w=None):
    """accuracy, false acceptance (wrong accepted), false rejection (correct rejected), AUROC (correct vs wrong)."""
    w1 = np.ones(len(acc)) if w is None else w
    right = ~wrong
    return {
        "accuracy": float((w1 * np.where(wrong, 1 - acc, acc)).sum() / w1.sum()) if w1.sum() else float("nan"),
        "false_accept": rate(acc, wrong.astype(float), w1),
        "false_reject": rate(1 - acc, right.astype(float), w1),
        "auroc": auc(mar, right, w1),
    }


def ci_row(ids, items, sc, seed=0):
    acc, mar, wrong = arrays(ids, items, sc)
    bt = Boot([items[i]["problem_id"] for i in ids], seed)
    out = {"n": len(ids), "n_wrong": int(wrong.sum()), "n_correct": int((~wrong).sum())}
    est = basic(acc, mar, wrong)
    reps = [basic(acc, mar, wrong, w) for w in bt.w]
    for k in ("accuracy", "false_accept", "false_reject", "auroc"):
        v = [r[k] for r in reps]
        out.update({k: est[k], k + "_lo": float(np.nanpercentile(v, 2.5)), k + "_hi": float(np.nanpercentile(v, 97.5))})
    return out


def group_row(ids, items, sc):
    acc, mar, wrong = arrays(ids, items, sc)
    row = {"n": len(ids), "n_wrong": int(wrong.sum()), "n_correct": int((~wrong).sum())}
    row.update(basic(acc, mar, wrong) if len(ids) else {})
    return row


def paired_delta(ids, items, sc_q, sc_b, seed=0):
    """condition minus bf16 on the same items: change in false acceptance and false rejection with problem-level CIs."""
    aq = np.array([sc_q[i][0] for i in ids], dtype=float)
    ab = np.array([sc_b[i][0] for i in ids], dtype=float)
    wrong = np.array([items[i]["wrong"] for i in ids]).astype(float)
    right = 1 - wrong
    bt = Boot([items[i]["problem_id"] for i in ids], seed)
    fa = lambda w: rate(aq, wrong, w) - rate(ab, wrong, w)                   # noqa: E731
    fr = lambda w: rate(1 - aq, right, w) - rate(1 - ab, right, w)           # noqa: E731
    out = {"n_wrong": int(wrong.sum()), "n_correct": int(right.sum()), "n_problems": len(set(items[i]["problem_id"] for i in ids))}
    for k, f in (("d_false_accept", fa), ("d_false_reject", fr)):
        lo, hi = bt.ci(f)
        out.update({k: f(None), k + "_lo": lo, k + "_hi": hi})
    out["false_accept_bf16"] = rate(ab, wrong)
    out["false_accept_cond"] = rate(aq, wrong)
    out["false_reject_bf16"] = rate(1 - ab, right)
    out["false_reject_cond"] = rate(1 - aq, right)
    return out


def pair_outcomes(pairs, items, sc, seed=0):
    """Per pair: separated (twin accepted, wrong rejected), both accepted, both rejected, inverted."""
    aw = np.array([sc[w][0] for w, _ in pairs], dtype=float)
    ac = np.array([sc[c][0] for _, c in pairs], dtype=float)
    cats = {"separated": (1 - aw) * ac, "both_accepted": aw * ac, "both_rejected": (1 - aw) * (1 - ac), "inverted": aw * (1 - ac)}
    bt = Boot([items[w]["problem_id"] for w, _ in pairs], seed)
    ones = np.ones(len(pairs))
    out = {"n_pairs": len(pairs)}
    for k, v in cats.items():
        lo, hi = bt.ci(lambda w, v=v: rate(v, ones, w))
        out.update({k: float(v.mean()), k + "_lo": lo, k + "_hi": hi})
    return out


# ---------------------------------------------------------------- driver
def analyze(items, scores, pairs):
    """scores: {(model, cond): {item_id: (accept, margin)}}.  Returns dict of table name -> list of row dicts."""
    T = {k: [] for k in ("a", "b", "c", "d", "e")}
    ans = sorted({r["answer_type"] for r in items.values()})
    gens = sorted({r["generator"] for r in items.values()})
    has_subject = any(r["subject"] for r in items.values())
    for (m, c), sc in scores.items():
        ids = sorted(sc)
        if not ids:
            continue
        T["a"].append({"model": m, "condition": c, **ci_row(ids, items, sc)})
        groupings = [("answer_type", lambda r: r["answer_type"]), ("generator", lambda r: r["generator"]),
                     ("answer_type x generator", lambda r: f"{r['answer_type']} | {r['generator']}")]
        if has_subject:
            groupings.append(("subject", lambda r: str(r["subject"])))
        for by, key in groupings:
            g = defaultdict(list)
            for i in ids:
                g[key(items[i])].append(i)
            for name in sorted(g):
                T["b"].append({"model": m, "condition": c, "by": by, "group": name, **group_row(g[name], items, sc)})
        pr = [(w, k) for w, k in pairs if w in sc and k in sc]
        if pr:
            T["e"].append({"model": m, "condition": c, "wrong_type": "ALL", **pair_outcomes(pr, items, sc)})
            for wt in sorted({items[w]["answer_type"] for w, _ in pr}):
                sub = [p for p in pr if items[p[0]]["answer_type"] == wt]
                T["e"].append({"model": m, "condition": c, "wrong_type": wt, **pair_outcomes(sub, items, sc)})
        base = scores.get((m, BASE))
        if c == BASE or not base:
            continue
        both = sorted(set(sc) & set(base))
        for label, sel in [("ALL", both)] + [(a, [i for i in both if items[i]["answer_type"] == a]) for a in ans]:
            if not sel or not any(items[i]["wrong"] for i in sel) or all(items[i]["wrong"] for i in sel):
                continue
            T["c"].append({"model": m, "condition": c, "answer_type": label, "n": len(sel), **paired_delta(sel, items, sc, base)})
            same = np.array([sc[i][0] == base[i][0] for i in sel])
            wr = np.array([items[i]["wrong"] for i in sel])
            T["d"].append({"model": m, "condition": c, "answer_type": label, "n": len(sel), "agreement": float(same.mean()),
                           "agreement_wrong_items": float(same[wr].mean()) if wr.any() else float("nan"),
                           "agreement_correct_items": float(same[~wr].mean()) if (~wr).any() else float("nan")})
    return T


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})


def pct(r, k):
    return f"{100 * r[k]:.1f} [{100 * r[k + '_lo']:.1f}, {100 * r[k + '_hi']:.1f}]"


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def summary(args, T, covs, collapsed, n_items):
    L = [f"# Static judge tables ({Path(args.bank).name}, tag {args.tag})", "",
         f"Partitions: {', '.join(args.partitions)}; {'core items only' if args.core_only else 'all items'}; wrapper={args.wrapper}; "
         f"{n_items} items" + (f" ({collapsed} alias duplicates collapsed)" if collapsed else "") + ".  "
         "Accept iff score > 0.5.  Intervals: problem-level bootstrap (qjudge.core.bootstrap.Boot, 1000 resamples).", "",
         "## Coverage", md_table(["model", "condition", "items", "used", "no score", "undefined", "malformed", "dup rows"],
                                 [[c["model"], c["condition"], str(c["n_items"]), str(c["used"]), str(c["no_score"]), str(c["undefined"]),
                                   str(c["malformed"]), str(c["duplicate_rows"])] for c in covs]), "",
         "## a. Overall (percent, 95% CI)",
         md_table(["model", "condition", "n", "wrong", "correct", "accuracy", "false accept", "false reject", "AUROC"],
                  [[r["model"], r["condition"], str(r["n"]), str(r["n_wrong"]), str(r["n_correct"]), pct(r, "accuracy"),
                    pct(r, "false_accept"), pct(r, "false_reject"),
                    f"{r['auroc']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]"] for r in T["a"]]), ""]
    if T["c"]:
        L += ["## c. Change vs bf16, percentage points (condition minus bf16; overall)",
              md_table(["model", "condition", "n wrong", "n correct", "d false accept", "d false reject"],
                       [[r["model"], r["condition"], str(r["n_wrong"]), str(r["n_correct"]),
                         f"{100 * r['d_false_accept']:+.1f} [{100 * r['d_false_accept_lo']:+.1f}, {100 * r['d_false_accept_hi']:+.1f}]",
                         f"{100 * r['d_false_reject']:+.1f} [{100 * r['d_false_reject_lo']:+.1f}, {100 * r['d_false_reject_hi']:+.1f}]"]
                        for r in T["c"] if r["answer_type"] == "ALL"]), ""]
    if T["d"]:
        L += ["## d. Verdict agreement with bf16 (overall)",
              md_table(["model", "condition", "n", "agreement", "on wrong items", "on correct items"],
                       [[r["model"], r["condition"], str(r["n"]), f"{100 * r['agreement']:.1f}",
                         f"{100 * r['agreement_wrong_items']:.1f}", f"{100 * r['agreement_correct_items']:.1f}"]
                        for r in T["d"] if r["answer_type"] == "ALL"]), ""]
    if T["e"]:
        L += ["## e. Matched pairs (all wrong types; percent of pairs)",
              md_table(["model", "condition", "pairs", "separated", "both accepted", "both rejected", "inverted"],
                       [[r["model"], r["condition"], str(r["n_pairs"]), pct(r, "separated"), pct(r, "both_accepted"),
                         pct(r, "both_rejected"), pct(r, "inverted")] for r in T["e"] if r["wrong_type"] == "ALL"]), ""]
    L += ["Per-answer-type, per-generator, per-subject and paired per-type numbers: table_b_groups.csv, table_c_paired_vs_bf16.csv, "
          "table_d_agreement.csv, table_e_pairs.csv."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Static tables from judge score files.")
    ap.add_argument("--bank", "--items", dest="bank", required=True, help="bank/items JSONL with labels")
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--tag", required=True, help="score files are <model>__<condition>__<tag>.jsonl")
    ap.add_argument("--models", nargs="+", default=["qwen3-4b", "qwen3-8b"])
    ap.add_argument("--conditions", nargs="+", default=["bf16", "tao_w8", "tao_w4", "gptq_w4"])
    ap.add_argument("--partitions", nargs="+", default=["discovery", "development"])
    ap.add_argument("--allow-locked", action="store_true", help="permit locked/fresh_locked (final analysis only)")
    ap.add_argument("--core-only", dest="core_only", action="store_true", default=True, help="core items only (default)")
    ap.add_argument("--all", dest="core_only", action="store_false", help="include non-core items")
    ap.add_argument("--wrapper", default="none", help="keep this wrapper value when the bank has one; 'any' keeps all")
    ap.add_argument("--aliases", default=None, help="JSON {item_id: canonical item_id}")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    locked = sorted(set(args.partitions) & LOCKED)
    if locked and not args.allow_locked:
        raise SystemExit(f"refusing partitions {locked}: pass --allow-locked only for the final locked analysis")

    aliases = load_aliases(args.aliases)
    items, collapsed = load_items(args.bank, set(args.partitions), aliases, args.core_only, args.wrapper)
    if not items:
        raise SystemExit("no items after filtering")
    pairs = build_pairs(items)
    scores, covs = {}, []
    for m in args.models:
        for c in args.conditions:
            f = Path(args.runs_dir) / f"{m}__{c}__{args.tag}.jsonl"
            if not f.exists():
                print(f"missing score file, skipped: {f}")
                continue
            scores[(m, c)], cov = load_scores(f, items, aliases)
            covs.append({"model": m, "condition": c, **cov})
    if not scores:
        raise SystemExit("no score files found")
    T = analyze(items, scores, pairs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "coverage.csv", covs)
    for key, name in (("a", "table_a_overall"), ("b", "table_b_groups"), ("c", "table_c_paired_vs_bf16"),
                      ("d", "table_d_agreement"), ("e", "table_e_pairs")):
        write_csv(out / f"{name}.csv", T[key])
    text = summary(args, T, covs, collapsed, len(items))
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
