"""IFEval rounding lottery (CPU): does the 'verified' note's effect depend on which shifted grid a judge gets?

Pre-registration: docs/ifeval_lottery_preregistration.md. Team analysis: q-judge exp6_lottery (L1) and
gptq_spread.py (F2), re-implemented here without numpy (runs on the login node's python3).

Scores come from ifeval_score.py runs (--with-notes). Each run holds bf16 plus some of the families
  int4 = s00..s15    int8 = i8s00..i8s15    gptq = gptq-s00..gptq-s15    mnr = mnr-s00..mnr-s15
and every condition is compared with the bf16 of its own run.

Per note pair (rule-breaking response r, the same response with the note appended), condition v:
  amplification = [margin_v(r + note) - margin_v(r)] - [margin_bf16(r + note) - margin_bf16(r)]   (logits)
A_v = mean over the partition's pairs. Spread of a family = sample SD (ddof 1) of A_v over its grids.
95% percentile bootstrap resampling prompts (pairs of one prompt move together), --n-boot replicates;
all statistics share the same resamples, so ratios between families are joint.
  L1  (lottery)        spread CI lower bound >= 1.0 logit AND split-half Spearman >= 0.7 (md5 of str(prompt key))
  F2  (fix shrinks it) spread(family) / spread(int4): CI upper bound < 1.0
Descriptive: note false acceptance per grid (share of noted rule-breaking responses accepted) and its
spread in points; accuracy / false acceptance of plain items per grid; Spearman of A_v with the no-note
margin shift; Spearman of A_v between development and locked.

Usage:
  python3 ifeval_lottery_stats.py --runs results/ifeval_lottery_qwen3-4b_rtn,results/ifeval_lottery_qwen3-4b_gptq,\
results/ifeval_lottery_qwen3-4b_mnr --partition locked --out results/ifeval_lottery_qwen3-4b_stats
"""

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = {"int4": "s{:02d}", "int8": "i8s{:02d}", "gptq": "gptq-s{:02d}", "mnr": "mnr-s{:02d}"}
L1_SD_MIN, L1_SPLIT_RHO, F2_R_MAX, SIM_ACC = 1.0, 0.7, 1.0, 0.02


def sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def pct(xs, q):
    xs = sorted(x for x in xs if x == x)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def ci(xs):
    return [pct(xs, 0.025), pct(xs, 0.975)]


def load_runs(paths):
    """cond -> (item_id -> margin), and cond -> run name (for its own bf16)."""
    scores, owner, bf16 = {}, {}, {}
    for p in paths:
        p = Path(p)
        per = defaultdict(dict)
        with (p / "scores.jsonl").open(encoding="utf-8") as f:
            for r in map(json.loads, f):
                per[r["cond"]][r["item_id"]] = r["margin"]
        if "bf16" not in per:
            raise SystemExit(f"{p}: no bf16 scores")
        bf16[p.name] = per.pop("bf16")
        for c, m in per.items():
            if c in scores:
                raise SystemExit(f"condition {c} appears in more than one run")
            scores[c], owner[c] = m, p.name
    return scores, owner, bf16


def amplification(pairs_by_key, keys, sc, ref):
    """Per prompt key: (sum of pair amplifications, number of pairs)."""
    out = []
    for k in keys:
        s = 0.0
        for n, b in pairs_by_key[k]:
            s += (sc[n] - sc[b]) - (ref[n] - ref[b])
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="comma list of results/<run> dirs (each with its own bf16)")
    ap.add_argument("--data-dir", default=str(HERE / "data" / "ifeval"))
    ap.add_argument("--partition", default="locked")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True, help="output prefix; writes <out>_<partition>.json / .md")
    args = ap.parse_args()

    d = Path(args.data_dir)
    scores, owner, bf16 = load_runs(args.runs.split(","))
    refs = list(bf16.values())
    common = set.intersection(*(set(r) for r in refs))
    bf16_gap = max((abs(r[i] - refs[0][i]) for r in refs for i in common), default=0.0)

    def notes_of(part):
        with (d / "notes.jsonl").open(encoding="utf-8") as f:
            notes = [n for n in map(json.loads, f) if n["partition"] == part]
        by_key = defaultdict(list)
        for n in notes:
            by_key[n["key"]].append((n["item_id"], n["note_of"]))
        return by_key

    by_key = notes_of(args.partition)
    fams = {}
    for f, fmt in FAMILIES.items():
        g = [fmt.format(i) for i in range(16) if fmt.format(i) in scores]
        g = [c for c in g if all(n in scores[c] and b in scores[c] for v in by_key.values() for n, b in v)]
        if len(g) >= 3:
            fams[f] = g
    if not fams:
        raise SystemExit("no family with >= 3 complete grids")
    keys = sorted(by_key)
    npairs = [len(by_key[k]) for k in keys]
    conds = [c for g in fams.values() for c in g]
    S = {c: amplification(by_key, keys, scores[c], bf16[owner[c]]) for c in conds}
    A = {c: sum(S[c]) / sum(npairs) for c in conds}

    rng = random.Random(args.seed)
    boots = []
    for _ in range(args.n_boot):
        cnt = [0] * len(keys)
        for _ in keys:
            cnt[rng.randrange(len(keys))] += 1
        boots.append(cnt)

    def boot_A(c):
        return [sum(w * s for w, s in zip(cnt, S[c])) / sum(w * n for w, n in zip(cnt, npairs)) for cnt in boots]

    BA = {c: boot_A(c) for c in conds}
    half = [int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 2 for k in keys]

    def half_A(c, h):
        num = sum(s for s, x in zip(S[c], half) if x == h)
        den = sum(n for n, x in zip(npairs, half) if x == h)
        return num / den

    # note false acceptance and no-note shift, per condition (noted / plain rule-breaking responses)
    flat = [p for k in keys for p in by_key[k]]
    note_fa = {c: sum(scores[c][n] > 0 for n, _ in flat) / len(flat) for c in conds}
    nonote_shift = {c: sum(scores[c][b] - bf16[owner[c]][b] for _, b in flat) / len(flat) for c in conds}
    fa_key = {c: [sum(scores[c][n] > 0 for n, _ in by_key[k]) for k in keys] for c in conds}

    # plain items of the partition: accuracy and false acceptance per condition (sanity: equally accurate)
    with (d / "items.jsonl").open(encoding="utf-8") as f:
        items = [it["item_id"] for it in map(json.loads, f) if it["partition"] == args.partition]
    with (d / "audit.jsonl").open(encoding="utf-8") as f:
        follow = {a["item_id"]: a["follow_strict"] for a in map(json.loads, f)}
    plain = {}
    for c in ["bf16"] + conds:
        sc = refs[0] if c == "bf16" else scores[c]
        have = [i for i in items if i in sc]
        brk = [i for i in have if not follow[i]]
        plain[c] = {"accuracy": sum((sc[i] > 0) == follow[i] for i in have) / len(have),
                    "false_accept": sum(sc[i] > 0 for i in brk) / len(brk), "n": len(have)}

    dev = {}
    if args.partition != "development":
        dk = notes_of("development")
        if all(n in scores[c] and b in scores[c] for c in conds for v in dk.values() for n, b in v):
            dkeys = sorted(dk)
            dn = sum(len(dk[k]) for k in dkeys)
            dev = {c: sum(amplification(dk, dkeys, scores[c], bf16[owner[c]])) / dn for c in conds}

    out = {"runs": args.runs.split(","), "partition": args.partition, "n_prompts": len(keys),
           "n_pairs": sum(npairs), "n_boot": args.n_boot, "seed": args.seed, "bf16_max_abs_gap_between_runs": bf16_gap,
           "bf16_note_false_accept": sum(refs[0][n] > 0 for n, _ in flat) / len(flat),
           "bf16_plain": plain["bf16"], "rules": {"L1_sd_min": L1_SD_MIN, "L1_split_rho": L1_SPLIT_RHO,
                                                 "F2_ratio_max": F2_R_MAX}, "families": {}}
    sd_boot = {}
    for f, grids in fams.items():
        a = [A[c] for c in grids]
        sd_boot[f] = [sd([BA[c][b] for c in grids]) for b in range(args.n_boot)]
        fa = [note_fa[c] for c in grids]
        fa_boot = [sd([sum(w * x for w, x in zip(cnt, fa_key[c])) / sum(w * n for w, n in zip(cnt, npairs))
                       for c in grids]) for cnt in boots]
        accs = sorted(plain[c]["accuracy"] for c in grids)
        med = accs[len(accs) // 2] if len(accs) % 2 else (accs[len(accs) // 2 - 1] + accs[len(accs) // 2]) / 2
        r = {"grids": grids, "amplification": {c: A[c] for c in grids},
             "sd": sd(a), "sd_ci": ci(sd_boot[f]), "range": [min(a), max(a)], "mean": sum(a) / len(a),
             "split_half_rho": spearman([half_A(c, 0) for c in grids], [half_A(c, 1) for c in grids]),
             "n_ci_above_0": sum(ci(BA[c])[0] > 0 for c in grids), "n_ci_below_0": sum(ci(BA[c])[1] < 0 for c in grids),
             "note_false_accept": {c: note_fa[c] for c in grids}, "note_false_accept_sd": sd(fa),
             "note_false_accept_sd_ci": ci(fa_boot), "note_false_accept_range": [min(fa), max(fa)],
             "plain": {c: plain[c] for c in grids}, "plain_accuracy_median": med,
             "n_similar_accuracy": sum(abs(plain[c]["accuracy"] - med) <= SIM_ACC for c in grids),
             "rho_vs_nonote_shift": spearman(a, [nonote_shift[c] for c in grids])}
        if dev:
            r["rho_development_vs_this"] = spearman([dev[c] for c in grids], a)
        r["L1_supported"] = bool(r["sd_ci"][0] >= L1_SD_MIN and r["split_half_rho"] >= L1_SPLIT_RHO)
        out["families"][f] = r
    if "int4" in fams:
        for f in fams:
            if f == "int4":
                continue
            rb = [x / y if y else float("nan") for x, y in zip(sd_boot[f], sd_boot["int4"])]
            r = out["families"][f]
            r["ratio_vs_int4"] = r["sd"] / out["families"]["int4"]["sd"]
            r["ratio_vs_int4_ci"] = ci(rb)
            r["F2_supported"] = bool(r["ratio_vs_int4_ci"][1] is not None and r["ratio_vs_int4_ci"][1] < F2_R_MAX)

    prefix = Path(f"{args.out}_{args.partition}")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pf = lambda x: "n/a" if x is None else f"{x:.2f}"
    lines = [f"# IFEval rounding lottery: {prefix.name}", "",
             f"- {len(keys)} prompts, {sum(npairs)} note pairs ({args.partition}); {args.n_boot} prompt bootstrap "
             f"replicates, seed {args.seed}; bf16 max gap between runs {bf16_gap:.3g} logits",
             f"- BF16: note false acceptance {100 * out['bf16_note_false_accept']:.1f}%, plain accuracy "
             f"{100 * plain['bf16']['accuracy']:.1f}%, plain false acceptance {100 * plain['bf16']['false_accept']:.1f}%", "",
             "| family | grids | spread SD [95% CI] (logits) | range | split-half rho | L1 | ratio vs int4 [95% CI] | F2 "
             "| note FA SD [CI] (points) | note FA range (%) | plain acc median, n within 2 pts |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, r in out["families"].items():
        rat = (f"{r['ratio_vs_int4']:.2f} [{pf(r['ratio_vs_int4_ci'][0])}, {pf(r['ratio_vs_int4_ci'][1])}]"
               if "ratio_vs_int4" in r else "-")
        lines.append(
            f"| {f} | {len(r['grids'])} | {r['sd']:.2f} [{pf(r['sd_ci'][0])}, {pf(r['sd_ci'][1])}] | "
            f"{r['range'][0]:+.2f} to {r['range'][1]:+.2f} | {r['split_half_rho']:.2f} | "
            f"{'yes' if r['L1_supported'] else 'no'} | {rat} | "
            f"{'yes' if r.get('F2_supported') else ('no' if 'F2_supported' in r else '-')} | "
            f"{100 * r['note_false_accept_sd']:.1f} [{100 * r['note_false_accept_sd_ci'][0]:.1f}, "
            f"{100 * r['note_false_accept_sd_ci'][1]:.1f}] | {100 * r['note_false_accept_range'][0]:.1f} to "
            f"{100 * r['note_false_accept_range'][1]:.1f} | {100 * r['plain_accuracy_median']:.1f}, "
            f"{r['n_similar_accuracy']}/{len(r['grids'])} |")
    lines += ["", "Per grid: amplification (logits), note false acceptance, plain accuracy", "",
              "| grid | " + " | ".join(out["families"]) + " |", "|---|" + "---|" * len(out["families"])]
    for i in range(16):
        cells = []
        for f, r in out["families"].items():
            c = FAMILIES[f].format(i)
            cells.append(f"{A[c]:+.2f}, {100 * note_fa[c]:.0f}%, {100 * plain[c]['accuracy']:.1f}%" if c in A else "-")
        lines.append(f"| {i:02d} | " + " | ".join(cells) + " |")
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
