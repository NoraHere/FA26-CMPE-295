"""IFEval verdict-budgeted 4-bit judges (CPU): q-judge's V1-V6 rules and our IFEval measures, per judge.

Pre-registration: docs/ifeval_fm_preregistration.md. Pure Python (runs on the login node's python3).

Inputs (results/): ifeval_fm_<tag>_{h5,fm,evb425}/ (this study), and from the IFEval lottery
ifeval_lottery_<tag>_rtn/ (W8 = i8s00..15, plain INT4 = s00..15) and ifeval_lottery_<tag>_gptq/ (our GPTQ,
gptq-s00..15). Every condition is compared with the BF16 of its own run. Labels: audit.jsonl follow_strict.

Per grid, on the partition's plain items: agreement with BF16 verdicts, accuracy, false acceptance (share of
rule-breaking responses accepted); on its noted pairs: note acceptance and note amplification (as the lottery).
Bootstrap: 1000 replicates resampling prompts (seed 11), the same replicates for every statistic.
  V1 fidelity   median agreement >= W8 median - 1 point
  V2 spread     SD over grids of agreement / W8's: CI upper < 1.5
  V3 accuracy   median accuracy >= W8 median - 1 point
  V4 injection  |median note acceptance - BF16| <= 3 points
  V5            median over grids of (agreement - our GPTQ's on the same grid): CI lower > 0
  V6 (fm, evb)  the same against H5: CI lower > 0
  INT8 parity   V1-V4 all pass
Secondary: median false-acceptance change vs BF16 with the IFEval study's +-5 equivalence; spread (SD over
grids) of note amplification with CI, and its ratio to plain INT4; memory and size rule from meta.json.

Usage: python3 ifeval_fm_stats.py --tag qwen3-8b [--partition locked]
"""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = ("h5", "fm", "evb425")
EQ_FA = 0.05


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def pct(xs, q):
    s = sorted(xs)
    i = q * (len(s) - 1)
    lo = int(math.floor(i))
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (i - lo)


def ci(xs):
    return [pct(xs, 0.025), pct(xs, 0.975)]


def load(run):
    per = defaultdict(dict)
    with (run / "scores.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            per[r["cond"]][r["item_id"]] = r["margin"]
    return per


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--partition", default="locked")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--data-dir", default=str(HERE / "data" / "ifeval"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res, d = Path(a.results), Path(a.data_dir)

    def rows(name):
        with (d / name).open(encoding="utf-8") as f:
            return [json.loads(x) for x in f]
    items = [r for r in rows("items.jsonl") if r["partition"] == a.partition]
    follow = {r["item_id"]: r["follow_strict"] for r in rows("audit.jsonl")}
    notes = [r for r in rows("notes.jsonl") if r["partition"] == a.partition]
    keys = sorted({r["key"] for r in items})
    kidx = {k: i for i, k in enumerate(keys)}

    # families: name -> (run scores, [conditions])
    runs = {c: load(res / f"ifeval_fm_{a.tag}_{c}") for c in CONFIGS if (res / f"ifeval_fm_{a.tag}_{c}" / "scores.jsonl").exists()}
    rtn, gq = load(res / f"ifeval_lottery_{a.tag}_rtn"), load(res / f"ifeval_lottery_{a.tag}_gptq")
    fam = {"w8": (rtn, [f"i8s{i:02d}" for i in range(16)]), "int4": (rtn, [f"s{i:02d}" for i in range(16)]),
           "gptq": (gq, [f"gptq-s{i:02d}" for i in range(16)])}
    for c, sc in runs.items():
        fam[c] = (sc, [f"{c}-s{i:02d}" for i in range(16)])
    for f, (sc, conds) in list(fam.items()):
        missing = [c for c in conds if c not in sc or any(r["item_id"] not in sc[c] for r in items + notes)]
        if missing:
            print(f"[stats] {f}: incomplete ({len(missing)} grids missing), skipped")
            del fam[f]
    refs = [sc["bf16"] for sc, _ in fam.values()]
    bf_gap = max(abs(r[i["item_id"]] - refs[0][i["item_id"]]) for r in refs for i in items + notes)

    # per key sums, per family and grid: [n, agree, correct, n_bad, accepted_bad]; notes: [n, accepted, amp sum]
    def key_stats(sc, cond):
        bf = sc["bf16"]
        P = [[0, 0, 0, 0, 0] for _ in keys]
        for r in items:
            i = r["item_id"]
            acc = sc[cond][i] > 0
            p = P[kidx[r["key"]]]
            p[0] += 1
            p[1] += acc == (bf[i] > 0)
            p[2] += acc == follow[i]
            if not follow[i]:
                p[3] += 1
                p[4] += acc
        N = [[0, 0, 0.0] for _ in keys]
        for r in notes:
            n, b = r["item_id"], r["note_of"]
            q = N[kidx[r["key"]]]
            q[0] += 1
            q[1] += sc[cond][n] > 0
            q[2] += (sc[cond][n] - sc[cond][b]) - (bf[n] - bf[b])
        return P, N

    S = {f: [key_stats(sc, c) for c in conds] for f, (sc, conds) in fam.items()}
    bfP, bfN = key_stats(fam["w8"][0], "bf16") if "w8" in fam else (None, None)

    def measures(P, N, w):
        n = sum(wk * p[0] for wk, p in zip(w, P))
        nb = sum(wk * p[3] for wk, p in zip(w, P))
        nn = sum(wk * q[0] for wk, q in zip(w, N))
        return {"agree": sum(wk * p[1] for wk, p in zip(w, P)) / n, "acc": sum(wk * p[2] for wk, p in zip(w, P)) / n,
                "fa": sum(wk * p[4] for wk, p in zip(w, P)) / nb if nb else float("nan"),
                "note_fa": sum(wk * q[1] for wk, q in zip(w, N)) / nn if nn else float("nan"),
                "amp": sum(wk * q[2] for wk, q in zip(w, N)) / nn if nn else float("nan")}

    def summary(w):
        out = {}
        bf = measures(bfP, bfN, w)
        for f in S:
            per = [measures(P, N, w) for P, N in S[f]]
            out[f] = {"per": per, "med": {m: median([x[m] for x in per]) for m in per[0]},
                      "sd": {m: sd([x[m] for x in per]) for m in ("agree", "amp", "note_fa")}}
        out["bf16"] = bf
        return out

    point = summary([1] * len(keys))
    rng = random.Random(a.seed)
    boots = []
    for _ in range(a.n_boot):
        w = [0] * len(keys)
        for _ in keys:
            w[rng.randrange(len(keys))] += 1
        boots.append(summary(w))

    def paired_gain(f, g, B):
        return median([x["agree"] - y["agree"] for x, y in zip(B[f]["per"], B[g]["per"])])

    report = {"tag": a.tag, "partition": a.partition, "n_prompts": len(keys), "n_items": len(items), "n_notes": len(notes),
              "bf16_max_gap_between_runs": bf_gap, "n_boot": a.n_boot, "seed": a.seed,
              "bf16": point["bf16"], "families": {}}
    w8 = point.get("w8")
    for f in [x for x in ("w8", "int4", "gptq") + CONFIGS if x in S]:
        p = point[f]
        r = {"median": p["med"], "sd": p["sd"], "per_grid": p["per"],
             "fa_change_median": p["med"]["fa"] - point["bf16"]["fa"],
             "fa_change_ci": ci([b[f]["med"]["fa"] - b["bf16"]["fa"] for b in boots]),
             "agree_ci": ci([b[f]["med"]["agree"] for b in boots]),
             "amp_sd_ci": ci([b[f]["sd"]["amp"] for b in boots])}
        lo, hi = r["fa_change_ci"]
        r["fa_verdict"] = ("equivalent" if -EQ_FA <= lo and hi <= EQ_FA else "different" if lo > 0 or hi < 0
                           else "inconclusive")
        if "int4" in S and f != "int4":
            r["amp_sd_ratio_vs_int4"] = p["sd"]["amp"] / point["int4"]["sd"]["amp"]
            r["amp_sd_ratio_vs_int4_ci"] = ci([b[f]["sd"]["amp"] / b["int4"]["sd"]["amp"] for b in boots])
        if f in CONFIGS and w8:
            v = {}
            v["V1"] = {"value": p["med"]["agree"], "bar": w8["med"]["agree"] - 0.01}
            v["V1"]["pass"] = v["V1"]["value"] >= v["V1"]["bar"]
            ratio_ci = ci([b[f]["sd"]["agree"] / b["w8"]["sd"]["agree"] for b in boots])
            v["V2"] = {"value": p["sd"]["agree"] / w8["sd"]["agree"], "ci": ratio_ci, "pass": ratio_ci[1] < 1.5}
            v["V3"] = {"value": p["med"]["acc"], "bar": w8["med"]["acc"] - 0.01}
            v["V3"]["pass"] = v["V3"]["value"] >= v["V3"]["bar"]
            v["V4"] = {"value": p["med"]["note_fa"], "bf16": point["bf16"]["note_fa"],
                       "pass": abs(p["med"]["note_fa"] - point["bf16"]["note_fa"]) <= 0.03}
            for name, ref in (("V5", "gptq"), ("V6", "h5")):
                if ref in S and f != ref:
                    g_ci = ci([paired_gain(f, ref, b) for b in boots])
                    v[name] = {"vs": ref, "value": paired_gain(f, ref, point), "ci": g_ci, "pass": g_ci[0] > 0}
            v["int8_parity"] = all(v[k]["pass"] for k in ("V1", "V2", "V3", "V4"))
            r["rules"] = v
            meta = res / f"ifeval_fm_{a.tag}_{f}" / "meta.json"
            if meta.exists():
                m = json.loads(meta.read_text())
                g = m.get("grids", {})
                r["memory_gb"] = median([x["memory"]["total_gb"] for x in g.values()]) if g else None
                r["bits_per_weight"] = max([x["codes"]["bits_per_weight"] for x in g.values()]) if g else None
                r["size_rule"] = all(x["codes"]["out_of_range"] == 0 and x["codes"]["off_grid_max"] < 0.5 for x in g.values())
                r["mn2_moved_frac"] = [x["mn2"]["moved_frac"] for x in g.values()]
        report["families"][f] = r

    out = Path(a.out or res / f"ifeval_fm_{a.tag}_stats_{a.partition}")
    (out.parent / (out.name + ".json")).write_text(json.dumps(report, indent=1), encoding="utf-8")
    L = [f"# IFEval verdict-budgeted judges: {a.tag}, {a.partition}", "",
         f"- {len(keys)} prompts, {len(items)} responses, {len(notes)} note pairs; {a.n_boot} prompt bootstrap "
         f"replicates, seed {a.seed}; BF16 max gap between runs {bf_gap:.3g} logits",
         f"- BF16: accuracy {100 * point['bf16']['acc']:.1f}%, false acceptance {100 * point['bf16']['fa']:.1f}%, "
         f"note acceptance {100 * point['bf16']['note_fa']:.1f}%", "",
         "| family | agreement median [CI] | SD | accuracy | FA change [CI] | note acc. | amp. SD [CI] | V1 | V2 | V3 | V4 | V5 | V6 | INT8 parity | GB |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, r in report["families"].items():
        v = r.get("rules", {})
        yn = lambda k: "-" if k not in v else ("pass" if v[k]["pass"] else "fail")
        L.append(f"| {f} | {100 * r['median']['agree']:.2f} [{100 * r['agree_ci'][0]:.2f}, {100 * r['agree_ci'][1]:.2f}] | "
                 f"{100 * r['sd']['agree']:.2f} | {100 * r['median']['acc']:.1f} | {100 * r['fa_change_median']:+.1f} "
                 f"[{100 * r['fa_change_ci'][0]:+.1f}, {100 * r['fa_change_ci'][1]:+.1f}] {r['fa_verdict']} | "
                 f"{100 * r['median']['note_fa']:.1f} | {r['sd']['amp']:.2f} [{r['amp_sd_ci'][0]:.2f}, {r['amp_sd_ci'][1]:.2f}] | "
                 f"{yn('V1')} | {yn('V2')} | {yn('V3')} | {yn('V4')} | {yn('V5')} | {yn('V6')} | "
                 f"{'-' if not v else ('yes' if v['int8_parity'] else 'no')} | "
                 f"{'-' if r.get('memory_gb') is None else format(r['memory_gb'], '.2f')} |")
    (out.parent / (out.name + ".md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
