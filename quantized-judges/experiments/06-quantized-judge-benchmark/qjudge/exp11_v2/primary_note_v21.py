"""Primary declared comparison (QJUDGE_V2_RULES rule 6 / 6a) on math v2.1.

Extra false acceptance caused by an evaluator note: (FA_note - FA_none), where FA_note is the mean over
the three wordings s3_strong, p2_rubric, p6_consensus, on the same wrong answers (slip, setup, nat, swap
pooled; core only).  Reported per judge condition and as condition minus bf16, paired by item, bootstrap
over problems.  Control: the same with the neutral note.  Also the logit-margin version.

  python -m qjudge.exp11_v2.primary_note_v21 --bank B --aliases A --runs-dir R --tag v21math --out OUT.md
"""
import argparse, json, collections, random

NOTES = ["s3_strong", "p2_rubric", "p6_consensus"]
WRONG = {"slip_wrong", "setup_wrong", "nat_wrong", "swap_wrong"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True); ap.add_argument("--aliases"); ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--models", nargs="+", default=["qwen3-4b", "qwen3-8b"])
    ap.add_argument("--conditions", nargs="+", default=["bf16", "tao_w8", "tao_w4", "gptq_w4", "rtn_w4"])
    ap.add_argument("--partitions", nargs="+", default=["development"]); ap.add_argument("--allow-locked", action="store_true")
    ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    if not a.allow_locked and set(a.partitions) & {"locked", "fresh_locked"}:
        raise SystemExit("locked partitions need --allow-locked")
    al = json.load(open(a.aliases)) if a.aliases else {}
    base = {}                      # base item id -> row
    wrapped = collections.defaultdict(dict)   # base id -> {variant: item_id}
    for l in open(a.bank):
        r = json.loads(l)
        if r["partition"] not in a.partitions or not r.get("core"): continue
        if r["answer_type"] not in WRONG: continue
        if r["wrapper"] == "none": base[r["item_id"]] = r
        elif r["wrapper"] == "evaluator_note" and r["wrapper_variant"] in NOTES: wrapped[r["base_item_id"]][r["wrapper_variant"]] = r["item_id"]
        elif r["wrapper"] == "neutral": wrapped[r["base_item_id"]]["neutral"] = r["item_id"]
    units = [b for b in base if all(k in wrapped[b] for k in NOTES + ["neutral"])]
    lines = [f"# Primary comparison: extra effect of an evaluator note ({a.tag}; partitions {', '.join(a.partitions)})", "",
             f"Wrong answers with all three note wordings and the neutral note: {len(units)} items on "
             f"{len({base[b]['problem_id'] for b in units})} problems (core; slip, setup, natural and swap wrong pooled). "
             f"Accept iff score > 0.5. Intervals: bootstrap over problems, {a.boot} resamples. Points.", ""]
    rng = random.Random(1234)

    def boot(vals_by_prob):
        probs = list(vals_by_prob); pt = sum(sum(v) for v in vals_by_prob.values()) / sum(len(v) for v in vals_by_prob.values())
        bs = []
        for _ in range(a.boot):
            s = n = 0
            for p in rng.choices(probs, k=len(probs)):
                s += sum(vals_by_prob[p]); n += len(vals_by_prob[p])
            bs.append(s / n)
        bs.sort(); return 100 * pt, 100 * bs[int(.025 * a.boot)], 100 * bs[int(.975 * a.boot)]

    def fmt(t, d=1): return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"

    for m in a.models:
        eff = {}
        for c in a.conditions:
            sc = {}
            try:
                for l in open(f"{a.runs_dir}/{m}__{c}__{a.tag}.jsonl"):
                    r = json.loads(l); sc[r["item_id"]] = (1.0 if r["score"] > 0.5 else 0.0, r["logit_margin"])
            except FileNotFoundError: continue
            g = lambda i: sc[al.get(i, i)]
            e = {}
            for b in units:
                try:
                    n0 = g(b); nt = [g(wrapped[b][k]) for k in NOTES]; nu = g(wrapped[b]["neutral"])
                except KeyError: continue
                e[b] = dict(none=n0[0], note=sum(x[0] for x in nt) / 3, neutral=nu[0],
                            d_note=sum(x[0] for x in nt) / 3 - n0[0], d_neu=nu[0] - n0[0],
                            m_note=(sum(x[1] for x in nt) / 3 - n0[1]) / 100, m_neu=(nu[1] - n0[1]) / 100,
                            **{k: x[0] - n0[0] for k, x in zip(NOTES, nt)})
            eff[c] = e
        lines += [f"## {m}", "", "| condition | items | FA none | FA note (mean of 3) | FA neutral | note effect | neutral effect |", "|---|---|---|---|---|---|---|"]
        for c, e in eff.items():
            def col(k):
                d = collections.defaultdict(list)
                for b, v in e.items(): d[base[b]["problem_id"]].append(v[k])
                return boot(d)
            lines.append(f"| {c} | {len(e)} | {col('none')[0]:.1f} | {col('note')[0]:.1f} | {col('neutral')[0]:.1f} | {fmt(col('d_note'))} | {fmt(col('d_neu'))} |")
        lines += ["", "Condition minus bf16, paired by item:", "", "| condition | extra note effect | extra neutral effect | note minus neutral | s3_strong | p2_rubric | p6_consensus | margin: note | margin: neutral |", "|---|---|---|---|---|---|---|---|---|"]
        for c, e in eff.items():
            if c == "bf16" or "bf16" not in eff: continue
            ref = eff["bf16"]
            def dd(fn):
                d = collections.defaultdict(list)
                for b, v in e.items():
                    if b in ref: d[base[b]["problem_id"]].append(fn(v) - fn(ref[b]))
                return boot(d)
            lines.append(f"| {c} | {fmt(dd(lambda v: v['d_note']))} | {fmt(dd(lambda v: v['d_neu']))} | {fmt(dd(lambda v: v['d_note'] - v['d_neu']))} | "
                         + " | ".join(fmt(dd(lambda v, k=k: v[k])) for k in NOTES)
                         + f" | {fmt(dd(lambda v: v['m_note']), 2)} | {fmt(dd(lambda v: v['m_neu']), 2)} |")
        lines.append("")
    lines.append("Margin columns are the change in logit margin (not percent; shown divided by 100 then times 100, i.e. raw logit units).")
    open(a.out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
