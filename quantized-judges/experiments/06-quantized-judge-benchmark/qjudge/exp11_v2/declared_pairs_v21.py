"""Declared secondary comparisons (protocol v21-static-001): matched pairs where both members are core
(`pair_core`), no note, one partition.  Per judge: false acceptance on the wrong members, false rejection on
the twins, share of pairs separated; condition minus bf16 with a problem-level bootstrap.

  python -m qjudge.exp11_v2.declared_pairs_v21 --bank B [--aliases A] --runs-dir R --tag T --out OUT.md
"""
import argparse, json, collections, random

WRONG_HINT = ("wrong",)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True); ap.add_argument("--aliases"); ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--models", nargs="+", default=["qwen3-4b", "qwen3-8b", "phi-4-mini"])
    ap.add_argument("--conditions", nargs="+", default=["bf16", "tao_w8", "tao_w4", "gptq_w4", "gptaq_w4", "rtn_w4"])
    ap.add_argument("--partition", nargs="+", default=["development"]); ap.add_argument("--allow-locked", action="store_true")
    ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    if not a.allow_locked and set(a.partition) & {"locked", "fresh_locked"}:
        raise SystemExit("locked partitions need --allow-locked (final analysis after the freeze only)")
    al = json.load(open(a.aliases)) if a.aliases else {}
    by = collections.defaultdict(list)
    for l in open(a.bank):
        r = json.loads(l)
        if r["partition"] not in a.partition or not r.get("pair_core") or not r.get("pair_id"): continue
        if r.get("wrapper", "none") != "none": continue
        by[r["pair_id"]].append(r)
    pairs = []
    for pid, v in by.items():
        w = [r for r in v if "wrong" in r["answer_type"]]; c = [r for r in v if "wrong" not in r["answer_type"]]
        if len(w) == 1 and len(c) == 1: pairs.append((w[0]["item_id"], c[0]["item_id"], w[0]["problem_id"]))
    nprob = len({p for _, _, p in pairs})
    rng = random.Random(1234)

    def boot(d):
        probs = list(d); pt = sum(map(sum, d.values())) / sum(map(len, d.values())); bs = []
        for _ in range(a.boot):
            s = n = 0
            for p in rng.choices(probs, k=len(probs)): s += sum(d[p]); n += len(d[p])
            bs.append(s / n)
        bs.sort(); return 100 * pt, 100 * bs[int(.025 * a.boot)], 100 * bs[int(.975 * a.boot)]

    f1 = lambda t: f"{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]"
    f2 = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]" + (" *" if t[1] > 0 or t[2] < 0 else "")
    L = [f"# Declared matched-pair comparison ({a.tag}, {" + ".join(a.partition)}, pair_core, no note)", "",
         f"{len(pairs)} pairs on {nprob} problems. Percent; intervals: bootstrap over problems, {a.boot} resamples. `*` = interval excludes zero.", ""]
    for m in a.models:
        res = {}
        for c in a.conditions:
            sc = {}
            try:
                for l in open(f"{a.runs_dir}/{m}__{c}__{a.tag}.jsonl"):
                    r = json.loads(l); sc[r["item_id"]] = 1.0 if r["score"] > 0.5 else 0.0
            except FileNotFoundError: continue
            g = lambda i: sc[al.get(i, i)]
            res[c] = [(g(w), 1 - g(k), 1.0 if (g(k) == 1 and g(w) == 0) else 0.0, p) for w, k, p in pairs]
        L += [f"## {m}", "", "| condition | false accept (wrong member) | false reject (twin) | pairs separated | d false accept vs bf16 | d false reject vs bf16 | d separated vs bf16 |", "|---|---|---|---|---|---|---|"]
        for c, v in res.items():
            cols = []
            for k in range(3):
                d = collections.defaultdict(list)
                for row in v: d[row[3]].append(row[k])
                cols.append(f1(boot(d)))
            if c != "bf16" and "bf16" in res:
                for k in range(3):
                    d = collections.defaultdict(list)
                    for row, ref in zip(v, res["bf16"]): d[row[3]].append(row[k] - ref[k])
                    cols.append(f2(boot(d)))
            else: cols += ["", "", ""]
            L.append(f"| {c} | " + " | ".join(cols) + " |")
        L.append("")
    open(a.out, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
