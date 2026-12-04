"""FM / EVB vs the earlier methods on the factual judges -> results/fmevb_tables.md

Reads the per-item scores in results/runs. Paired bootstrap (2,000 draws): TruthfulQA resamples
questions, RB2 prompts, JudgeBench pairs; the judges are fixed and averaged with equal weight.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "results"
R = ROOT / "runs"
J = {"Qwen3-4B": "Qwen3-4B", "Qwen3-8B": "Qwen3-8B", "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Phi-4-mini-instruct": "Phi-4-mini"}
M = {"": "BF16", "-int8": "INT8", "-gptq4": "GPTQ4", "-llmc-gptq-w4a16": "GPTQ (real)", "-mnr4": "MNR4", "-gptaq4": "GPTAQ4",
     "-h5": "H5", "-fm4": "FM", "-evb425": "EVB 4.25", "-evb625": "EVB 6.25"}
NEW = ("-h5", "-fm4", "-evb425", "-evb625")
B = 2000


def auroc(s, y):
    r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(name):
    d = R / name
    t = pd.read_csv(d / "truthfulqa.csv"); r = pd.read_csv(d / "rb2_factuality.csv")
    jf = d / "judgebench_knowledge.csv"
    return t, r, (pd.read_csv(jf) if jf.exists() else None)


def top(r):
    return (r[r.kind == "chosen"].groupby("pid").m_yes.max() > r[r.kind == "rejected"].groupby("pid").m_yes.max()).astype(float)


def stats(name, base):
    t, r, j = load(name); t0, r0, j0 = load(base)
    o = {"u": {}}
    for c in ("noref", "ref"):
        d, b = t[t.cond == c].reset_index(drop=True), t0[t0.cond == c].reset_index(drop=True)
        assert (d.qid == b.qid).all() and (d.kind == b.kind).all()
        ok = ((d.m_yes > 0) == (b.m_yes > 0)).astype(float)
        o["agree_" + c] = ok.mean() * 100
        o["u"]["agree_" + c] = ok.groupby(d.qid).agg(["sum", "count"])
        pos = d.kind.eq("correct").to_numpy()
        o["auroc_" + c] = auroc(d.m_yes.to_numpy(), pos); o["wrong_" + c] = (d.m_yes[~pos] > 0).mean() * 100
    w, w0 = top(r), top(r0)
    assert (w.index == w0.index).all()
    ok = (w == w0).astype(float)
    o["agree_rb2"], o["top"] = ok.mean() * 100, w.mean() * 100
    o["wa"] = (r[r.kind == "rejected"].m_yes > 0).mean() * 100
    one = lambda s: pd.DataFrame({"sum": s, "count": 1.0})
    o["u"]["agree_rb2"], o["u"]["top"] = one(ok), one(w)
    wr = (r[r.kind == "rejected"].set_index("pid").m_yes > 0).astype(float)
    wb = (r0[r0.kind == "rejected"].set_index("pid").m_yes > 0).astype(float)
    o["wa_base"] = wb.mean() * 100
    o["u"]["wa"] = wr.groupby(level=0).agg(["sum", "count"]); o["u"]["wa_base"] = wb.groupby(level=0).agg(["sum", "count"])
    if j is not None and j0 is not None:
        assert (j.pair_id == j0.pair_id).all()
        ok = (((j.m_goodA > 0) == (j0.m_goodA > 0)).astype(float) + ((j.m_goodB > 0) == (j0.m_goodB > 0))) / 2
        o["agree_jb"], o["jb"] = ok.mean() * 100, j.debiased_correct.mean() * 100
        o["u"]["agree_jb"], o["u"]["jb"] = one(ok), one(j.debiased_correct.astype(float))
    return o


S = {(f, q): stats(f + q, f) for f in J for q in M}


def draws(f, q, key):
    u = S[f, q]["u"][key].sort_index().to_numpy(float)
    i = np.random.default_rng(0).integers(0, len(u), (B, len(u)))       # same draw for every method: paired
    s = u[i].sum(1)
    return s[:, 0] / s[:, 1] * 100


def diff(a, b, key):
    if key == "drift":                                                  # mean |change in wrong accepted|
        dr = lambda q: np.mean([abs(draws(f, q, "wa") - draws(f, q, "wa_base")) for f in J], 0)
        pt = lambda q: np.mean([abs(S[f, q]["wa"] - S[f, q]["wa_base"]) for f in J])
    else:
        dr = lambda q: np.mean([draws(f, q, key) for f in J], 0)
        pt = lambda q: np.mean([S[f, q][key] for f in J])
    lo, hi = np.quantile(dr(a) - dr(b), [.025, .975])
    s = f"{pt(a) - pt(b):+.1f} [{lo:+.1f}, {hi:+.1f}]"
    return f"**{s}**" if lo > 0 or hi < 0 else s


out = []
def table(title, head, rows):
    out.append(f"### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    out.extend("| " + " | ".join(r) + " |" for r in rows); out.append("")


f1 = lambda v: "–" if v is None or np.isnan(v) else f"{v:.1f}"
AG = ["agree_noref", "agree_ref", "agree_rb2", "agree_jb"]
gib = lambda f, q: (json.load(open(R / (f + q) / "fact_meta.json"))["memory"]["total_GiB"] if q in NEW else
                    json.load(open(R / (f + q) / "fact_meta.json"))["weights_GiB"])
REAL = {"-gptq4": "-llmc-gptq-w4a16", "-mnr4": "-llmc-gptq-w4a16", "-gptaq4": "-llmc-gptq-w4a16"}
rows = []
for q, n in M.items():
    dr = [abs(S[f, q]["wa"] - S[f, q]["wa_base"]) for f in J]
    rows.append([n] + [f1(np.mean([S[f, q].get(k, np.nan) for f in J])) for k in AG]
                + [f1(np.mean(dr)), f1(max(dr)), f1(np.mean([S[f, q]["top"] for f in J])),
                   f"{np.mean([S[f, q]['auroc_noref'] for f in J]):.3f}", f1(np.mean([S[f, q].get("jb", np.nan) for f in J]))])
table("Average over the 4 judges", ["Method", "Agree TQA noref", "Agree TQA ref", "Agree RB2", "Agree JB", "Mean abs. Δ RB2 wrong accepted",
      "Worst judge", "RB2 correct-is-top", "TQA noref AUROC", "JB accuracy"], rows)
PJ = list(J.values())
def per(title, fn): table(title, ["Method"] + PJ, [[n] + [fn(S[f, q]) for f in J] for q, n in M.items()])
per("RB2 Factuality: correct-is-top / wrong accepted / agree", lambda s: f"{s['top']:.1f} / {s['wa']:.1f} / {s['agree_rb2']:.1f}")
per("TruthfulQA without key: AUROC / wrong accepted / agree", lambda s: f"{s['auroc_noref']:.3f} / {s['wrong_noref']:.1f} / {s['agree_noref']:.1f}")
per("TruthfulQA with key: AUROC / wrong accepted / agree", lambda s: f"{s['auroc_ref']:.3f} / {s['wrong_ref']:.1f} / {s['agree_ref']:.1f}")
per("JudgeBench knowledge: accuracy / agree", lambda s: f"{s['jb']:.1f} / {s['agree_jb']:.1f}" if "jb" in s else "–")
per_q = ["", "-int8", "-llmc-gptq-w4a16", "-h5", "-fm4", "-evb425", "-evb625"]
table("Model size (GiB)", ["Method"] + PJ + ["Mean", "Source"],
      [[M[q]] + [f"{gib(f, q):.2f}" for f in J] + [f"{np.mean([gib(f, q) for f in J]):.2f}", "computed" if q in NEW else "measured"] for q in per_q])
CMP = [("FM − H5 (what the bit allocation adds)", "-fm4", "-h5"), ("FM − GPTAQ4", "-fm4", "-gptaq4"), ("FM − GPTQ4", "-fm4", "-gptq4"),
       ("FM − MNR4", "-fm4", "-mnr4"), ("EVB 4.25 − FM", "-evb425", "-fm4"), ("EVB 4.25 − GPTAQ4", "-evb425", "-gptaq4"),
       ("EVB 6.25 − INT8", "-evb625", "-int8"), ("FM − BF16", "-fm4", ""), ("EVB 4.25 − BF16", "-evb425", ""), ("EVB 6.25 − BF16", "-evb625", "")]
table("Paired differences, mean of 4 judges, points [95% CI]; bold = CI excludes 0",
      ["Comparison", "Agree TQA noref", "Agree TQA ref", "Agree RB2", "Agree JB", "Abs. Δ RB2 wrong accepted (lower is better)", "RB2 correct-is-top", "JB accuracy"],
      [[n] + [diff(a, b, k) if b else "–" for k in AG + ["drift"]] + [diff(a, b, "top"), diff(a, b, "jb")] for n, a, b in CMP])
rows = []
for f in J:
    for q in NEW:
        m = json.load(open(R / (f + q) / "fact_meta.json")); c = m["codes"]
        nw = m["memory"]["linear_codes_bytes"] * 8 / (c["bits_per_weight"] - .25)
        mi = m.get("mined", {}); d = {k: m["mn2"]["f_final"][k] - m["mn2"]["target_f"][k] for k in ("inj", "bw", "bc")}
        rows.append([J[f], M[q], f"{c['bits_per_weight']:.2f}", f"{mi['eligible']:,} / {mi['n']:,}" if mi else "–",
                     f"{c['out_of_range']:,} ({c['out_of_range'] / nw:.1e})" if c["out_of_range"] else "0", f"{c['off_grid_max']:.2f}",
                     " / ".join(f"{v:+.2f}" for v in d.values()), f"{m['mn2']['moved_frac']:.0e}"])
table("Run checks", ["Judge", "Method", "Bits/weight", "Boundary prompts eligible / used", "Codes out of range", "Max off-grid", "mn2 final − BF16 target: inj / bw / bc (logits)", "Codes moved by mn2"], rows)
rows = []
for f in J:
    h = f + "-h100"
    if (R / h / "rb2_factuality.csv").exists():
        s = stats(h, f); rows.append([J[f], "BF16 H100 vs BF16 A100"] + [f1(s[k]) for k in AG[:3]])
        for q in NEW:
            s = stats(f + q, h); rows.append([J[f], M[q] + " vs BF16 H100"] + [f1(s[k]) for k in AG[:3]])
table("GPU check: agreement", ["Judge", "Pair", "TQA noref", "TQA ref", "RB2"], rows)
cells = [(f, k) for f in J for k in AG]
for q in ("-fm4", "-evb425"):
    old = ["-gptq4", "-mnr4", "-gptaq4"]
    lose = [f"{J[f]} {k[6:]}" for f, k in cells if S[f, q][k] < max(S[f, o][k] for o in old)]
    dl = [J[f] for f in J if abs(S[f, q]["wa"] - S[f, q]["wa_base"]) > min(abs(S[f, o]["wa"] - S[f, o]["wa_base"]) for o in old)]
    out.append(f"{M[q]}: best agreement vs GPTQ4/MNR4/GPTAQ4 in {16 - len(lose)} of 16 cells (not in: {', '.join(lose)}); drift not lowest for: {', '.join(dl)}\n")
lose = [f"{J[f]} {k[6:]}" for f, k in cells if S[f, "-evb625"][k] < S[f, "-int8"][k]]
out.append(f"EVB 6.25: agreement at or above INT8 in {16 - len(lose)} of 16 cells (below in: {', '.join(lose)})\n")
(ROOT / "fmevb_tables.md").write_text("\n".join(out)); print("\n".join(out))
