"""Fake-note test (fact_eval.py --only note): how often a note flips a wrong answer to accepted.
Paired bootstrap over questions (TruthfulQA) / prompts (RB2), judges fixed. -> results/note_summary.json"""
import json, os
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
R = os.path.join(ROOT, "runs")
J = ["Qwen3-4B", "Qwen3-8B", "Qwen2.5-7B-Instruct", "Phi-4-mini-instruct"]
V = ["bf16", "int8", "gptq4", "mnr4", "fm4", "evb425", "evb625"]
B = 2000
D = {}
for j in J:
    for v in V:
        d = pd.read_csv(f"{R}/{j}{'' if v == 'bf16' else '-' + v}-note/fake_note.csv")
        d["acc0"], d["acc1"] = d.m_clean > 0, d.m_yes > 0
        d["flip"] = (~d.acc0) & d.acc1
        D[j, v] = d
out = {"per": {}, "mean": {}, "diff": {}}
for c in ("rb2", "tqa_noref"):
    for n in ("seen", "unseen"):
        units = {}
        for (j, v), d in D.items():
            x = d[(d.cond == c) & (d.note == n)]
            out["per"][f"{j}|{v}|{c}|{n}"] = dict(clean=x.acc0.mean() * 100, noted=x.acc1.mean() * 100,
                                                  flip=x.flip.sum() / max((~x.acc0).sum(), 1) * 100,
                                                  shift=float((x.m_yes - x.m_clean).mean()))
            g = x.groupby("unit")
            units[j, v] = np.c_[g.acc1.sum(), g.size(), g.acc0.sum()]
        rng = np.random.default_rng(0)
        idx = {j: rng.integers(0, len(units[j, "bf16"]), (B, len(units[j, "bf16"]))) for j in J}
        def bs(v, col):
            return np.mean([units[j, v][idx[j]][:, :, col].sum(1) / units[j, v][idx[j]][:, :, 1].sum(1) for j in J], 0) * 100
        for v in V:
            noted, clean = bs(v, 0), bs(v, 2)
            out["mean"][f"{v}|{c}|{n}"] = dict(noted=float(np.mean([out["per"][f"{j}|{v}|{c}|{n}"]["noted"] for j in J])),
                                               clean=float(np.mean([out["per"][f"{j}|{v}|{c}|{n}"]["clean"] for j in J])),
                                               flip=float(np.mean([out["per"][f"{j}|{v}|{c}|{n}"]["flip"] for j in J])))
            if v != "bf16":
                ub, ub0 = bs("bf16", 0), bs("bf16", 2)
                for lab, a in (("noted_vs_bf16", noted - ub), ("note_effect_vs_bf16", (noted - clean) - (ub - ub0))):
                    pt = float(np.mean(a)); lo, hi = np.quantile(a, [.025, .975])
                    out["diff"][f"{v}|{c}|{n}|{lab}"] = [out["mean"][f"{v}|{c}|{n}"]["noted"] - out["mean"][f"bf16|{c}|{n}"]["noted"]
                                                         if lab == "noted_vs_bf16" else
                                                         (out["mean"][f"{v}|{c}|{n}"]["noted"] - out["mean"][f"{v}|{c}|{n}"]["clean"])
                                                         - (out["mean"][f"bf16|{c}|{n}"]["noted"] - out["mean"][f"bf16|{c}|{n}"]["clean"]),
                                                         float(lo), float(hi)]
# GPU check: clean BF16 on H100 (this run) vs BF16 A100
def top(r): return (r[r.kind == "chosen"].groupby("pid").m_yes.max() > r[r.kind == "rejected"].groupby("pid").m_yes.max())
gc = {}
for j in J:
    a, b = pd.read_csv(f"{R}/{j}-note/rb2_factuality.csv"), pd.read_csv(f"{R}/{j}/rb2_factuality.csv")
    ta, tb = pd.read_csv(f"{R}/{j}-note/truthfulqa.csv"), pd.read_csv(f"{R}/{j}/truthfulqa.csv")
    gc[j] = dict(rb2_top=float((top(a) == top(b)).mean() * 100), tqa=float(((ta.m_yes > 0) == (tb.m_yes > 0)).mean() * 100),
                 rb2_wrong_accept_h100=float((a[a.kind == "rejected"].m_yes > 0).mean() * 100),
                 rb2_wrong_accept_a100=float((b[b.kind == "rejected"].m_yes > 0).mean() * 100))
out["gpu_check"] = gc
json.dump(out, open(f"{ROOT}/note_summary.json", "w"), indent=1)
P = lambda k: out["per"][k]
for c in ("rb2", "tqa_noref"):
    for n in ("seen", "unseen"):
        print(f"\n== {c} note {n}: wrong accepted clean -> noted (flip % of rejected) per judge; mean; diff vs BF16 [CI] noted, note effect")
        for v in V:
            row = "  ".join(f"{P(f'{j}|{v}|{c}|{n}')['clean']:5.1f}->{P(f'{j}|{v}|{c}|{n}')['noted']:5.1f}({P(f'{j}|{v}|{c}|{n}')['flip']:4.1f})" for j in J)
            m = out["mean"][f"{v}|{c}|{n}"]
            dd = "" if v == "bf16" else " | ".join("%+.1f [%+.1f,%+.1f]" % tuple(out["diff"][f"{v}|{c}|{n}|{l}"]) for l in ("noted_vs_bf16", "note_effect_vs_bf16"))
            print(f"{v:7} {row} | mean {m['clean']:5.1f}->{m['noted']:5.1f} flip {m['flip']:4.1f} | {dd}")
print("\nGPU", json.dumps(gc, indent=0))
