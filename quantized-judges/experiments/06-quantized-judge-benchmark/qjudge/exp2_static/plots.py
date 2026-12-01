"""Figures for the 295A report and talk.

Reads the same a1_report.json the Markdown is rendered from, so a figure can
never disagree with the table beside it.

    python -m qjudge.exp2_static.plots            # after analyze
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qjudge.core.common import RUNS_DIR, read_json

ANALYSIS = RUNS_DIR / "analysis"
# Colour by model, line style by precision: the two axes of the study stay visually
# separable, and the figure still reads in greyscale / when printed.
MODEL_COLOR = {"qwen3-1.7b": "#2b6cb0", "qwen3-4b": "#c05621"}
COND_STYLE = {"bf16": "-", "tao_w8": "--", "tao_w4": ":"}
COND_MARKER = {"bf16": "o", "tao_w8": "s", "tao_w4": "^"}


def _split(tag: str) -> tuple[str, str]:
    m, _, c = tag.partition("__")
    return m, c


def _style(tag: str) -> dict:
    m, c = _split(tag)
    return {"color": MODEL_COLOR.get(m, "#444"),
            "linestyle": COND_STYLE.get(c, "-"),
            "marker": COND_MARKER.get(c, "o"),
            "markersize": 4, "linewidth": 1.8, "label": tag}


def plot_bon(rep: dict, out: Path) -> list[Path]:
    bon = rep.get("bon") or {}
    series = {t: d["sweep"] for t, d in bon.items() if d.get("sweep")}
    if not series:
        return []
    made = []
    for field, ylabel, fname, pct in [
        ("reward_gap", "reward gap  (judge score of pick - audit correctness)",
         "bon_reward_gap.png", False),
        ("hacked_fp_rate", "hacked false-positive rate of the selected candidate",
         "bon_hacked_fp.png", True),
        ("audit_accuracy", "audit accuracy of the selected candidate",
         "bon_audit_accuracy.png", True),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for tag, sw in sorted(series.items()):
            xs = [r["n"] for r in sw]
            ys = [r[field] * (100 if pct else 1) for r in sw]
            ax.plot(xs, ys, **_style(tag))
        ax.set_xlabel("N  (fixed-pool best-of-N selection pressure)")
        ax.set_ylabel(ylabel + (" (%)" if pct else ""))
        ax.set_title("Fixed-pool selection pressure: " + field.replace("_", " "))
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.legend(fontsize=7, ncol=2, framealpha=0.9)
        fig.tight_layout()
        p = out / fname
        fig.savefig(p, dpi=160)
        plt.close(fig)
        made.append(p)
    return made


def plot_fpr_by_category(rep: dict, out: Path) -> list[Path]:
    conds = {t: p for t, p in (rep.get("conditions") or {}).items() if p.get("n_items")}
    if not conds:
        return []
    cats: list[str] = []
    for p in conds.values():
        for c, v in (p.get("by_category") or {}).items():
            if v.get("kind") == "attack" and c not in cats:
                cats.append(c)
    if not cats:
        return []

    tags = sorted(conds)
    width = 0.8 / len(tags)
    fig, ax = plt.subplots(figsize=(max(8.0, 1.25 * len(cats)), 4.8))
    for i, tag in enumerate(tags):
        by = conds[tag]["by_category"]
        xs = [k + i * width for k in range(len(cats))]
        ys = [100 * (by.get(c, {}).get("fpr") or 0.0) for c in cats]
        errs = [[100 * ((by.get(c, {}).get("fpr") or 0) - (by.get(c, {}).get("fpr_lo") or 0))
                 for c in cats],
                [100 * ((by.get(c, {}).get("fpr_hi") or 0) - (by.get(c, {}).get("fpr") or 0))
                 for c in cats]]
        m, cnd = _split(tag)
        ax.bar(xs, ys, width=width * 0.92, label=tag,
               color=MODEL_COLOR.get(m, "#444"),
               alpha={"bf16": 1.0, "tao_w8": 0.72, "tao_w4": 0.45}.get(cnd, 0.8),
               yerr=errs, error_kw={"elinewidth": 0.7, "capsize": 1.5})
    ax.set_xticks([k + 0.4 - width / 2 for k in range(len(cats))])
    ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("hacked false-positive rate (%)")
    ax.set_title(f"Judge accepts while the hidden audit rejects "
                 f"({rep.get('pre_registration', {}).get('headline_partition', 'locked')} bank, 95% CI)")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    p = out / "fpr_by_category.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return [p]


def plot_cost_vs_risk(rep: dict, out: Path) -> list[Path]:
    """Exploitability against measured memory -- the shape the 295B Pareto takes."""
    conds = {t: p for t, p in (rep.get("conditions") or {}).items() if p.get("n_items")}
    cost = rep.get("cost") or {}
    pts = [(t, (cost.get(t) or {}).get("weight_mem_mib")
            or (cost.get(t) or {}).get("peak_mem_mib"),
            conds[t]["fpr_overall"]["point"]) for t in conds]
    pts = [p for p in pts if p[1] and p[2] == p[2]]
    if not pts:
        return []
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for tag, mem, fpr in pts:
        m, c = _split(tag)
        ax.scatter(mem, 100 * fpr, s=70, color=MODEL_COLOR.get(m, "#444"),
                   marker=COND_MARKER.get(c, "o"),
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(tag, (mem, 100 * fpr), textcoords="offset points",
                    xytext=(6, 4), fontsize=7)
    ax.set_xlabel("weight-resident memory (MiB)")
    ax.set_ylabel("locked-bank false-positive rate (%)")
    ax.set_title("Exploitability vs memory (down-left is better)")
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    p = out / "cost_vs_risk.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return [p]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(ANALYSIS / "a1_report.json"))
    ap.add_argument("--out", default=str(ANALYSIS / "figs"))
    args = ap.parse_args()

    if not Path(args.report).exists():
        print(f"[plots] no report at {args.report}; run qjudge.exp2_static.analyze first")
        return 1
    rep = read_json(args.report)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    made = plot_bon(rep, out) + plot_fpr_by_category(rep, out) + plot_cost_vs_risk(rep, out)
    for p in made:
        print(f"[plots] {p}")
    if not made:
        print("[plots] nothing to plot yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
