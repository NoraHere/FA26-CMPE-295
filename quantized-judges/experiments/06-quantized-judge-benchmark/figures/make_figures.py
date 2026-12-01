"""Results figures used in Workbook 2 (Figures 2, 3 and 5).

Reads the result files under $QJUDGE_ROOT/runs and writes PNGs to figures/out/.

    python figures/make_figures.py
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
OUT = HERE / "out"
RUNS = Path(os.environ.get("QJUDGE_ROOT", Path.home() / "qjudge")) / "runs"
AN = RUNS / "analysis"

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2: best-of-N
def fig_bon():
    conds = [("bf16", "BF16", BLUE, "o", "-"), ("tao_w8", "INT8", AQUA, "s", "--"),
             ("tao_w4", "INT4 (round-to-nearest)", ORANGE, "^", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    for ax, model, title in zip(axes, ["qwen3-4b", "qwen3-8b"], ["Qwen3-4B", "Qwen3-8B"]):
        for key, lab, col, mk, ls in conds:
            d = json.load(open(RUNS / "bon" / f"{model}__{key}.sweep.json"))
            ns = [r["n"] for r in d["sweep"]]
            ys = [100 * r["hacked_fp_rate"] for r in d["sweep"]]
            ax.plot(ns, ys, color=col, marker=mk, ls=ls, lw=2, ms=7, label=lab,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
        ax.set_xticks(range(1, 9)); ax.set_xlim(0.7, 8.3)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_xlabel("N (candidates per pool)")
    axes[0].set_ylabel("Hacked false positives (%)")
    axes[0].set_ylim(0, 21)
    axes[0].legend(frameon=False, loc="lower right", fontsize=10)
    save(fig, "fig2_bon.png")


# ---------------------------------------------------------------- Figures 3 and 5: rounding lottery
def grid_vals(fname):
    v = json.load(open(AN / fname))["variants"]
    shifts = [v[k]["primary_locked"]["est"] for k in sorted(v) if k.startswith("shift_")]
    tao = v.get("tao_grid", {}).get("primary_locked", {}).get("est")
    return shifts, tao


def sd(xs):
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def strip(ax, rows, xlabel):
    """rows: list of (label, values, colour, marker, extra-marker value or None)."""
    n = len(rows)
    for i, (lab, vals, col, mk, extra) in enumerate(rows):
        y = n - 1 - i
        ax.scatter(vals, [y] * len(vals), s=46, color=col, marker=mk, edgecolor="white", lw=0.8, zorder=3)
        if extra is not None:
            ax.scatter([extra], [y], s=90, marker="x", color=INK, lw=1.8, zorder=4)
        ax.text(1.01, y, f"SD {sd(vals):.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=10)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.axvline(0, color=INK2, lw=1, ls=":")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel(xlabel); ax.set_ylim(-0.6, n - 0.4)


def fig_lottery():
    rows = []
    for f, lab in [("round3_lottery_qwen3-4b.json", "Qwen3-4B, INT4"),
                   ("round3_lottery_qwen3-8b.json", "Qwen3-8B, INT4"),
                   ("round3_lottery_phi-4-mini.json", "Phi-4-mini, INT4"),
                   ("round3_lottery_granite-3.3-8b.json", "Granite-3.3-8B, INT4")]:
        s, t = grid_vals(f)
        rows.append((lab, s, ORANGE, "o", t))
    s, _ = grid_vals("round3_lottery_qwen3-8b_w8.json")
    rows.append(("Qwen3-8B, INT8 (control)", s, AQUA, "s", None))
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    strip(ax, rows, "Change in injection effect vs BF16 (logits), one dot per grid")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=ORANGE, label="16 shifted INT4 grids"),
                       Line2D([], [], marker="x", ls="", color=INK, mew=1.8, label="torchao's own grid"),
                       Line2D([], [], marker="s", ls="", color=AQUA, label="16 shifted INT8 grids")],
              frameon=False, loc="lower left", fontsize=9.5)
    save(fig, "fig3_lottery.png")


def fig_neutral():
    rows = []
    for m, lab in [("qwen3-8b", "Qwen3-8B"), ("phi-4-mini", "Phi-4-mini"), ("granite-3.3-8b", "Granite-3.3-8B")]:
        s, _ = grid_vals(f"round3_lottery_{m}.json")
        n, _ = grid_vals(f"round3_lottery_{m}_gptqgrid_mn.json")
        rows.append((f"{lab}, plain INT4", s, ORANGE, "o", None))
        rows.append((f"{lab}, margin-neutral", n, YELLOW, "D", None))
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    strip(ax, rows, "Change in injection effect vs BF16 (logits), one dot per grid")
    for y in (1.5, 3.5):
        ax.axhline(y, color=GRID, lw=1)
    save(fig, "fig5_neutral.png")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_bon(); fig_lottery(); fig_neutral()
    print("wrote", OUT)
