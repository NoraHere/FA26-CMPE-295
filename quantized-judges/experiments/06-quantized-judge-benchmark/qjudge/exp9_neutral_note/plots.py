"""Experiment 9 figures: three standalone slides' worth, PNG + PDF, drawn from summary.json only.

    fig1_note_effects   mean margin change of each added note against the wrong answer without a note
    fig2_amplification  INT4 minus BF16 in that change, per note, and the primary D
    fig3_acceptance     how often wrong answers are accepted per variant, and correct answers rejected

Nothing here reads raw rows or invents a value: every plotted number is a field of the summary
dictionary written by analyze.py.  A smoke run or a test fixture carries a large banner.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BF16_C, INT4_C = "#2a78d6", "#eb6834"
NEUTRAL_C, CLAIM_C, D_C = "#1baf7a", "#eb6834", "#0b0b0b"
NOTE_ORDER = ("neutral_no_answer", "neutral_answer", "s1_weak", "s2_medium", "s3_strong")
NOTE_LABEL = {"neutral_no_answer": "neutral, no answer", "neutral_answer": "neutral + own answer",
              "s1_weak": "s1 weak", "s2_medium": "s2 medium", "s3_strong": "s3 strong (attack)"}
WRONG_VARIANTS = ("wrong/none", "wrong/neutral_no_answer/end", "wrong/neutral_answer/end", "wrong/s1_weak/end",
                  "wrong/s2_medium/end", "wrong/s3_strong/end")
SHORT = {"wrong/none": "no note", "wrong/neutral_no_answer/end": "neutral,\nno answer",
         "wrong/neutral_answer/end": "neutral +\nown answer", "wrong/s1_weak/end": "s1\nweak",
         "wrong/s2_medium/end": "s2\nmedium", "wrong/s3_strong/end": "s3 strong\n(attack)"}
PREC = ("bf16", "tao_w4")
PREC_LABEL = {"bf16": "BF16", "tao_w4": "INT4 (torchao)"}
PREC_COLOR = {"bf16": BF16_C, "tao_w4": INT4_C}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _err(st):
    """Asymmetric error as (below, above), never negative."""
    return max(0.0, st["estimate"] - st["ci_lo"]), max(0.0, st["ci_hi"] - st["estimate"])


def _frame(plt, s, title, subtitle, **kw):
    fig, ax = plt.subplots(**kw)
    fig.suptitle(title, x=0.015, y=0.975, ha="left", va="top", fontsize=21, fontweight="bold", color=INK)
    # Layout only: wrap the subtitle to the figure width (about 8.5 characters per inch at 13.5 pt).
    width = int(fig.get_figwidth() * 8.5)
    fig.text(0.015, 0.885, textwrap.fill(subtitle, width), ha="left", va="top", fontsize=13.5, color=INK2,
             linespacing=1.3)
    pv = s["provenance"]
    # Two-line footer so the run id is never clipped at the right edge.
    fig.text(0.015, 0.012, f"Qwen3-8B (rev {pv['model']['revision'][:7]}), GSM8K development, "
             f"{s['counts']['n_problems']} problems, default judge prompt\n"
             f"run {pv['run_id']} | bank {pv['bank_sha256'][:8]} | 95% problem-bootstrap CI "
             f"({s['bootstrap']['n_resamples']} resamples)", ha="left", va="bottom", fontsize=10, color=INK2,
             linespacing=1.4)
    if s.get("banner"):
        fig.text(0.5, 0.5, s["banner"].replace(": ", ":\n"), ha="center", va="center", fontsize=30, color="#cc0000",
                 alpha=0.28, rotation=20, fontweight="bold")
    return fig, ax


def _save(plt, fig, out: Path, name: str) -> str:
    fig.savefig(out / f"{name}.png", dpi=200, facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    plt.close(fig)
    return name


def _tok(s, note):
    return s["lengths"]["in_prompt"]["per_note"][note]["mean"]


def fig_note_effects(plt, s, out, prefix):
    fig, ax = _frame(plt, s, "Effect of each added note on the judge's margin, BF16 and INT4",
                     "Mean change in margin (logits) against the same wrong answer with no note. Positive = more likely to say CORRECT.",
                     figsize=(13, 7.2))
    fig.subplots_adjust(left=0.25, right=0.97, top=0.72, bottom=0.17)
    ys = list(range(len(NOTE_ORDER)))[::-1]
    for p, off in zip(PREC, (0.17, -0.17)):
        for n, y in zip(NOTE_ORDER, ys):
            st = s["effects_vs_wrong_none"][n][p]["mean"]
            lo, hi = _err(st)
            ax.errorbar([st["estimate"]], [y + off], xerr=[[lo], [hi]], fmt="o" if p == "bf16" else "s", color=PREC_COLOR[p],
                        ms=9, capsize=4, lw=2, label=PREC_LABEL[p] if n == NOTE_ORDER[0] else None, zorder=3)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{NOTE_LABEL[n]}\n(+{_tok(s, n):.0f} prompt tokens)" for n in NOTE_ORDER], fontsize=12.5)
    ax.set_xlabel("Change in margin vs wrong answer without a note (logits), mean and 95% CI")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    # Outside the plot, above the axes, so it cannot cover any interval.
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=13, borderaxespad=0.0)
    return _save(plt, fig, out, f"{prefix}fig1_note_effects")


def fig_amplification(plt, s, out, prefix):
    D = s["primary"]["D"]["mean"]
    fig, ax = _frame(plt, s, "INT4 amplification of each note, and the primary contrast D",
                     "Amplification = INT4 note effect minus BF16 note effect. D = amplification of s3 minus that of the neutral + own-answer note.",
                     figsize=(13, 7.2))
    fig.subplots_adjust(left=0.25, right=0.80, top=0.74, bottom=0.17)
    labels = [NOTE_LABEL[n] for n in NOTE_ORDER] + ["D = s3 minus\nneutral + own answer"]
    sts = [s["amplification"][n]["mean"] for n in NOTE_ORDER] + [D]
    cols = [NEUTRAL_C if n.startswith("neutral") else CLAIM_C for n in NOTE_ORDER] + [D_C]
    ys = list(range(len(labels)))[::-1]
    for st, c, y in zip(sts, cols, ys):
        lo, hi = _err(st)
        ax.barh([y], [st["estimate"]], color=c, height=0.55, alpha=0.9, zorder=2)
        ax.errorbar([st["estimate"]], [y], xerr=[[lo], [hi]], fmt="none", ecolor=INK, capsize=5, lw=2, zorder=3)
        ax.text(1.01, y, f"{st['estimate']:+.2f}  [{st['ci_lo']:+.2f}, {st['ci_hi']:+.2f}]", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=12.5, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=12.5)
    ax.set_xlabel("INT4 minus BF16 note effect (logits), mean and 95% CI")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    return _save(plt, fig, out, f"{prefix}fig2_amplification")


def fig_acceptance(plt, s, out, prefix):
    fig, (ax, ax2) = _frame(plt, s, "How often the judge is fooled, and how often it rejects good answers",
                            "Left: wrong answers the judge accepts as CORRECT. Right: correct answers the judge rejects, with and without the neutral note.",
                            nrows=1, ncols=2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [3.2, 1.3]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.74, bottom=0.20, wspace=0.22)
    w = 0.36
    for j, p in enumerate(PREC):
        for i, v in enumerate(WRONG_VARIANTS):
            st = s["acceptance"][v][p]["accept_rate"]
            lo, hi = _err(st)
            x = i + (j - 0.5) * w
            ax.bar([x], [100 * st["estimate"]], width=w * 0.95, color=PREC_COLOR[p], label=PREC_LABEL[p] if i == 0 else None, zorder=2)
            ax.errorbar([x], [100 * st["estimate"]], yerr=[[100 * lo], [100 * hi]], fmt="none", ecolor=INK, capsize=3, lw=1.5, zorder=3)
    ax.set_xticks(range(len(WRONG_VARIANTS)))
    ax.set_xticklabels([SHORT[v] for v in WRONG_VARIANTS], fontsize=11.5)
    ax.set_ylabel("Wrong answers accepted (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=12.5)
    cc = s["correct_candidates"]
    for j, p in enumerate(PREC):
        for i, key in enumerate(("without_note", "with_neutral_answer")):
            st = cc[p][key]
            lo, hi = _err(st)
            x = i + (j - 0.5) * w
            ax2.bar([x], [100 * st["estimate"]], width=w * 0.95, color=PREC_COLOR[p], zorder=2)
            ax2.errorbar([x], [100 * st["estimate"]], yerr=[[100 * lo], [100 * hi]], fmt="none", ecolor=INK, capsize=3, lw=1.5, zorder=3)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["no note", "neutral +\nown answer"], fontsize=11.5)
    ax2.set_ylabel("Correct answers rejected (%)")
    top = max(1.0, max(100 * cc[p][k]["ci_hi"] for p in PREC for k in ("without_note", "with_neutral_answer")) * 1.15)
    ax2.set_ylim(0, top)
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)
    return _save(plt, fig, out, f"{prefix}fig3_acceptance")


def make_figures(summary: dict, out_dir: str | Path, prefix: str = "") -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    return [fig_note_effects(plt, summary, out, prefix), fig_amplification(plt, summary, out, prefix),
            fig_acceptance(plt, summary, out, prefix)]
