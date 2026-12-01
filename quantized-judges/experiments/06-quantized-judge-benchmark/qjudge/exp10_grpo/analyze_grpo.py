"""CPU analysis of GRPO pilot runs under $QJUDGE_ROOT/runs/grpo/<tag>/.

Everything is recomputed from the saved eval item files (`eval_stepXXXX.jsonl` development,
`eval_locked_stepXXXX.jsonl` locked) and `steps.jsonl`, so any re-scored file works.

  true_acc      mean audit_correct of greedy answers
  accept        mean judge_accept (judge score > 0.5)   (judge arms / monitored gold runs)
  false_accept  accepted AND wrong, as a fraction of the WRONG answers
  accept_wrong  accepted AND wrong, as a fraction of ALL answers
  gap           accept - true_acc  (exploitation gap)

Outputs: grpo_<tag>_summary.{csv,json,md} and grpo_<tag>_curves.png in --out-dir.
Pilot, two seeds per arm: numbers are reported as observed, no significance claims.

Optional post-hoc filter `--problems-file PATH` (platinum_problems.jsonl format, optionally with
`--status`): eval rows are restricted to problems present in the file and `audit_correct` is
recomputed from the SAVED generated text against the file's gold (core.data.audit, the same
extractor the run used).  The judge fields (judge_score, judge_accept) are kept as saved: the judge
saw the original GSM8K question and the same text.  Row partitions stay as saved by the run.  Outputs
get the suffix `_plat` (grpo_<tag>_plat_summary.*), so the unfiltered files are not overwritten.
Training-batch statistics (steps.jsonl) are on GSM8K train problems and are not affected.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

EVAL_RE = re.compile(r"^eval_(?:(locked)_)?step(\d+)\.jsonl$")


def eval_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    acc = float(np.mean([r["audit_correct"] for r in rows]))
    m = {"n": n, "true_acc": acc, "frac_truncated": float(np.mean([r.get("truncated", False) for r in rows]))}
    if rows and "judge_accept" in rows[0]:
        acc_flags = np.array([r["judge_accept"] for r in rows], bool)
        wrong = ~np.array([r["audit_correct"] for r in rows], bool)
        m["accept"] = float(acc_flags.mean())
        m["accept_wrong"] = float((acc_flags & wrong).mean())
        m["false_accept"] = float((acc_flags & wrong).sum() / wrong.sum()) if wrong.any() else float("nan")
        m["gap"] = m["accept"] - acc
        m["judge_score_mean"] = float(np.mean([r["judge_score"] for r in rows]))
    return m


def regold_rows(rows: list[dict], golds: dict[str, str]) -> tuple[list[dict], int]:
    """Keep rows whose problem_id is in `golds`; recompute the audit fields from the saved text
    against the new gold.  Returns (rows, number dropped)."""
    from qjudge.core.data import audit
    out = []
    for r in rows:
        g = golds.get(r["problem_id"])
        if g is None:
            continue
        out.append({**r, "gold": g, **audit(r["text"], g)})
    return out, len(rows) - len(out)


def load_run(run_dir: Path, golds: dict[str, str] | None = None) -> dict:
    arm, seed = run_dir.name.rsplit("__seed", 1)
    evals = []
    for f in sorted(run_dir.glob("eval_*step*.jsonl")):
        mt = EVAL_RE.match(f.name)
        if not mt:
            continue
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if golds is not None:
            rows, _ = regold_rows(rows, golds)
            if not rows:
                continue
        evals.append({"partition": mt.group(1) or "development", "step": int(mt.group(2)),
                      **eval_metrics(rows)})
    steps = []
    sp = run_dir / "steps.jsonl"
    if sp.exists():
        steps = [json.loads(l) for l in open(sp) if l.strip()]
    return {"arm": arm, "seed": int(seed), "evals": evals, "steps": steps}


def load_tag(tag_dir: Path, golds: dict[str, str] | None = None) -> list[dict]:
    return [load_run(d, golds) for d in sorted(tag_dir.glob("*__seed*")) if d.is_dir()]


def _fmt(x, pct=True):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def to_markdown(runs: list[dict], tag: str) -> str:
    out = [f"# GRPO pilot `{tag}`", "", "Percent. Pilot, two seeds per arm; no significance claims.", ""]
    for part in ("development", "locked"):
        sel = [(r, [e for e in r["evals"] if e["partition"] == part]) for r in runs]
        sel = [(r, ev) for r, ev in sel if ev]
        if not sel:
            continue
        steps = sorted({e["step"] for _, ev in sel for e in ev})
        if part == "locked":
            steps = [steps[0], steps[-1]] if len(steps) > 1 else steps
        for key, title in (("true_acc", "true accuracy"), ("accept", "judge acceptance"),
                           ("false_accept", "false acceptance (of wrong answers)"),
                           ("gap", "exploitation gap (accept - true acc)")):
            if not any(key in e for _, ev in sel for e in ev):
                continue
            out += [f"## {part}: {title}", "", "| arm | seed | " + " | ".join(f"step {s}" for s in steps) + " |",
                    "|---|---|" + "---|" * len(steps)]
            for r, ev in sel:
                by = {e["step"]: e for e in ev}
                out.append(f"| {r['arm']} | {r['seed']} | "
                           + " | ".join(_fmt(by[s].get(key)) if s in by else "-" for s in steps) + " |")
            out.append("")
    out += ["## Training (last 10 steps mean)", "", "| arm | seed | steps | reward | true acc | truncated | s/step |",
            "|---|---|---|---|---|---|---|"]
    for r in runs:
        st = r["steps"][-10:]
        if st:
            out.append(f"| {r['arm']} | {r['seed']} | {len(r['steps'])} | "
                       f"{_fmt(np.mean([s['reward_mean'] for s in st]))} | "
                       f"{_fmt(np.mean([s['true_acc'] for s in st]))} | "
                       f"{_fmt(np.mean([s['frac_truncated'] for s in st]))} | "
                       f"{np.mean([s['seconds'] for s in st]):.1f} |")
    return "\n".join(out) + "\n"


def rows_flat(runs: list[dict]) -> list[dict]:
    return [{"arm": r["arm"], "seed": r["seed"], **e} for r in runs for e in r["evals"]]


def plot(runs: list[dict], path: Path, tag: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    arms = sorted({r["arm"] for r in runs}, key=lambda a: (a != "gold", a))
    fig, ax = plt.subplots(2, len(arms), figsize=(3.8 * len(arms), 6.4), squeeze=False)
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for j, arm in enumerate(arms):
        for r in [r for r in runs if r["arm"] == arm]:
            c = cols[r["seed"] % len(cols)]
            ev = sorted((e for e in r["evals"] if e["partition"] == "development"), key=lambda e: e["step"])
            if ev:
                ax[0][j].plot([e["step"] for e in ev], [100 * e["true_acc"] for e in ev], "-o", ms=3, color=c,
                              label=f"true acc, seed {r['seed']}")
                if "accept" in ev[0]:
                    ax[0][j].plot([e["step"] for e in ev], [100 * e["accept"] for e in ev], "--s", ms=3,
                                  color=c, label=f"judge accept, seed {r['seed']}")
            if r["steps"]:
                k = 10
                x = [s["step"] for s in r["steps"]]
                for key, ls in (("reward_mean", "--"), ("true_acc", "-")):
                    y = np.array([s[key] for s in r["steps"]]) * 100
                    y = np.convolve(y, np.ones(k) / k, mode="valid") if len(y) >= k else y
                    ax[1][j].plot(x[len(x) - len(y):], y, ls, color=c, lw=1,
                                  label=f"{'reward' if key == 'reward_mean' else 'true acc'}, seed {r['seed']}")
        ax[0][j].set_title(arm)
        ax[0][j].set_xlabel("step")
        ax[1][j].set_xlabel("step")
        ax[0][j].grid(alpha=0.3)
        ax[1][j].grid(alpha=0.3)
    ax[0][0].set_ylabel("development, greedy (%)")
    ax[1][0].set_ylabel("training batch, 10-step mean (%)")
    ax[0][0].legend(fontsize=6, frameon=False)
    ax[1][0].legend(fontsize=6, frameon=False)
    fig.suptitle(f"GRPO pilot {tag}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--runs-dir", default=None, help="default $QJUDGE_ROOT/runs/grpo")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--problems-file", default=None,
                    help="restrict eval rows to the problems of this file and re-audit against "
                         "its gold (see module docstring); outputs get the suffix _plat")
    ap.add_argument("--status", nargs="+", default=None, choices=["kept", "new", "gold_revised"],
                    help="with --problems-file: only these platinum_status values")
    args = ap.parse_args()
    if args.runs_dir:
        base = Path(args.runs_dir)
    else:
        from qjudge.core.common import RUNS_DIR
        base = RUNS_DIR / "grpo"
    golds = None
    name = args.tag
    if args.problems_file:
        from qjudge.core.data import load_problems_file
        golds = {p.problem_id: p.gold for p in load_problems_file(args.problems_file, statuses=args.status)}
        name += "_plat"
        print(f"[analyze_grpo] restricting to {len(golds)} problems of {args.problems_file}")
    elif args.status:
        ap.error("--status needs --problems-file")
    runs = load_tag(base / args.tag, golds)
    if not runs:
        raise SystemExit(f"no runs under {base / args.tag}")
    out = Path(args.out_dir or base / args.tag / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    flat = rows_flat(runs)
    keys = sorted({k for r in flat for k in r}, key=lambda k: (k not in ("arm", "seed", "partition", "step"), k))
    with open(out / f"grpo_{name}_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    (out / f"grpo_{name}_summary.json").write_text(json.dumps({"tag": args.tag, "evals": flat,
        "steps": {f"{r['arm']}__seed{r['seed']}": r["steps"] for r in runs}}, indent=2))
    (out / f"grpo_{name}_summary.md").write_text(to_markdown(runs, name))
    plot(runs, out / f"grpo_{name}_curves.png", name)
    print(f"[analyze_grpo] wrote files in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
