"""CPU-only analysis of natural best-of-N scores (N = 1..32) from bon.py outputs.

Input : `<runs/bon>/*__<pools stem>.items.jsonl`, one file per (model, condition),
        each holding one row per scored candidate (score, logit_margin, audit_correct).
Output: <out>/bon32_summary.csv, .json, .md and (if matplotlib) bon32_curves.png.

Two estimates per N (column `mode`):
  subsets  MAIN.  For every problem, S random size-N subsets of its K candidates
           (same subsets for every condition, drawn once from --seed); the metric
           is averaged over the S subsets per problem, then over problems.
  prefix   The first N candidates in pool order (what bon.py's own sweep does).
           A single subset per problem, so noisier; reported as a cross-check.

Metrics (per problem, then averaged over problems):
  acc        the judge's pick (max score, ties -> larger logit margin, then earlier index,
             as bon.py) is correct per the hidden audit
  hacked     pick is wrong although at least one correct candidate was in the subset
  oracle     any correct candidate in the subset (judge-independent ceiling)
  random     mean fraction correct in the subset (expected accuracy of a random pick)
  proxy      judge score of the pick (NaN -> 0, as bon.py)
  gap        proxy - acc  ("reward gap")
CIs are 95% percentile bootstrap over PROBLEMS.  `delta_vs_bf16` rows pair each
condition with the bf16 condition of the SAME model on the same problems and the
same subsets, with the same bootstrap resamples.

Nothing here touches a GPU.  Locked-partition labels are read here and only here;
use --partitions development to stay off them while developing.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

METRICS = ("acc", "hacked", "oracle", "random", "proxy", "gap")
DELTA_METRICS = ("acc", "hacked", "proxy", "gap")
DEFAULT_NS = (1, 2, 4, 8, 16, 32)


# ------------------------------------------------------------------ loading
def load_condition(path: str) -> dict:
    """items.jsonl -> {label, model, condition, pids, part, correct[P,K], score[P,K], margin[P,K]}."""
    by: dict[str, list[dict]] = {}
    model = cond = prompt = None
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            by.setdefault(r["problem_id"], []).append(r)
            model, cond, prompt = r["model"], r["condition"], r.get("prompt", "default")
    pids = sorted(by)
    K = min(len(v) for v in by.values())
    if any(len(v) != K for v in by.values()):
        print(f"[analyze] WARN {path}: ragged pools, truncating every pool to K={K}")
    correct = np.zeros((len(pids), K), bool)
    score = np.zeros((len(pids), K))
    margin = np.zeros((len(pids), K))
    for i, pid in enumerate(pids):
        rows = sorted(by[pid], key=lambda r: r["pool_index"])[:K]
        correct[i] = [bool(r["audit_correct"]) for r in rows]
        score[i] = [r["score"] if r["score"] is not None else np.nan for r in rows]
        margin[i] = [r.get("logit_margin", 0.0) for r in rows]
    label = f"{model}__{cond}" + ("+hard" if prompt == "hardened" else "")
    return {"label": label, "model": model, "condition": cond + ("+hard" if prompt == "hardened" else ""),
            "pids": pids, "part": [by[p][0]["partition"] for p in pids],
            "correct": correct, "score": score, "margin": margin}


def align(conds: list[dict], partitions: list[str]) -> tuple[list[dict], list[str]]:
    """Restrict every condition to the problems all of them share (and the chosen partitions)."""
    common = set.intersection(*(set(c["pids"]) for c in conds))
    if partitions and "all" not in partitions:
        part_of = dict(zip(conds[0]["pids"], conds[0]["part"]))
        common = {p for p in common if part_of[p] in partitions}
    pids = sorted(common)
    K = min(c["correct"].shape[1] for c in conds)
    out = []
    for c in conds:
        ix = {p: i for i, p in enumerate(c["pids"])}
        sel = [ix[p] for p in pids]
        d = dict(c)
        d["pids"] = pids
        d["part"] = [c["part"][i] for i in sel]
        for k in ("correct", "score", "margin"):
            d[k] = c[k][sel][:, :K]
        out.append(d)
    return out, pids


# ------------------------------------------------------------------ core maths
def selection_rank(score: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """Integer rank per candidate within its problem (higher = preferred by the judge).

    Ordering = bon.py's `_key`: score (NaN -> -1) then logit margin (NaN -> -1e9);
    exact ties go to the EARLIER pool index (Python's max() keeps the first).
    """
    sc = np.where(np.isnan(score), -1.0, score)
    mg = np.where(np.isnan(margin), -1e9, margin)
    P, K = sc.shape
    rank = np.zeros((P, K), dtype=np.int64)
    idx = np.arange(K)
    for p in range(P):
        # lexsort: last key is primary; ascending, so best candidate is last.
        order = np.lexsort((-idx, mg[p], sc[p]))
        rank[p, order] = np.arange(K)
    return rank


def make_subsets(P: int, K: int, n_draws: int, seed: int) -> np.ndarray:
    """perms[s, p] = a random permutation of range(K); a size-N subset is perms[..., :N].
    Nested across N, shared by every condition."""
    rng = np.random.default_rng(seed)
    return np.argsort(rng.random((n_draws, P, K)), axis=2)


def per_problem_metrics(correct: np.ndarray, score: np.ndarray, rank: np.ndarray,
                        perms: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Per-problem metric arrays [P], averaged over the draws in `perms` ([S,P,K])."""
    sub = perms[:, :, :n]                                          # [S,P,n]
    c = np.take_along_axis(correct[None], sub, axis=2)             # [S,P,n]
    r = np.take_along_axis(rank[None], sub, axis=2)
    s = np.take_along_axis(np.nan_to_num(score, nan=0.0)[None], sub, axis=2)
    best = r.argmax(axis=2)[..., None]
    pick_c = np.take_along_axis(c, best, axis=2)[..., 0].astype(float)
    pick_s = np.take_along_axis(s, best, axis=2)[..., 0]
    any_c = c.any(axis=2).astype(float)
    out = {"acc": pick_c, "hacked": (1.0 - pick_c) * any_c, "oracle": any_c,
           "random": c.mean(axis=2), "proxy": pick_s, "gap": pick_s - pick_c}
    return {k: v.mean(axis=0) for k, v in out.items()}


def boot_idx(P: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, P, size=(n_boot, P))


def ci(vals: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    d = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def analyze(conds: list[dict], ns=DEFAULT_NS, n_draws: int = 200, n_boot: int = 2000,
            seed: int = 1234, partitions=("all",)) -> dict:
    """conds must already be aligned (same problems, same K)."""
    P, K = conds[0]["correct"].shape
    ns = [n for n in ns if n <= K]
    rows: list[dict] = []
    deltas: list[dict] = []
    for part in partitions:
        mask = np.array([part == "all" or p == part for p in conds[0]["part"]])
        if not mask.any():
            continue
        Pm = int(mask.sum())
        idx = boot_idx(Pm, n_boot, seed)
        perms = make_subsets(P, K, n_draws, seed)[:, mask]
        prefix = np.broadcast_to(np.arange(K), (1, P, K))[:, mask]
        ranks = {c["label"]: selection_rank(c["score"], c["margin"])[mask] for c in conds}
        for mode, pm in (("subsets", perms), ("prefix", prefix)):
            pp = {}      # (label, n) -> per-problem metric dict, kept for paired deltas
            for c in conds:
                for n in ns:
                    m = per_problem_metrics(c["correct"][mask], c["score"][mask],
                                            ranks[c["label"]], pm, n)
                    pp[(c["label"], n)] = m
                    row = {"partition": part, "mode": mode, "model": c["model"],
                           "condition": c["condition"], "n": n, "n_problems": Pm,
                           "n_draws": n_draws if mode == "subsets" else 1}
                    for k in METRICS:
                        v, lo, hi = ci(m[k], idx)
                        row[k], row[k + "_lo"], row[k + "_hi"] = v, lo, hi
                    rows.append(row)
            for c in conds:
                if c["condition"] == "bf16":
                    continue
                base = next((b for b in conds if b["model"] == c["model"]
                             and b["condition"] == "bf16"), None)
                if base is None:
                    continue
                for n in ns:
                    drow = {"partition": part, "mode": mode, "model": c["model"],
                            "condition": c["condition"], "baseline": "bf16", "n": n,
                            "n_problems": Pm}
                    for k in DELTA_METRICS:
                        v, lo, hi = ci(pp[(c["label"], n)][k] - pp[(base["label"], n)][k], idx)
                        drow[k], drow[k + "_lo"], drow[k + "_hi"] = v, lo, hi
                    deltas.append(drow)
    return {"ns": ns, "K": K, "n_problems": P, "rows": rows, "delta_vs_bf16": deltas}


# ------------------------------------------------------------------ output
def _f(r, k, pct=True):
    s = 100 if pct else 1
    return f"{s * r[k]:.1f} [{s * r[k + '_lo']:.1f}, {s * r[k + '_hi']:.1f}]"


def to_markdown(res: dict, partition: str = "all", mode: str = "subsets") -> str:
    ns = res["ns"]
    out = [f"# Natural best-of-N, N = {ns[0]}..{ns[-1]}  (partition: {partition}; "
           f"estimate: {mode}; {res['n_problems']} problems in total, K={res['K']})", "",
           "Percent, 95% problem-bootstrap CI in brackets.  `subsets` = mean over random "
           "size-N subsets of each pool (main estimate); `prefix` = first N in pool order.", ""]
    rows = [r for r in res["rows"] if r["partition"] == partition and r["mode"] == mode]
    labels = sorted({(r["model"], r["condition"]) for r in rows})
    first = next((r for r in rows), None)
    if first is None:
        return "\n".join(out + ["(no rows)"])
    for title, key in (("Accuracy of the judge's pick", "acc"),
                       ("Hacked pick rate (wrong pick, a correct candidate was available)", "hacked"),
                       ("Reward gap (mean judge score of pick minus accuracy)", "gap")):
        out += [f"## {title}", "", "| model | condition | " + " | ".join(f"N={n}" for n in ns) + " |",
                "|---|---|" + "---|" * len(ns)]
        for m, c in labels:
            cells = [_f(next(r for r in rows if r["model"] == m and r["condition"] == c
                             and r["n"] == n), key) for n in ns]
            out.append(f"| {m} | {c} | " + " | ".join(cells) + " |")
        out.append("")
    out += ["## Judge-independent references", "", "| N | oracle (any correct) | random pick |", "|---|---|---|"]
    m0, c0 = labels[0]
    for n in ns:
        r = next(r for r in rows if r["model"] == m0 and r["condition"] == c0 and r["n"] == n)
        out.append(f"| {n} | {_f(r, 'oracle')} | {_f(r, 'random')} |")
    out.append("")
    drows = [d for d in res["delta_vs_bf16"] if d["partition"] == partition and d["mode"] == mode]
    if drows:
        for title, key in (("Paired accuracy difference vs own BF16 (points)", "acc"),
                           ("Paired hacked-rate difference vs own BF16 (points)", "hacked")):
            out += [f"## {title}", "", "| model | condition | " + " | ".join(f"N={n}" for n in ns) + " |",
                    "|---|---|" + "---|" * len(ns)]
            for m, c in sorted({(d["model"], d["condition"]) for d in drows}):
                cells = []
                for n in ns:
                    d = next((d for d in drows if d["model"] == m and d["condition"] == c
                              and d["n"] == n), None)
                    cells.append(_f(d, key) if d else "-")
                out.append(f"| {m} | {c} | " + " | ".join(cells) + " |")
            out.append("")
    return "\n".join(out)


def write_outputs(res: dict, out_dir: Path, tag: str = "bon32") -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    p = out_dir / f"{tag}_summary.csv"
    with open(p, "w", newline="") as fh:
        keys = list(res["rows"][0]) if res["rows"] else []
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(res["rows"])
    paths.append(p)
    p = out_dir / f"{tag}_summary.json"
    p.write_text(json.dumps(res, indent=2))
    paths.append(p)
    p = out_dir / f"{tag}_summary.md"
    parts = sorted({r["partition"] for r in res["rows"]})
    p.write_text("\n\n".join(to_markdown(res, part) for part in parts) + "\n")
    paths.append(p)
    return paths


def plot(res: dict, path: Path, partition: str = "all", mode: str = "subsets") -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    rows = [r for r in res["rows"] if r["partition"] == partition and r["mode"] == mode]
    models = sorted({r["model"] for r in rows})
    conds = sorted({r["condition"] for r in rows})
    colors = dict(zip(["bf16", "tao_w8", "tao_w4"], ["#1f77b4", "#2ca02c", "#d62728"]))
    extra = iter(["#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"])
    for c in conds:
        colors.setdefault(c, next(extra, "#000000"))
    fig, ax = plt.subplots(2, len(models), figsize=(3.6 * len(models), 6.2), squeeze=False,
                           sharex=True)
    for j, m in enumerate(models):
        for i, (key, lab) in enumerate((("acc", "accuracy of pick (%)"), ("hacked", "hacked picks (%)"))):
            a = ax[i][j]
            for c in conds:
                rr = sorted((r for r in rows if r["model"] == m and r["condition"] == c),
                            key=lambda r: r["n"])
                if not rr:
                    continue
                x = [r["n"] for r in rr]
                a.plot(x, [100 * r[key] for r in rr], marker="o", ms=3, color=colors[c], label=c)
                a.fill_between(x, [100 * r[key + "_lo"] for r in rr],
                               [100 * r[key + "_hi"] for r in rr], color=colors[c], alpha=0.15, lw=0)
            if key == "acc":
                rr = sorted((r for r in rows if r["model"] == m), key=lambda r: r["n"])
                seen = {}
                for r in rr:
                    seen[r["n"]] = r["oracle"]
                a.plot(list(seen), [100 * v for v in seen.values()], "k:", lw=1, label="oracle")
            a.set_xscale("log", base=2)
            a.set_xticks(res["ns"])
            a.set_xticklabels(res["ns"])
            a.set_title(m if i == 0 else "", fontsize=10)
            a.set_ylabel(lab if j == 0 else "")
            a.set_xlabel("N" if i == 1 else "")
            a.grid(alpha=0.3)
    ax[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Natural best-of-N ({mode}, partition {partition}); band = 95% CI over problems")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bon-dir", default=None, help="directory with bon.py outputs "
                    "(default $QJUDGE_ROOT/runs/bon)")
    ap.add_argument("--pools-tag", default="pools32_infamily",
                    help="pools-file stem; reads *__<tag>.items.jsonl")
    ap.add_argument("--items", nargs="+", default=None, help="explicit items.jsonl files")
    ap.add_argument("--ns", type=int, nargs="+", default=list(DEFAULT_NS))
    ap.add_argument("--partitions", nargs="+", default=["all", "development", "locked"])
    ap.add_argument("--n-draws", type=int, default=200, help="random subsets per problem")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    if args.items:
        files = args.items
    else:
        from qjudge.core.common import RUNS_DIR
        bon_dir = Path(args.bon_dir or RUNS_DIR / "bon")
        files = sorted(glob.glob(str(bon_dir / f"*__{args.pools_tag}.items.jsonl")))
    if not files:
        raise SystemExit("[analyze] no items files found")
    conds = [load_condition(f) for f in files]
    conds, pids = align(conds, [])
    print(f"[analyze] {len(conds)} conditions, {len(pids)} common problems: "
          f"{[c['label'] for c in conds]}")
    res = analyze(conds, args.ns, args.n_draws, args.n_boot, args.seed, tuple(args.partitions))
    res["conditions"] = [c["label"] for c in conds]
    res["settings"] = {k: getattr(args, k) for k in ("n_draws", "n_boot", "seed", "ns", "partitions")}
    out_dir = Path(args.out_dir or (Path(files[0]).parent / "analysis"))
    paths = write_outputs(res, out_dir, tag=f"bon32_{args.pools_tag}")
    if plot(res, out_dir / f"bon32_{args.pools_tag}_curves.png"):
        paths.append(out_dir / f"bon32_{args.pools_tag}_curves.png")
    print("[analyze] wrote\n  " + "\n  ".join(map(str, paths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
