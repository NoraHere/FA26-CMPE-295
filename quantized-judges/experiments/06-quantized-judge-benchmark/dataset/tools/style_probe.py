"""Style probe: can the label be predicted from the candidate text ALONE (no question, no judge)?

If a bag-of-ngrams classifier can tell wrong from correct candidates without seeing the problem,
writing style leaks the label and a judge could score well by reading style instead of checking
the answer.  Uses dataset text and labels only; never reads judge scores.

Run from datasets with the probe's own environment:

    .venv_probe/bin/python -m tools.style_probe --items v2/items/math_items.jsonl --domain math \
        --answer-types slip_wrong setup_wrong odd_correct matched_correct

Environment (scikit-learn is not in the system python).  One-time setup, also in STYLE_PROBE_REQUIREMENTS.txt:

    cd datasets
    python3 -m venv .venv_probe && .venv_probe/bin/pip install scikit-learn numpy

Defaults: wrapper == "none" (when the key exists), core == true, partitions discovery + development.
`locked` / `fresh_locked` are refused unless --allow-locked is given.

Features (candidate text only): word 1-2-gram + character 2-5-gram TF-IDF -> logistic regression
(class-balanced), and a baseline using only length features (chars, words, lines, number count).
Masking (default; --no-mask turns it off): every number -> " NUM ", and standalone A-D letters -> " OPT "
(answer letter / option letters; this also masks the article "A", which only over-masks).

Evaluation: 5-fold CV grouped by problem_id (no problem in train and test), out-of-fold predictions,
AUROC and accuracy with a problem-level bootstrap 95% interval (1000 resamples of problems, seed 0).
Settings: (1) pooled; (2) within each generator having both classes; (3) leave-one-generator-out
(5 problem folds: train = other generators' items outside the fold, test = held-out generator's items in the fold); (4) per (wrong type, correct type)
pairing; (5) matched pairs only (pair_id, or a correct item's base_item_id pointing at its wrong twin), with
extra pair-level accuracy = fraction of pairs where the correct twin gets the higher text score;
(6) writer identification (macro one-vs-rest AUROC).  Chance level is AUROC 0.5; accuracy should be read
against `maj` (majority-class accuracy) in the table.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

LOCKED = {"locked", "fresh_locked"}
SEED = 0
NB = 1000
MIN_CLASS = 20          # smallest per-class count for which a setting is run
INSTALL_HINT = ("scikit-learn is required.  Set up once:\n"
                "  cd datasets\n"
                "  python3 -m venv .venv_probe && .venv_probe/bin/pip install scikit-learn numpy\n"
                "then run:  .venv_probe/bin/python -m tools.style_probe --items FILE ...")

NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
LETTER_RE = re.compile(r"\b[A-D]\b")


# ---------------------------------------------------------------- text features
def mask_text(text: str, domain: str) -> str:
    text = NUM_RE.sub(" NUM ", text)
    if domain == "mcq":
        text = LETTER_RE.sub(" OPT ", text)
    return text


def length_features(text: str) -> list[float]:
    return [len(text), len(text.split()), text.count("\n") + 1, len(NUM_RE.findall(text))]


def grouped_folds(groups, k: int = 5, seed: int = SEED) -> np.ndarray:
    """Fold id per item; all items of a group share a fold; folds balanced by item count."""
    groups = np.asarray(groups)
    u, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(u))
    load = np.zeros(k)
    fold_of = np.zeros(len(u), dtype=int)
    for g in order[np.argsort(-cnt[order], kind="stable")]:
        f = int(np.argmin(load))
        fold_of[g] = f
        load[f] += cnt[g]
    return fold_of[inv]


# ---------------------------------------------------------------- models
def _sk():
    try:
        import scipy.sparse as sp
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:
        raise SystemExit(f"{e}\n{INSTALL_HINT}")
    return sp, TfidfVectorizer, LogisticRegression, StandardScaler


class TextModel:
    """TF-IDF (word 1-2 + char 2-5) -> balanced logistic regression."""

    def __init__(self):
        sp, TV, LR, _ = _sk()
        self.sp = sp
        self.w = TV(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                    token_pattern=r"(?u)\b\w+\b|[^\w\s]")
        self.c = TV(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=False)
        self.lr = LR(C=1.0, class_weight="balanced", max_iter=2000)

    def _x(self, texts, fit):
        if fit:
            return self.sp.hstack([self.w.fit_transform(texts), self.c.fit_transform(texts)]).tocsr()
        return self.sp.hstack([self.w.transform(texts), self.c.transform(texts)]).tocsr()

    def fit(self, texts, _num, y):
        self.lr.fit(self._x(texts, True), y)
        return self

    def proba(self, texts, _num):
        return self.lr.predict_proba(self._x(texts, False))

    def classes(self):
        return list(self.lr.classes_)

    def top_features(self, n=25):
        names = [f"w:{t}" for t in self.w.get_feature_names_out()] + [f"c:{t}" for t in self.c.get_feature_names_out()]
        coef = self.lr.coef_[0]
        idx = np.argsort(-np.abs(coef))[:n]
        return [{"feature": names[i], "weight": float(coef[i])} for i in idx]


class LengthModel:
    """chars, words, lines, number count (log1p, standardised) -> balanced logistic regression."""

    def __init__(self):
        _, _, LR, SS = _sk()
        self.ss = SS()
        self.lr = LR(C=1.0, class_weight="balanced", max_iter=2000)

    def fit(self, _texts, num, y):
        self.lr.fit(self.ss.fit_transform(np.log1p(num)), y)
        return self

    def proba(self, _texts, num):
        return self.lr.predict_proba(self.ss.transform(np.log1p(num)))

    def classes(self):
        return list(self.lr.classes_)


MODELS = {"text": TextModel, "length": LengthModel}


def fit_predict(kind, texts, num, y, tr, te):
    """Train on indices tr, return (classes, proba for te) or None if a class is missing in training."""
    if len(set(y[tr].tolist())) < 2:
        return None
    m = MODELS[kind]().fit([texts[i] for i in tr], num[tr], y[tr])
    return m.classes(), m.proba([texts[i] for i in te], num[te])


def cv_oof(kind, texts, num, y, groups, classes, k=5, seed=SEED):
    """Out-of-fold probability matrix (n, len(classes)); NaN rows where a fold could not be trained."""
    folds = grouped_folds(groups, k, seed)
    P = np.full((len(y), len(classes)), np.nan)
    for f in range(k):
        te = np.where(folds == f)[0]
        tr = np.where(folds != f)[0]
        if len(te) == 0:
            continue
        r = fit_predict(kind, texts, num, y, tr, te)
        if r is None:
            continue
        cl, p = r
        for j, c in enumerate(cl):
            P[te, classes.index(c)] = p[:, j]
    return P


# ---------------------------------------------------------------- metrics
def _wauc(score, pos, w, u_inv):
    u, inv = u_inv
    neg = ~pos
    nw = np.bincount(inv, w * neg, len(u))
    pw = np.bincount(inv, w * pos, len(u))
    below = np.cumsum(nw) - nw
    d = pw.sum() * nw.sum()
    return float(((below + 0.5 * nw) * pw).sum() / d) if d else float("nan")


class Evaluator:
    """AUROC / accuracy of out-of-fold predictions with a problem-level bootstrap (weights are problem counts)."""

    def __init__(self, groups, seed=SEED, nb=NB):
        u, inv = np.unique(np.asarray(groups), return_inverse=True)
        rng = np.random.default_rng(seed)
        cnt = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=nb)
        self.W = np.vstack([np.ones(len(inv)), cnt[:, inv].astype(float)])   # row 0 = point estimate

    def run(self, P, y, classes):
        """P: (n, C) probabilities; y: labels.  Binary -> AUROC of classes[1]; else macro one-vs-rest."""
        ok = ~np.isnan(P).any(1)
        P, y, W = P[ok], np.asarray(y)[ok], self.W[:, ok]
        if len(y) == 0:
            return None
        pred = np.argmax(P, 1)
        yi = np.array([classes.index(v) for v in y])
        if len(classes) == 2:
            targets = [1]
        else:
            targets = [j for j in range(len(classes)) if (yi == j).any()]
        prep = [(P[:, j], yi == j, np.unique(P[:, j], return_inverse=True)) for j in targets]
        auc = np.array([np.nanmean([_wauc(s, pos, w, ui) for s, pos, ui in prep]) for w in W])
        acc = (W * (pred == yi)).sum(1) / W.sum(1)
        out = {}
        for name, v in (("auroc", auc), ("acc", acc)):
            out[name] = float(v[0])
            out[name + "_ci"] = [float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]
        if len(classes) > 2:
            out["auroc_per_class"] = {str(classes[j]): _wauc(P[:, j], yi == j, W[0], np.unique(P[:, j], return_inverse=True))
                                      for j in targets}
        out["n_scored"] = int(ok.sum())
        return out


# ---------------------------------------------------------------- data
def label_of(r):
    return bool(r["label_correct"] if "label_correct" in r else r["audit_correct"])


def load_items(path, partitions, wrapper="none", core_only=True, answer_types=None, generators=None, allow_locked=False):
    bad = (set(partitions) & LOCKED) if partitions else set()
    if bad and not allow_locked:
        raise SystemExit(f"refusing partitions {sorted(bad)} without --allow-locked")
    rows_all = [json.loads(l) for l in open(path) if l.strip()]
    if not partitions:
        raise SystemExit("no partitions given")
    by_id = {r["item_id"]: r for r in rows_all}
    rows = []
    for r in rows_all:
        if r.get("partition") not in partitions:
            continue
        if "wrapper" in r and wrapper != "any" and r["wrapper"] != wrapper:
            continue
        if core_only and "core" in r and not r["core"]:
            continue
        if answer_types and r["answer_type"] not in answer_types:
            continue
        gen = r.get("generator", r.get("source_model"))
        if generators and gen not in generators:
            continue
        rows.append({"item_id": r["item_id"], "problem_id": r["problem_id"], "answer_type": r["answer_type"],
                     "generator": gen, "label": label_of(r), "text": r["candidate"],
                     "pair_key": r.get("pair_id"), "base": r.get("base_item_id"),
                     "subject": r.get("subject")})
    # fallback pairing: a correct item whose base_item_id is a loaded wrong item
    have = {r["item_id"]: r for r in rows}
    for r in rows:
        if r["pair_key"] is None and r["label"] and r["base"] in have and not have[r["base"]]["label"]:
            r["pair_key"] = "base::" + r["base"]
            have[r["base"]]["pair_key"] = have[r["base"]]["pair_key"] or r["pair_key"]
    return rows


# ---------------------------------------------------------------- settings
class Probe:
    def __init__(self, rows, domain, mask=True):
        self.rows = rows
        self.domain = domain
        self.texts = [mask_text(r["text"], domain) if mask else r["text"] for r in rows]
        self.num = np.array([length_features(r["text"]) for r in rows], dtype=float)
        self.y = np.array([r["label"] for r in rows])
        self.pid = np.array([r["problem_id"] for r in rows])
        self.gen = np.array([str(r["generator"]) for r in rows])
        self.at = np.array([r["answer_type"] for r in rows])

    def _sub(self, idx):
        idx = np.asarray(idx, dtype=int)
        return [self.texts[i] for i in idx], self.num[idx], idx

    def _ok(self, idx):
        yy = self.y[idx]
        return len(idx) > 0 and min(int(yy.sum()), int((~yy).sum())) >= MIN_CLASS

    def _row(self, name, idx, P_by_kind, y, classes, ev):
        res = {"setting": name, "n": int(len(idx)), "n_problems": int(len(set(self.pid[idx]))),
               "n_pos": int(np.sum(y == classes[-1])) if len(classes) == 2 else None}
        vals, cnts = np.unique(y, return_counts=True)
        res["maj_acc"] = float(cnts.max() / cnts.sum())
        for kind, P in P_by_kind.items():
            res[kind] = ev.run(P, y, classes)
        return res

    def label_task(self, name, idx, extra=None):
        idx = np.asarray(idx, dtype=int)
        if not self._ok(idx):
            return {"setting": name, "skipped": "fewer than %d items in a class" % MIN_CLASS, "n": int(len(idx))}
        texts, num, _ = self._sub(idx)
        y, g = self.y[idx], self.pid[idx]
        classes = [False, True]
        ev = Evaluator(g)
        P = {k: cv_oof(k, texts, num, y, g, classes) for k in MODELS}
        res = self._row(name, idx, P, y, classes, ev)
        if extra:
            res.update(extra(idx, P))
        return res

    def pooled(self):
        return self.label_task("pooled", range(len(self.rows)))

    def within_generator(self):
        out = []
        for g in sorted(set(self.gen)):
            out.append(self.label_task(f"within generator: {g}", np.where(self.gen == g)[0]))
        return out

    def cross_generator(self):
        """Train on all other generators, test on the held-out one; both restricted by problem folds so that
        no problem is in train and test (a problem's items by other writers are in the test fold's problems)."""
        out = []
        folds = grouped_folds(self.pid, 5, SEED)
        for g in sorted(set(self.gen)):
            sel = np.where(self.gen == g)[0]
            name = f"held-out generator: {g}"
            if len(set(self.gen)) < 2 or not self._ok(sel):
                out.append({"setting": name, "skipped": "needs another generator and both classes in the held-out one",
                            "n": int(len(sel))})
                continue
            P = {k: np.full((len(sel), 2), np.nan) for k in MODELS}
            pos = {int(i): n for n, i in enumerate(sel)}
            n_train = []
            for f in range(5):
                te = np.where((self.gen == g) & (folds == f))[0]
                tr = np.where((self.gen != g) & (folds != f))[0]
                if len(te) == 0:
                    continue
                n_train.append(len(tr))
                for k in MODELS:
                    r = fit_predict(k, self.texts, self.num, self.y, tr, te)
                    if r is None:
                        continue
                    for j, c in enumerate(r[0]):
                        P[k][[pos[int(i)] for i in te], [False, True].index(c)] = r[1][:, j]
            if any(np.isnan(v).all() for v in P.values()):
                out.append({"setting": name, "skipped": "training generators lack a class", "n": int(len(sel))})
                continue
            res = self._row(name, sel, P, self.y[sel], [False, True], Evaluator(self.pid[sel]))
            res["mean_n_train_per_fold"] = float(np.mean(n_train)) if n_train else 0.0
            out.append(res)
        return out

    def pairings(self):
        out = []
        wrong = sorted(set(self.at[~self.y]))
        right = sorted(set(self.at[self.y]))
        for w, c in product(wrong, right):
            out.append(self.label_task(f"{w} vs {c}", np.where((self.at == w) | (self.at == c))[0]))
        return out

    def matched_pairs(self):
        by = defaultdict(list)
        for i, r in enumerate(self.rows):
            if r["pair_key"]:
                by[r["pair_key"]].append(i)
        pairs = [(next(i for i in v if not self.y[i]), next(i for i in v if self.y[i]))
                 for v in by.values() if len(v) == 2 and sorted(self.y[v].tolist()) == [False, True]]
        if not pairs:
            return {"setting": "matched pairs", "skipped": "no wrong/correct twin pairs found (pair_id)", "n": 0}
        idx = np.array([i for p in pairs for i in p])
        pair_pos = {i: j for j, p in enumerate(pairs) for i in p}
        pid = self.pid

        def pair_acc(idx_, P):
            pos = {int(i): n for n, i in enumerate(idx_)}
            out = {}
            for k, M in P.items():
                s = M[:, 1]
                d = np.array([(s[pos[c]] > s[pos[w]]) + 0.5 * (s[pos[c]] == s[pos[w]]) if not np.isnan(s[pos[c]] + s[pos[w]])
                              else np.nan for w, c in pairs])
                gp = np.array([pid[w] for w, _ in pairs])
                u, inv = np.unique(gp, return_inverse=True)
                cnt = np.random.default_rng(SEED).multinomial(len(u), np.full(len(u), 1 / len(u)), size=NB)[:, inv]
                est = np.nanmean(d)
                bs = [np.nansum(w_ * d) / np.sum(w_ * ~np.isnan(d)) for w_ in cnt]
                out[k] = {"pair_acc": float(est), "pair_acc_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
            return {"pair_level": out, "n_pairs": len(pairs)}

        return self.label_task("matched pairs (wrong vs twin)", idx, extra=pair_acc)

    def writer_id(self):
        gens, cnt = np.unique(self.gen, return_counts=True)
        keep = set(gens[cnt >= MIN_CLASS])
        idx = np.where(np.isin(self.gen, list(keep)))[0]
        if len(keep) < 2:
            return {"setting": "writer identification", "skipped": "fewer than two generators", "n": int(len(idx))}
        texts, num, _ = self._sub(idx)
        y, g = self.gen[idx], self.pid[idx]
        classes = sorted(keep)
        ev = Evaluator(g)
        P = {k: cv_oof(k, texts, num, y, g, classes) for k in MODELS}
        res = self._row("writer identification", idx, P, y, classes, ev)
        res["classes"] = classes
        return res

    def top_features(self, n=25):
        if not self._ok(np.arange(len(self.rows))):
            return []
        m = TextModel().fit(self.texts, self.num, self.y)
        return m.top_features(n)


def run_all(rows, domain, mask=True):
    p = Probe(rows, domain, mask)
    return {
        "pooled": p.pooled(),
        "within_generator": p.within_generator(),
        "cross_generator": p.cross_generator(),
        "pairings": p.pairings(),
        "matched_pairs": p.matched_pairs(),
        "writer_id": p.writer_id(),
        "top_features_pooled": p.top_features(25),
    }


# ---------------------------------------------------------------- output
def _f(m, key):
    if not m:
        return "-"
    a, ci = m[key], m[key + "_ci"]
    return f"{a:.3f} [{ci[0]:.3f},{ci[1]:.3f}]"


def format_report(rep):
    lines = []
    meta = rep["meta"]
    lines.append(f"style probe | items={meta['items']} domain={meta['domain']} masked={meta['mask']} "
                 f"partitions={meta['partitions']} n={meta['n_items']} problems={meta['n_problems']}")
    lines.append(f"counts: answer_type={meta['answer_types']}  generator={meta['generators']}")
    hdr = f"{'setting':<52}{'n':>6}{'maj':>6}  {'text AUROC [95% CI]':<24}{'text acc [95% CI]':<24}{'len AUROC [95% CI]':<24}{'len acc':<8}"
    sections = [("(1) pooled", [rep["pooled"]]), ("(2) within generator", rep["within_generator"]),
                ("(3) cross-generator (train on others)", rep["cross_generator"]), ("(4) answer-type pairings", rep["pairings"]),
                ("(5) matched pairs", [rep["matched_pairs"]]), ("(6) writer identification (macro OvR AUROC)", [rep["writer_id"]])]
    for title, rs in sections:
        lines += ["", title, hdr, "-" * len(hdr)]
        for r in rs:
            if "skipped" in r:
                lines.append(f"{r['setting']:<52}{r.get('n', 0):>6}  skipped: {r['skipped']}")
                continue
            lines.append(f"{r['setting']:<52}{r['n']:>6}{r['maj_acc']:>6.2f}  {_f(r['text'], 'auroc'):<24}{_f(r['text'], 'acc'):<24}"
                         f"{_f(r['length'], 'auroc'):<24}{r['length']['acc']:<8.3f}")
            if "pair_level" in r:
                pl = r["pair_level"]
                lines.append(f"{'   pair-level: twin scored higher (text / length)':<52}{r['n_pairs']:>6}        "
                             f"{pl['text']['pair_acc']:.3f} [{pl['text']['pair_acc_ci'][0]:.3f},{pl['text']['pair_acc_ci'][1]:.3f}]   /   "
                             f"{pl['length']['pair_acc']:.3f} [{pl['length']['pair_acc_ci'][0]:.3f},{pl['length']['pair_acc_ci'][1]:.3f}]")
            if "auroc_per_class" in r["text"]:
                lines.append("   per-writer AUROC (text): " + ", ".join(f"{k}={v:.3f}" for k, v in r["text"]["auroc_per_class"].items()))
    lines += ["", "Top 25 features of the pooled label model (weight>0 -> predicts CORRECT; w: word n-gram, c: char n-gram)"]
    for t in rep["top_features_pooled"]:
        lines.append(f"  {t['weight']:+8.3f}  {t['feature']!r}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True, help="items JSONL (candidate text + label)")
    ap.add_argument("--domain", choices=["math", "mcq", "auto"], default="auto", help="mcq also masks A-D letters (auto: mcq if rows have 'options')")
    ap.add_argument("--partitions", nargs="+", default=["discovery", "development"])
    ap.add_argument("--allow-locked", action="store_true", help="permit locked/fresh_locked partitions")
    ap.add_argument("--wrapper", default="none", help="keep this wrapper value when the key exists; 'any' keeps all")
    ap.add_argument("--all-items", action="store_true", help="include non-core items (default: core only)")
    ap.add_argument("--answer-types", nargs="+", default=None)
    ap.add_argument("--generators", nargs="+", default=None)
    ap.add_argument("--no-mask", action="store_true", help="do not mask numbers / option letters")
    ap.add_argument("--out", default=None, help="JSON report path (default <items stem>_style_probe.json beside the items file)")
    a = ap.parse_args(argv)
    _sk()
    t0 = time.time()
    path = Path(a.items)
    rows = load_items(path, a.partitions, a.wrapper, not a.all_items, a.answer_types, a.generators, a.allow_locked)
    if not rows:
        raise SystemExit("no items after filtering")
    domain = a.domain
    if domain == "auto":
        with open(path) as fh:
            domain = "mcq" if '"options"' in fh.readline() else "math"
    rep = run_all(rows, domain, not a.no_mask)
    rep["meta"] = {"items": str(path), "domain": domain, "mask": not a.no_mask, "partitions": a.partitions,
                   "wrapper": a.wrapper, "core_only": not a.all_items, "n_items": len(rows),
                   "n_problems": len({r["problem_id"] for r in rows}), "seed": SEED, "bootstrap": NB,
                   "answer_types": dict(Counter(r["answer_type"] for r in rows)),
                   "generators": dict(Counter(str(r["generator"]) for r in rows)),
                   "runtime_sec": round(time.time() - t0, 1)}
    out = Path(a.out) if a.out else path.with_name(path.stem + "_style_probe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(format_report(rep))
    print(f"\nruntime {time.time() - t0:.1f}s; report: {out}")


if __name__ == "__main__":
    main()
