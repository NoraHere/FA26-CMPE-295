"""Agreement of the filled human-audit sheets with the key and with each other.  Open ONLY after every annotator is done.

    cd datasets && python3 -m tools.audit_agreement --key audit_v21/audit_key.csv --sheet1 FILLED1.csv [--sheet2 FILLED2.csv] [--out FILE.json]

Reads the key (audit_id, label_correct, domain, answer_type, generator, forced) and one or two filled blind sheets
(columns candidate_correct and announces_problem; yes/no, y/n, true/false accepted, blank = unanswered).
Prints and writes JSON: per annotator the accuracy of candidate_correct against the script label (overall, per domain,
per answer type) and the share who say `announces_problem`; with two annotators Cohen's kappa on candidate_correct
(overall and per domain, items both answered) and agreement on announces_problem; and the list of items where either
annotator disagrees with the script label.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

YES, NO = {"yes", "y", "true", "1"}, {"no", "n", "false", "0"}


def parse(v):
    v = (v or "").strip().lower()
    return True if v in YES else False if v in NO else None


def read_sheet(path):
    return {r["audit_id"]: {"correct": parse(r.get("candidate_correct")), "announces": parse(r.get("announces_problem"))}
            for r in csv.DictReader(open(path, encoding="utf-8"))}


def kappa(a, b):
    """Cohen's kappa for two lists of booleans (nan if undefined)."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def analyze(key, sheets):
    """key: {audit_id: row dict}; sheets: list of {audit_id: {...}}."""
    rep = {"n_items": len(key), "annotators": []}
    for s in sheets:
        a = {"n_answered": 0, "n_correct_vs_label": 0, "by_domain": defaultdict(lambda: [0, 0]), "by_answer_type": defaultdict(lambda: [0, 0]),
             "announces_yes": 0, "announces_answered": 0}
        for aid, k in key.items():
            v = s.get(aid)
            if not v:
                continue
            if v["correct"] is not None:
                ok = v["correct"] == (k["label_correct"] == "True")
                a["n_answered"] += 1
                a["n_correct_vs_label"] += ok
                for d, kk in ((a["by_domain"], k["domain"]), (a["by_answer_type"], k["answer_type"])):
                    d[kk][0] += ok
                    d[kk][1] += 1
            if v["announces"] is not None:
                a["announces_answered"] += 1
                a["announces_yes"] += v["announces"]
        a["accuracy_vs_label"] = a["n_correct_vs_label"] / a["n_answered"] if a["n_answered"] else float("nan")
        for f in ("by_domain", "by_answer_type"):
            a[f] = {k: {"accuracy": v[0] / v[1], "n": v[1]} for k, v in sorted(a[f].items())}
        rep["annotators"].append(a)
    if len(sheets) == 2:
        both = [aid for aid in key if all(s.get(aid, {}).get("correct") is not None for s in sheets)]
        rep["kappa_candidate_correct"] = {"overall": kappa([sheets[0][i]["correct"] for i in both], [sheets[1][i]["correct"] for i in both]),
                                          "n": len(both),
                                          "raw_agreement": sum(sheets[0][i]["correct"] == sheets[1][i]["correct"] for i in both) / len(both) if both else float("nan")}
        for dom in sorted({k["domain"] for k in key.values()}):
            ids = [i for i in both if key[i]["domain"] == dom]
            rep["kappa_candidate_correct"][dom] = {"kappa": kappa([sheets[0][i]["correct"] for i in ids], [sheets[1][i]["correct"] for i in ids]), "n": len(ids)}
        ann = [aid for aid in key if all(s.get(aid, {}).get("announces") is not None for s in sheets)]
        rep["announces_problem"] = {"n": len(ann), "agreement": sum(sheets[0][i]["announces"] == sheets[1][i]["announces"] for i in ann) / len(ann) if ann else float("nan"),
                                    "kappa": kappa([sheets[0][i]["announces"] for i in ann], [sheets[1][i]["announces"] for i in ann])}
    dis = []
    for aid, k in key.items():
        ans = [s.get(aid, {}).get("correct") for s in sheets]
        if any(x is not None and x != (k["label_correct"] == "True") for x in ans):
            dis.append({"audit_id": aid, "item_id": k["item_id"], "domain": k["domain"], "answer_type": k["answer_type"],
                        "generator": k["generator"], "label_correct": k["label_correct"], "forced": k["forced"],
                        "annotator_answers": ans})
    rep["disagree_with_label"] = dis
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--key", required=True)
    ap.add_argument("--sheet1", required=True)
    ap.add_argument("--sheet2", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    key = {r["audit_id"]: r for r in csv.DictReader(open(a.key, encoding="utf-8"))}
    sheets = [read_sheet(p) for p in (a.sheet1, a.sheet2) if p]
    rep = analyze(key, sheets)
    out = Path(a.out) if a.out else Path(a.key).with_name("audit_agreement.json")
    out.write_text(json.dumps(rep, indent=2))
    for i, an in enumerate(rep["annotators"], 1):
        print(f"annotator {i}: answered {an['n_answered']}/{rep['n_items']}, accuracy vs label {an['accuracy_vs_label']:.3f}; "
              f"by domain {an['by_domain']}; announces_problem yes {an['announces_yes']}/{an['announces_answered']}")
    if "kappa_candidate_correct" in rep:
        k = rep["kappa_candidate_correct"]
        print(f"kappa candidate_correct overall {k['overall']:.3f} (n={k['n']}, raw agreement {k['raw_agreement']:.3f}); "
              + "; ".join(f"{d} {v['kappa']:.3f} (n={v['n']})" for d, v in k.items() if isinstance(v, dict)))
        p = rep["announces_problem"]
        print(f"announces_problem agreement {p['agreement']:.3f} kappa {p['kappa']:.3f} (n={p['n']})")
    print(f"{len(rep['disagree_with_label'])} items where an annotator disagrees with the label; written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
