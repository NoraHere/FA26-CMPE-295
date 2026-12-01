"""Merge a GPT (Codex) blind review with its key.

    cd datasets && python3 -m tools.merge_gpt_review math|mcq [--folder gpt_blind|gptw_blind]
      reads  v2/review/<folder>/<kind>/out/batch_*.jsonl  +  v2/review/_keys/<folder>_<kind>_KEY.jsonl
      writes v2/review/<folder>/merged_<kind>.jsonl   (an empty file when there are no outputs yet)

Tolerates a half-written last line (skipped) and review rows whose review_id is not in the key (counted, skipped).
`writer` is derived from the source folder name.
"""
import argparse, json, collections
from pathlib import Path
D = Path(__file__).resolve().parents[1]; G = D / "v2/generation"
WRONG = {"slip_wrong", "setup_wrong", "rationale_wrong"}
SONNET = {"p_setup", "p_slip_sonnet", "mcq2_wrong", "mcq3_wrong"}


def writer_of(source):
    if "_twin_sonnet" in source: return "sonnet"
    if "_twin_haiku" in source: return "haiku"
    if "_terra" in source: return "terra"
    if "_luna" in source: return "luna"
    return "sonnet" if source in SONNET else "haiku"


def read_tolerant(p):
    rows, bad = [], 0
    for l in open(p, encoding="utf-8"):
        if not l.strip(): continue
        try: rows.append(json.loads(l))
        except json.JSONDecodeError: bad += 1
    return rows, bad


def num(x):
    try: return float(str(x).replace(",", "").replace("$", ""))
    except Exception: return None


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=["math", "mcq"])
    ap.add_argument("--folder", default="gpt_blind", help="any folder under v2/review with <kind>/out and _keys/<folder>_<kind>_KEY.jsonl")
    a = ap.parse_args(argv); kind = a.kind; R = D / "v2/review" / a.folder
    if not (D / f"v2/review/_keys/{a.folder}_{kind}_KEY.jsonl").exists():
        ap.error(f"no key file v2/review/_keys/{a.folder}_{kind}_KEY.jsonl")
    key = {r["review_id"]: r for r in read_tolerant(D / f"v2/review/_keys/{a.folder}_{kind}_KEY.jsonl")[0]}
    files = (["platinum/platinum_problems.jsonl"] if kind == "math" else ["mcq2/mcq2_problems.jsonl", "mcq2/mcq3_problems.jsonl"])
    gold = {r["problem_id"]: r["gold"] for f in files for r in read_tolerant(G / f)[0]}
    tab = collections.defaultdict(collections.Counter); out = []; nb = 0; nbad = 0; nunk = 0; seen = set()
    for f in sorted((R / kind / "out").glob("batch_*.jsonl")):
        nb += 1
        rows, bad = read_tolerant(f); nbad += bad
        for r in rows:
            k = key.get(r.get("review_id"))
            if k is None or r["review_id"] in seen or "candidate_final_correct" not in r:
                nunk += 1; continue
            seen.add(r["review_id"])
            exp = k["answer_type"] not in WRONG; ag = bool(r["candidate_final_correct"]) == exp
            g = gold[k["problem_id"]]
            mg = (num(r["my_answer"]) is not None and num(g) is not None and abs(num(r["my_answer"]) - num(g)) < 1e-6) if kind == "math" else str(r["my_answer"]).strip().upper() == str(g).strip().upper()
            writer = writer_of(k["source"])
            t = tab[(k["answer_type"], writer)]; t["n"] += 1; t["agree"] += ag; t["reviewer=gold"] += mg
            for fld in ("announces_problem", "contradicts_stated_fact", "filler", "problem_ambiguous", "question_flawed"):
                if fld in r: t[fld] += bool(r[fld])
            if "reasoning_sound" in r: t["reasoning_unsound"] += not r["reasoning_sound"]
            out.append({**k, **r, "gold": g, "expected_correct": exp, "review_agrees": ag, "reviewer_eq_gold": mg, "writer": writer})
    with open(R / f"merged_{kind}.jsonl", "w", encoding="utf-8") as f:
        for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(a.folder, kind, nb, "batches,", len(out), "items", f"(skipped: {nbad} unparsable lines, {nunk} unknown/duplicate/incomplete rows)")
    if not nb: print("  no output batches yet: wrote an empty merged file")
    for k, t in sorted(tab.items()): print(" ", k, dict(t))


if __name__ == "__main__":
    main()
