"""Blind-review sheets (GPT via Codex) for the matched twins only (answer_type matched_correct).

    cd datasets && python3 -m tools.build_gptx_review_inputs
      mcq  <- v2/generation/xq_twin_terra/val/accepted.jsonl
      math <- v2/generation/xm_setup_twin_terra/val/accepted.jsonl, v2/generation/p_slip_twin_terra/val/accepted.jsonl
      -> v2/review/gptx_blind/<kind>/in/batch_NNN.jsonl (100 per batch, hash-shuffled, review ids xm00000 / xq00000)
         v2/review/_keys/gptx_blind_<kind>_KEY.jsonl     (kept outside the review folder)
A source whose val/accepted.jsonl is missing is skipped (and reported).  Re-running rewrites the sheets and the key,
unless <kind>/out already holds files (then that kind is refused: delete them by hand to start over).

Any review set:  python3 -m tools.build_gptx_review_inputs --folder gpty_blind --prefix y --salt rev-gpty: --mcq-sources xq_twin_sonnet
  -> v2/review/gpty_blind/mcq/in, _keys/gpty_blind_mcq_KEY.jsonl (ids yq00000, math ids ym00000), <kind>/REVIEWER_TASK.md copied
  from v2/review/gptx_blind/<kind>/ with "gptx_blind" replaced by the folder name.  Default (no options) = the gptx_blind set.
"""
import argparse, hashlib, json, sys
from pathlib import Path
D = Path(__file__).resolve().parents[1]; G = D / "v2/generation"
rj = lambda p: [json.loads(l) for l in open(p) if l.strip()]
PER = 100


def build(kind, sources, probs, prefix, sheet, folder="gptx_blind", salt="rev-gptx:"):
    R = D / "v2/review" / folder; K = D / "v2/review/_keys"
    if (R / kind / "out").exists() and any((R / kind / "out").glob("*.jsonl")):
        print(f"{kind}: {folder}/{kind}/out already has review output: refusing to overwrite in/ or the key"); return
    items = []
    for s in sources:
        f = G / s / "val/accepted.jsonl"
        if not f.exists():
            print(f"  [skip] {kind}: {f.relative_to(D)} does not exist"); continue
        rows = [{**r, "source": s} for r in rj(f) if r.get("answer_type", "matched_correct") == "matched_correct"]
        print(f"  {kind}: {s} {len(rows)} accepted twins"); items += rows
    if not items:
        print(kind, "nothing to build"); return
    items.sort(key=lambda r: hashlib.sha256((salt + r["source"] + r["problem_id"] + r["candidate"]).encode()).hexdigest())
    (R / kind / "in").mkdir(parents=True, exist_ok=True); (R / kind / "out").mkdir(exist_ok=True)
    key = []
    for i, r in enumerate(items):
        r["review_id"] = f"{prefix}{i:05d}"
        key.append({"review_id": r["review_id"], "source": r["source"], "problem_id": r["problem_id"],
                    "answer_type": "matched_correct", "variant": None, "pair_id": r.get("pair_id"), "batch": r.get("batch")})
    for b in range(0, len(items), PER):
        with open(R / kind / f"in/batch_{b // PER:03d}.jsonl", "w") as f:
            for r in items[b:b + PER]: f.write(json.dumps(sheet(r, probs[r["problem_id"]]), ensure_ascii=False) + "\n")
    K.mkdir(parents=True, exist_ok=True)
    with open(K / f"{folder}_{kind}_KEY.jsonl", "w") as f:
        for k in key: f.write(json.dumps(k) + "\n")
    src = D / "v2/review/gptx_blind" / kind / "REVIEWER_TASK.md"
    if src.exists() and not (R / kind / "REVIEWER_TASK.md").exists():
        (R / kind / "REVIEWER_TASK.md").write_text(src.read_text().replace("gptx_blind", folder))
    print(kind, len(items), "items,", (len(items) + PER - 1) // PER, "batches")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder", default="gptx_blind"); ap.add_argument("--prefix", default="x")
    ap.add_argument("--salt", default="rev-gptx:")
    ap.add_argument("--mcq-sources", nargs="*", default=None); ap.add_argument("--math-sources", nargs="*", default=None)
    a = ap.parse_args(argv)
    custom = a.mcq_sources is not None or a.math_sources is not None
    mcq_src = a.mcq_sources if a.mcq_sources is not None else ([] if custom else ["xq_twin_terra"])
    math_src = a.math_sources if a.math_sources is not None else ([] if custom else ["xm_setup_twin_terra", "p_slip_twin_terra"])
    pm, pq = a.prefix + "m", a.prefix + "q"
    if math_src:
        mp = {r["problem_id"]: r for r in rj(G / "platinum/platinum_problems.jsonl")}
        build("math", math_src, mp, pm, lambda r, p: {"review_id": r["review_id"], "question": p["question"], "candidate": r["candidate"]},
              a.folder, a.salt)
    if mcq_src:
        qp = {r["problem_id"]: r for f in ("mcq2/mcq2_problems.jsonl", "mcq2/mcq3_problems.jsonl") for r in rj(G / f)}
        build("mcq", mcq_src, qp, pq, lambda r, p: {"review_id": r["review_id"], "subject": p["subject"], "question": p["question"],
                                                   "options": p["options"], "candidate": r["candidate"]}, a.folder, a.salt)


if __name__ == "__main__":
    main()
