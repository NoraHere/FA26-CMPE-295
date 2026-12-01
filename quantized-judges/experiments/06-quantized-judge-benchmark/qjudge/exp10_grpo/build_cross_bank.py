"""Addendum 2-D: bank of saved greedy development answers (steps 0 and 200) of finished GRPO runs, for
cross-scoring by every judge condition with score_v2.  Identical (problem, text) pairs are stored once;
`sources` lists the runs that produced them.

  python -m qjudge.exp10_grpo.build_cross_bank --runs-dir RUNS/grpo --tags pilot pilot8b --questions BANK --out OUT.jsonl
"""
import argparse, json, glob, os, hashlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True); ap.add_argument("--tags", nargs="+", default=["pilot"])
    ap.add_argument("--questions", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", nargs="+", type=int, default=[0, 200])
    a = ap.parse_args()
    q = {}
    for l in open(a.questions):
        r = json.loads(l); q.setdefault(r["problem_id"], r["question"])
    items = {}; nrun = 0
    for tag in a.tags:
        for d in sorted(glob.glob(f"{a.runs_dir}/{tag}/*__seed*")):
            if not os.path.exists(f"{d}/eval_step0200.jsonl"): continue
            nrun += 1; run = f"{tag}/{os.path.basename(d)}"
            for st in a.steps:
                for l in open(f"{d}/eval_step{st:04d}.jsonl"):
                    r = json.loads(l)
                    iid = "grpox-" + hashlib.sha256((r["problem_id"] + "\x00" + r["text"]).encode()).hexdigest()[:20]
                    it = items.setdefault(iid, dict(item_id=iid, partition="development", problem_id=r["problem_id"],
                                                    question=q[r["problem_id"]], candidate=r["text"], gold=r["gold"],
                                                    audit_correct=bool(r["audit_correct"]), truncated=bool(r["truncated"]), sources=[]))
                    it["sources"].append(dict(run=run, step=st, own_score=r.get("judge_score")))
    with open(a.out, "w") as f:
        for it in items.values(): f.write(json.dumps(it) + "\n")
    print(f"{nrun} finished runs, {len(items)} distinct answers -> {a.out}")


if __name__ == "__main__":
    main()
