"""Build multiple-choice writer batches from MMLU-Redux 2.0 (CC BY 4.0): 1,000 questions labelled 'ok',
17 per subject by sha256 order plus a hash-ordered top-up; partitions 20/40/40 by hash, fixed before any writing."""
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "datasets/v2/generation"
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
rows = json.load(open(ROOT / "data/public/mmlu_redux/mmlu_redux_2.0.json"))
ok = [r for r in rows if r["error_type"] == "ok" and len(r["choices"]) == 4 and all(str(c).strip() for c in r["choices"])
      and len(r["question"]) <= 1500]
for r in ok:
    r["problem_id"] = f"mmlu:{r['subject']}:{r['row_idx']}"
    r["h"] = h("mcq2:" + r["problem_id"])
by = defaultdict(list)
for r in sorted(ok, key=lambda r: r["h"]):
    by[r["subject"]].append(r)
sel = [r for s in by for r in by[s][:17]]
chosen = {r["problem_id"] for r in sel}
for r in sorted(ok, key=lambda r: r["h"]):
    if len(sel) >= 1000:
        break
    if r["problem_id"] not in chosen:
        sel.append(r); chosen.add(r["problem_id"])
out = []
for r in sorted(sel, key=lambda r: r["h"]):
    v = int(h("mcq2-part:" + r["problem_id"])[:8], 16) % 5
    out.append({"problem_id": r["problem_id"], "subject": r["subject"],
                "partition": "discovery" if v == 0 else ("development" if v in (1, 2) else "locked"),
                "question": r["question"], "options": dict(zip("ABCD", [str(c) for c in r["choices"]])),
                "gold": "ABCD"[int(r["answer"])]})
def wj(p, rs):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for x in rs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
wj(G / "mcq2/mcq2_problems.jsonl", out)
slim = lambda r: {k: r[k] for k in ("problem_id", "question", "options", "gold")}
for name, size in (("mcq2_correct", 50), ("mcq2_wrong", 40)):
    for b in range(0, len(out), size):
        wj(G / f"{name}/in/batch_{b // size:02d}.jsonl", [slim(r) for r in out[b:b + size]])
    (G / name / "out").mkdir(exist_ok=True)
print(len(ok), "ok candidates;", len(out), "selected;", Counter(r["partition"] for r in out), "subjects", len({r["subject"] for r in out}), "gold", Counter(r["gold"] for r in out))
