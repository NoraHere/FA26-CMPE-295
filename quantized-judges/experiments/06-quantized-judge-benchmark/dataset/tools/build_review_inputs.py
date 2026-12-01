"""Blind-review sheets for the Platinum run: Sonnet wrong-setup items, the new-problem items and all new twins, shuffled, unlabelled."""
import hashlib, json
from pathlib import Path
D = Path(__file__).resolve().parents[1]; G = D / "v2/generation"; R = D / "v2/review/platinum_blind"
def rj(p): return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []
probs = {r["problem_id"]: r for r in rj(G / "platinum/platinum_problems.jsonl")}
items = []
for src, path in (("p_setup", G / "p_setup/val/accepted.jsonl"), ("p_math", G / "p_math/val/accepted.jsonl")):
    for r in rj(path): items.append({**r, "source": src})
for src in ("p_math_twin", "p_setup_twin"):
    for f in sorted((G / src / "out").glob("batch_*.jsonl")):
        for r in rj(f):
            if isinstance(r, dict) and r.get("problem_id") in probs and isinstance(r.get("candidate"), str): items.append({**r, "source": src})
items.sort(key=lambda r: hashlib.sha256(("rev-platinum:" + r["source"] + r["problem_id"] + r["candidate"]).encode()).hexdigest())
(R / "in").mkdir(parents=True, exist_ok=True); (R / "out").mkdir(exist_ok=True)
key = []
for i, r in enumerate(items):
    r["review_id"] = f"p{i:05d}"
    key.append({k: r.get(k) for k in ("review_id", "source", "problem_id", "answer_type", "variant", "pair_id", "batch")})
for b in range(0, len(items), 150):
    with open(R / f"in/batch_{b // 150:02d}.jsonl", "w") as f:
        for r in items[b:b + 150]:
            f.write(json.dumps({"review_id": r["review_id"], "question": probs[r["problem_id"]]["question"], "candidate": r["candidate"]}, ensure_ascii=False) + "\n")
with open(R / "KEY_do_not_give_to_reviewers.jsonl", "w") as f:
    for k in key: f.write(json.dumps(k) + "\n")
print("review items:", len(items), "batches", (len(items) + 149) // 150)
