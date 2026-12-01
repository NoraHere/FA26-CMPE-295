"""Twin inputs for the Sonnet slip items (both variants). pair_id = <problem>::pair::slip_wrong::sonnet<variant>."""
import json
from pathlib import Path
D = Path(__file__).resolve().parents[1]; G = D / "v2/generation"
rj = lambda p: [json.loads(l) for l in open(p) if l.strip()]
probs = {r["problem_id"]: r for r in rj(G / "platinum/platinum_problems.jsonl")}
acc = [r for r in rj(G / "p_slip_sonnet/val/accepted.jsonl") if r["answer_type"] == "slip_wrong"]
acc.sort(key=lambda r: (r.get("batch", ""), r["problem_id"], r["variant"]))
rows, pairs = [], []
for it in acc:
    p = probs[it["problem_id"]]; pid = f"{it['problem_id']}::pair::slip_wrong::sonnet{it['variant']}"
    rows.append({"pair_id": pid, "problem_id": it["problem_id"], "question": p["question"], "gold": p["gold"], "wrong_candidate": it["candidate"]})
    pairs.append({**it, "pair_id": pid})
out = G / "p_slip_twin"; (out / "in").mkdir(parents=True, exist_ok=True); (out / "out").mkdir(exist_ok=True)
for b in range(0, len(rows), 60):
    with open(out / f"in/batch_{b // 60:02d}.jsonl", "w") as f:
        for r in rows[b:b + 60]: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(out / "math_pairs.jsonl", "w") as f:
    for r in pairs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("slip twin inputs:", len(rows), "pairs,", (len(rows) + 59) // 60, "batches")
