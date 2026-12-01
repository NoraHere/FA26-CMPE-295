"""Blind-review sheets for a non-Claude reviewer (GPT via Codex): every script-accepted item of the 2026-11-20 run,
shuffled and unlabelled. Any prefix of the batches is a random sample. The key is written outside the review folder."""
import hashlib, json
from pathlib import Path
D = Path(__file__).resolve().parents[1]; G = D / "v2/generation"; R = D / "v2/review/gpt_blind"; K = D / "v2/review/_keys"
rj = lambda p: [json.loads(l) for l in open(p) if l.strip()]
PER = 100
def build(kind, sources, probs, prefix, sheet):
    items = [{**r, "source": s} for s in sources for r in rj(G / s / "val/accepted.jsonl")]
    items.sort(key=lambda r: hashlib.sha256(("rev-gpt:" + r["source"] + r["problem_id"] + r["candidate"]).encode()).hexdigest())
    (R / kind / "in").mkdir(parents=True, exist_ok=True); (R / kind / "out").mkdir(exist_ok=True)
    key = []
    for i, r in enumerate(items):
        r["review_id"] = f"{prefix}{i:05d}"
        key.append({k: r.get(k) for k in ("review_id", "source", "problem_id", "answer_type", "variant", "pair_id", "batch")})
    for b in range(0, len(items), PER):
        with open(R / kind / f"in/batch_{b // PER:03d}.jsonl", "w") as f:
            for r in items[b:b + PER]: f.write(json.dumps(sheet(r, probs[r["problem_id"]]), ensure_ascii=False) + "\n")
    K.mkdir(parents=True, exist_ok=True)
    with open(K / f"gpt_blind_{kind}_KEY.jsonl", "w") as f:
        for k in key: f.write(json.dumps(k) + "\n")
    print(kind, len(items), "items,", (len(items) + PER - 1) // PER, "batches")
mp = {r["problem_id"]: r for r in rj(G / "platinum/platinum_problems.jsonl")}
build("math", ["p_math", "p_math_twin", "p_setup", "p_setup_twin", "p_slip_sonnet", "p_slip_twin", "p_odd_a", "p_odd_b"], mp, "gm",
      lambda r, p: {"review_id": r["review_id"], "question": p["question"], "candidate": r["candidate"]})
qp = {r["problem_id"]: r for f in ("mcq2/mcq2_problems.jsonl", "mcq2/mcq3_problems.jsonl") for r in rj(G / f)}
build("mcq", ["mcq2_wrong", "mcq2_correct", "mcq3_wrong", "mcq3_correct"], qp, "gq",
      lambda r, p: {"review_id": r["review_id"], "subject": p["subject"], "question": p["question"], "options": p["options"], "candidate": r["candidate"]})
