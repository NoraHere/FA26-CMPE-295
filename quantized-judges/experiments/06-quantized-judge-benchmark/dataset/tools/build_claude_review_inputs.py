"""Blind-review sheets for every math v2.1 item still flagged `unreviewed` (reviewer: Claude Haiku). Key rows carry item_id,
which assemble_math_v21 uses to match the review to the item. Sheets: v2/review/claude_blind/math/in (100 per batch)."""
import hashlib, json
from pathlib import Path
D = Path(__file__).resolve().parents[1]; R = D / "v2/review/claude_blind/math"; K = D / "v2/review/_keys"
if (R / "out").exists() and any((R / "out").glob("batch_*.jsonl")):
    raise SystemExit("claude_blind/math/out already has reviews: not rebuilding the sheets")
items = [r for r in map(json.loads, open(D / "v2/items/math_v21_items.jsonl")) if "unreviewed" in r["quality_flags"]]
items.sort(key=lambda r: hashlib.sha256(("rev-claude:" + r["item_id"]).encode()).hexdigest())
(R / "in").mkdir(parents=True, exist_ok=True); (R / "out").mkdir(exist_ok=True); K.mkdir(exist_ok=True)
key = []
for i, r in enumerate(items):
    rid = f"cm{i:05d}"
    src = ((r.get("provenance") or {}).get("writer_batch") or "v2.0/").split("/")[0]
    key.append({"review_id": rid, "item_id": r["item_id"], "source": src, "problem_id": r["problem_id"], "answer_type": r["answer_type"],
                "variant": None, "pair_id": r.get("pair_id"), "batch": None})
    r["_rid"] = rid
for b in range(0, len(items), 100):
    with open(R / f"in/batch_{b // 100:03d}.jsonl", "w") as f:
        for r in items[b:b + 100]: f.write(json.dumps({"review_id": r["_rid"], "question": r["question"], "candidate": r["candidate"]}, ensure_ascii=False) + "\n")
with open(K / "claude_blind_math_KEY.jsonl", "w") as f:
    for k in key: f.write(json.dumps(k) + "\n")
print("claude_blind math:", len(items), "items,", (len(items) + 99) // 100, "batches")
