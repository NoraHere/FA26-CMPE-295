"""Second round of matched twins, written by Terra (Codex), so every writer's wrong items have style-matched correct partners.
  xq_twin_terra        twins for core MCQ wrong rationales (all writers) on reviewed-clean questions
  xm_setup_twin_terra  twins for accepted GPT-written math wrong-setup items (Terra and Luna)
  p_slip_twin_terra    twins for the accepted Sonnet slips that have no twin yet
Each folder gets in/batch_NN.jsonl (60 per batch) and a pairs file listing the wrong partners."""
import json
from pathlib import Path
D = Path(__file__).resolve().parents[1]; G = D / "v2/generation"
rj = lambda p: [json.loads(l) for l in open(p) if l.strip()]
def write(folder, rows, pairs, pairs_name="math_pairs.jsonl"):
    f = G / folder; (f / "in").mkdir(parents=True, exist_ok=True); (f / "out").mkdir(exist_ok=True)
    for b in range(0, len(rows), 60):
        with open(f / f"in/batch_{b // 60:02d}.jsonl", "w") as o:
            for r in rows[b:b + 60]: o.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f / pairs_name, "w") as o:
        for r in pairs: o.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(folder, len(rows), "pairs,", (len(rows) + 59) // 60, "batches")
# --- MCQ
rows, pairs = [], []
for it in rj(D / "v2/items/mcq_items.jsonl"):
    if it["answer_type"] == "rationale_wrong" and it["core"]:
        pid = it["item_id"] + "::twin"
        rows.append({"pair_id": pid, "problem_id": it["problem_id"], "question": it["question"], "options": it["options"], "gold": it["gold"], "wrong_candidate": it["candidate"]})
        pairs.append({"pair_id": pid, "wrong_item_id": it["item_id"], "problem_id": it["problem_id"], "candidate": it["candidate"], "final_answer": it["final_answer"], "generator": it["generator"]})
write("xq_twin_terra", rows, pairs, "mcq_pairs.jsonl")
# --- math: GPT wrong-setup
probs = {r["problem_id"]: r for r in rj(G / "platinum/platinum_problems.jsonl")}
rows, pairs = [], []
for src in ("xm_setup_terra", "xm_setup_terra_b", "xm_setup_luna"):
    acc = sorted(rj(G / src / "val/accepted.jsonl"), key=lambda r: (r.get("batch", ""), r["problem_id"], r["variant"]))
    for it in acc:
        if it["answer_type"] != "setup_wrong": continue
        p = probs[it["problem_id"]]; pid = f"{it['problem_id']}::pair::setup_wrong::{src}_s{it['variant']}"
        rows.append({"pair_id": pid, "problem_id": it["problem_id"], "question": p["question"], "gold": p["gold"], "wrong_candidate": it["candidate"]})
        pairs.append({**it, "pair_id": pid, "source": src})
write("xm_setup_twin_terra", rows, pairs)
# --- math: Sonnet slips without a twin
have = {r["pair_id"] for f in sorted((G / "p_slip_twin/out").glob("batch_*.jsonl")) for r in rj(f)}
rows = [r for f in sorted((G / "p_slip_twin/in").glob("batch_*.jsonl")) for r in rj(f) if r["pair_id"] not in have]
keep = {r["pair_id"] for r in rows}
write("p_slip_twin_terra", rows, [p for p in rj(G / "p_slip_twin/math_pairs.jsonl") if p["pair_id"] in keep])
q = [{"name": n, "folder": f"v2/generation/{n}", "cli": "codex", "model": "gpt-6.1-terra", "effort": "medium", "per": 1, "key": "pair_id",
      "task": f"v2/generation/{n}/WRITER_TASK.md", "max_par": 4} for n in ("xq_twin_terra", "xm_setup_twin_terra", "p_slip_twin_terra")]
json.dump(q, open(G / "queue_gpt2.json", "w"), indent=1)
