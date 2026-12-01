"""Inputs for GPT-family writers (Codex: Terra and Luna). Each model writes BOTH wrong and correct items, so writer is not tied to label.
MCQ: the questions that passed the GPT blind review filter. Math: all 1,209 problems, split by batch parity between the two models."""
import json, shutil
from pathlib import Path
D = Path(__file__).resolve().parents[1]; G = D / "v2/generation"
rj = lambda p: [json.loads(l) for l in open(p) if l.strip()]
m = rj(D / "v2/review/gpt_blind/merged_mcq.jsonl")
bad = {x["problem_id"] for x in m if not x["reviewer_eq_gold"] or x["question_flawed"]}
clean = sorted({x["problem_id"] for x in m} - bad)
probs = {r["problem_id"]: r for f in ("mcq2/mcq2_problems.jsonl", "mcq2/mcq3_problems.jsonl") for r in rj(G / f)}
rows = [{k: probs[q][k] for k in ("problem_id", "question", "options", "gold")} for q in clean]
queue = []
def group(name, task_src, model, files=None, per=2):
    f = G / name; (f / "in").mkdir(parents=True, exist_ok=True); (f / "out").mkdir(exist_ok=True)
    shutil.copy(G / task_src / "WRITER_TASK.md", f / "WRITER_TASK.md")
    if files is None:
        for b in range(0, len(rows), 40):
            with open(f / f"in/batch_{b // 40:02d}.jsonl", "w") as o:
                for r in rows[b:b + 40]: o.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        for src in files: shutil.copy(src, f / "in" / src.name)
    queue.append({"name": name, "folder": f"v2/generation/{name}", "cli": "codex", "model": model, "effort": "medium", "per": per,
                  "task": f"v2/generation/{name}/WRITER_TASK.md", "max_par": 3})
setup = sorted((G / "p_setup/in").glob("batch_*.jsonl")); odd = sorted((G / "p_odd_a/in").glob("batch_*.jsonl"))
for tag, model, par in (("terra", "gpt-6.1-terra", 0), ("luna", "gpt-6-luna", 1)):
    group(f"xq_wrong_{tag}", "mcq2_wrong", model); group(f"xq_correct_{tag}", "mcq2_correct", model)
    group(f"xm_setup_{tag}", "p_setup", model, [f for i, f in enumerate(setup) if i % 2 == par])
    group(f"xm_odd_{tag}", "p_odd_a", model, [f for i, f in enumerate(odd) if i % 2 != par])
queue.sort(key=lambda g: g["name"].split("_")[1])  # interleave: correct, odd, setup, wrong across both models
json.dump(queue, open(G / "queue_gpt.json", "w"), indent=1)
print(len(clean), "clean mcq questions;", [(g["name"], len(list((G / g["name"] / "in").glob("*.jsonl")))) for g in queue])
