"""Show how far each writer batch of a generation folder has got. Usage: python3 -m tools.gen_status v2/generation/p_math 5"""
import json, sys
from collections import Counter
from pathlib import Path

folder, per = Path(sys.argv[1]), int(sys.argv[2])
key = sys.argv[3] if len(sys.argv) > 3 else "problem_id"
tot_in = tot_done = tot_lines = 0
todo = []
for f in sorted((folder / "in").glob("batch_*.jsonl")):
    ids = [json.loads(l)[key] for l in open(f) if l.strip()]
    out = folder / "out" / f.name
    c = Counter()
    if out.exists():
        for l in open(out):
            try:
                c[json.loads(l)[key]] += 1
            except Exception:
                pass
    done = sum(1 for i in ids if c[i] >= per)
    tot_in += len(ids); tot_done += done; tot_lines += sum(c.values())
    if done < len(ids):
        todo.append(f"{f.stem}:{done}/{len(ids)}")
print(f"{folder.name}: {tot_done}/{tot_in} units complete, {tot_lines} lines. Incomplete: {' '.join(todo) if todo else 'none'}")
