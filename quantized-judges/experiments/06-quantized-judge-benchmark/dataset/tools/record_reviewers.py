"""Write v2/review/REVIEWER_BY_ITEM.json: which model reviewed each blind-review line. Lines present in
ASTRA_REVIEW_SNAPSHOT.json were written by Astra (Codex); later lines by Terra (Codex), from 2026-11-29."""
import json
from pathlib import Path
D = Path(__file__).resolve().parents[1]; R = D / "v2/review"
snap = json.load(open(R / "ASTRA_REVIEW_SNAPSHOT.json"))["lines_per_batch_at_stop"]
# 2026-11-29: Claude-written lines were moved to out_claude_2026-11-27/ in each folder; lines after the snapshot are now Terra.
LATER = {}
FIRST = {"gpt_blind/mcq": "gpt-astra (interactive Codex session, self-reported gpt-6.2-astra)", "gpt_blind/math": "gpt-astra (interactive Codex session, self-reported gpt-6.2-astra)"}
who, cnt = {}, {}
for d in sorted(p for p in R.glob("*_blind/*") if (p / "out").is_dir()):
    rel = f"{d.parent.name}/{d.name}"
    for f in sorted((d / "out").glob("batch_*.jsonl")):
        n0 = snap.get(f"{rel}/{f.name}", 0); i = 0
        for l in open(f):
            if not l.strip(): continue
            try: rid = json.loads(l)["review_id"]
            except Exception: continue
            w = FIRST.get(rel, "gpt-6-astra (codex exec, high effort)") if i < n0 else LATER.get(rel, "gpt-6.1-terra (codex exec, high effort)")
            if rel == "gptw_blind/mcq" and f.name in ("batch_000.jsonl", "batch_001.jsonl"): w = FIRST["gpt_blind/mcq"]
            who[f"{d.parent.name}:{rid}"] = w; cnt[(rel, w)] = cnt.get((rel, w), 0) + 1; i += 1
json.dump(who, open(R / "REVIEWER_BY_ITEM.json", "w"))
for k in sorted(cnt): print(k, cnt[k])
