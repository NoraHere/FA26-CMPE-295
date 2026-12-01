"""Build writer batches for the GSM8K-Platinum rebase (v2.1).

Reads the Platinum map (data/public/gsm8k_platinum), the existing writer inputs, and writes:
  v2/generation/platinum/platinum_problems.jsonl   all 1,209 problems, with partition and status
  v2/generation/p_math/in/batch_NN.jsonl           new + gold-revised problems (full five-item set, Haiku)
  v2/generation/p_setup/in/batch_NN.jsonl          all problems (two setup_wrong each, Sonnet)
New problems are assigned to partitions by sha256 order, filling each partition to an equal size,
before any item for them is written or scored.
"""
import hashlib, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "datasets/v2/generation"
PL = ROOT / "data/public/gsm8k_platinum"


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def wj(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ref_solution(answer):
    body, gold = answer.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    gold = gold.strip().replace(",", "")
    return f"{body}\nTherefore the final answer is {gold}.", gold


def h(tag, pid):
    return hashlib.sha256(f"{tag}:{pid}".encode()).hexdigest()


def main():
    pmap = {r["problem_id"]: r for r in json.load(open(PL / "platinum_map.json"))}
    old_in = {}
    for folder in ("math", "math_fresh"):
        for f in sorted((G / folder / "in").glob("batch_*.jsonl")):
            for r in rj(f):
                old_in[r["problem_id"]] = r
    part = {}
    for l in open(ROOT / "datasets/v2/items/math_items.jsonl"):
        d = json.loads(l)
        part[d["problem_id"]] = d["partition"]
    kept = sorted(p for p in part if p in pmap)
    new = sorted((p for p in pmap if p not in part), key=lambda p: h("platinum-v2.1", p))
    names = ["discovery", "development", "locked", "fresh_locked"]
    have = {n: sum(1 for p in kept if part[p] == n) for n in names}
    total = len(pmap)
    target = {n: total // 4 for n in names}
    target["fresh_locked"] += total - 4 * (total // 4)
    need = [n for n in names for _ in range(target[n] - have[n])]
    assert len(need) == len(new), (len(need), len(new))
    # interleave so the order of `new` (hash order) is spread over partitions
    need.sort(key=lambda n: 0)  # stable; then round-robin below
    slots = {n: target[n] - have[n] for n in names}
    assign, i = {}, 0
    for p in new:
        while slots[names[i % 4]] == 0:
            i += 1
        n = names[i % 4]
        assign[p] = n
        slots[n] -= 1
        i += 1
    problems = []
    for p in sorted(pmap):
        m = pmap[p]
        ref, gold = ref_solution(m["answer"])
        assert gold == m["gold_platinum"], p
        status = "new" if p in assign else ("gold_revised" if m["gold_changed"] else "kept")
        avoid = old_in[p].get("avoid_final_answer") if p in old_in else None
        if status != "kept":
            avoid = None if status == "new" else avoid
        if status == "kept":
            assert old_in[p]["gold"] == gold, p
        problems.append({"problem_id": p, "partition": assign.get(p) or part[p], "platinum_status": status,
                         "cleaning_status": m["cleaning_status"], "question": m["question"],
                         "reference_solution": ref, "gold": gold, "avoid_final_answer": avoid})
    wj(G / "platinum/platinum_problems.jsonl", problems)
    keys = ("problem_id", "question", "reference_solution", "gold", "avoid_final_answer")
    slim = lambda r: {k: r[k] for k in keys}
    full = sorted((r for r in problems if r["platinum_status"] != "kept"), key=lambda r: h("p_math", r["problem_id"]))
    for b in range(0, len(full), 25):
        wj(G / f"p_math/in/batch_{b // 25:02d}.jsonl", [slim(r) for r in full[b:b + 25]])
    allp = sorted(problems, key=lambda r: h("p_setup", r["problem_id"]))
    for b in range(0, len(allp), 40):
        wj(G / f"p_setup/in/batch_{b // 40:02d}.jsonl", [slim(r) for r in allp[b:b + 40]])
    from collections import Counter
    print("problems", len(problems), Counter(r["partition"] for r in problems), Counter(r["platinum_status"] for r in problems))
    print("p_math problems", len(full), "batches", (len(full) + 24) // 25, "| p_setup batches", (len(allp) + 39) // 40)


if __name__ == "__main__":
    main()
