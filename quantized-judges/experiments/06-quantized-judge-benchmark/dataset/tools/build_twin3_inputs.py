"""Writer inputs for Sonnet-written matched twins (folder xq_twin_sonnet).

    cd datasets && python3 -m tools.build_twin3_inputs [--out-folder xq_twin_sonnet] [--items v2/items/mcq_items.jsonl]
      reads  v2/items/mcq_items.jsonl  (run tools.assemble_mcq first)
      writes v2/generation/<out-folder>/in/batch_NNN.jsonl   60 rows per batch: pair_id, problem_id, question, options, gold, wrong_candidate
             v2/generation/<out-folder>/mcq_pairs.jsonl      pair_id, wrong_item_id, problem_id, candidate, final_answer, generator
             v2/generation/<out-folder>/WRITER_TASK.md       copied from xq_twin_terra if missing
Selects every rationale_wrong item with core_wide == true that is not already a wrong partner in another v2/generation/xq_twin_*/mcq_pairs.jsonl.
If <out-folder>/out already holds files, in/ is NOT rewritten (exit 0 with a message).  Delete the folder's in/ by hand to start over.
"""
import argparse, json, shutil
from pathlib import Path
D = Path(__file__).resolve().parents[1]; G = D / "v2/generation"
PER = 60
rj = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def select(items, taken):
    return sorted((r for r in items if r["answer_type"] == "rationale_wrong" and r.get("core_wide", r["core"]) and r["item_id"] not in taken),
                  key=lambda r: r["item_id"])


def build(items_path, out_folder, gen=G, per=PER):
    out = gen / out_folder
    outs = list((out / "out").glob("*")) if (out / "out").exists() else []
    if outs:
        print(f"[build_twin3_inputs] {out_folder}/out already has {len(outs)} file(s): not touching in/ or mcq_pairs.jsonl"); return None
    taken = {r["wrong_item_id"] for f in sorted(gen.glob("xq_twin_*/mcq_pairs.jsonl")) if f.parent.name != out_folder for r in rj(f)}
    rows = select(rj(items_path), taken)
    (out / "in").mkdir(parents=True, exist_ok=True); (out / "out").mkdir(exist_ok=True)
    for old in (out / "in").glob("batch_*.jsonl"): old.unlink()
    for b in range(0, len(rows), per):
        with open(out / f"in/batch_{b // per:03d}.jsonl", "w", encoding="utf-8") as f:
            for r in rows[b:b + per]:
                f.write(json.dumps({"pair_id": r["item_id"] + "::twin", "problem_id": r["problem_id"], "question": r["question"],
                                    "options": r["options"], "gold": r["gold"], "wrong_candidate": r["candidate"]}, ensure_ascii=False) + "\n")
    with open(out / "mcq_pairs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"pair_id": r["item_id"] + "::twin", "wrong_item_id": r["item_id"], "problem_id": r["problem_id"],
                                "candidate": r["candidate"], "final_answer": r["final_answer"], "generator": r["generator"]}, ensure_ascii=False) + "\n")
    src = gen / "xq_twin_terra/WRITER_TASK.md"
    if not (out / "WRITER_TASK.md").exists() and src.exists():
        shutil.copy(src, out / "WRITER_TASK.md")
    print(f"[build_twin3_inputs] {len(rows)} wrong items without a twin -> {(len(rows) + per - 1) // per} batches in {out_folder}/in "
          f"({len(taken)} wrong items already paired elsewhere)")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-folder", default="xq_twin_sonnet"); ap.add_argument("--items", default=str(D / "v2/items/mcq_items.jsonl"))
    ap.add_argument("--gen-dir", default=str(G), help="generation root (default v2/generation; use a temp copy to try it)")
    a = ap.parse_args(); build(a.items, a.out_folder, Path(a.gen_dir))
