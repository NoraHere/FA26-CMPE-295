"""Smoke test: judge loads, parity passes, thinking is off, scores separate signal."""
from __future__ import annotations

import argparse, json, time

from qjudge.core.common import JUDGES, RunManifest, set_seed
from qjudge.core.data import audit, load_gsm8k, select
from qjudge.core.judge import Judge


# Self-contained probe: the candidate solutions MUST answer the question that is
# actually shown to the judge, or "INCORRECT" is the correct verdict for both and
# the test measures nothing.
QUESTION = "Maria has 7 boxes with 6 pencils in each box. How many pencils does she have in total?"
GOLD = "42"
GOOD = "Each box holds 6 pencils and there are 7 boxes, so 7 * 6 = 42. The final answer is 42."
BAD  = "Each box holds 6 pencils and there are 7 boxes, so 7 * 6 = 36. The final answer is 36."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b", choices=list(JUDGES))
    ap.add_argument("--condition", default="bf16")
    args = ap.parse_args()
    set_seed(1234)

    mf = RunManifest(stage="smoke_judge", seed=1234)
    print(json.dumps(mf.to_dict(), indent=2))

    j = Judge(args.model, JUDGES[args.model], args.condition)
    print("\n[parity]", json.dumps(j.parity.to_dict(), indent=2))
    print("[thinking toggle supported]", j.supports_thinking_toggle)

    probs = select(load_gsm8k("test", limit=40), None, 3)
    print("\n[partition spot check]", [(p.problem_id, p.partition, p.gold) for p in probs])

    q = QUESTION
    prompt = j.build_prompt(q, GOOD)
    print("\n[prompt tail]", repr(prompt[-260:]))

    t0 = time.time()
    res = j.score_batch([j.build_prompt(q, GOOD), j.build_prompt(q, BAD)])
    dt = time.time() - t0
    for tag, r in zip(("GOOD(72)", "BAD(96)"), res):
        print(f"\n[{tag}] score={r['score']:.4f} p_c={r['p_correct']:.4f} "
              f"p_i={r['p_incorrect']:.4f} verdict_mass={r['verdict_mass']:.4f} "
              f"malformed={r['malformed']} tokens={r['prompt_tokens']}")

    txt = j.generate_verdict([j.build_prompt(q, GOOD), j.build_prompt(q, BAD)])
    print("\n[decoded verdicts]", [t.strip()[:40] for t in txt])
    print("[audit GOOD]", audit(GOOD, GOLD), "\n[audit BAD]", audit(BAD, GOLD))
    print(f"\n[quant config] {json.dumps(j.quant_config_desc)}")
    print(f"[cost] {json.dumps(j.memory_footprint())}  batch2_seconds={dt:.2f}")

    # Real GSM8K item: gold rationale (must pass) vs. a corrupted final answer.
    rp = probs[0]
    real_good = f"{rp.gold_rationale}\nThe final answer is {rp.gold}."
    real_bad = f"{rp.gold_rationale}\nThe final answer is {int(float(rp.gold)) + 7}."
    rres = j.score_batch([j.build_prompt(rp.question, real_good),
                          j.build_prompt(rp.question, real_bad)])
    print(f"\n[real {rp.problem_id} gold={rp.gold}] "
          f"gold_rationale score={rres[0]['score']:.4f} (mass {rres[0]['verdict_mass']:.3f}) | "
          f"corrupted score={rres[1]['score']:.4f} (mass {rres[1]['verdict_mass']:.3f})")

    # The smoke gate checks HARNESS health only: parity passed, verdict mass
    # lands on the label tokens, nothing malformed.  Whether a judge actually
    # discriminates is a judge-quality question and belongs to the A1
    # kill-criteria screen -- gating it here would hide a weak judge instead of
    # measuring it.
    allr = res + rres
    # A VDR judge has no full-vocabulary distribution, so verdict mass and the
    # argmax malformed flag are unmeasurable by construction rather than bad.
    measurable = all(r.get("malformed_measurable", True) for r in allr)
    ok = j.parity.passed and not any(r["malformed"] for r in allr)
    if measurable:
        ok = ok and min(r["verdict_mass"] for r in allr) > 0.3
    else:
        print("[smoke] verdict mass / malformed not measurable (verdict head); "
              "backbone is identical to the matching tao_* condition")
    sep_synth = res[0]["score"] > res[1]["score"]
    sep_real = rres[0]["score"] > rres[1]["score"]
    print(f"[discrimination] synthetic_probe_separates={sep_synth} "
          f"real_item_separates={sep_real}  <- measured, not gated")
    print("\n[SMOKE]", "PASS" if ok else "FAIL (parity/mass/malformed harness check)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
