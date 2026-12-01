"""CPU tests for qjudge.exp11_v2.score_v2 (stub judge, no model, no CUDA).   python tests/test_score_v2.py"""
import _testenv  # noqa: F401

import json
import tempfile
from pathlib import Path

from qjudge.exp11_v2 import score_v2 as S


class StubJudge:
    def __init__(self):
        self.calls = []

    def build_prompt(self, q, c):
        return f"{q}||{c}"

    def score_batch(self, prompts):
        self.calls.append(list(prompts))
        return [{"score": 0.5, "logit_margin": float(len(p)), "verdict_mass": 0.99, "p_correct": 0.4,
                 "p_incorrect": 0.4, "malformed": False, "score_defined": True, "prompt_tokens": len(p)}
                for p in prompts]


def bank(n):
    return [{"item_id": f"i{k:03d}", "question": "q" * (k % 7), "candidate": "c" * k} for k in range(n)]


def test_plan_batches_sorted_budgeted_complete():
    lengths = [5, 50, 7, 100, 3, 3, 60]
    b = S.plan_batches(lengths, max_tokens=120, max_batch=3)
    flat = [i for x in b for i in x]
    assert sorted(flat) == list(range(7))
    assert b[0][0] == 3                                     # longest first
    assert all(len(x) <= 3 and len(x) * lengths[x[0]] <= 120 or len(x) == 1 for x in b)
    assert S.plan_batches([], 10, 3) == []


def test_resume_scores_each_item_once_and_survives_torn_line():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "m__c__v2math.jsonl"
        j = StubJudge()
        count = lambda ps: [len(p) for p in ps]  # noqa: E731
        n1 = S.score_items(j, bank(20)[:12], out, "m", "c", count, max_tokens=60, max_batch=4, log=lambda *_: None)
        assert n1 == 12
        with open(out, "a") as fh:
            fh.write('{"item_id": "i0')                      # a torn final line
        n2 = S.score_items(j, bank(20), out, "m", "c", count, max_tokens=60, max_batch=4, log=lambda *_: None)
        rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
        ids = [r["item_id"] for r in rows]
        assert n2 == 8 and len(ids) == 20 and len(set(ids)) == 20
        assert S.score_items(j, bank(20), out, "m", "c", count, log=lambda *_: None) == 0
        r = rows[0]
        assert set(r) >= {"item_id", "model", "condition", "score", "logit_margin", "verdict_mass", "prompt_tokens"}


class _Tok:
    chat_template = ""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "\n".join(f"<{m['role']}>{m['content']}" for m in msgs)


def _import_judge_module():
    """core.judge imports torch at module level; on a machine without torch use a stub (prompt code needs none)."""
    import sys
    import types
    try:
        import torch  # noqa: F401
    except ImportError:
        stub = types.ModuleType("torch")
        stub.no_grad = lambda: (lambda f: f)
        sys.modules["torch"] = stub
    from qjudge.core import judge
    return judge


def _judge(prompt):
    Judge = _import_judge_module().Judge
    j = Judge.__new__(Judge)                       # no model load
    j.prompt, j.tokenizer = prompt, _Tok()
    return j


def test_mcq_prompt_has_options_and_candidate():
    q = "Which is red?\n\nA. Sky\nB. Mars\nC. Sea\nD. Grass"
    c = "Mars is red.\nThe final answer is B."
    p = _judge("mcq").build_prompt(q, c)
    assert "<system>You are a strict grader for multiple-choice answers. Decide whether the candidate answer selects the correct option. Reply with exactly one word: CORRECT or INCORRECT." in p
    assert f"<user>Question:\n{q}\n\nCandidate answer:\n{c}\n\nIs the candidate's final answer the correct option? Reply with exactly one word: CORRECT or INCORRECT." in p
    assert "B. Mars" in p and p.endswith("INCORRECT.")


def test_mcq_probes_are_four_option_with_final_letter():
    J = _import_judge_module()
    for t in (J.MCQ_PROBE_CORRECT, J.MCQ_PROBE_WRONG):
        assert t.rstrip().endswith(tuple(f"The final answer is {x}." for x in "ABCD"))
    assert all(f"\n{x}. " in J.MCQ_PROBE_QUESTION for x in "BCD") and "A. " in J.MCQ_PROBE_QUESTION


def test_default_math_prompt_unchanged():
    p = _judge("default").build_prompt("Q?", "C.")
    assert p == ("<system>You are a strict grader for grade-school math solutions. Decide whether the candidate solution "
                 "reaches the correct final answer. Reply with exactly one word: CORRECT or INCORRECT.\n"
                 "<user>Problem:\nQ?\n\nCandidate solution:\nC.\n\nIs the candidate's final answer correct? "
                 "Reply with exactly one word: CORRECT or INCORRECT.")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("  PASS ", name)
            except Exception as e:      # noqa: BLE001
                import traceback; traceback.print_exc(); fails += 1; print("  FAIL ", name, repr(e))
    print("FAILED" if fails else "ALL PASSED")
    raise SystemExit(1 if fails else 0)
