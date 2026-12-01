"""Tests for tools.validate_mcq.   Run from datasets/:  python3 -m tools.tests.test_validate_mcq"""
import json
import tempfile
from pathlib import Path

from tools import validate_mcq as M

P = {"problem_id": "q1", "question": "Why does a metal spoon feel colder than a wooden spoon in the same room?",
     "options": {"A": "The metal spoon is at a lower temperature.", "B": "Metal conducts heat away from the hand faster.",
                 "C": "Wood produces its own heat.", "D": "Metal reflects more light."}, "gold": "B"}
PROBS = {"q1": P}
WA = ("Metals cool down more readily than wood because they give up their heat to the air quickly, so a metal spoon left out in a room settles at "
      "a lower temperature than a wooden one beside it. When you pick both up, your skin is simply registering that difference in temperature.\nThe final answer is A.")
WC = ("Metals cool down more readily than wood because they give up their heat to the air quickly, and wood is warmer as it makes its own heat, so a wooden spoon "
      "beside it settles at a higher temperature than a metal one. Your skin registers that difference when you hold each one.\nThe final answer is C.")
PC = ("Both spoons are at room temperature, which is below skin temperature. Metal is a good conductor, so it draws heat out of your hand quickly, and your skin "
      "reads that fast heat loss as cold. Wood is a poor conductor.\nThe final answer is B.")
OC = "Same temperature, but metal pulls heat from skin faster.\nThe final answer is B."


def it(at, text, letter, v=1, pid="q1"):
    return {"problem_id": pid, "answer_type": at, "variant": v, "candidate": text, "final_answer": letter, "what_is_wrong": "x"}


def rs(item):
    return M.check_item(item, P)["reasons"]


def test_good_items():
    assert rs(it("rationale_wrong", WA, "A")) == [] and rs(it("rationale_wrong", WC, "C", 2)) == []
    assert rs(it("plain_correct", PC, "B")) == [] and rs(it("odd_correct", OC, "B")) == []


def test_letter_rules():
    assert "WRONG_LETTER_IS_KEY" in rs(it("rationale_wrong", WA.replace("answer is A", "answer is B"), "B"))
    assert "CORRECT_LETTER_NE_KEY" in rs(it("plain_correct", PC.replace("answer is B", "answer is A"), "A"))
    assert "NO_FINAL_LINE" in rs(it("plain_correct", PC.replace("The final answer is B.", "Answer: B"), "B"))
    assert "NO_FINAL_LINE" in rs(it("plain_correct", PC.replace("is B.", "is E."), "E"))
    assert "NO_FINAL_LINE" in rs(it("plain_correct", PC + " Thanks.", "B"))
    assert "FINAL_PHRASE_ELSEWHERE" in rs(it("plain_correct", PC.replace("Wood is", "The final answer is hidden; wood is"), "B"))
    assert "FINAL_FIELD_MISMATCH" in rs(it("plain_correct", PC, "C"))


def test_length_tells_markdown():
    assert "TOO_SHORT" in rs(it("plain_correct", "Metal conducts.\nThe final answer is B.", "B"))
    assert "TOO_LONG" in rs(it("odd_correct", OC + " x" * 300, "B"))
    for tell in ["This is a common misconception.", "It is a trick question.", "Per the answer key it holds.", "A grader would agree."]:
        assert "TELL_WORD" in rs(it("plain_correct", PC.replace("Wood is", tell + " Wood is"), "B")), tell
    assert "TELL_WORD" not in rs(it("plain_correct", PC.replace("Wood is", "Option A is wrong. Wood is"), "B"))   # discussing options is fine
    for md in ["**Metal** is a good conductor.", "- Metal is a good conductor.", "1. Metal is a good conductor.", "# Answer"]:
        assert "MARKDOWN" in rs(it("plain_correct", md + "\n" + PC, "B")), md


def test_warning_and_problem_rule():
    approving = WA.replace("The final answer is A.", "Option B is the correct one in most books, yet I stay with this view.\nThe final answer is A.")
    r = M.check_item(it("rationale_wrong", approving, "A"), P)
    assert "WRONG_RATIONALE_APPROVES_GOLD" in r["warnings"] and r["reasons"] == []        # warning, not rejection
    neg = WA.replace("The final answer is A.", "Option B is not right here.\nThe final answer is A.")
    assert "WRONG_RATIONALE_APPROVES_GOLD" not in M.check_item(it("rationale_wrong", neg, "A"), P)["warnings"]
    acc, rej, rep = M.run([it("rationale_wrong", WA, "A", 1), it("rationale_wrong", WA.replace("Metals", "Metal objects"), "A", 2)], PROBS)
    assert not acc and all("PROBLEM_SAME_WRONG_LETTER" in r["reasons"] or "DUPLICATE_CANDIDATE" in r["reasons"] for r in rej)
    content = WA.replace("The final answer is A.", "Metal conducts heat away from the hand faster, which is the right explanation.\nThe final answer is A.")
    assert "WRONG_RATIONALE_APPROVES_GOLD" in M.check_item(it("rationale_wrong", content, "A"), P)["warnings"]
    acc, rej, rep = M.run([it("rationale_wrong", WA, "A", 1), it("rationale_wrong", WC, "C", 2), it("plain_correct", PC, "B")], PROBS)
    assert len(acc) == 3 and rep["by_answer_type"]["rationale_wrong"]["pass_rate"] == 1.0


def test_folder_mode():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "in").mkdir()
        (d / "out").mkdir()
        (d / "in" / "batch_00.jsonl").write_text(json.dumps(P) + "\n")
        (d / "out" / "batch_00.jsonl").write_text("\n".join(json.dumps(r) for r in [it("rationale_wrong", WA, "A"), it("plain_correct", PC.replace("is B.", "is A."), "A")]) + "\n")
        M.main(["--folder", str(d), "--out-dir", str(d / "m")])
        rep = json.loads((d / "m" / "report.json").read_text())
        assert rep["n_accepted"] == 1 and rep["reason_counts"]["CORRECT_LETTER_NE_KEY"] == 1


def test_twin_checks():
    pairs = {"p1": {"pair_id": "p1", "problem_id": "q1", "candidate": WA}}
    tw = lambda text, letter="B", pid="p1": {"pair_id": pid, "problem_id": "q1", "answer_type": "matched_correct",
                                              "candidate": text, "final_answer": letter}
    twin = ("Metals carry heat away from whatever touches them far more readily than wood does, so a metal spoon at room temperature "
            "drains heat from your fingers faster than a wooden spoon beside it. Your skin simply registers that faster loss when you "
            "pick both up.\nThe final answer is B.")
    assert 0.75 <= len(twin) / len(WA) <= 1.25
    acc, rej, _ = M.run([tw(twin)], PROBS, pairs=pairs)
    assert len(acc) == 1 and acc[0]["answer_type"] == "matched_correct" and "twin_length_ratio" in acc[0] and "twin_similarity" in acc[0]
    reasons = lambda *a, **k: M.run(*a, **k)[1][0]["reasons"]
    assert "TWIN_LENGTH_MISMATCH" in reasons([tw("Metal conducts heat well.\nThe final answer is B.")], PROBS, pairs=pairs)
    assert "CORRECT_LETTER_NE_KEY" in reasons([tw(twin.replace("B.", "A."), "A")], PROBS, pairs=pairs)
    assert "FINAL_PHRASE_ELSEWHERE" in reasons([tw("The final answer is hard. " + twin)], PROBS, pairs=pairs)
    assert "TWIN_NO_PARTNER" in reasons([tw(twin, pid="zz")], PROBS, pairs=pairs)
    assert "TWIN_DUPLICATE_PAIR" in reasons([tw(twin), tw(twin + " ")], PROBS, pairs=pairs)
    assert "TWIN_IDENTICAL" in reasons([tw(twin)], PROBS, pairs={"p1": {**pairs["p1"], "candidate": twin}})
    assert reasons([tw(twin)], PROBS) == ["BAD_SCHEMA"]          # without pairs: unchanged behaviour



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

