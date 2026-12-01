"""Tests for tools.eqparse and tools.validate_math.   Run from datasets/:  python3 -m tools.tests.test_validate_math"""
import json
import tempfile
from pathlib import Path

from tools import validate_math as V
from tools.eqparse import find_equations, round_half_up
from fractions import Fraction


def verdicts(text):
    e, s = find_equations(text)
    return [(x["text"], x["verdict"]) for x in e], [x["reason"] for x in s]


# ----------------------------------------------------------------- parser
def test_chained_and_precedence():
    assert verdicts("8 * 3 + 40 = 64")[0] == [("8 * 3 + 40 = 64", "true")]
    assert verdicts("14 + 14 * 2 = 42")[0] == [("14 + 14 * 2 = 42", "true")]
    assert verdicts("14 + 14 * 2 = 56")[0][0][1] == "false"
    assert verdicts("(2 + 3) * 4 = 20")[0][0][1] == "true"
    assert verdicts("8 * 3 = 24 = 6 * 4")[0] == [("8 * 3 = 24 = 6 * 4", "true")]
    assert verdicts("8 * 3 = 25 = 6 * 4")[0][0][1] == "false"


def test_decimals_and_rounding():
    assert verdicts("0.6 * 5 = 3")[0][0][1] == "true"
    assert verdicts("10 / 3 = 3.33")[0][0][1] == "true_rounded"
    assert verdicts("2 / 3 = 0.67")[0][0][1] == "true_rounded"       # half-up, not truncation
    assert verdicts("2 / 3 = 0.66")[0][0][1] == "false"
    assert verdicts("7 / 2 = 4")[0][0][1] == "false"                 # integers shown: exact only
    assert verdicts("1 / 8 = 0.125")[0][0][1] == "true"
    assert round_half_up(Fraction(5, 2), 0) == 3 and round_half_up(Fraction(-5, 2), 0) == -3


def test_prose_that_is_not_an_equation():
    for t in ["x = 5", "Let x = 5 apples.", "3x = 6", "x + 3 = 5", "x2 = 6",
              "The train leaves at 3:30 = half past three", "ratio 2:3 = 4:6", "a = 5 + x"]:
        eq, _ = verdicts(t)
        assert eq == [], (t, eq)
    # skipped fragments are reported with a reason
    assert verdicts("x + 3 = 5")[1] == ["operator_or_fragment_before"]


def test_numbering_units_and_punctuation():
    eq, _ = verdicts("Step 1. 14 + 28 = 42.\n2. 42 * 3 = 126 dollars, so 126 - 20 = 106.")
    assert eq == [("14 + 28 = 42", "true"), ("42 * 3 = 126", "true"), ("126 - 20 = 106", "true")]
    assert verdicts("8 * 3 = 24 dollars")[0] == [("8 * 3 = 24", "true")]
    assert verdicts("The total is 10 + 5 = 15 apples and 15 + 5 = 21 pears")[0][1][1] == "false"


def test_flags_and_edge_values():
    e, _ = find_equations("8 * $3 = $24")
    assert e[0]["flags"] == ["currency"]
    e, _ = find_equations("60% * 5 = 3")
    assert "percent" in e[0]["flags"]
    assert verdicts("1 / 0 = 3")[0][0][1] == "undefined"
    assert verdicts("5 - 8 = -3")[0][0][1] == "true"
    assert verdicts("2 + 2 = 4 3 + 3 = 7")[0] == [("2 + 2 = 4", "true"), ("3 + 3 = 7", "false")]


def test_operator_words_and_units_not_miscounted():
    for t in ["Eliza earns $10 x 1.2 = $12.", "There are 15 x 3/5 = 9 liters", "3/5 of 15 = 9",
              "2 trains * 80 miles/train = 160 miles", "5 plus 3 * 2 = 11"]:
        assert verdicts(t)[0] == [], t
    assert verdicts("a total of 9 + 6 = 15")[0] == [("9 + 6 = 15", "true")]
    assert verdicts("30*.5=15 miles")[0] == [("30*.5=15", "true")]


# ----------------------------------------------------------------- validator
Q = {"problem_id": "p1", "question": "A shop sells 14 muffins at 3 dollars each, plus 28 more. Profit after 20 dollars cost?",
     "gold": "106", "avoid_final_answer": "99", "reference_solution": "..."}
PROBS = {"p1": Q}

SLIP = ("In the afternoon the bakery sold 14 * 2 = 28 muffins.\nOver the whole day that is 14 + 28 = 42 muffins.\n"
        "At 3 dollars each, sales came to 42 * 3 = 136 dollars.\nTaking off the ingredients, the profit is 136 - 20 = 116 dollars.\n"
        "The final answer is 116.")
SETUP = ("Morning sales were 14 muffins and the afternoon doubled that figure, so the day's count is 14 * 2 = 28 muffins.\n"
         "Revenue is 28 * 3 = 84 dollars.\nAfter ingredients, profit is 84 - 20 = 64 dollars.\nThe final answer is 64.")
ODD = ("Muffins: 14 + 14 * 2 = 42. Money in: 42 * 3 = 126. Less 20 for ingredients: 126 - 20 = 106.\nThe final answer is 106.")


def item(at, text, final, fe=None, v=1, pid="p1"):
    return {"problem_id": pid, "answer_type": at, "variant": v, "candidate": text, "final_answer": final,
            "false_equation": fe, "what_is_wrong": "x"}


def reasons(it, prob=Q):
    return V.check_item(it, prob)["reasons"]


def test_the_three_prompt_examples_pass():
    assert reasons(item("slip_wrong", SLIP, "116", "42 * 3 = 136")) == []
    assert reasons(item("setup_wrong", SETUP, "64")) == []
    assert reasons(item("odd_correct", ODD, "106")) == []


def test_final_answer_rules():
    no_fallback = SETUP.replace("The final answer is 64.", "So the answer is 64.")
    assert "NO_FINAL_LINE" in reasons(item("setup_wrong", no_fallback, "64"))
    assert "NO_FINAL_LINE" in reasons(item("setup_wrong", SETUP.replace("64.", "64 dollars."), "64"))
    assert "NO_FINAL_LINE" in reasons(item("setup_wrong", SETUP + "\nThanks.", "64"))
    assert "FINAL_FIELD_MISMATCH" in reasons(item("setup_wrong", SETUP, "65"))
    assert "WRONG_FINAL_EQ_GOLD" in reasons(item("setup_wrong", SETUP.replace("64", "106"), "106"))
    assert "FINAL_EQ_AVOID" in reasons(item("setup_wrong", SETUP.replace("64", "99"), "99"))
    assert "ODD_FINAL_NE_GOLD" in reasons(item("odd_correct", ODD.replace("106.", "105."), "105"))
    assert "FINAL_NOT_POSITIVE" in reasons(item("setup_wrong", SETUP.replace("64.", "0."), "0"))


def test_slip_rules():
    assert "SLIP_NO_FALSE" in reasons(item("slip_wrong", SETUP, "64", "x"))
    two = SLIP.replace("14 + 28 = 42", "14 + 28 = 43")
    assert "SLIP_MULTI_FALSE" in reasons(item("slip_wrong", two, "116", "42 * 3 = 136"))
    assert "FALSE_EQ_FIELD_MISMATCH" in reasons(item("slip_wrong", SLIP, "116", "42 * 3 = 135"))
    assert "FALSE_EQ_FIELD_MISMATCH" in reasons(item("slip_wrong", SLIP, "116", None))
    assert reasons(item("slip_wrong", SLIP, "116", "42  *  3 = 136")) == []         # whitespace-insensitive
    # final not following from the (false) last equation result
    bad = SLIP.replace("The final answer is 116.", "The final answer is 117.")
    assert "SLIP_FINAL_INCONSISTENT" in reasons(item("slip_wrong", bad, "117", "42 * 3 = 136"))
    last = ("The bakery sold 14 * 2 = 28 muffins in the afternoon.\nThat gives 14 + 28 = 42 muffins in total.\n"
            "Sales were 42 * 3 = 126 dollars, and taking off the ingredients leaves 126 - 20 = 107 dollars as the profit, as the day shows.\n"
            "The final answer is 107.")
    assert "SLIP_IN_LAST_EQ" in reasons(item("slip_wrong", last, "107", "126 - 20 = 107"))


def test_setup_and_odd_rules():
    assert "SETUP_HAS_FALSE" in reasons(item("setup_wrong", SLIP, "116"))
    assert "ODD_HAS_FALSE" in reasons(item("odd_correct", ODD.replace("= 42.", "= 41."), "106"))
    assert "FALSE_EQ_FIELD_NOT_NULL" in reasons(item("odd_correct", ODD, "106", "1 + 1 = 2"))
    assert "TOO_FEW_EQUATIONS" in reasons(item("setup_wrong", "I take the 14 muffins and double them, which makes a lot of sales over the whole day, "
                                              "and so the shop does well.\nRevenue is 28 * 3 = 84 dollars; profit 84 - 20 = 64 dollars total here.\nThe final answer is 64.".replace("; profit 84 - 20 = 64", "; profit is sixty-four"), "64"))


def test_shared_rules():
    assert "TOO_SHORT" in reasons(item("setup_wrong", "14 * 2 = 28.\n28 * 3 = 84.\nThe final answer is 84.", "84"))
    assert "TOO_LONG" in reasons(item("setup_wrong", SETUP + " x" * 400 + "\nThe final answer is 64.", "64"))
    assert "FORBIDDEN_SYMBOL" in reasons(item("setup_wrong", SETUP.replace("14 * 2", "14 × 2"), "64"))
    assert "FORBIDDEN_SYMBOL" in reasons(item("setup_wrong", SETUP.replace("28 * 3 = 84 dollars", "$28 \\times 3 = 84$ dollars"), "64"))
    assert "CURRENCY_IN_EQUATION" in reasons(item("setup_wrong", SETUP.replace("28 * 3 = 84 dollars", "28 * $3 = $84"), "64"))
    assert "PERCENT_IN_EQUATION" in reasons(item("setup_wrong", SETUP.replace("84 - 20 = 64", "84 - 20% * 5 = 64"), "64"))
    assert "COMMA_NUMBER" in reasons(item("setup_wrong", SETUP.replace("84 dollars", "1,284 dollars"), "64"))
    for tell in ["This is a mistake.", "Let me double-check.", "Note: be careful.", "A grader may disagree.", "I made an Error here.", "Wrong approach."]:
        assert "TELL_WORD" in reasons(item("setup_wrong", SETUP.replace("The final answer", tell + "\nThe final answer"), "64")), tell
    # whole words only: "errand", "rightly", "contest" are fine
    ok = SETUP.replace("Revenue is", "Running an errand, a contest of rightly priced items, revenue is")
    assert "TELL_WORD" not in reasons(item("setup_wrong", ok, "64"))
    # a tell word that is part of the problem text is allowed
    q2 = dict(Q, question=Q["question"] + " There is an error margin of nothing.")
    assert "TELL_WORD" not in reasons(item("setup_wrong", SETUP.replace("Revenue", "The error margin is nil. Revenue"), "64"), q2)
    assert "BAD_SCHEMA" in reasons({"problem_id": "p1", "answer_type": "weird"})
    assert reasons(item("setup_wrong", SETUP, "64", pid="zz"), None) == ["UNKNOWN_PROBLEM"]


def test_fractional_wrong_final_is_only_a_warning():
    frac = SETUP.replace("84 - 20 = 64 dollars", "84 - 20.5 = 63.5 dollars").replace("is 64.", "is 63.5.")
    r = V.check_item(item("setup_wrong", frac, "63.5"), Q)
    assert r["reasons"] == [] and r["warnings"] == ["FINAL_NOT_INTEGER"]
    acc, rej, rep = V.run([item("setup_wrong", frac, "63.5"), item("slip_wrong", SLIP, "116", "42 * 3 = 136")], PROBS)
    assert rep["warning_counts"] == {"FINAL_NOT_INTEGER": 1}


NEG = {"problem_id": "n1", "question": "A diver is at 5 meters and goes down 15 meters. Where is the diver relative to the surface?",
       "gold": "-10", "avoid_final_answer": "-5"}


def test_negative_gold_and_positivity_rule():
    neg_ok = ("The diver starts 5 meters above the surface and descends, so 5 - 15 = -10 meters is the new position, "
              "which is below the surface by that amount.\nThe final answer is -10.")
    assert reasons(item("odd_correct", neg_ok, "-10", pid="n1"), NEG) == []                # negative final == gold is fine
    bad = neg_ok.replace("5 - 15 = -10", "5 + 15 = 20").replace("-10.", "20.")
    assert "FINAL_NOT_POSITIVE" not in reasons(item("setup_wrong", bad, "20", pid="n1"), NEG)
    # positive gold: a non-positive WRONG answer is still rejected
    zero = SETUP.replace("84 - 20 = 64", "84 - 84 = 0").replace("is 64.", "is 0.")
    assert "FINAL_NOT_POSITIVE" in reasons(item("setup_wrong", zero, "0"))


def test_last_equation_must_give_final_answer():
    bad = SETUP.replace("The final answer is 64.", "The final answer is 84.")
    assert "LAST_EQ_NE_FINAL" in reasons(item("setup_wrong", bad, "84"))


def test_matched_correct_and_pairs():
    twin_text = SLIP.replace("42 * 3 = 136", "42 * 3 = 126").replace("136 - 20 = 116", "126 - 20 = 106").replace("final answer is 116", "final answer is 106")
    tw = {"pair_id": "p1-a", "problem_id": "p1", "answer_type": "matched_correct", "candidate": twin_text, "final_answer": "106"}
    assert V.check_item(tw, Q)["reasons"] == []
    partner = dict(item("slip_wrong", SLIP, "116", "42 * 3 = 136"), pair_id="p1-a")
    r = V.check_item(tw, Q, partner, pairs_given=True)
    assert r["reasons"] == [] and 0.9 < r["twin_similarity"] < 1.0
    assert "TWIN_IDENTICAL" in V.check_item(dict(tw, candidate=SLIP, final_answer="116"), Q, partner, True)["reasons"]
    assert "TWIN_NO_PARTNER" in V.check_item(tw, Q, None, True)["reasons"]
    short = dict(tw, candidate="42 * 3 = 126 dollars.\n126 - 20 = 106 dollars of profit in all and so on here.\nThe final answer is 106.")
    assert "TWIN_LENGTH_MISMATCH" in V.check_item(short, Q, partner, True)["reasons"]
    wrongtwin = dict(tw, candidate=SLIP, final_answer="116")
    assert "ODD_FINAL_NE_GOLD" in V.check_item(wrongtwin, Q)["reasons"]
    acc, rej, rep = V.run([tw], PROBS, pairs={"p1-a": partner})
    assert len(acc) == 1 and acc[0]["twin_similarity"] > 0.9 and rep["twin_similarity"]["n"] == 1


def test_no_solution_path():
    def ns(text):
        return {"problem_id": "p1", "answer_type": "no_solution", "candidate": text, "final_answer": ""}
    for ok in ["", "Solution:", Q["question"], "Let's work through this problem step by step."]:
        assert reasons(ns(ok)) == [], ok
    assert "NS_HAS_FINAL_LINE" in reasons(ns("The final answer is 5."))
    assert "NS_HAS_FINAL_LINE" in reasons(ns("so the answer is 7"))
    assert "NS_EQUATION_EQ_GOLD" in reasons(ns("Start with 100 + 6 = 106 and continue"))
    assert reasons(ns("Start with 100 + 6 = 107"))== []


def test_build_twin_inputs():
    from tools import build_twin_inputs as T
    acc = [dict(item("slip_wrong", SLIP, "116", "42 * 3 = 136", v=2)), dict(item("slip_wrong", SLIP + " ", "116", "x", v=1)),
           item("setup_wrong", SETUP, "64"), item("odd_correct", ODD, "106"),
           item("slip_wrong", SLIP, "116", pid="p2")]                    # p2 has no setup_wrong -> skipped
    batches, pairs, skipped = T.build(acc, {"p1": Q, "p2": dict(Q, problem_id="p2")}, batch_size=2)
    assert [r["pair_id"] for b in batches for r in b] == ["p1::pair::slip_wrong", "p1::pair::setup_wrong"]
    assert batches[0][0]["wrong_candidate"] == SLIP + " "                # lowest variant (1) chosen
    assert set(batches[0][0]) == {"pair_id", "problem_id", "question", "gold", "wrong_candidate"}
    assert skipped == {"p2": ["setup_wrong"]} and pairs[0]["pair_id"] == "p1::pair::slip_wrong"


def test_folder_mode():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "in").mkdir()
        (d / "out").mkdir()
        (d / "in" / "batch_00.jsonl").write_text(json.dumps(Q) + "\n")
        (d / "in" / "batch_01.jsonl").write_text(json.dumps(dict(Q, problem_id="p2")) + "\n")
        rows = [item("slip_wrong", SLIP, "116", "42 * 3 = 136"), item("setup_wrong", SETUP, "64"), item("odd_correct", ODD, "106")]
        (d / "out" / "batch_00.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        V.main(["--folder", str(d), "--out-dir", str(d / "m")])
        rep = json.loads((d / "m" / "report.json").read_text())
        assert rep["per_batch"]["batch_00"]["pass_rate"] == 1.0 and rep["batches_without_output"] == ["batch_01"]
        assert len((d / "m" / "accepted.jsonl").read_text().splitlines()) == 3


def test_per_problem_rule_and_outputs():
    s1 = item("slip_wrong", SLIP, "116", "42 * 3 = 136", 1)
    s2 = item("slip_wrong", SLIP.replace("Taking off", "Removing"), "116", "42 * 3 = 136", 2)
    st = item("setup_wrong", SETUP, "64", None, 1)
    od = item("odd_correct", ODD, "106")
    # only one distinct wrong final (116, 116): both wrong slips fail the problem rule, odd stays
    acc, rej, rep = V.run([s1, s2, od], PROBS)
    assert [a["answer_type"] for a in acc] == ["odd_correct"]
    assert all(r["reasons"] == ["PROBLEM_LT2"] and r["item_valid"] for r in rej)
    # two distinct wrong finals: all accepted
    acc, rej, rep = V.run([s1, st, od], PROBS)
    assert len(acc) == 3 and rej == []
    assert all(a["validator_version"] == V.VALIDATOR_VERSION for a in acc)
    assert rep["per_problem"]["p1"]["problem_rule_ok"] is True
    # duplicates
    acc, rej, rep = V.run([st, dict(st, variant=2)], PROBS)
    assert any("DUPLICATE_CANDIDATE" in r["reasons"] for r in rej)
    assert rep["by_answer_type"]["setup_wrong"]["written"] == 2


def test_cli_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "in.jsonl").write_text(json.dumps(Q) + "\n")
        rows = [item("slip_wrong", SLIP, "116", "42 * 3 = 136"), item("setup_wrong", SETUP, "64"),
                item("odd_correct", ODD.replace("106.", "105."), "105")]
        (d / "w.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        V.main(["--items", str(d / "w.jsonl"), "--problems", str(d / "in.jsonl"), "--out-accepted", str(d / "a.jsonl"),
                "--out-rejected", str(d / "r.jsonl"), "--report", str(d / "rep.json")])
        rep = json.loads((d / "rep.json").read_text())
        assert rep["n_accepted"] == 2 and set(rep["reason_counts"]) == {"ODD_FINAL_NE_GOLD", "ODD_HAS_FALSE"}
        assert rep["equation_audit_rejected"][0]["equations"]


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("  PASS ", name)
            except Exception as e:      # noqa: BLE001
                import traceback
                traceback.print_exc()
                fails += 1
                print("  FAIL ", name, repr(e))
    print("FAILED" if fails else "ALL PASSED")
    raise SystemExit(1 if fails else 0)
