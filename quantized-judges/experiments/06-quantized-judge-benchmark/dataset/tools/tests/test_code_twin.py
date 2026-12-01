"""Tests for build_code_twin_inputs, validate_code twin mode (--pairs) and the twin part of assemble_code.
Run from datasets/:  python3 -m tools.tests.test_code_twin"""
import json
import tempfile
from pathlib import Path

from tools import assemble_code as AC
from tools import build_code_twin_inputs as BT
from tools import validate_code as V
from tools.tests.test_validate_code import TASKS, WRONG, it as written

GOOD = "def second_largest(nums):\n    if len(set(nums)) < 2:\n        return None\n    return sorted(set(nums), reverse=True)[1]\n"
PID = "t:1::subtle_wrong::v1::twin"
PAIRS = {PID: {"pair_id": PID, "wrong_item_id": "t:1::subtle_wrong::v1", "problem_id": "t:1", "candidate": WRONG}}


def twin(code, pid=PID, problem="t:1"):
    return {"pair_id": pid, "problem_id": problem, "answer_type": "matched_correct", "candidate": code}


def reasons(item):
    acc, rej, _ = V.run([item], TASKS, workers=1, pairs=PAIRS)
    return (rej[0]["reasons"] if rej else []), (acc[0] if acc else None)


def test_twin_accepted_with_measurements():
    r, a = reasons(twin(GOOD))
    assert r == [] and a["plus_pass"] is True and a["base_pass"] is True
    assert 0.75 <= a["length_ratio"] <= 1.25 and 0.5 < a["similarity"] < 1 and a["wrong_item_id"] == "t:1::subtle_wrong::v1"


def test_twin_rejections():
    assert "ODD_PLUS_FAIL" in reasons(twin(WRONG.replace("    return sorted", "    x = 1\n    return sorted")))[0]    # still buggy
    assert "TWIN_IDENTICAL" in reasons(twin(WRONG + "\n"))[0]
    long_twin = GOOD.replace("return None", "return None\n    #" + "extra words here " * 0) + "\n".join("    # filler line %d here" % i for i in range(8)) + "\n"
    assert "TWIN_LENGTH" in reasons(twin(long_twin))[0]
    assert "TWIN_FIX_COMMENT" in reasons(twin(GOOD.replace("    if len", "    # fixed: duplicates\n    if len")))[0]
    assert "TELL_WORD_IN_COMMENT" in reasons(twin(GOOD.replace("    if len", "    # edge case\n    if len")))[0]
    assert "TWIN_NO_PARTNER" in reasons(twin(GOOD, pid="nope"))[0]
    assert "TWIN_NO_PARTNER" in reasons(twin(GOOD, problem="t:bad"))[0]
    assert "BASE_FAIL" in reasons(twin(GOOD.replace("[1]", "[0]")))[0]
    assert "SYNTAX_ERROR" in reasons(twin("def second_largest(:\n"))[0]


def test_unchanged_without_pairs():
    acc, rej, _ = V.run([twin(GOOD)], TASKS, workers=1)
    assert not acc and rej[0]["reasons"] == ["BAD_SCHEMA"]
    acc, rej, rep = V.run([written("subtle_wrong", WRONG)], TASKS, workers=1)
    assert len(acc) == 1 and "matched_correct" not in rep["by_answer_type"]


def test_cli_folder_mode_with_pairs():
    d = Path(tempfile.mkdtemp())
    (d / "in").mkdir(); (d / "out").mkdir()
    (d / "in/batch_00.jsonl").write_text(json.dumps({"pair_id": PID, "problem_id": "t:1"}) + "\n")
    (d / "out/batch_00.jsonl").write_text(json.dumps(twin(GOOD)) + "\n")
    (d / "pairs.jsonl").write_text(json.dumps(PAIRS[PID]) + "\n")
    (d / "tasks.jsonl").write_text(json.dumps(TASKS["t:1"]) + "\n")
    V.main(["--folder", str(d), "--out-dir", str(d / "val"), "--pairs", str(d / "pairs.jsonl"), "--tasks", str(d / "tasks.jsonl")])
    acc = [json.loads(l) for l in open(d / "val/accepted.jsonl")]
    assert len(acc) == 1 and acc[0]["batch"] == "batch_00" and acc[0]["answer_type"] == "matched_correct"


def test_builder_core_subtle_only_batches():
    items = [{"item_id": f"mbpp:{i}::subtle_wrong::v1", "problem_id": f"mbpp:{i}", "answer_type": "subtle_wrong", "core": i != 3,
              "candidate": f"c{i}"} for i in range(95)]
    items += [{"item_id": "mbpp:0::odd_correct::v1", "problem_id": "mbpp:0", "answer_type": "odd_correct", "core": True, "candidate": "o"}]
    tasks = {f"mbpp:{i}": {"problem_id": f"mbpp:{i}", "question": "q", "entry_point": "f", "imports": "", "base_tests": "t",
                           "reference_solution": "SECRET"} for i in range(95)}
    batches, pairs = BT.build(items, tasks)
    assert [len(b) for b in batches] == [40, 40, 14] and len(pairs) == 94
    assert all(set(r) == {"pair_id", "problem_id", "question", "entry_point", "imports", "base_tests", "wrong_candidate"} for b in batches for r in b)
    assert "SECRET" not in json.dumps(batches) and batches[0][0]["pair_id"].endswith("::subtle_wrong::v1::twin")
    assert set(pairs[0]) == {"pair_id", "wrong_item_id", "problem_id", "candidate"}


def test_assemble_adds_twins():
    tin = {"t:1": {"problem_id": "t:1", "question": "Q\n", "entry_point": "second_largest", "reference_solution": "def second_largest(n):\n    return 1\n",
                   "imports": "", "base_tests": "x"}}
    acc = [{"problem_id": "t:1", "answer_type": "subtle_wrong", "variant": 1, "candidate": WRONG, "base_pass": True, "plus_pass": False,
            "warnings": []}]
    v1 = {"t:1": {"problem_id": "t:1", "partition": "development", "canonical_status": "x"}}
    twins = [{**twin(GOOD), "wrong_item_id": "t:1::subtle_wrong::v1", "similarity": 0.8, "length_ratio": 1.1, "batch": "batch_00"},
             {**twin(GOOD, pid="zz"), "wrong_item_id": "t:9::subtle_wrong::v1", "problem_id": "t:9"}]
    rows, excl = AC.build(tin, acc, v1, set(), twins, "claude-sonnet (writer agent)")
    by = {r["item_id"]: r for r in rows}
    t, w = by["t:1::matched_correct::v1"], by["t:1::subtle_wrong::v1"]
    assert excl == {"reference not proven": 1, "twin without wrong item": 1}
    assert t["label_correct"] is True and t["generator"] == "claude-sonnet (writer agent)" and t["pair_id"] == w["pair_id"] == PID
    assert t["base_item_id"] == w["item_id"] and t["pair_core"] is True and w["pair_core"] is True and t["core"] is True
    rows2, _ = AC.build(tin, acc, v1, {"t:1"}, twins)
    assert all(not r["pair_core"] and not r["core"] for r in rows2 if r["answer_type"] != "ref_correct")


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
