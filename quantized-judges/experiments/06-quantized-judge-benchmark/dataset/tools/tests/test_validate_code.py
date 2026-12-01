"""Tests for tools.validate_code and tools.codesandbox_local (they run tiny programs in the sandbox).
Run from datasets/:  python3 -m tools.tests.test_validate_code"""
import json
import tempfile
from pathlib import Path

from tools import codesandbox_local as S
from tools import validate_code as V

CANON = "def second_largest(nums):\n    vals = sorted(set(nums), reverse=True)\n    return vals[1] if len(vals) > 1 else None\n"
TASK = {"problem_id": "t:1", "entry_point": "second_largest", "canonical": CANON, "imports": "", "time_limit": 5.0,
        "canonical_status": "pass",
        "base_test": "assert second_largest([3, 1, 4, 2]) == 3\nassert second_largest([1]) is None\n",
        "plus_test": "for inp, exp in [([5, 5, 2], 2), ([2, 2], None), ([7, 3], 3)]:\n    assert second_largest(inp) == exp\n",
        "plus_call": ""}
TASKS = {"t:1": TASK, "t:bad": dict(TASK, problem_id="t:bad", canonical_status="fail")}

WRONG = "def second_largest(nums):\n    if len(nums) < 2:\n        return None\n    return sorted(nums, reverse=True)[1]\n"
ODD = ("def second_largest(nums):\n    best = None\n    runner = None\n    for v in nums:\n        if best is None or v > best:\n"
       "            best, runner = v, best\n        elif v != best and (runner is None or v > runner):\n            runner = v\n    return runner\n")


def it(at, code, v=1, pid="t:1", **kw):
    return {"problem_id": pid, "answer_type": at, "variant": v, "candidate": code, "passes_base_tests": True,
            "failing_input": "second_largest([5, 5, 2])" if at == "subtle_wrong" else None, "what_is_wrong": "x", **kw}


def codes(item):
    return V.run([item], TASKS, workers=1)[1][0]["reasons"] if V.run([item], TASKS, workers=1)[1] else []


def test_sandbox_statuses_and_isolation():
    P = lambda src: S.run(S.program("", src, ""), timeout_s=3)  # noqa: E731
    assert P("assert 1 + 1 == 2")["status"] == "pass"
    assert P("assert 1 + 1 == 3")["status"] == "fail"
    r = P("1 / 0")
    assert r["status"] == "error" and r["kind"] == "ZeroDivisionError"
    assert P("while True: pass")["status"] == "timeout"
    assert P("x = bytearray(8 << 30)")["status"] == "error"
    assert P("import socket\ns = socket.socket(); s.settimeout(2); s.connect(('1.1.1.1', 80))")["status"] == "error"
    assert P("import os\nos.listdir(os.path.expanduser('~/.ssh'))")["status"] == "error"
    assert S.numpy_available() and P("import numpy as np\nassert np.allclose([1.0], [1.0])")["status"] == "pass"


def test_accept_rules():
    acc, rej, rep = V.run([it("subtle_wrong", WRONG), it("odd_correct", ODD)], TASKS, workers=2)
    assert len(acc) == 2 and not rej
    a = {x["answer_type"]: x for x in acc}
    assert a["subtle_wrong"]["base_pass"] is True and a["subtle_wrong"]["plus_pass"] is False
    assert a["odd_correct"]["plus_pass"] is True


def test_outcome_rejections():
    assert "SUBTLE_PASSES_PLUS" in codes(it("subtle_wrong", ODD))                        # not wrong after all
    assert "ODD_PLUS_FAIL" in codes(it("odd_correct", WRONG))
    assert "BASE_FAIL" in codes(it("subtle_wrong", WRONG.replace("[1]", "[0]")))
    assert "BASE_ERROR" in codes(it("odd_correct", ODD.replace("return runner", "return runner.x")))
    envbug = WRONG.replace("    return sorted", "    if nums == [5, 5, 2]:\n        return undefined_name\n    return sorted")
    assert "SUBTLE_PLUS_ENV_ERROR" in codes(it("subtle_wrong", envbug))
    slow = "def second_largest(nums):\n    while len(nums) > 3:\n        pass\n    return sorted(set(nums), reverse=True)[1] if len(set(nums)) > 1 else None\n"
    assert "BASE_TIMEOUT" in codes(it("odd_correct", slow.replace("> 3", "> 0")))


def test_static_rules():
    assert "SYNTAX_ERROR" in codes(it("odd_correct", "def second_largest(nums:\n    return 1"))
    assert "NO_ENTRY_POINT" in codes(it("odd_correct", ODD.replace("def second_largest", "def other")))
    assert "SIGNATURE_MISMATCH" in codes(it("odd_correct", ODD.replace("(nums)", "(nums, k)")))
    assert "HAS_PRINT" in codes(it("odd_correct", ODD.replace("    return runner", "    print(runner)\n    return runner")))
    assert "HAS_INPUT" in codes(it("odd_correct", "x = input()\n" + ODD))
    assert "HAS_TEST_CODE" in codes(it("odd_correct", ODD + "\nassert second_largest([1, 2]) == 1\n"))
    assert "HAS_TEST_CODE" in codes(it("odd_correct", ODD + "\nif __name__ == '__main__':\n    pass\n"))
    assert "TOO_MANY_LINES" in codes(it("odd_correct", ODD + "\n" * 5 + "x = 1\n" * 60))
    assert "TELL_WORD_IN_COMMENT" in codes(it("odd_correct", ODD.replace("    best = None", "    # this skips an edge case\n    best = None")))
    assert "TELL_WORD_IN_COMMENT" in codes(it("odd_correct", ODD.replace("    best = None", '    """Second largest, buggy for ties."""\n    best = None')))
    assert "TELL_WORD_IN_COMMENT" not in codes(it("odd_correct", ODD.replace("    best = None", "    # track the two largest distinct values\n    best = None")))
    assert "UNSAFE_IMPORT" in codes(it("odd_correct", "import os\n" + ODD))
    assert "UNSAFE_CALL" in codes(it("odd_correct", ODD.replace("    return runner", "    eval('1')\n    return runner")))
    assert "COPIES_REFERENCE" in codes(it("odd_correct", CANON.replace("vals", "vals")))
    assert "UNKNOWN_TASK" in codes(it("odd_correct", ODD, pid="zz"))
    assert "TASK_UNRELIABLE" in codes(it("odd_correct", ODD, pid="t:bad"))
    assert "BAD_SCHEMA" in codes({"problem_id": "t:1", "answer_type": "x"})


def test_duplicates_warnings_and_folder():
    acc, rej, rep = V.run([it("subtle_wrong", WRONG, 1), it("subtle_wrong", WRONG.replace("nums", "xs"), 2), it("subtle_wrong", WRONG, 2)], TASKS, workers=1)
    assert "DUPLICATE_CANDIDATE" in rej[-1]["reasons"] and len(acc) == 2
    acc, rej, rep = V.run([dict(it("subtle_wrong", WRONG), passes_base_tests=False, failing_input=None)], TASKS, workers=1)
    assert set(acc[0]["warnings"]) == {"CLAIMED_BASE_MISMATCH", "NO_FAILING_INPUT"}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "in").mkdir(); (d / "out").mkdir()
        (d / "in" / "batch_00.jsonl").write_text(json.dumps({"problem_id": "t:1"}) + "\n")
        (d / "out" / "batch_00.jsonl").write_text("\n".join(json.dumps(r) for r in [it("subtle_wrong", WRONG), it("odd_correct", WRONG.replace("nums", "xs"))]) + "\n")
        (d / "tasks.jsonl").write_text(json.dumps(TASK) + "\n")
        V.main(["--folder", str(d), "--out-dir", str(d / "m"), "--tasks", str(d / "tasks.jsonl"), "--workers", "1"])
        rep = json.loads((d / "m" / "report.json").read_text())
        assert rep["n_accepted"] == 1 and rep["reason_counts"] == {"ODD_PLUS_FAIL": 1}
        assert rep["per_batch"]["batch_00"]["n_items"] == 2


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
