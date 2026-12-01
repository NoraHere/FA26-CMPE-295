"""Tests for tools.assemble_code / export_code_for_scoring on synthetic input.  Run from datasets/:
    python3 -m tools.tests.test_assemble_code"""
import json
import tempfile
from pathlib import Path

from tools import assemble_code as A
from tools import export_code_for_scoring as X


def task(pid, ref="def f(x):\n    return x\n"):
    return {"problem_id": pid, "question": f"Q {pid}\nYour code should pass this test:\nassert f(1)==1", "entry_point": "f",
            "reference_solution": ref, "imports": "", "base_tests": "assert f(1)==1"}


def acc(pid, at, v, plus, base=True, warn=()):
    return {"problem_id": pid, "answer_type": at, "variant": v, "candidate": f"def f(x):\n    return {v}\n", "base_pass": base,
            "plus_pass": plus, "plus_kind": "ok", "passes_base_tests": base, "failing_input": None, "what_is_wrong": "w",
            "batch": "b0", "warnings": list(warn), "validator_version": "t"}


def v1(pid, part="development", status="pass", ref="def f(x):\n    return x\n"):
    return {"problem_id": pid, "partition": part, "canonical_status": status, "canonical_base_status": "pass", "canonical": ref}


def fixture():
    tasks = {p: task(p) for p in ("mbpp:1", "mbpp:2", "mbpp:3")}
    accepted = [acc("mbpp:1", "subtle_wrong", 1, False), acc("mbpp:1", "odd_correct", 1, True),
                acc("mbpp:2", "subtle_wrong", 1, True),                      # label/test mismatch -> excluded
                acc("mbpp:3", "odd_correct", 1, True, warn=["CLAIMED_BASE_MISMATCH"]), acc("mbpp:9", "odd_correct", 1, True)]
    v1t = {"mbpp:1": v1("mbpp:1"), "mbpp:2": v1("mbpp:2", "locked"), "mbpp:3": v1("mbpp:3", status="fail")}
    return tasks, accepted, v1t


def test_labels_partitions_flags_and_reference():
    tasks, accepted, v1t = fixture()
    rows, excl = A.build(tasks, accepted, v1t, {"mbpp:3"})
    by = {r["item_id"]: r for r in rows}
    assert excl == {"label/test mismatch": 1, "no task": 1, "reference not proven": 1}
    assert by["mbpp:1::subtle_wrong::v1"]["label_correct"] is False and by["mbpp:1::odd_correct::v1"]["label_correct"] is True
    assert by["mbpp:1::ref_correct::ref"]["generator"] == "MBPP reference" and "mbpp:3::ref_correct::ref" not in by
    r = by["mbpp:3::odd_correct::v1"]
    assert r["core"] is False and r["quality_flags"] == ["claimed_base_mismatch", "task_in_doubt"] and r["partition"] == "development"
    assert by["mbpp:2::ref_correct::ref"]["partition"] == "locked" and by["mbpp:1::subtle_wrong::v1"]["core"] is True
    assert all(r["domain"] == "code" and r["dataset_version"] == "code-v1-draft1" and r["question"].startswith("Q ") for r in rows)


def test_hash_partition_stable_and_split():
    ps = [A.hash_partition(f"mbpp:{i}") for i in range(2000)]
    assert ps == [A.hash_partition(f"mbpp:{i}") for i in range(2000)]
    fr = {k: ps.count(k) / 2000 for k in set(ps)}
    assert abs(fr["discovery"] - .4) < .05 and abs(fr["development"] - .3) < .05 and abs(fr["locked"] - .3) < .05


def test_export_bank_rows_and_manifest():
    tasks, accepted, v1t = fixture()
    rows, _ = A.build(tasks, accepted, v1t, {"mbpp:3"})
    d = Path(tempfile.mkdtemp())
    (d / "items.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    X.main(["--items", str(d / "items.jsonl"), "--out-dir", str(d)])
    bank = [json.loads(l) for l in open(d / "code_v1_bank.jsonl")]
    man = json.load(open(d / "code_v1_bank.manifest.json"))
    assert set(bank[0]) == {"item_id", "problem_id", "partition", "question", "candidate", "gold", "answer_type", "label_correct",
                            "generator", "core", "quality_flags", "pair_id", "base_item_id", "pair_core"} and bank[0]["gold"] is None
    assert man["n_rows"] == len(bank) == sum(r["core"] for r in rows) and len(man["sha256"]) == 64


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
