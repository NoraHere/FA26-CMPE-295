"""CPU test: natpool output -> assemble_math_v21 --natural schema.   python tests/test_natpool_to_natural.py"""
import _testenv  # noqa: F401

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

from qjudge.core import data as D
from qjudge.exp3_best_of_n import natpool

SPEC = importlib.util.spec_from_file_location(
    "natpool_to_natural", Path(__file__).resolve().parents[1] / "jobs_v21" / "natpool_to_natural.py")
C = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C)

TEXTS = ["so \\boxed{18}", "The final answer is 1,200.", "#### 7", "it is 5 apples", "no number", "answer: $3.50"]


def make_pool(pid="gsm8k-test-00001", gen="infamily"):
    return natpool.build_pool({"problem_id": pid, "partition": "locked", "question": "q", "gold": "18"},
                              TEXTS, [False, False, False, False, True, False], generator=gen, seed=1234)


def test_fields_and_explicit_answer_rule():
    out = C.convert_row(make_pool())
    assert out["generator"] == "Qwen/Qwen3-1.7B" and out["seed"] == 1234 and out["problem_id"] == "gsm8k-test-00001"
    assert [s["index"] for s in out["samples"]] == list(range(6))
    assert [s["final_answer"] for s in out["samples"]] == ["18", "1200", "7", None, None, "3.5"]
    assert [s["parse_ok"] for s in out["samples"]] == [True, True, True, False, False, True]
    assert out["samples"][3]["text"] == "it is 5 apples"          # text kept, only the flag differs
    assert set(out) == {"problem_id", "generator", "seed", "samples"}
    assert C.convert_row(make_pool(gen="nonqwen"))["generator"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"


def test_patterns_match_core_data():
    assert [p.pattern for p in C._PATTERNS] == [p.pattern for p in D._ANCHOR_PATTERNS]
    for t in TEXTS + ["x 2.50.", "answer is -4"]:
        want = None
        for pat in D._ANCHOR_PATTERNS:
            h = pat.findall(t)
            if h:
                want = D.normalize_number(h[-1])
                break
        assert C.explicit_answer(t) == want, t


def test_files_roundtrip_and_duplicates():
    with tempfile.TemporaryDirectory() as d:
        a, b, o = Path(d) / "a.jsonl", Path(d) / "b.jsonl", Path(d) / "n.jsonl"
        a.write_text(json.dumps(make_pool("p1")) + "\n")
        b.write_text(json.dumps(make_pool("p1", "nonqwen")) + "\n")
        assert C.main([str(a), str(b), "--out", str(o)]) == 0
        lines = [json.loads(l) for l in o.read_text().splitlines()]
        assert len(lines) == 2 and {l["generator"] for l in lines} == set(C.GENERATOR_NAMES.values())
        try:
            C.convert_files([str(a), str(a)])
            raise AssertionError("expected SystemExit")
        except SystemExit:
            pass
        # the dataset side's own validator accepts the file (only when that checkout is next to us)
        ds = Path(__file__).resolve().parents[3] / "datasets"
        if (ds / "tools" / "assemble_math_v21.py").exists():
            sys.path.insert(0, str(ds))
            try:
                from tools.assemble_math_v21 import load_natural
                assert len(load_natural(o)) == 2
            finally:
                sys.path.remove(str(ds))


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("  PASS ", name)
            except Exception as e:      # noqa: BLE001
                fails += 1; print("  FAIL ", name, repr(e))
    print("FAILED" if fails else "ALL PASSED")
    raise SystemExit(1 if fails else 0)
