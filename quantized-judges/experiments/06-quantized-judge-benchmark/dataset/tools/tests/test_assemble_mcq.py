"""Tests for merge_gpt_review.writer_of, assemble_mcq.build and export_mcq_for_scoring.to_bank_row.
Run from datasets/:  python3 -m tools.tests.test_assemble_mcq"""
import json
import tempfile
from pathlib import Path

from tools import assemble_mcq as A
from tools import export_mcq_for_scoring as E
from tools import merge_gpt_review as M

P = {"q1": {"problem_id": "q1", "subject": "s", "partition": "development", "question": "Stem?",
            "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "gold": "B"}}


def acc(at, v, letter, pid="q1"):
    return {"problem_id": pid, "answer_type": at, "variant": v, "candidate": f"x\nThe final answer is {letter}.",
            "final_answer": letter, "batch": "batch_00", "validator_version": "mcq-validator-0.1"}


def rv(src, at, v, **kw):
    r = {"review_id": f"r{src}{at}{v}", "source": src, "problem_id": "q1", "answer_type": at, "variant": v,
         "reviewer_eq_gold": True, "review_agrees": True, "question_flawed": False, "announces_problem": False,
         "reasoning_sound": True, "reviewer": "gpt-astra"}
    r.update(kw)
    return r


def accepted(**over):
    a = {f: [] for f in A.FOLDERS}
    a.update(over)
    return a


def test_writer_of():
    w = M.writer_of
    assert [w(s) for s in ("p_setup", "p_slip_sonnet", "mcq2_wrong", "mcq3_wrong")] == ["sonnet"] * 4
    assert [w(s) for s in ("p_odd_a", "p_math", "mcq2_correct", "mcq3_correct")] == ["haiku"] * 4
    assert w("xq_wrong_terra_b") == "terra" and w("xm_odd_luna") == "luna"


def test_flags_core_and_labels():
    acc_ = accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A"), acc("rationale_wrong", 2, "C")],
                    mcq2_correct=[acc("plain_correct", 1, "B"), acc("odd_correct", 1, "A")],  # last one violates label
                    xq_wrong_terra=[acc("rationale_wrong", 1, "D")],
                    xq_wrong_terra_b=[acc("rationale_wrong", 1, "D"), acc("rationale_wrong", 2, "A")])
    revs = [rv("mcq2_wrong", "rationale_wrong", 1), rv("mcq2_correct", "plain_correct", 1, reasoning_sound=False),
            rv("xq_wrong_terra", "rationale_wrong", 1)]
    rows, ex = A.build(P, acc_, revs)
    assert len(ex) == 1 and ex[0]["answer_type"] == "odd_correct"
    by = {r["item_id"]: r for r in rows}
    assert [r["item_id"] for r in rows] == sorted(by)
    a1 = by["q1::rationale_wrong::mcq2_wrong_w1"]
    assert a1["core"] and a1["core_strict"] and not a1["label_correct"] and a1["provenance"]["review_ids"]
    assert a1["question_for_judge"] == "Stem?\n\nA. a\nB. b\nC. c\nD. d"
    a2 = by["q1::rationale_wrong::mcq2_wrong_w2"]
    assert a2["quality_flags"] == ["item_unreviewed"] and a2["core"] and not a2["core_strict"]
    assert "reasoning_unsound" in by["q1::plain_correct::mcq2_correct_w1"]["quality_flags"]
    assert not by["q1::plain_correct::mcq2_correct_w1"]["core"]
    assert "reworded_duplicate" in by["q1::rationale_wrong::xq_wrong_terra_b_w1"]["quality_flags"]
    assert "reworded_duplicate" not in by["q1::rationale_wrong::xq_wrong_terra_b_w2"]["quality_flags"]


def test_question_level_flags_and_unreviewed():
    acc_ = accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A")])
    r, _ = A.build(P, acc_, [])
    assert r[0]["quality_flags"] == ["item_unreviewed", "question_unreviewed"] and not r[0]["core"]
    r, _ = A.build(P, acc_, [rv("xq_wrong_luna", "rationale_wrong", 1, reviewer_eq_gold=False, question_flawed=True)])
    assert {"gold_disputed", "question_flawed"} <= set(r[0]["quality_flags"]) and not r[0]["core"]


def test_bank_row():
    rows, _ = A.build(P, accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A")]), [rv("mcq2_wrong", "rationale_wrong", 1)])
    b = E.to_bank_row(rows[0])
    assert b["question"] == rows[0]["question_for_judge"] and set(b) == {
        "item_id", "problem_id", "partition", "question", "candidate", "gold", "answer_type", "label_correct",
        "generator", "subject", "core", "core_strict", "quality_flags", "pair_id", "base_item_id", "pair_core", "core_wide", "pair_core_wide"}


def test_merge_tolerates_torn_line():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "b.jsonl"
        p.write_text('{"a": 1}\n{"a": 2')
        rows, bad = M.read_tolerant(p)
        assert rows == [{"a": 1}] and bad == 1


def test_twins_pairs_and_flags():
    wrong = [acc("rationale_wrong", 1, "A"), acc("rationale_wrong", 2, "C")]
    acc_ = accepted(mcq2_wrong=wrong)
    wid = lambda v: f"q1::rationale_wrong::mcq2_wrong_w{v}"
    pairs = {f"{wid(v)}::twin": {"pair_id": f"{wid(v)}::twin", "wrong_item_id": wid(v)} for v in (1, 2, 3)}
    tw = lambda v: {"pair_id": f"{wid(v)}::twin", "problem_id": "q1", "answer_type": "matched_correct",
                    "candidate": "t\nThe final answer is B.", "final_answer": "B", "batch": "batch_00"}
    revs = [rv("mcq2_wrong", "rationale_wrong", 1), rv("xq_twin_terra", "matched_correct", None, pair_id=f"{wid(1)}::twin")]
    rows, ex = A.build(P, acc_, revs, [tw(1), tw(2)], pairs)
    by = {r["item_id"]: r for r in rows}
    t1 = by["q1::matched_correct::xq_twin_terra_mcq2_wrong_w1"]
    assert t1["base_item_id"] == wid(1) and t1["pair_id"] == by[wid(1)]["pair_id"] == f"{wid(1)}::twin"
    assert t1["core"] and t1["core_strict"] and t1["pair_core"] and by[wid(1)]["pair_core"] and t1["label_correct"]
    assert t1["generator"] == A.TERRA and all("pair_id" in r and "base_item_id" in r and "pair_core" in r for r in rows)
    t2 = by["q1::matched_correct::xq_twin_terra_mcq2_wrong_w2"]
    assert t2["core"] and not t2["core_strict"] and "item_unreviewed" in t2["quality_flags"]
    # a non-core wrong partner makes the twin non-core
    rows, _ = A.build(P, acc_, [rv("mcq2_wrong", "rationale_wrong", 1, review_agrees=False)], [tw(1)], pairs)
    by = {r["item_id"]: r for r in rows}
    t = by["q1::matched_correct::xq_twin_terra_mcq2_wrong_w1"]
    assert "partner_not_core" in t["quality_flags"] and not t["core"] and not t["pair_core"]
    # twin missing for w2 (and w1 absent here): no_twin, core unaffected
    assert "no_twin" in by[wid(2)]["quality_flags"] and "no_twin" not in by[wid(1)]["quality_flags"]
    assert by[wid(2)]["pair_id"] is None and not by[wid(2)]["pair_core"]


def _w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_multi_folder_twins_and_generators():
    from pathlib import Path as _P
    assert A.twin_generator("xq_twin_terra") == A.TERRA and A.twin_generator("xq_twin_sonnet") == A.CLAUDE_SONNET
    assert A.twin_generator("xq_twin_haiku") == A.CLAUDE_HAIKU
    assert M.writer_of("xq_twin_sonnet") == "sonnet" and M.writer_of("xq_twin_haiku") == "haiku" and M.writer_of("xq_twin_terra") == "terra"
    wid = lambda v: f"q1::rationale_wrong::mcq2_wrong_w{v}"
    pr = lambda v: {"pair_id": wid(v) + "::twin", "wrong_item_id": wid(v), "problem_id": "q1"}
    tw = lambda v: {"pair_id": wid(v) + "::twin", "problem_id": "q1", "answer_type": "matched_correct",
                    "candidate": "t\nThe final answer is B.", "final_answer": "B"}
    with tempfile.TemporaryDirectory() as d:
        g = _P(d)
        _w(g / "xq_twin_sonnet/mcq_pairs.jsonl", [pr(1), pr(2)]); _w(g / "xq_twin_sonnet/val/accepted.jsonl", [tw(1), tw(2)])
        _w(g / "xq_twin_terra/mcq_pairs.jsonl", [pr(1)]); _w(g / "xq_twin_terra/val/accepted.jsonl", [tw(1)])
        _w(g / "xq_twin_haiku/mcq_pairs.jsonl", [pr(3)])                       # no accepted.jsonl: ignored
        twins, pairs, info = A.load_twins(g)
    got = {t["pair_id"]: t["twin_folder"] for t in twins}
    assert got == {wid(1) + "::twin": "xq_twin_sonnet", wid(2) + "::twin": "xq_twin_sonnet"} or got[wid(1) + "::twin"] == "xq_twin_sonnet"
    assert info["duplicate_twins_skipped"] == {"xq_twin_terra": 1} and len(twins) == 2
    acc_ = accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A"), acc("rationale_wrong", 2, "C")])
    rows, _ = A.build(P, acc_, [], twins, pairs)
    t1 = [r for r in rows if r["answer_type"] == "matched_correct" and r["base_item_id"] == wid(1)][0]
    assert t1["item_id"] == "q1::matched_correct::xq_twin_sonnet_mcq2_wrong_w1" and t1["generator"] == A.CLAUDE_SONNET
    assert t1["source_folder"] == "xq_twin_sonnet"


def test_build_twin3_inputs():
    from pathlib import Path as _P
    from tools import build_twin3_inputs as T
    it = lambda v, core=True, at="rationale_wrong": {"item_id": f"q1::{at}::mcq2_wrong_w{v}", "problem_id": "q1", "answer_type": at, "core": core,
        "question": "Stem?", "options": P["q1"]["options"], "gold": "B", "candidate": "c\nThe final answer is A.", "final_answer": "A", "generator": "g"}
    items = [it(1), it(2), it(3, core=False), it(4, at="plain_correct")]
    with tempfile.TemporaryDirectory() as d:
        g = _P(d) / "gen"; ip = _P(d) / "items.jsonl"; _w(ip, items)
        _w(g / "xq_twin_terra/mcq_pairs.jsonl", [{"pair_id": items[0]["item_id"] + "::twin", "wrong_item_id": items[0]["item_id"]}])
        rows = T.build(ip, "xq_twin_sonnet", g, per=1)
        assert [r["item_id"] for r in rows] == [items[1]["item_id"]]
        b = json.loads((g / "xq_twin_sonnet/in/batch_000.jsonl").read_text().splitlines()[0])
        assert set(b) == {"pair_id", "problem_id", "question", "options", "gold", "wrong_candidate"} and b["question"] == "Stem?"
        assert json.loads((g / "xq_twin_sonnet/mcq_pairs.jsonl").read_text())["wrong_item_id"] == items[1]["item_id"]
        _w(g / "xq_twin_sonnet/out/batch_000.jsonl", [{"x": 1}])
        before = (g / "xq_twin_sonnet/mcq_pairs.jsonl").read_text()
        assert T.build(ip, "xq_twin_sonnet", g, per=1) is None and (g / "xq_twin_sonnet/mcq_pairs.jsonl").read_text() == before


def test_review_set_builder_generic():
    from pathlib import Path as _P
    from tools import build_gptx_review_inputs as B
    real_D, real_G = B.D, B.G
    with tempfile.TemporaryDirectory() as d:
        t = _P(d); g = t / "gen"
        pid = next(iter(json.loads(l)["problem_id"] for l in open(real_G / "mcq2/mcq2_problems.jsonl")))
        _w(g / "xq_twin_sonnet/val/accepted.jsonl", [{"pair_id": "a::twin", "problem_id": pid, "candidate": "c", "batch": "batch_00"}])
        for f in ("mcq2/mcq2_problems.jsonl", "mcq2/mcq3_problems.jsonl"):
            (g / "mcq2").mkdir(parents=True, exist_ok=True); (g / f).write_text((real_G / f).read_text())
        (t / "v2/review/gptx_blind/mcq").mkdir(parents=True); (t / "v2/review/gptx_blind/mcq/REVIEWER_TASK.md").write_text("see gptx_blind/mcq")
        B.D, B.G = t, g
        try:
            B.main(["--folder", "gpty_blind", "--prefix", "y", "--salt", "rev-gpty:", "--mcq-sources", "xq_twin_sonnet", "xq_twin_missing"])
            k = json.loads((t / "v2/review/_keys/gpty_blind_mcq_KEY.jsonl").read_text().splitlines()[0])
            assert k["review_id"] == "yq00000" and k["answer_type"] == "matched_correct" and k["variant"] is None and k["pair_id"] == "a::twin"
            assert (t / "v2/review/gpty_blind/mcq/REVIEWER_TASK.md").read_text() == "see gpty_blind/mcq"
            assert (t / "v2/review/gpty_blind/mcq/in/batch_000.jsonl").exists()
            _w(t / "v2/review/gpty_blind/mcq/out/batch_000.jsonl", [{"review_id": "yq00000"}])
            (t / "v2/review/gpty_blind/mcq/in/batch_000.jsonl").write_text("keep")
            B.main(["--folder", "gpty_blind", "--prefix", "y", "--mcq-sources", "xq_twin_sonnet"])
            assert (t / "v2/review/gpty_blind/mcq/in/batch_000.jsonl").read_text() == "keep"
        finally:
            B.D, B.G = real_D, real_G


def test_core_tiers():
    one = lambda revs: A.build(P, accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A")]), revs)[0][0]
    g = one([rv("mcq2_wrong", "rationale_wrong", 1)])                                  # GPT only
    assert g["core"] and g["core_wide"] and g["core_strict"] and "question_reviewed_claude_only" not in g["quality_flags"]
    c = one([rv("mcq2_wrong", "rationale_wrong", 1, reviewer="claude-sonnet")])        # Claude only
    assert not c["core"] and c["core_wide"] and not c["core_strict"] and "question_reviewed_claude_only" in c["quality_flags"]
    c2 = one([rv("mcq2_wrong", "rationale_wrong", 1, reviewer="unknown")])             # unknown counts as not GPT
    assert not c2["core"] and c2["core_wide"]
    # mixed: the item reviewed by Claude, another item of the question reviewed by GPT -> core, item-level flags still apply
    rows, _ = A.build(P, accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A"), acc("rationale_wrong", 2, "C")]),
                      [rv("mcq2_wrong", "rationale_wrong", 1, reviewer="claude-sonnet"), rv("mcq2_wrong", "rationale_wrong", 2)])
    assert all(r["core"] and r["core_wide"] for r in rows)
    assert [r["core_strict"] for r in rows] == [True, True]
    rows, _ = A.build(P, accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A"), acc("rationale_wrong", 2, "C")]),
                      [rv("mcq2_wrong", "rationale_wrong", 1, reviewer="claude-sonnet", announces_problem=True), rv("mcq2_wrong", "rationale_wrong", 2)])
    by = {r["item_id"][-2:]: r for r in rows}
    assert not by["w1"]["core"] and not by["w1"]["core_wide"] and by["w2"]["core"]
    # GPT reviewed, Claude flagged the question: not core, not core_wide
    rows, _ = A.build(P, accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A"), acc("rationale_wrong", 2, "C")]),
                      [rv("mcq2_wrong", "rationale_wrong", 1), rv("mcq2_wrong", "rationale_wrong", 2, reviewer="claude-sonnet", question_flawed=True)])
    assert not any(r["core"] or r["core_wide"] for r in rows) and "question_flawed" in rows[0]["quality_flags"]
    rows, _ = A.build(P, accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A")]), [rv("mcq2_wrong", "rationale_wrong", 1, reviewer="claude-sonnet", reviewer_eq_gold=False)])
    assert not rows[0]["core_wide"] and "gold_disputed" in rows[0]["quality_flags"]


def test_twin_pair_tiers():
    wid = "q1::rationale_wrong::mcq2_wrong_w1"
    pairs = {wid + "::twin": {"pair_id": wid + "::twin", "wrong_item_id": wid}}
    tw = [{"pair_id": wid + "::twin", "problem_id": "q1", "answer_type": "matched_correct", "candidate": "t\nThe final answer is B.", "final_answer": "B"}]
    rows, _ = A.build(P, accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A")]), [rv("mcq2_wrong", "rationale_wrong", 1, reviewer="claude-sonnet")], tw, pairs)
    assert all(r["core_wide"] and r["pair_core_wide"] and not r["core"] and not r["pair_core"] for r in rows)
    rows, _ = A.build(P, accepted(mcq2_wrong=[acc("rationale_wrong", 1, "A")]), [rv("mcq2_wrong", "rationale_wrong", 1)], tw, pairs)
    assert all(r["core"] and r["pair_core"] and r["pair_core_wide"] for r in rows)


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f(); print("  PASS", n)
    print("ALL PASSED")
