"""Tests for assemble_math_v21 (+ the v21 switches of the pools builder).  pytest or: python3 -m tools.tests.test_assemble_v21
Small invented fixtures in a temp dir; nothing under v2/ is read except by the optional integration test."""
import json
import tempfile
from pathlib import Path

from tools import assemble_math_v21 as A
from tools import build_math_pools as P
from tools.common import DATASETS, read_jsonl, v2_row, write_jsonl

HAIKU = A.HAIKU


def pl(pid, status, gold, part="development"):
    return {"problem_id": pid, "partition": part, "platinum_status": status, "question": f"q {pid}", "gold": gold,
            "reference_solution": "x", "cleaning_status": "c", "avoid_final_answer": "0"}


def old_row(iid, pid, at, label, gold, fa, **kw):
    return v2_row(item_id=iid, problem_id=pid, partition="development", question=f"q {pid}", gold=gold,
                  candidate=f"t {iid}\nThe final answer is {fa}.", answer_type=at, generator=kw.pop("gen", "g"),
                  generator_kind="model", label_correct=label, label_source="s", final_answer=fa,
                  provenance=kw.pop("prov", {}), **kw)


def acc(pid, at, var, fa, **kw):
    return {"problem_id": pid, "answer_type": at, "variant": var, "candidate": f"c {pid} {at} {var}\nThe final answer is {fa}.",
            "final_answer": fa, "false_equation": None, "what_is_wrong": "w", "batch": "batch_00",
            "validator_version": "v", "n_equations": 1, "n_false_equations": 0, "warnings": [], **kw}


def make_tree(tmp: Path, reviews=()):
    v2, gen, tools = tmp / "v2", tmp / "gen", tmp / "tools"
    for d in (v2 / "review/math_blind", v2 / "items", tools):
        d.mkdir(parents=True, exist_ok=True)
    (v2 / "review/math_blind/review_summary.json").write_text(json.dumps({"suspect_problems": {}, "announcing_setup_items": []}))
    (v2 / "review/math_blind/merged_reviews.json").write_text("[]")
    write_jsonl(v2 / "review/math_blind/KEY_do_not_give_to_reviewers.jsonl", [])
    (v2 / "review/manual_flagged_problems.json").write_text(json.dumps({"math_gold_in_doubt": [], "math_low_concern": []}))
    (tools / "no_solution_strings.json").write_text(json.dumps({"strings": [{"id": "n1", "text": "no answer for {question}"},
                                                                          {"id": "n2", "text": "skip"}]}))
    write_jsonl(gen / "platinum/platinum_problems.jsonl",
                [pl("A", "kept", "10"), pl("B", "gold_revised", "7"), pl("N", "new", "4")])
    old = [old_row("A::ref_correct::r", "A", "ref_correct", True, "10", "10", gen="template"),
           old_row("A::nat_correct::n", "A", "nat_correct", True, "10", "10"),
           old_row("A::setup_wrong::w1", "A", "setup_wrong", False, "10", "9", gen=HAIKU, prov={"prompt_version": "math_writer_v1"}),
           old_row("A::matched_correct::m_setup", "A", "matched_correct", True, "10", "10", base_item_id="A::setup_wrong::w1"),
           old_row("A::no_solution::n1", "A", "no_solution", False, "10", None),
           old_row("B::nat_correct::n1", "B", "nat_correct", True, "5", "5"),      # old gold 5 -> now wrong
           old_row("B::nat_wrong::n2", "B", "nat_wrong", False, "5", "7.0"),       # now correct (numeric)
           old_row("B::slip_wrong::w1", "B", "slip_wrong", False, "5", "6"),       # dropped: written against old gold
           old_row("C::nat_correct::n1", "C", "nat_correct", True, "1", "1"),      # problem not in platinum
           old_row("C::no_solution::n1", "C", "no_solution", False, "1", None)]
    for r in old:
        if r["problem_id"] == "B":
            r["question"] = "q B"
    write_jsonl(v2 / "items/math_items.jsonl", old)
    # new written: p_math for N (slip + setup), pairs for both, twin only for the slip; p_setup for A
    write_jsonl(gen / "p_math/val/accepted.jsonl", [acc("N", "slip_wrong", 1, "5"), acc("N", "setup_wrong", 1, "6"),
                                                    acc("Z", "slip_wrong", 1, "6")])          # Z not in platinum
    pairs = [{"pair_id": f"N::pair::{t}", "problem_id": "N", "answer_type": t, "variant": 1,
              "candidate": acc("N", t, 1, fa)["candidate"]} for t, fa in (("slip_wrong", "5"), ("setup_wrong", "6"))]
    write_jsonl(gen / "p_math_twin/math_pairs.jsonl", pairs)
    write_jsonl(gen / "p_math_twin/val/accepted.jsonl", [{
        "pair_id": "N::pair::slip_wrong", "problem_id": "N", "answer_type": "matched_correct", "candidate": "twin\nThe final answer is 4.",
        "final_answer": "4", "batch": "batch_00", "validator_version": "v", "n_equations": 1, "n_false_equations": 0}])
    write_jsonl(gen / "p_setup/val/accepted.jsonl", [acc("A", "setup_wrong", 1, "9")])
    write_jsonl(gen / "p_setup_twin/math_pairs.jsonl", [])
    write_jsonl(gen / "p_setup_twin/val/accepted.jsonl", [])
    write_jsonl(gen / "p_slip_twin/math_pairs.jsonl", [])
    write_jsonl(gen / "p_slip_twin/val/accepted.jsonl", [])
    for f in A.WRITERS:
        (gen / f / "val").mkdir(parents=True, exist_ok=True)
        if not (gen / f / "val/accepted.jsonl").exists():
            write_jsonl(gen / f / "val/accepted.jsonl", [])
    rfiles = []
    for k, rows in enumerate(reviews):
        write_jsonl(tmp / f"rev{k}.jsonl", rows)
        rfiles.append((("haiku", "gpt", "gptw")[k], tmp / f"rev{k}.jsonl"))
    return v2, gen, tools, rfiles


def run(tmp, reviews=(), missing_review_file=False, natural=None):
    v2, gen, tools, rfiles = make_tree(Path(tmp), reviews)
    if missing_review_file:
        rfiles.append(("gptw", Path(tmp) / "does_not_exist.jsonl"))
    rows, probs, meta = A.build(v2, tools, natural, gen / "platinum/platinum_problems.jsonl", rfiles, gen)
    return {r["item_id"]: r for r in rows}, probs, meta


def rv(source, pid, at, var, **kw):
    return {"source": source, "problem_id": pid, "answer_type": at, "variant": var, "pair_id": kw.pop("pair_id", None),
            "my_answer": kw.pop("my_answer", None), "announces_problem": False, "filler": False, "review_agrees": True, **kw}


def test_gold_revised_relabel_and_drops():
    with tempfile.TemporaryDirectory() as t:
        by, probs, meta = run(t)
    # item_id kept, answer_type / label / gold updated
    r1, r2 = by["B::nat_correct::n1"], by["B::nat_wrong::n2"]
    assert (r1["answer_type"], r1["label_correct"], r1["gold"]) == ("nat_wrong", False, "7")
    assert (r2["answer_type"], r2["label_correct"], r2["gold"]) == ("nat_correct", True, "7")
    assert r1["provenance"]["v21_relabel"]["old_gold"] == "5" and r1["provenance"]["v21_relabel"]["changed"] is True
    assert "B::slip_wrong::w1" not in by                                           # written against the old gold
    rep = meta["rep"]["v20"]
    assert rep["relabel_changed"] == 2 and rep["dropped_gold_revised_non_natural"] == 1
    assert all(r["dataset_version"] == A.VERSION for r in by.values())


def test_problems_not_in_platinum_dropped_and_no_solution_regenerated():
    with tempfile.TemporaryDirectory() as t:
        by, probs, meta = run(t)
    assert not [i for i in by if i.startswith("C::") or i.startswith("Z::")]
    assert meta["rep"]["v20"]["dropped_problem_not_in_platinum"] == 2 and meta["dropped_problems"] == ["C"]
    assert meta["rep"]["skipped_not_in_platinum"]["p_math"] == 1
    ns = [i for i in by if "::no_solution::" in i]
    assert len(ns) == 2 * len(probs) and by["N::no_solution::n1"]["candidate"] == "no answer for q N"


def test_ids_unique_and_twin_linkage():
    with tempfile.TemporaryDirectory() as t:
        by, _, _ = run(t)
    assert "N::slip_wrong::p_math_w1" in by and "N::matched_correct::p_math_twin_slip_wrong" in by
    w, tw = by["N::slip_wrong::p_math_w1"], by["N::matched_correct::p_math_twin_slip_wrong"]
    assert tw["base_item_id"] == w["item_id"] and tw["pair_id"] == w["pair_id"] == "N::pair::slip_wrong"
    assert w["label_correct"] is False and tw["label_correct"] is True and tw["generator"] == HAIKU
    # setup partner has no accepted twin -> flagged; slip partner is not
    s = by["N::setup_wrong::p_math_w1"]
    assert "twin_rejected_partner" in s["quality_flags"] and "twin_rejected_partner" not in w["quality_flags"]
    # v2.0 twin keeps its link
    assert by["A::matched_correct::m_setup"]["base_item_id"] == "A::setup_wrong::w1"


def test_old_setup_prompt_flags_and_core():
    with tempfile.TemporaryDirectory() as t:
        by, _, _ = run(t)
    assert "old_setup_prompt" in by["A::setup_wrong::w1"]["quality_flags"] and not by["A::setup_wrong::w1"]["core"]
    assert "partner_old_setup_prompt" in by["A::matched_correct::m_setup"]["quality_flags"] and not by["A::matched_correct::m_setup"]["core"]
    assert "old_setup_prompt" in by["N::setup_wrong::p_math_w1"]["quality_flags"]             # p_math is math_writer_v1 by Haiku
    assert "old_setup_prompt" not in by["N::slip_wrong::p_math_w1"]["quality_flags"] and by["N::slip_wrong::p_math_w1"]["core"]
    assert by["A::setup_wrong::p_setup_w1"]["core"] or "unreviewed" in by["A::setup_wrong::p_setup_w1"]["quality_flags"]
    assert by["A::nat_correct::n"]["core"]


def test_finish_flag_to_core():
    row = lambda: v2_row(item_id="x", problem_id="p")                                          # noqa: E731
    for bad in ("suspect_problem", "manual_flag_gold", "announces", "partner_announces", "review_disagrees",
                "old_setup_prompt", "partner_old_setup_prompt"):
        assert A.finish(row(), [bad])["core"] is False, bad
    for ok in ("filler", "manual_low_concern", "twin_rejected_partner", "unreviewed", "contradicts_stated_fact"):
        assert A.finish(row(), [ok])["core"] is True, ok
    assert A.finish(row(), ["filler", "filler", "announces"])["quality_flags"] == ["announces", "filler"]


def test_review_flags_gpt_preferred_and_partner_announces():
    hk = rv("p_setup", "A", "setup_wrong", 1, announces_problem=True)
    gp = rv("p_setup", "A", "setup_wrong", 1, announces_problem=False, contradicts_stated_fact=True)
    assert "announces" in A.review_flags([("haiku", hk)])
    assert "announces" not in A.review_flags([("haiku", hk), ("gpt", gp)])                    # GPT review decides when present
    assert A.review_flags([("gpt", dict(gp, review_agrees=False))]) == ["review_disagrees", "contradicts_stated_fact"]
    assert A.review_flags([]) == ["unreviewed"]
    with tempfile.TemporaryDirectory() as t:
        by, _, _ = run(t, reviews=[[rv("p_math", "N", "setup_wrong", 1, announces_problem=True),
                                    rv("p_math", "N", "slip_wrong", 1, filler=True),
                                    rv("p_math_twin", "N", "matched_correct", None, pair_id="N::pair::slip_wrong")]])
    assert "announces" in by["N::setup_wrong::p_math_w1"]["quality_flags"] and not by["N::setup_wrong::p_math_w1"]["core"]
    s = by["N::slip_wrong::p_math_w1"]
    assert "filler" in s["quality_flags"] and s["core"] and "unreviewed" not in s["quality_flags"]
    assert "unreviewed" not in by["N::matched_correct::p_math_twin_slip_wrong"]["quality_flags"]
    # twin of an announcing wrong item
    with tempfile.TemporaryDirectory() as t:
        by, _, _ = run(t, reviews=[[rv("p_math", "N", "slip_wrong", 1, announces_problem=True)]])
    assert "partner_announces" in by["N::matched_correct::p_math_twin_slip_wrong"]["quality_flags"]


def test_suspect_problem_needs_two_differing_reviewer_answers():
    probs = {"N": {"gold": "4"}, "A": {"gold": "10"}}
    one = [("haiku", rv("p_math", "N", "slip_wrong", 1, my_answer="5")), ("gpt", rv("p_math", "N", "slip_wrong", 1, my_answer="4.0"))]
    assert A.suspect_from_reviews(one, probs)[0] == set()
    two = one + [("gpt", rv("p_math", "N", "setup_wrong", 1, my_answer="6"))]
    assert A.suspect_from_reviews(two, probs)[0] == {"N"}
    with tempfile.TemporaryDirectory() as t:
        by, _, _ = run(t, reviews=[[rv("p_math", "N", "slip_wrong", 1, my_answer="5"), rv("p_math", "N", "setup_wrong", 1, my_answer="6")]])
    assert all("suspect_problem" in r["quality_flags"] and not r["core"] for r in by.values() if r["problem_id"] == "N")
    assert all(r["core"] or r["problem_id"] != "A" for r in by.values() if r["problem_id"] == "A" and r["answer_type"] == "nat_correct")


def test_torn_last_review_line_is_ignored():
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "m.jsonl"
        f.write_text(json.dumps(rv("p_math", "N", "slip_wrong", 1)) + "\n" + '{"source": "p_ma')
        rows, used = A.load_reviews([("gpt", f)])
    assert len(rows) == 1 and len(used) == 1


def test_missing_optional_review_files_are_fine():
    with tempfile.TemporaryDirectory() as t:
        by, _, meta = run(t, reviews=[[]], missing_review_file=True)
    assert meta["review_rows"] == 0 and meta["review_files_used"] == []        # empty and missing files are skipped
    assert "unreviewed" in by["N::slip_wrong::p_math_w1"]["quality_flags"]
    assert by["N::slip_wrong::p_math_w1"]["core"]                                            # unreviewed does not remove core
    rows, used = A.load_reviews([("gpt", Path("/nonexistent/x.jsonl"))])
    assert rows == [] and used == []


def test_natural_file_numeric_labels_and_ignored_lines():
    nat = [{"problem_id": "N", "generator": "Qwen/Qwen3-1.7B", "seed": 1, "samples": [
        {"index": 0, "text": "a\nThe final answer is 4.0.", "final_answer": "4.0", "parse_ok": True},
        {"index": 1, "text": "b\nThe final answer is 5.", "final_answer": "5", "parse_ok": True},
        {"index": 2, "text": "c", "final_answer": None, "parse_ok": False}]},
        {"problem_id": "A", "generator": "Qwen/Qwen3-1.7B", "samples": [{"index": 0, "text": "x", "final_answer": "10", "parse_ok": True}]},
        {"problem_id": "Q", "generator": "Qwen/Qwen3-1.7B", "samples": []}]
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "nat.jsonl"
        write_jsonl(f, nat)
        by, probs, meta = run(t, natural=f)
        by0, _, meta0 = run(t)                                                                # without the file
        lines = A.load_natural(f)
    assert by["N::nat_correct::nat21-Qwen3_1.7B-s0"]["label_correct"] is True
    assert by["N::nat_wrong::nat21-Qwen3_1.7B-s1"]["label_correct"] is False
    assert not [i for i in by if i.startswith("N::nat") and i.endswith("s2")]
    assert meta["nat_rep"]["samples_dropped_no_explicit_answer"] == 1 and meta["nat_rep"]["lines_problem_already_has_natural"] == 1
    assert meta["nat_rep"]["lines_problem_not_in_platinum"] == 1
    assert not [i for i in by0 if i.startswith("N::nat")]
    rep0 = A.report(list(by0.values()), probs, meta0, None)
    assert "N" in rep0["problems_without_natural_answers_ids"] and A.report(list(by.values()), probs, meta, "f")["problems_without_natural_answers"] == 0
    # pools: the natural file gives N a pool, and the unparsed slot does not trip the audit
    items = list(by.values())
    extra, unparsed = P.natural_pool_rows(lines, items)
    pools, extras = P.build(items, [], extra, ("unreviewed",), unparsed)
    nat_pool = [p for p in pools if p["design"] == "natural"]
    assert [p["problem_id"] for p in nat_pool] == ["N"] and nat_pool[0]["size"] == 2 and nat_pool[0]["n_correct"] == 1


def test_numeric_compare():
    assert A.same_number("7.0", "7") and A.same_number("1,000", "1000") and A.same_number("0.50", "0.5")
    assert not A.same_number("7", "8") and not A.same_number(None, "8") and not A.same_number("x", "x")


def add_twin_sources(tmp, with_terra_accepted=True):
    """xm_setup_terra setup item for A + xm twin pair; p_slip_sonnet slip for N whose p_slip_twin twin was rejected."""
    gen = Path(tmp) / "gen"
    write_jsonl(gen / "xm_setup_terra/val/accepted.jsonl", [acc("A", "setup_wrong", 1, "8")])
    write_jsonl(gen / "p_slip_sonnet/val/accepted.jsonl", [acc("N", "slip_wrong", 1, "3")])
    xp = dict(acc("A", "setup_wrong", 1, "8"), pair_id="A::pair::setup_wrong::xm_setup_terra_s1", source="xm_setup_terra")
    sp = dict(acc("N", "slip_wrong", 1, "3"), pair_id="N::pair::slip_wrong::sonnet1")
    write_jsonl(gen / "p_slip_twin/math_pairs.jsonl", [sp])
    write_jsonl(gen / "p_slip_twin/val/accepted.jsonl", [])                                    # rejected there
    if with_terra_accepted:
        tw = lambda pid, pair, fa: {"pair_id": pair, "problem_id": pid, "answer_type": "matched_correct",   # noqa: E731
                                    "candidate": f"twin {pair}\nThe final answer is {fa}.", "final_answer": fa,
                                    "batch": "batch_00", "validator_version": "v", "n_equations": 1, "n_false_equations": 0}
        write_jsonl(gen / "xm_setup_twin_terra/math_pairs.jsonl", [xp])
        write_jsonl(gen / "xm_setup_twin_terra/val/accepted.jsonl", [tw("A", xp["pair_id"], "10")])
        write_jsonl(gen / "p_slip_twin_terra/math_pairs.jsonl", [sp])
        write_jsonl(gen / "p_slip_twin_terra/val/accepted.jsonl", [tw("N", sp["pair_id"], "4")])


def run_twin(tmp, **kw):
    v2, gen, tools, rfiles = make_tree(Path(tmp), kw.pop("reviews", ()))
    add_twin_sources(tmp, **kw)
    rows, probs, meta = A.build(v2, tools, None, gen / "platinum/platinum_problems.jsonl", rfiles, gen)
    return {r["item_id"]: r for r in rows}, meta


def test_new_twin_sources_linkage_and_generator():
    with tempfile.TemporaryDirectory() as t:
        by, meta = run_twin(t)
    x = by["A::matched_correct::xm_setup_twin_terra_setup_wrong_xm_setup_terra_s1"]
    w = by["A::setup_wrong::xm_setup_terra_w1"]
    assert x["base_item_id"] == w["item_id"] and x["pair_id"] == w["pair_id"] and x["generator"] == A.TERRA
    assert w["pair_id"] == "A::pair::setup_wrong::xm_setup_terra_s1" and "twin_rejected_partner" not in w["quality_flags"]
    s = by["N::slip_wrong::p_slip_sonnet_w1"]
    t2 = by["N::matched_correct::p_slip_twin_terra_slip_wrong_sonnet1"]
    assert t2["base_item_id"] == s["item_id"] and t2["pair_id"] == s["pair_id"] == "N::pair::slip_wrong::sonnet1"
    assert "twin_rejected_partner" not in s["quality_flags"]            # rejected in p_slip_twin, accepted in the terra source
    assert meta["rep"]["twin_sources_used"]["p_slip_twin_terra"] == 1 and not meta["rep"]["twin_sources_skipped"].get("p_slip_twin_terra")
    assert w["pair_core"] is True and x["pair_core"] is True          # both core (unreviewed does not remove core)
    ids = list(by)
    assert len(ids) == len(set(ids))


def test_missing_twin_source_is_skipped_not_fatal():
    with tempfile.TemporaryDirectory() as t:
        by, meta = run_twin(t, with_terra_accepted=False)
    sk = meta["rep"]["twin_sources_skipped"]
    assert set(sk) == {"xm_setup_twin_terra", "p_slip_twin_terra"} and "missing" in sk["p_slip_twin_terra"]
    # nothing accepted anywhere -> the slip's only pair (p_slip_twin) is rejected there
    assert "twin_rejected_partner" in by["N::slip_wrong::p_slip_sonnet_w1"]["quality_flags"]
    assert by["A::setup_wrong::xm_setup_terra_w1"]["pair_id"] is None


def test_pair_core_rule():
    with tempfile.TemporaryDirectory() as t:
        by, _ = run_twin(t)
        (Path(t) / "b").mkdir()
        by2, _ = run_twin(Path(t) / "b",
                          reviews=[[rv("xm_setup_terra", "A", "setup_wrong", 1, announces_problem=True)]])
    pair = ["A::setup_wrong::xm_setup_terra_w1", "A::matched_correct::xm_setup_twin_terra_setup_wrong_xm_setup_terra_s1"]
    assert all(by[i]["core"] and by[i]["pair_core"] for i in pair)                    # both core
    assert [by2[i]["core"] for i in pair] == [False, False] and not any(by2[i]["pair_core"] for i in pair)
    assert all(r["pair_core"] is False for r in by.values() if r["pair_id"] is None)
    # one member non-core, the other core -> both False
    b3 = {k: dict(v) for k, v in by.items()}
    assert A.finish(b3[pair[0]], ["announces"])["core"] is False


def test_default_review_files_globs_nonempty_merged_math():
    with tempfile.TemporaryDirectory() as t:
        rd = Path(t)
        write_jsonl(rd / "platinum_blind/merged.jsonl", [rv("p_math", "N", "slip_wrong", 1)])
        write_jsonl(rd / "gpt_blind/merged_math.jsonl", [rv("p_math", "N", "slip_wrong", 1)])
        (rd / "gptw_blind").mkdir()
        (rd / "gptw_blind/merged_math.jsonl").write_text("")                              # empty: ignored
        write_jsonl(rd / "gptx_blind/merged_math.jsonl", [rv("xm_setup_twin_terra", "A", "matched_correct", None, pair_id="p")])
        (rd / "other").mkdir()
        files = A.default_review_files(rd)
        rows, used = A.load_reviews(files)
    assert [Path(u).parent.name for u in used] == ["platinum_blind", "gpt_blind", "gptx_blind"] or \
        sorted(Path(u).parent.name for u in used) == ["gpt_blind", "gptx_blind", "platinum_blind"]
    assert len(rows) == 3


def test_bank_carries_pair_fields_for_v21_rows_only():
    from tools import export_for_scoring as X
    r = dict(v2_row(item_id="a", problem_id="p", question="q", gold="1", candidate="c", answer_type="matched_correct",
                    generator="g", generator_kind="model", label_correct=True, final_answer="1", pair_id="p::pair::x",
                    base_item_id="b"), pair_core=True)
    b = X.to_bank_row(r)
    assert (b["pair_id"], b["pair_core"], b["base_item_id"]) == ("p::pair::x", True, "b")
    r2 = {k: v for k, v in r.items() if k != "pair_core"}
    assert "pair_core" not in X.to_bank_row(r2) and "pair_id" not in X.to_bank_row(r2)


def build_with(tmp, doubt=(), reviews=()):
    v2, gen, tools, rfiles = make_tree(Path(tmp), reviews)
    (v2 / "review/manual_flagged_problems.json").write_text(json.dumps({"math_gold_in_doubt": list(doubt), "math_low_concern": []}))
    rows, probs, meta = A.build(v2, tools, None, gen / "platinum/platinum_problems.jsonl", rfiles, gen)
    return {r["item_id"]: r for r in rows}, probs, meta


def test_gold_flag_resolved_on_gold_revised_only():
    with tempfile.TemporaryDirectory() as t:
        by, probs, meta = build_with(t, doubt=["A", "B"])
        rep = A.report(list(by.values()), probs, meta, None)
    for r in by.values():
        if r["problem_id"] == "B":
            assert "manual_flag_gold_resolved_by_platinum" in r["quality_flags"] and "manual_flag_gold" not in r["quality_flags"]
        if r["problem_id"] == "A":
            assert "manual_flag_gold" in r["quality_flags"] and not r["core"]
    assert by["B::nat_correct::n1"]["core"] and by["B::nat_wrong::n2"]["core"]       # informational flag keeps core
    assert rep["n_rows_gold_flag_resolved"] == sum(r["problem_id"] == "B" for r in by.values())


def test_review_matched_by_item_id_takes_precedence():
    # v2.0 item without a generation-folder key: the id-review replaces 'unreviewed' and can announce / disagree
    idrow = rv("claude_blind", "A", "setup_wrong", 1, item_id="A::setup_wrong::w1", announces_problem=True)
    idrow["source"] = "v20"                                   # source is irrelevant when item_id is present
    idpair = rv("x", "A", "matched_correct", None, item_id="A::matched_correct::m_setup")
    with tempfile.TemporaryDirectory() as t:
        by, _, _ = build_with(t, reviews=[[], [idrow, idpair]])
        by0, _, _ = build_with(Path(t) / "z" if (Path(t) / "z").mkdir() is None else t)
    assert "unreviewed" in by0["A::setup_wrong::w1"]["quality_flags"]
    w = by["A::setup_wrong::w1"]
    assert "unreviewed" not in w["quality_flags"] and "announces" in w["quality_flags"]
    tw = by["A::matched_correct::m_setup"]
    assert "unreviewed" not in tw["quality_flags"] and "partner_announces" in tw["quality_flags"]
    # precedence over a key match on a new item: the id row replaces the key row
    key_row = rv("p_math", "N", "slip_wrong", 1, announces_problem=True)
    id_row = rv("p_math", "N", "slip_wrong", 1, item_id="N::slip_wrong::p_math_w1", announces_problem=False)
    idx = A.index_reviews([("haiku", key_row), ("gpt", id_row)])
    assert A.reviews_for(idx, "N::slip_wrong::p_math_w1", ("p_math", "N", "slip_wrong", 1)) == [("gpt", id_row)]
    assert A.reviews_for(idx, "other", ("p_math", "N", "slip_wrong", 1)) == [("haiku", key_row)]


def test_real_v21_items_if_built():
    f = DATASETS / "v2/items/math_v21_items.jsonl"
    if not f.exists():
        print("    (v2.1 not built: skipped)")
        return
    rows = read_jsonl(f)
    ids = [r["item_id"] for r in rows]
    assert len(ids) == len(set(ids))
    assert all(r["core"] == (not (A.CORE_BAD & set(r["quality_flags"]))) for r in rows)
    assert all(r["dataset_version"] == A.VERSION for r in rows)
    probs = A.load_problems(DATASETS / "v2/generation/platinum/platinum_problems.jsonl")
    assert {r["problem_id"] for r in rows} == set(probs)
    assert all(r["gold"] == probs[r["problem_id"]]["gold"] and r["question"] == probs[r["problem_id"]]["question"] for r in rows)
    nat = [r for r in rows if r["answer_type"] in A.NAT_TYPES]
    assert all(r["label_correct"] == A.same_number(r["final_answer"], r["gold"]) and (r["answer_type"] == "nat_correct") == r["label_correct"]
               for r in nat)
    assert len([r for r in rows if r["answer_type"] == "no_solution"]) == 8 * len(probs)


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
