"""CPU fixtures for causal_restoration_001 (synthetic tensors/records only; no vLLM, no model files). Not executed by the author."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import canonical_gptq as cg  # noqa: E402
import causal_restoration_001 as cr  # noqa: E402
from common import sha256_ids  # noqa: E402

F = torch.nn.functional


class FakeMod(torch.nn.Module):
    bias = None


class RowArithmetic(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(6, 16, generator=g).bfloat16()
        self.out = torch.randn(6, 8, generator=g).bfloat16()
        self.wq = torch.randn(8, 16, generator=g).bfloat16()
        self.wb = torch.randn(8, 16, generator=g).bfloat16()
        self.row = 3

    def test_native_and_sham_are_bit_identical_and_record_hashes(self):
        for arm in ("NATIVE", "SHAM"):
            new, info = cr.apply_arm(self.x, self.out, self.row, arm)
            self.assertTrue(torch.equal(new, self.out))
            self.assertEqual(info["x_sha256"], cr.row_sha(self.x[self.row]))
        self.assertFalse(info["row_changed"])
        self.assertEqual(info["y_new_sha256"], info["y_native_sha256"])
        self.assertIsNot(new, self.out)   # SHAM returns a clone, not the original tensor

    def test_dense_and_restore_change_exactly_one_row_with_matched_op(self):
        d, di = cr.apply_arm(self.x, self.out, self.row, "DENSE_Q", self.wq)
        r, ri = cr.apply_arm(self.x, self.out, self.row, "RESTORE_BF16", self.wb)
        for new, w in ((d, self.wq), (r, self.wb)):
            other = [i for i in range(6) if i != self.row]
            self.assertTrue(torch.equal(new[other], self.out[other]))               # every other row byte-identical
            self.assertTrue(torch.equal(new[self.row], F.linear(self.x[self.row:self.row + 1], w)[0]))
            self.assertEqual(new.dtype, torch.bfloat16)
        self.assertFalse(torch.equal(d[self.row], r[self.row]))
        # same weight in both arms => identical result: the weight tensor is the ONLY difference between the arms
        r2, _ = cr.apply_arm(self.x, self.out, self.row, "RESTORE_BF16", self.wq)
        self.assertTrue(torch.equal(r2, d))
        self.assertTrue(di["other_rows_identical"] and ri["row_changed"])
        self.assertTrue(torch.equal(self.out, self.out.clone()))                   # input output tensor not mutated

    def test_dtype_discipline(self):
        with self.assertRaises(AssertionError):
            cr.apply_arm(self.x, self.out, self.row, "DENSE_Q", self.wq.float())
        with self.assertRaises(AssertionError):
            cr.apply_arm(self.x.float(), self.out, self.row, "DENSE_Q", self.wq)
        with self.assertRaises(ValueError):
            cr.apply_arm(self.x, self.out, self.row, "BOGUS", self.wq)

    def test_hook_preserves_tuple_structure_and_asserts_single_prefill_and_no_bias(self):
        st = {"calls": 0, "rec": None}
        hook = cr.make_row_hook(st, self.row, 6, "RESTORE_BF16", self.wb)
        res = hook(FakeMod(), (self.x,), (self.out, None))
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 2)
        self.assertIsNone(res[1])
        self.assertFalse(torch.equal(res[0][self.row], self.out[self.row]))
        self.assertIsNone(hook(FakeMod(), (self.x,), (self.out, None)))   # a second call is never modified...
        self.assertEqual(st["calls"], 2)                                  # ...but is visible to the caller's assertion
        bare = cr.make_row_hook({"calls": 0, "rec": None}, self.row, 6, "SHAM")(FakeMod(), (self.x,), self.out)
        self.assertIsInstance(bare, torch.Tensor)                          # bare-tensor convention preserved
        native = cr.make_row_hook({"calls": 0, "rec": None}, self.row, 6, "NATIVE")
        self.assertIsNone(native(FakeMod(), (self.x,), (self.out, None)))
        with self.assertRaises(AssertionError):                            # unexpected token count
            cr.make_row_hook({"calls": 0, "rec": None}, self.row, 7, "SHAM")(FakeMod(), (self.x,), (self.out, None))
        with self.assertRaises(AssertionError):                            # bias returned
            cr.make_row_hook({"calls": 0, "rec": None}, self.row, 6, "SHAM")(FakeMod(), (self.x,), (self.out, self.out[0]))
        biased = FakeMod()
        biased.bias = torch.zeros(8)
        with self.assertRaises(AssertionError):                            # module has a bias
            cr.make_row_hook({"calls": 0, "rec": None}, self.row, 6, "SHAM")(biased, (self.x,), (self.out, None))

    def test_runtime_bf16_weight_dtype_path(self):
        g = torch.Generator().manual_seed(1)
        k, n, groups = 32, 16, 4
        codes = torch.randint(0, 16, (k, n), dtype=torch.uint8, generator=g)
        scales = (torch.rand(groups, n, generator=g) * 0.0123 + 0.00123).to(torch.float16)
        g_idx = (torch.arange(k) // 8).to(torch.int32)
        zeros = torch.full((groups, n), 8, dtype=torch.int16)
        w = cr.runtime_bf16_weight(codes, scales, zeros, g_idx)
        self.assertEqual((w.dtype, tuple(w.shape)), (torch.bfloat16, (n, k)))
        s_bf = scales.to(torch.bfloat16).float()                 # stored scales cast to runtime BF16 FIRST
        manual = torch.empty(n, k)
        for o in range(n):
            for j in range(k):
                manual[o, j] = s_bf[int(g_idx[j]), o] * (float(codes[j, o]) - 8.0)   # FP32 product
        self.assertTrue(torch.equal(w, manual.to(torch.bfloat16)))              # then the matrix is cast to BF16
        raw = cg.dequantize_oj(codes, scales.float(), zeros, g_idx).to(torch.bfloat16)
        self.assertFalse(torch.equal(w, raw))                                    # differs from the raw-fp16-scale path

    def test_entry_digest_is_bit_exact(self):
        lp = lambda v, r: SimpleNamespace(logprob=v, rank=r)  # noqa: E731
        a = {1: lp(-0.5, 1), 2: lp(-1.0, 2)}
        b = {1: lp(-0.5, 1), 2: lp(-1.0, 2)}
        c = {1: lp(-0.5, 1), 2: lp(float(torch.tensor(-1.0).nextafter(torch.tensor(-2.0))), 2)}
        self.assertEqual(cr.entry_digest(a), cr.entry_digest(b))
        self.assertNotEqual(cr.entry_digest(a), cr.entry_digest(c))


def fake_plan():
    ids = {111: list(range(100, 110)), 222: list(range(200, 210))}
    plan = {"examples": [], "rows": []}
    for n, grp in ((111, "T"), (222, "G")):
        plan["examples"].append({"id": f"gsm8k-main-train-{n}", "group": grp, "token_ids": ids[n],
                                 "token_ids_sha256": sha256_ids(ids[n])})
    ident = "gsm8k-main-train-111"
    plan["rows"].append({"row": 0, "example_id": ident, "kind": "numeric", "predictor_position": 4, "target_position": 5,
                         "teacher_token_id": 105, "teacher_token": "3",
                         "wrong_token": {"status": "aligned_comparator", "wrong_token_id": 99, "common_prefix_tokens": 5}})
    plan["rows"].append({"row": 1, "example_id": ident, "kind": "marker_probe", "predictor_position": 2, "target_position": 3,
                         "teacher_token_id": 103, "teacher_token": "####", "wrong_token": None})
    for k, pos in enumerate((6, 8)):
        plan["rows"].append({"row": 2 + k, "example_id": "gsm8k-main-train-222", "kind": "numeric",
                             "predictor_position": pos - 1, "target_position": pos, "teacher_token_id": 200 + pos,
                             "teacher_token": "7", "wrong_token": None})
    lp = {"records": [{"row": r["row"], "teacher_token_id": r["teacher_token_id"], "top10": []} for r in plan["rows"]]}
    lp["records"][2]["top10"] = [{"token_id": 206, "logprob": -0.1}, {"token_id": 55, "logprob": -2.0},
                                 {"token_id": 44, "logprob": -2.0}, {"token_id": 33, "logprob": -5.0}]
    lp["records"][3]["top10"] = [{"token_id": 77, "logprob": -0.3}, {"token_id": 208, "logprob": -0.4}]
    return plan, lp


class ProbeFreeze(unittest.TestCase):
    KW = dict(targets={111: 5}, guard_numbers=[222], expect_guard_rows=2)

    def test_full_original_sequence_and_positions_are_preserved(self):
        plan, lp = fake_plan()
        m = cr.build_probes(plan, lp, **self.KW)
        self.assertEqual(len(m["probes"]), 3)
        t = m["probes"][0]
        self.assertEqual((t["predictor_position"], t["target_position"], t["comparator_token_id"], t["teacher_token_id"]),
                         (4, 5, 99, 105))
        seq = m["sequences"]["gsm8k-main-train-111"]
        self.assertEqual(seq["token_ids"], list(range(100, 110)))                  # NOT truncated at p
        self.assertEqual(seq["token_ids"][t["target_position"]], t["teacher_token_id"])
        self.assertEqual(seq["token_ids_sha256"], sha256_ids(seq["token_ids"]))
        self.assertEqual(m["max_sequence_tokens_observed"], 10)
        self.assertNotIn("marker_probe", {p["probe_id"] for p in m["probes"]})
        self.assertEqual([p["target_position"] for p in m["probes"] if p["group"] == "G"], [6, 8])   # all guard numeric rows

    def test_guard_comparator_is_top_non_correct_with_token_id_tiebreak(self):
        plan, lp = fake_plan()
        g = [p for p in cr.build_probes(plan, lp, **self.KW)["probes"] if p["group"] == "G"]
        self.assertEqual(g[0]["comparator_token_id"], 44)   # -2.0 tie between 55 and 44 -> smaller id; correct token 206 skipped
        self.assertEqual(g[1]["comparator_token_id"], 77)
        self.assertEqual(g[0]["comparator_source"], "int4_stored_top_non_correct")

    def test_spec_violations_are_rejected(self):
        for mutate, kw in (
            (lambda p, l: p["rows"][0]["wrong_token"].update(status="divergent_prefix"), {}),
            (lambda p, l: p["rows"][0]["wrong_token"].update(common_prefix_tokens=4), {}),
            (lambda p, l: p["rows"][0].update(teacher_token="4"), {}),
            (lambda p, l: p["rows"][0]["wrong_token"].update(wrong_token_id=105), {}),
            (lambda p, l: p["examples"][0].update(token_ids_sha256="0" * 64), {}),
            (lambda p, l: l["records"][3].update(teacher_token_id=1), {}),
            (lambda p, l: None, {"max_tokens": 9}),
            (lambda p, l: None, {"expect_guard_rows": 3}),
            (lambda p, l: None, {"targets": {111: 7}}),
        ):
            plan, lp = fake_plan()
            mutate(plan, lp)
            with self.assertRaises((AssertionError, KeyError)):
                cr.build_probes(plan, lp, **{**self.KW, **kw})

    def test_comparator_query_changes_only_token_p(self):
        ids = list(range(100, 110))
        q = cr.comparator_sequence(ids, 5, 99)
        self.assertEqual(len(q), len(ids))
        self.assertEqual(q[:5], ids[:5])                       # identical earlier prefix
        self.assertEqual(q[6:], ids[6:])                       # later teacher tokens unchanged
        self.assertEqual([i for i, (a, b) in enumerate(zip(ids, q)) if a != b], [5])
        self.assertEqual(ids, list(range(100, 110)))           # original not mutated
        with self.assertRaises(ValueError):
            cr.comparator_sequence(ids, 5, 105)
        with self.assertRaises(ValueError):
            cr.comparator_sequence(ids, 10, 1)


T, C, O = 10, 20, 30
LAY = [24]


def make_rec(pass_no, pid, arm, layer, top, tlp, digest, group="T", comp=None, x="x", y="y", y_new=None, consistent=None):
    d = {"teacher_logprob": tlp, "teacher_rank_vocab": 1,
         "top10": [{"token_id": i, "logprob": lp, "rank_vocab": k + 1} for k, (i, lp) in enumerate(top)]}
    if arm == "NATIVE":
        loc = {str(L): {"x_sha256": x, "y_native_sha256": y} for L in LAY}
    else:
        loc = {str(layer): {"x_sha256": x, "y_native_sha256": y, "y_new_sha256": y_new or "ynew-" + arm,
                            "other_rows_identical": True}}
    c = comp if comp is not None else {"token_id": C, "source": "main_entry", "logprob": dict(top).get(C), "query_consistent": consistent}
    return {"kind": "main", "pass": pass_no, "probe_id": pid, "arm": arm, "layer": layer, "group": group,
            "teacher_token_id": T, "decision": d, "entry_digest": digest, "locality": loc, "comparator": c}


NATIVE_WRONG = ([(C, -0.5), (T, -1.0), (O, -3.0)], -1.0)
RESTORED = ([(T, -0.2), (C, -1.5), (O, -3.0)], -0.2)
DENSE_WRONG = ([(C, -0.6), (T, -1.1), (O, -3.0)], -1.1)
GUARD_OK = ([(T, -0.2), (C, -2.0), (O, -3.0)], -0.2)


def set_for(pass_no, pid, native=NATIVE_WRONG, sham=None, dense=DENSE_WRONG, restore=RESTORED, group="T", **kw):
    sham = sham or native
    rec = lambda arm, spec, dig, layer=24, **k: make_rec(pass_no, pid, arm, layer, spec[0], spec[1], dig, group=group, **k)  # noqa: E731
    return [rec("NATIVE", native, "dN", None), rec("SHAM", sham, kw.get("sham_digest", "dN"), y_new="y"),
            rec("DENSE_Q", dense, kw.get(f"dense_digest{pass_no}", "dD"), x=kw.get("dense_x", "x")),
            rec("RESTORE_BF16", restore, kw.get(f"restore_digest{pass_no}", "dR"),
                consistent=kw.get("restore_consistent"), comp=kw.get(f"restore_comp{pass_no}"))]


def bf16_rec(pid, correct=True):
    top = [(T, -0.1), (C, -2.0)] if correct else [(C, -0.1), (T, -2.0)]
    r = make_rec(1, pid, "BF16_NATIVE", None, top, dict(top)[T], "b")
    return r


PROBES = {"probes": [{"probe_id": "t:1", "group": "T"}, {"probe_id": "g:1", "group": "G"}]}


def summarize(student, bf16=None, probes=PROBES):
    return cr.build_summary(probes, student, bf16 if bf16 is not None else [bf16_rec("t:1")], layers=LAY)


def full_student(**kw):
    s = set_for(1, "t:1", **kw) + set_for(2, "t:1", **kw)
    gn = kw.pop("guard_native", GUARD_OK)
    s += set_for(1, "g:1", native=gn, sham=gn, dense=GUARD_OK, restore=kw.pop("guard_restore", GUARD_OK), group="G")
    return s


class GoRules(unittest.TestCase):
    def test_valid_reproduced_rescue_makes_component_eligible(self):
        s = summarize(full_student())
        c = s["components"][24]
        self.assertEqual((c["valid_reproduced_rescues"], c["rescued_targets"]), (1, ["t:1"]))
        self.assertTrue(c["eligible_for_next_stage"])
        self.assertEqual(s["eligible_layers"], [24])
        self.assertEqual(c["targets"]["t:1"]["label"], "valid_reproduced_local_rescue")

    def test_sham_failure_excludes_rescue(self):
        s = summarize(full_student(sham_digest="different"))
        self.assertEqual(s["components"][24]["valid_reproduced_rescues"], 0)
        self.assertFalse(s["components"][24]["eligible_for_next_stage"])

    def test_dense_control_rescue_is_confounded_not_a_weight_restoration(self):
        s = summarize(full_student(dense=RESTORED))
        t = s["components"][24]["targets"]["t:1"]
        self.assertTrue(t["pass1"]["kernel_rounding_confounded"])
        self.assertEqual(t["label"], "kernel_rounding_confounded")
        self.assertFalse(s["components"][24]["eligible_for_next_stage"])

    def test_nonreproducible_second_pass_excludes(self):
        s = summarize(full_student(restore_digest2="dR2"))
        t = s["components"][24]["targets"]["t:1"]
        self.assertTrue(t["pass1"]["valid"] and t["pass2"]["valid"])
        self.assertFalse(t["probability_identical_across_passes"])
        self.assertEqual(s["components"][24]["valid_reproduced_rescues"], 0)

    def test_input_inequality_or_inconsistent_comparator_query_invalidates(self):
        self.assertEqual(summarize(full_student(dense_x="other"))["components"][24]["valid_reproduced_rescues"], 0)
        self.assertEqual(summarize(full_student(restore_consistent=False))["components"][24]["valid_reproduced_rescues"], 0)

    def test_bf16_no_longer_correct_flags_target_invalid(self):
        s = summarize(full_student(), bf16=[bf16_rec("t:1", correct=False)])
        self.assertFalse(s["targets"]["t:1"]["bf16_valid_for_go"])
        self.assertEqual(s["components"][24]["valid_reproduced_rescues"], 0)

    def test_guard_losing_correct_top1_blocks_eligibility_but_is_reported(self):
        broken = ([(C, -0.2), (T, -1.0), (O, -3.0)], -1.0)
        s = summarize(full_student(guard_restore=broken))
        c = s["components"][24]
        self.assertEqual(c["valid_reproduced_rescues"], 1)
        self.assertEqual(c["guards_lost_correct_top1"], ["g:1"])
        self.assertFalse(c["eligible_for_next_stage"])
        self.assertAlmostEqual(s["guards"]["24/g:1"]["restore_minus_native_teacher_logprob"], -0.8)
        self.assertEqual(c["worst_guard_restore_margin_vs_alt"], s["guards"]["24/g:1"]["restore"]["margin_vs_alt"])

    def test_guard_native_now_wrong_is_baseline_unverified_not_preservation(self):
        wrong = ([(C, -0.2), (T, -1.0), (O, -3.0)], -1.0)         # a guard that was correct in the original packet, wrong now
        s = summarize(full_student(guard_native=wrong))
        c = s["components"][24]
        self.assertEqual(c["valid_reproduced_rescues"], 1)         # the target rescue itself is untouched
        self.assertEqual(c["guards_native_now_wrong"], ["g:1"])
        self.assertTrue(c["guard_baseline_unverified"])
        self.assertEqual(c["guards_lost_correct_top1"], [])        # NOT reported as preservation or as a loss: unverified
        self.assertFalse(c["eligible_for_next_stage"])
        self.assertEqual(s["eligible_layers"], [])
        self.assertIn("guards are never replaced", s["guard_baseline_note"])
        ok = summarize(full_student())["components"][24]
        self.assertEqual((ok["guards_native_now_wrong"], ok["guard_baseline_unverified"]), ([], False))

    def test_unverified_guard_locality_blocks_eligibility(self):
        s = full_student()
        for r in s:
            if r["probe_id"] == "g:1" and r["arm"] == "DENSE_Q":
                r["locality"]["24"]["x_sha256"] = "changed"
        self.assertEqual(summarize(s)["components"][24]["guards_unverified"], ["g:1"])
        self.assertFalse(summarize(s)["eligible_layers"])

    def test_unique_top1_tie_and_unmeasured_comparator(self):
        tie = ([(T, -0.2), (C, -0.2), (O, -3.0)], -0.2)          # correct token ties with the comparator
        v = cr.view(make_rec(1, "t:1", "RESTORE_BF16", 24, tie[0], tie[1], "d"))
        self.assertTrue(v["correct_top1"])
        self.assertFalse(v["correct_unique_top1"])
        self.assertEqual(summarize(full_student(restore=tie))["components"][24]["valid_reproduced_rescues"], 0)
        unmeasured = {"token_id": C, "source": "unmeasured", "logprob": None, "query_consistent": None}
        top = [(T, -0.2), (O, -3.0)]                              # comparator absent from top10 and never queried
        r = make_rec(1, "t:1", "RESTORE_BF16", 24, top, -0.2, "d", comp=unmeasured)
        self.assertIsNone(cr.view(r)["margin_vs_comparator"])
        e = {"views": {"restore": cr.view(r)}, "sham_ok": True, "inputs_equal": True, "locality_ok": True,
             "comparator_queries_consistent": True}
        e["views"].update(native={"correct_top1": False}, dense={"correct_top1": False})
        self.assertFalse(cr.rescue_flags(e, {"correct_top1": True})["restore_rescue"])   # exact-margin criterion unmet

    def test_dense_changes_on_guards_are_reported(self):
        s = full_student()
        for r in s:
            if r["probe_id"] == "g:1" and r["arm"] == "DENSE_Q":
                r["decision"]["top10"] = [{"token_id": C, "logprob": -0.2, "rank_vocab": 1}, {"token_id": T, "logprob": -1.0, "rank_vocab": 2}]
                r["decision"]["teacher_logprob"] = -1.0
        self.assertEqual(summarize(s)["components"][24]["dense_control_changes"], ["g:1"])
        self.assertTrue(summarize(s)["components"][24]["eligible_for_next_stage"])   # dense moves are reported, not gating


EXT_RESTORE = ([(T, -0.2), (O, -3.0)], -0.2)   # comparator C is OUTSIDE the main top10 -> measured by a separate query


def ext(lp, rank=50, ok=True):
    return {"token_id": C, "source": "comparator_query", "logprob": lp, "rank_vocab": rank, "query_consistent": ok}


class ExternalComparatorRepeat(unittest.TestCase):
    def run_pair(self, c1, c2):
        s = summarize(full_student(restore=EXT_RESTORE, restore_comp1=c1, restore_comp2=c2))
        return s["components"][24]["targets"]["t:1"], s["components"][24]["valid_reproduced_rescues"]

    def test_identical_external_comparator_repeats_and_rescues(self):
        t, n = self.run_pair(ext(-4.0), ext(-4.0))
        self.assertEqual(n, 1)
        self.assertTrue(t["comparator_identical_across_passes"] and t["probability_identical_across_passes"])
        self.assertAlmostEqual(t["margin_vs_comparator_pass1"]["restore"], 3.8)

    def test_altered_external_comparator_logprob_breaks_reproduction_though_main_digest_matches(self):
        t, n = self.run_pair(ext(-4.0), ext(-4.1))
        self.assertTrue(t["entry_digests_identical_across_passes"])      # the main-entry digest alone would pass
        self.assertFalse(t["comparator_identical_across_passes"])
        self.assertFalse(t["probability_identical_across_passes"])
        self.assertTrue(t["pass1"]["valid"] and t["pass2"]["valid"])    # both passes individually valid
        self.assertEqual((n, t["label"]), (0, "nonreproducible_or_invalid"))

    def test_changed_external_query_digest_blocks_exact_repeat_though_main_digest_is_unchanged(self):
        q = lambda p, d: {"kind": "comparator_query", "pass": p, "probe_id": "t:1", "arm": "RESTORE_BF16",  # noqa: E731
                          "layer": 24, "entry_digest": d}
        base = full_student(restore=EXT_RESTORE, restore_comp1=ext(-4.0), restore_comp2=ext(-4.0))
        same = summarize(base + [q(1, "qd"), q(2, "qd")])["components"][24]
        self.assertEqual(same["valid_reproduced_rescues"], 1)
        s = summarize(base + [q(1, "qd"), q(2, "qd-changed")])["components"][24]
        t = s["targets"]["t:1"]
        self.assertTrue(t["entry_digests_identical_across_passes"])      # main digests alone match
        self.assertFalse(t["probability_identical_across_passes"])
        self.assertFalse(t["comparator_identical_across_passes"])
        self.assertTrue(t["pass1"]["valid"] and t["pass2"]["valid"])
        self.assertEqual((s["valid_reproduced_rescues"], t["label"]), (0, "nonreproducible_or_invalid"))

    def test_altered_rank_or_consistency_or_source_breaks_reproduction(self):
        for c2 in (ext(-4.0, rank=51), ext(-4.0, ok=False),
                   {"token_id": C, "source": "main_entry", "logprob": -4.0, "rank_vocab": 50, "query_consistent": None}):
            self.assertEqual(self.run_pair(ext(-4.0), c2)[1], 0)


def _mk(k, phase="student", kind="main"):
    p, pid, arm, L = k
    return {"run_id": cr.RUN_ID, "phase": phase, "kind": kind, "pass": p, "probe_id": pid, "arm": arm, "layer": L}


def _bf(pid, phase="bf16", kind="main"):
    return {"run_id": cr.RUN_ID, "phase": phase, "kind": kind, "pass": 1, "probe_id": pid, "arm": "BF16_NATIVE", "layer": None}


_DEL = object()   # in an override dict: delete this key from the default meta


def good_meta(recs, **over):
    """Default meta consistent with the records: completed, hashes, and resource counters equal to the actual counts."""
    m = {"completed": True, "probes_sha256": "H", "run_id": cr.RUN_ID, "script_sha256": "S", "evaluate_py_sha256": "E",
         "resources": {"student_requests": sum(r["kind"] == "main" for r in recs),
                       "comparator_query_requests": sum(r["kind"] == "comparator_query" for r in recs)}}
    for k, v in over.items():
        if v is _DEL:
            m.pop(k, None)
        else:
            m[k] = v
    return m


def sourced(main, src="comparator_query"):
    return dict(main, comparator={"source": src})


class RunIntegrity(unittest.TestCase):
    def logs(self):
        es, eb = cr.expected_main_keys(PROBES, LAY)
        return [_mk(k) for k in sorted(es, key=str)], [_bf(p) for p in sorted(eb)]

    def with_query(self, s, key=(1, "t:1", "RESTORE_BF16", 24)):
        """s with the main at `key` marked comparator_query-sourced, plus its single partner query record."""
        s = [sourced(r) if (r["pass"], r["probe_id"], r["arm"], r["layer"]) == key else r for r in s]
        return s + [_mk(key, kind="comparator_query")]

    def check(self, student=None, bf16=None, smeta=None, bmeta=None, sha="H"):
        """smeta/bmeta are OVERRIDES merged onto a default meta that matches the supplied records."""
        s0, b0 = self.logs()
        s, b = s0 if student is None else student, b0 if bf16 is None else bf16
        return cr.validate_run_integrity(PROBES, s, b, good_meta(s, **(smeta or {})), good_meta(b, **(bmeta or {})), sha,
                                         layers=LAY)

    def test_frozen_design_has_888_student_and_20_bf16_main_keys(self):
        probes = {"probes": [{"probe_id": f"t{i}", "group": "T"} for i in range(4)] +
                  [{"probe_id": f"g{i}", "group": "G"} for i in range(16)]}
        es, eb = cr.expected_main_keys(probes)
        self.assertEqual((len(es), len(eb)), (888, 20))
        self.assertEqual(sum(k[0] == 1 for k in es), 740)
        self.assertEqual(sum(k[0] == 2 for k in es), 148)

    def test_complete_run_passes_and_comparator_queries_are_not_main_keys(self):
        s, b = self.logs()
        out = self.check()
        self.assertEqual((out["student_main"], out["bf16_main"]), (12, 2))
        self.assertEqual(self.check(student=self.with_query(s))["student_comparator_queries"], 1)

    def test_missing_duplicate_and_extra_main_keys_rejected(self):
        s, b = self.logs()
        with self.assertRaisesRegex(ValueError, "student missing"):
            self.check(student=s[1:])
        with self.assertRaisesRegex(ValueError, "student duplicate"):
            self.check(student=s + [dict(s[0])])
        with self.assertRaisesRegex(ValueError, "student extra"):
            self.check(student=s + [_mk((1, "zzz", "SHAM", 24))])
        with self.assertRaisesRegex(ValueError, "student extra"):
            self.check(student=s + [_mk((1, "t:1", "SHAM", 99))])
        with self.assertRaisesRegex(ValueError, "student extra"):
            self.check(student=s + [_mk((2, "g:1", "NATIVE", None))])      # guards must not appear in pass 2
        with self.assertRaisesRegex(ValueError, "bf16 missing"):
            self.check(bf16=b[1:])
        with self.assertRaisesRegex(ValueError, "bf16 duplicate"):
            self.check(bf16=b + [dict(b[0])])
        with self.assertRaisesRegex(ValueError, "bf16 extra"):
            self.check(bf16=b + [_bf("zzz")])

    def test_mixed_phase_or_run_id_rejected(self):
        s, b = self.logs()
        bad_s = [dict(s[0], phase="bf16")] + s[1:]
        with self.assertRaisesRegex(ValueError, "phase"):
            self.check(student=bad_s)
        with self.assertRaisesRegex(ValueError, "phase"):
            self.check(bf16=[dict(b[0], phase="student")] + b[1:])
        with self.assertRaisesRegex(ValueError, "run_id"):
            self.check(student=[dict(s[0], run_id="other")] + s[1:])

    def test_orphan_or_duplicate_comparator_queries_rejected(self):
        s, b = self.logs()
        q = _mk((1, "t:1", "RESTORE_BF16", 24), kind="comparator_query")
        with self.assertRaisesRegex(ValueError, "duplicate comparator_query"):
            self.check(student=self.with_query(s) + [dict(q)])
        orphan = _mk((2, "g:1", "SHAM", 24), kind="comparator_query")   # no such main request exists
        with self.assertRaisesRegex(ValueError, "without a main"):
            self.check(student=s + [orphan])

    def test_meta_must_be_completed_and_bound_to_the_actual_probes_file(self):
        with self.assertRaisesRegex(ValueError, "student_meta.completed"):
            self.check(smeta={"completed": False})
        with self.assertRaisesRegex(ValueError, "bf16_meta.completed"):
            self.check(bmeta={"completed": False})
        with self.assertRaisesRegex(ValueError, "bf16_meta.completed"):
            self.check(bmeta={"completed": _DEL})                                  # key absent
        with self.assertRaisesRegex(ValueError, "student_meta.probes_sha256"):
            self.check(smeta={"probes_sha256": "other"})
        with self.assertRaisesRegex(ValueError, "bf16_meta.probes_sha256"):
            self.check(bmeta={"probes_sha256": "other"})
        with self.assertRaisesRegex(ValueError, "probes_sha256"):
            self.check(sha="not-the-file-hash")
        with self.assertRaisesRegex(ValueError, "bf16_meta.run_id"):
            self.check(bmeta={"run_id": "x"})

    def test_script_and_evaluate_hashes_must_be_nonempty_and_equal_across_captures(self):
        for field in ("script_sha256", "evaluate_py_sha256"):
            with self.assertRaisesRegex(ValueError, f"{field} empty or different"):
                self.check(bmeta={field: "other"})                  # differs between student and bf16
            with self.assertRaisesRegex(ValueError, f"{field} empty or different"):
                self.check(smeta={field: ""}, bmeta={field: ""})    # equal but empty
            with self.assertRaisesRegex(ValueError, f"{field} empty or different"):
                self.check(smeta={field: _DEL}, bmeta={field: _DEL})   # absent in both

    def test_recorded_resource_counts_must_match_actual_main_and_query_records(self):
        s, b = self.logs()
        with self.assertRaisesRegex(ValueError, "student_meta.resources.student_requests 13 != 12"):
            self.check(smeta={"resources": {"student_requests": 13, "comparator_query_requests": 0}})
        with self.assertRaisesRegex(ValueError, "bf16_meta.resources.student_requests"):
            self.check(bmeta={"resources": {"student_requests": 1, "comparator_query_requests": 0}})
        with self.assertRaisesRegex(ValueError, "student_meta.resources.comparator_query_requests 0 != 1"):
            self.check(student=self.with_query(s), smeta={"resources": {"student_requests": 12, "comparator_query_requests": 0}})
        with self.assertRaisesRegex(ValueError, "student_meta.resources"):
            self.check(smeta={"resources": _DEL})
        # matching counts including one query: passes
        self.assertEqual(self.check(student=self.with_query(s))["student_comparator_queries"], 1)

    def test_comparator_query_partner_rule_is_two_sided(self):
        s, b = self.logs()
        key = (1, "t:1", "RESTORE_BF16", 24)
        marked_only = [sourced(r) if (r["pass"], r["probe_id"], r["arm"], r["layer"]) == key else r for r in s]
        with self.assertRaisesRegex(ValueError, "lack their single query partner"):
            self.check(student=marked_only)                         # source says query was needed, no query record
        with self.assertRaisesRegex(ValueError, "whose main is not comparator_query-sourced"):
            self.check(student=s + [_mk(key, kind="comparator_query")])   # main says main_entry/absent, query exists
        main_entry = [sourced(r, "main_entry") if (r["pass"], r["probe_id"], r["arm"], r["layer"]) == key else r for r in s]
        with self.assertRaisesRegex(ValueError, "whose main is not comparator_query-sourced"):
            self.check(student=main_entry + [_mk(key, kind="comparator_query")])
        # same rule on the BF16 side
        bq = [sourced(r) if r["probe_id"] == "t:1" else r for r in b]
        with self.assertRaisesRegex(ValueError, "bf16: .*lack their single query partner"):
            self.check(bf16=bq)
        self.assertEqual(self.check(bf16=bq + [_bf("t:1", kind="comparator_query")])["bf16_comparator_queries"], 1)


if __name__ == "__main__":
    unittest.main()
