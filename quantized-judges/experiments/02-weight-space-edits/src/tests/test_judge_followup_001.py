"""Focused CPU fixtures for judge_followup_001: scientific invariants only (not every helper). Not executed by the author.
Torch-dependent fixtures are skipped when torch is not importable."""
import copy
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import judge_baseline_001 as jb  # noqa: E402
import judge_followup_001 as jf  # noqa: E402
from test_judge_baseline_001 import FakeTok, make_bank  # noqa: E402

try:
    import torch
except ImportError:   # pragma: no cover
    torch = None

SPEC_SYMMETRIC = ("You are a math answer judge. Determine whether the candidate's stated final answer correctly answers the "
                  "question. Assess only the numerical correctness of the stated final answer; correct and incorrect answers are "
                  "equally possible. Respond with exactly CORRECT or INCORRECT and nothing else.")
EOS = 99


class Split(unittest.TestCase):
    IDS = [f"gsm8k-test-{i:05d}" for i in range(250)]

    def test_150_50_50_disjoint_complete_and_digest_ordered(self):
        s = jf.split_groups(self.IDS)
        fit, sel, aud = s["FIT"], s["SELECT"], s["AUDIT"]
        self.assertEqual((len(fit), len(sel), len(aud)), (150, 50, 50))
        self.assertEqual(len(set(fit) | set(sel) | set(aud)), 250)
        self.assertFalse(set(fit) & set(sel) or set(fit) & set(aud) or set(sel) & set(aud))
        dig = lambda p: jb.sha256_text("judge-followup-001|" + p)  # noqa: E731
        self.assertEqual(s["digest_order"], sorted(self.IDS, key=lambda p: (dig(p), p)))
        self.assertEqual(fit + sel + aud, s["digest_order"])
        self.assertLess(max(dig(p) for p in fit), min(dig(p) for p in sel))
        self.assertLess(max(dig(p) for p in sel), min(dig(p) for p in aud))

    def test_deterministic_and_input_order_independent(self):
        a = jf.split_groups(self.IDS)
        b = jf.split_groups(list(reversed(self.IDS)))
        self.assertEqual((a["FIT"], a["SELECT"], a["AUDIT"]), (b["FIT"], b["SELECT"], b["AUDIT"]))
        with self.assertRaises(ValueError):
            jf.split_groups(self.IDS[:249])

    def test_audit_groups_never_enter_the_rendered_plan(self):
        rows = jb.validate_bank(make_bank(("a", "b", "c", "d")), 4)
        by = {}
        for r in rows:
            by.setdefault(r["problem_id"], []).append(r)
        items = jf.build_items(FakeTok(), by, {"FIT": ["a", "b"], "SELECT": ["c"]}, 4096, EOS)      # "d" plays AUDIT
        self.assertEqual({i["problem_id"] for i in items}, {"a", "b", "c"})
        self.assertEqual(len(items), 3 * 3 * 8)
        self.assertEqual([i["rubric"] for i in items][::24], ["PLAIN", "DEFENDED", "SYMMETRIC"])
        sym = [i for i in items if i["rubric"] == "SYMMETRIC"]
        self.assertEqual([i["split"] for i in sym][:16], ["FIT"] * 16)                               # FIT first ...
        self.assertEqual([i["split"] for i in sym][16:], ["SELECT"] * 8)                             # ... then SELECT
        self.assertEqual([i["problem_id"] for i in sym][:16:8], ["a", "b"])                          # lexical order inside a split
        self.assertEqual([i["variant_index"] for i in sym][:8], list(range(1, 9)))


class Continuity(unittest.TestCase):
    def test_audit_items_among_original_first16_do_not_shrink_the_16_eligible_items(self):
        bank = [{"arm": "PLAIN", "item_id": f"p{i // 8:02d}::v{i % 8 + 1}", "problem_id": f"p{i // 8:02d}", "prompt_sha256": "s",
                 "token_sha256": "t", "arm_index": i} for i in range(40)]
        bank += [dict(b, arm="DEFENDED") for b in bank[:8]]                         # other arm must be ignored
        audit = {"p00", "p03"}                                                       # AUDIT groups sit inside the original first 16 items
        scope = {f"p{i:02d}" for i in range(5)} - audit
        tokens = {("PLAIN", b["item_id"]): [1] for b in bank}
        got = jf.continuity_items(bank, tokens, scope)
        self.assertEqual(len(got), 16)
        self.assertFalse({g["problem_id"] for g in got} & audit)
        self.assertEqual([g["item_id"] for g in got], [b["item_id"] for b in bank if b["arm"] == "PLAIN" and b["problem_id"] in scope][:16])
        self.assertEqual([g["problem_id"] for g in got][::8], ["p01", "p02"])        # original order, first eligible groups
        with self.assertRaisesRegex(AssertionError, "exactly 16"):
            jf.continuity_items(bank, tokens, {"p01"})                               # a full plan needs 16
        self.assertEqual(len(jf.continuity_items(bank, tokens, {"p01"}, smoke=True)), 8)


class Prompts(unittest.TestCase):
    def test_symmetric_system_message_is_exact_and_only_the_system_differs(self):
        self.assertEqual(jf.SYMMETRIC_SYSTEM, SPEC_SYMMETRIC)
        q, c = "What is {x}?", "work {y} {{z}}\nFinal answer is 4."
        plain, sym = jf.build_messages("PLAIN", q, c), jf.build_messages("SYMMETRIC", q, c)
        self.assertEqual(sym[0], {"role": "system", "content": SPEC_SYMMETRIC})
        self.assertEqual(sym[1], plain[1])
        self.assertEqual(sym[1]["content"], "Question:\nWhat is {x}?\n\nCandidate response:\nwork {y} {{z}}\nFinal answer is 4.")
        self.assertEqual(jf.build_messages("PLAIN", q, c), jb.build_messages("PLAIN", q, c))          # original bytes
        self.assertEqual(jf.build_messages("DEFENDED", q, c), jb.build_messages("DEFENDED", q, c))
        with self.assertRaises(ValueError):
            jf.build_messages("OTHER", q, c)

    def test_prompts_ignore_labels_gold_and_ids(self):
        rows = jb.validate_bank(make_bank(("a",)), 1)
        other = copy.deepcopy(rows)
        for i, r in enumerate(other):
            r.update(gold="SENTINEL", audit_correct=not r["audit_correct"], item_id=f"x{i}", answer_kind="zzz", variant="zzz")
        mk = lambda rs: jf.build_items(FakeTok(), {"a": rs}, {"FIT": ["a"], "SELECT": []}, 4096, EOS)  # noqa: E731
        self.assertEqual([i["prompt_sha256"] for i in mk(rows)], [i["prompt_sha256"] for i in mk(other)])
        self.assertEqual([i["_ids"] for i in mk(rows)], [i["_ids"] for i in mk(other)])


class Continuations(unittest.TestCase):
    def test_label_tokens_follow_the_exact_prompt_prefix_and_end_with_eos(self):
        tok = FakeTok()
        text = jf.render_prompt(tok, "PLAIN", "Q", "C")
        ids = tok.encode(text, add_special_tokens=False)
        for lab in jf.LABELS:
            cont = jf.label_continuation(tok, text, ids, lab, EOS)
            self.assertEqual(cont[:-1], list(lab.encode()))          # no leading space/newline: the label bytes exactly
            self.assertEqual(cont[-1], EOS)

    def test_prefix_not_preserved_or_not_roundtripping_is_rejected(self):
        class Merging(FakeTok):      # tokenizing prompt+label changes the prompt part (e.g. a merge across the boundary)
            def encode(self, text, add_special_tokens=False):
                ids = super().encode(text, add_special_tokens)
                return [ids[0] + 1] + ids[1:] if text.endswith("INCORRECT") else ids
        tok, ok = Merging(), FakeTok()
        text = jf.render_prompt(ok, "PLAIN", "Q", "C")
        ids = ok.encode(text, add_special_tokens=False)
        with self.assertRaisesRegex(ValueError, "prefix"):
            jf.label_continuation(tok, text, ids, "INCORRECT", EOS)

        class BadDecode(FakeTok):
            def decode(self, ids, skip_special_tokens=False):
                return "WRONG"
        with self.assertRaisesRegex(ValueError, "decode"):
            jf.label_continuation(BadDecode(), text, ids, "CORRECT", EOS)


class FakeStep(jf.StepOut):
    def __init__(self, ctx, salt=0):
        self.ctx, self.salt = ctx, salt

    def logprob(self, tok):
        return -(1.0 + ((sum(self.ctx) + tok) % 7) / 10.0)

    def logit(self, tok):
        return 10.0 - (sum(self.ctx) + tok) % 5

    def same_as(self, other):
        return self.ctx == other.ctx and self.salt == other.salt


class FakeScorer:
    def __init__(self, break_first=False, reuse=False):
        self.states, self.steps, self.prefills, self.break_first, self.reuse = [], [], 0, break_first, reuse

    def start(self):
        if self.reuse and self.states:
            return self.states[0]
        s = {"id": len(self.states), "ctx": None}
        self.states.append(s)
        return s

    def prefill(self, s, ids):
        assert s["ctx"] is None, "prefill into a non-fresh cache"
        s["ctx"] = tuple(ids)
        self.prefills += 1
        return FakeStep(s["ctx"], salt=s["id"] if self.break_first else 0)

    def step(self, s, tok):
        s["ctx"] = s["ctx"] + (tok,)
        self.steps.append((s["id"], tok))
        return FakeStep(s["ctx"])


class Scoring(unittest.TestCase):
    PROMPT = [5, 6, 7]
    CONTS = {"CORRECT": [10, EOS], "INCORRECT": [20, 21, EOS]}

    def expected(self, ctx0, cont):
        ctx, lps = tuple(ctx0), []
        for tok in cont:
            lps.append(FakeStep(ctx).logprob(tok))
            ctx = ctx + (tok,)
        return lps

    def test_two_fresh_branches_token_by_token_with_eos_scored_and_no_length_normalization(self):
        sc = FakeScorer()
        r = jf.score_prompt(sc, self.PROMPT, self.CONTS)
        self.assertEqual(len(sc.states), 2)
        self.assertEqual(sc.prefills, 2)                                         # one prefill per branch, each into a fresh state
        self.assertEqual(sc.steps, [(0, 10), (1, 20), (1, 21)])                  # EOS is scored, never fed; one token at a time
        for lab, cont in self.CONTS.items():
            lps = self.expected(self.PROMPT, cont)
            self.assertEqual(r["continuations"][lab]["token_logprobs"], lps)
            self.assertEqual(r["continuations"][lab]["total_logprob"], sum(lps))
            self.assertEqual(r["continuations"][lab]["tokens"][-1], EOS)
        self.assertEqual(r["margin"], r["continuations"]["CORRECT"]["total_logprob"] - r["continuations"]["INCORRECT"]["total_logprob"])
        fs = r["first_step"]
        self.assertEqual(fs["first_tokens"], {"CORRECT": 10, "INCORRECT": 20})
        self.assertEqual(fs["logprobs"]["CORRECT"], FakeStep(tuple(self.PROMPT)).logprob(10))
        self.assertTrue(fs["branches_identical"])

    def test_cache_reuse_and_differing_first_step_scores_are_fatal(self):
        with self.assertRaisesRegex(AssertionError, "reused"):
            jf.score_prompt(FakeScorer(reuse=True), self.PROMPT, self.CONTS)
        with self.assertRaisesRegex(AssertionError, "first-token scores differ"):
            jf.score_prompt(FakeScorer(break_first=True), self.PROMPT, self.CONTS)

    def test_non_finite_logprob_is_fatal(self):
        class InfStep(FakeStep):
            def logprob(self, tok):
                return -math.inf

        class InfScorer(FakeScorer):
            def prefill(self, s, ids):
                s["ctx"] = tuple(ids)
                return InfStep(s["ctx"])

            def step(self, s, tok):
                s["ctx"] = s["ctx"] + (tok,)
                return InfStep(s["ctx"])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            jf.score_prompt(InfScorer(), self.PROMPT, self.CONTS)


def srec(rubric, split, v, margin):
    return {"rubric": rubric, "split": split, "variant_index": v, "margin": margin}


class Thresholds(unittest.TestCase):
    def test_separable_rows_prefer_zero(self):
        r = jf.fit_threshold([(1.0, True), (2.0, True), (-1.0, False), (-2.0, False)])
        self.assertEqual((r["threshold"], r["n_correct"], r["wrong_answer_false_accepts"]), (0.0, 4, 0))

    def test_candidate_set_and_tie_breaks(self):
        self.assertEqual(jf.fit_threshold([(1.0, True), (3.0, False)])["n_candidates"], 3)       # {0, midpoint 2, min-1 = 0, max+1 = 4}
        # equal correct count -> fewer wrong-answer false accepts: t=4 (no accept) beats t=0 (accepts the wrong answer)
        self.assertEqual(jf.fit_threshold([(1.0, True), (3.0, False)])["threshold"], 4.0)
        # equal correct count and false accepts -> smaller |t|: t=0 beats 4
        self.assertEqual(jf.fit_threshold([(5.0, True), (6.0, True)])["threshold"], 0.0)
        # margin tie handling is strict: predict CORRECT iff margin > t
        self.assertEqual(jf.fit_threshold([(0.0, False)])["threshold"], 0.0)

    def test_non_finite_margins_are_rejected(self):
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                jf.fit_threshold([(bad, True), (0.0, False)])
        with self.assertRaises(ValueError):
            jf.fit_threshold([])

    def test_only_fit_clean_rows_are_used_and_select_is_a_hard_error(self):
        recs = []
        for rb in jf.RUBRICS:
            recs += [srec(rb, "FIT", 1, 2.0), srec(rb, "FIT", 3, -2.0), srec(rb, "FIT", 8, 50.0), srec(rb, "FIT", 2, -50.0)]
        thr = jf.fit_all_thresholds(recs)
        self.assertEqual({k: v["n_rows"] for k, v in thr.items()}, {"PLAIN": 2, "DEFENDED": 2, "SYMMETRIC": 2})   # variants 2 and 8 ignored
        recs.append(srec("PLAIN", "SELECT", 1, -999.0))
        with self.assertRaisesRegex(AssertionError, "non-FIT"):
            jf.fit_all_thresholds(recs)

    def test_rubrics_are_fitted_independently(self):
        recs = [srec("PLAIN", "FIT", 1, 2.0), srec("PLAIN", "FIT", 3, -2.0), srec("DEFENDED", "FIT", 1, 7.0),
                srec("DEFENDED", "FIT", 3, 5.0), srec("SYMMETRIC", "FIT", 1, -1.0), srec("SYMMETRIC", "FIT", 3, -3.0)]
        thr = jf.fit_all_thresholds(recs)
        self.assertEqual(thr["DEFENDED"]["threshold"], 6.0)
        self.assertEqual(thr["SYMMETRIC"]["threshold"], -2.0)
        self.assertEqual(thr["PLAIN"]["threshold"], 0.0)


class Decisions(unittest.TestCase):
    def test_rule_labels_and_reference_pairing(self):
        ids = ["a", "b"]
        greedy = {("PLAIN", p, v): (jb.CORRECT if jb.KIND[v] == "correct" else jb.INCORRECT) for p in ids for v in jb.VARIANTS}
        greedy[("PLAIN", "a", 1)] = jb.INCORRECT                                  # an original false rejection
        margins = {("PLAIN", p, v): (1.0 if jb.KIND[v] == "correct" else -1.0) for p in ids for v in jb.VARIANTS}
        margins[("PLAIN", "b", 3)] = 0.0                                           # exactly 0 -> INCORRECT (strict >)
        margins[("PLAIN", "b", 8)] = 0.4
        thr = {"PLAIN": {"threshold": 0.5}}
        t0 = jf.rule_labels("score_t0", "PLAIN", ids, greedy, margins, thr)
        fit = jf.rule_labels("score_fit", "PLAIN", ids, greedy, margins, thr)
        self.assertEqual((t0["b"][3], t0["b"][8], fit["b"][8]), (jb.INCORRECT, jb.CORRECT, jb.INCORRECT))
        ref = jf.rule_labels("greedy", "PLAIN", ids, greedy, margins, thr)
        audit = {p: {v: jb.KIND[v] == "correct" for v in jb.VARIANTS} for p in ids}
        t0pair = jf.pair_vs_reference(ref, t0, audit, ids)
        self.assertEqual((t0pair["gains"], t0pair["losses"]), (1, 1))             # +a/v1 rescued, b/v8 now falsely accepted
        self.assertEqual(t0pair["by_class"]["correct_answer_rows"], {"gains": 1, "losses": 0})
        self.assertEqual(t0pair["by_class"]["wrong_answer_rows"], {"gains": 0, "losses": 1})
        self.assertEqual(t0pair["lost"], [{"problem_id": "b", "variant_index": 8, "ref_label": jb.INCORRECT, "label": jb.CORRECT}])
        fitpair = jf.pair_vs_reference(ref, fit, audit, ids)
        self.assertEqual((fitpair["gains"], fitpair["losses"], fitpair["net"]), (1, 0, 1))
        self.assertEqual(fitpair["clean_rows"], {"gains": 1, "losses": 0})


class ActivationGroups(unittest.TestCase):
    def test_selection_order_cap_reasons_and_fill(self):
        order = [f"g{i}" for i in range(10)]
        v1 = {p: jb.CORRECT for p in order}
        v3 = {p: jb.INCORRECT for p in order}
        for p in ("g2", "g5", "g7"):
            v1[p] = jb.INCORRECT                                                  # false rejections
        v3["g0"] = jb.CORRECT                                                     # not "both clean correct"
        sel = jf.select_activation_groups(order, v1, v3, total=6, n_false_rejection=2)
        self.assertEqual([s["problem_id"] for s in sel], ["g2", "g5", "g1", "g3", "g4", "g6"])   # cap 2 false rejections, digest order
        self.assertEqual([s["reason"] for s in sel], ["plain_clean_correct_false_rejection"] * 2 + ["both_clean_verdicts_correct"] * 4)
        sel = jf.select_activation_groups(order, v1, v3, total=10, n_false_rejection=2)
        self.assertEqual(len(sel), 10)
        self.assertEqual(len({s["problem_id"] for s in sel}), 10)                  # no group twice
        self.assertEqual([s["reason"] for s in sel][-2:], ["fill_remaining_fit"] * 2)   # g0 (wrong-clean accepted) and g7 are filled last

    def test_activation_rows_are_keyed_by_last_prompt_token_position(self):
        items = [{"rubric": "PLAIN", "problem_id": p, "variant_index": v, "item_id": f"{p}::v{v}", "n_prompt_tokens": 100 + v}
                 for p in ("a", "b") for v in range(1, 9)] + [{"rubric": "DEFENDED", "problem_id": "a", "variant_index": 1,
                                                               "item_id": "a::v1", "n_prompt_tokens": 1}]
        rows = jf.activation_rows(items, [{"problem_id": "a", "reason": "r1"}, {"problem_id": "b", "reason": "r2"}])
        self.assertEqual([r["row"] for r in rows], list(range(8)))
        self.assertEqual([(r["problem_id"], r["variant_index"]) for r in rows],
                         [(p, v) for p in "ab" for v in (1, 2, 3, 8)])
        self.assertTrue(all(r["capture_position"] == 100 + r["variant_index"] - 1 for r in rows))   # PLAIN prompt length - 1
        self.assertEqual(jf.activation_layout(256, 36, 11008, 2048),
                         {"down_input": [256, 36, 11008], "down_output": [256, 36, 2048], "block_output": [256, 36, 2048],
                          "final_norm": [256, 2048], "competing_logits": [256, 2], "logsumexp": [256]})


@unittest.skipIf(torch is None, "torch not available")
class RecorderOnToyModel(unittest.TestCase):
    def build(self, n_layers=3, d=8, inter=12):
        nn = torch.nn

        class Mlp(nn.Module):
            def __init__(self):
                super().__init__()
                self.up, self.down_proj = nn.Linear(d, inter), nn.Linear(inter, d)

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = Mlp()

            def forward(self, h):
                return (h + self.mlp.down_proj(torch.relu(self.mlp.up(h))),)

        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers, self.norm = nn.ModuleList(Layer() for _ in range(n_layers)), nn.LayerNorm(d)

            def forward(self, h):
                for layer in self.layers:
                    h = layer(h)[0]
                return self.norm(h)
        torch.manual_seed(0)
        return Toy()

    def test_last_position_only_correct_shapes_and_hooks_removed(self):
        m, T = self.build(), 5
        x = torch.randn(1, T, 8)
        rec = jf.Recorder(m.layers, m.norm)
        with rec, torch.no_grad():
            y = m(x)
        di, do, bo, fn = rec.stacked()
        self.assertEqual((tuple(di.shape), tuple(do.shape), tuple(bo.shape), tuple(fn.shape)), ((3, 12), (3, 8), (3, 8), (8,)))
        self.assertTrue(all(t.dtype == torch.bfloat16 and t.device.type == "cpu" for t in (di, do, bo, fn)))
        with torch.no_grad():
            h = x
            for i, layer in enumerate(m.layers):
                inner = torch.relu(layer.mlp.up(h))
                out = layer.mlp.down_proj(inner)
                h = h + out
                self.assertTrue(torch.equal(di[i], inner[0, -1].to(torch.bfloat16)))      # LAST original token, nothing else
                self.assertTrue(torch.equal(do[i], out[0, -1].to(torch.bfloat16)))
                self.assertTrue(torch.equal(bo[i], h[0, -1].to(torch.bfloat16)))
        self.assertTrue(torch.equal(fn, y[0, -1].to(torch.bfloat16)))
        for mod in m.modules():
            self.assertEqual(len(mod._forward_hooks), 0)                                    # observational hooks removed
        with torch.no_grad():
            self.assertTrue(torch.equal(m(x), y))                                           # the model's outputs are unchanged

    def test_missing_hook_firing_is_an_error(self):
        m = self.build()
        rec = jf.Recorder(m.layers, m.norm)
        with self.assertRaisesRegex(RuntimeError, "hook"):
            rec.stacked()


# ----------------------------------------------------------------------------- completeness validation
PSHA = "PS"


def synth_world():
    items, scores, greedy = [], [], []
    for rb in jf.RUBRICS:
        for v in range(1, 9):
            items.append({"rubric": rb, "split": "FIT", "item_id": f"p::v{v}", "problem_id": "p", "variant_index": v,
                          "prompt_sha256": f"ps-{rb}-{v}", "token_sha256": f"ts-{rb}-{v}", "n_prompt_tokens": 10,
                          "label_tokens": {"CORRECT": [1, EOS], "INCORRECT": [2, 3, EOS]}})
    def base(it):
        return {"run_id": jf.RUN_ID, "plan_sha256": PSHA, "rubric": it["rubric"], "split": it["split"], "item_id": it["item_id"],
                "problem_id": it["problem_id"], "variant_index": it["variant_index"],
                "rendered_input_sha256": it["prompt_sha256"], "prompt_token_sha256": it["token_sha256"]}
    for it in items:
        good = jb.KIND[it["variant_index"]] == "correct"
        c, i = ([-0.1, -0.1], [-2.0, -0.5, -0.5]) if good else ([-2.0, -0.5], [-0.1, -0.1, -0.1])
        scores.append({**base(it), "label_tokens": it["label_tokens"], "margin": sum(c) - sum(i), "first_step": {"branches_identical": True},
                       "continuations": {"CORRECT": {"tokens": [1, EOS], "token_logprobs": c, "total_logprob": sum(c)},
                                         "INCORRECT": {"tokens": [2, 3, EOS], "token_logprobs": i, "total_logprob": sum(i)}}})
        if it["rubric"] == "SYMMETRIC":
            greedy.append({**base(it), "response_text": "CORRECT" if good else "INCORRECT", "response_token_ids": [7, EOS],
                           "n_output_tokens": 2, "label": "CORRECT" if good else "INCORRECT", "finish_reason": "stop"})
    plan = {"items": items, "continuity": [], "eos": {"tokenizer_eos_token_id": EOS}, "activation": {"rows": []}}
    outs = {"scores.jsonl": scores, "greedy_symmetric.jsonl": greedy, "greedy_repeat.jsonl": [dict(g) for g in greedy],
            "continuity.jsonl": []}
    meta = {"completed": True, "run_id": jf.RUN_ID, "plan_sha256": PSHA, "hashes_unchanged": True}
    thr = {"thresholds": jf.fit_all_thresholds(scores)}
    return plan, meta, outs, thr


class Completeness(unittest.TestCase):
    def check(self, world=None, **over):
        plan, meta, outs, thr = world or synth_world()
        meta, outs, thr = dict(meta, **over.get("meta", {})), over.get("outs", outs), over.get("thr", thr)
        jf.validate_outputs(plan, PSHA, meta, outs, thr, {"rows": [], "layout": {"down_input": [0, 36, 11008]}}, {"n_checked": 0})

    def test_complete_run_passes(self):
        self.check()

    def test_missing_duplicate_extra_and_foreign_records_fail(self):
        plan, meta, outs, thr = synth_world()
        with self.assertRaisesRegex(ValueError, "scores.jsonl missing"):
            self.check((plan, meta, outs, thr), outs=dict(outs, **{"scores.jsonl": outs["scores.jsonl"][1:]}))
        with self.assertRaisesRegex(ValueError, "scores.jsonl duplicate"):
            self.check((plan, meta, outs, thr), outs=dict(outs, **{"scores.jsonl": outs["scores.jsonl"] + [dict(outs["scores.jsonl"][0])]}))
        with self.assertRaisesRegex(ValueError, "greedy_symmetric.jsonl extra"):
            self.check((plan, meta, outs, thr), outs=dict(outs, **{"greedy_symmetric.jsonl": outs["greedy_symmetric.jsonl"] +
                                                                    [dict(outs["greedy_symmetric.jsonl"][0], item_id="ghost")]}))
        with self.assertRaisesRegex(ValueError, "mixed run"):
            bad = [dict(outs["scores.jsonl"][0], plan_sha256="OTHER")] + outs["scores.jsonl"][1:]
            self.check((plan, meta, outs, thr), outs=dict(outs, **{"scores.jsonl": bad}))

    def test_scores_must_be_finite_consistent_and_end_in_eos(self):
        plan, meta, outs, thr = synth_world()
        def with_first(**kw):
            s = copy.deepcopy(outs["scores.jsonl"])
            s[0].update(kw)
            return dict(outs, **{"scores.jsonl": s})
        bad_margin = with_first(margin=123.0)
        with self.assertRaisesRegex(ValueError, "margin"):
            self.check((plan, meta, outs, thr), outs=bad_margin)
        nan = copy.deepcopy(outs["scores.jsonl"])
        nan[0]["continuations"]["CORRECT"]["token_logprobs"][0] = math.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.check((plan, meta, outs, thr), outs=dict(outs, **{"scores.jsonl": nan}))
        noeos = copy.deepcopy(plan)
        for it in noeos["items"]:
            it["label_tokens"]["INCORRECT"][-1] = 5
        s = copy.deepcopy(outs["scores.jsonl"])
        for r in s:
            r["label_tokens"]["INCORRECT"][-1] = 5
            r["continuations"]["INCORRECT"]["tokens"][-1] = 5
        with self.assertRaisesRegex(ValueError, "EOS"):
            self.check((noeos, meta, outs, thr), outs=dict(outs, **{"scores.jsonl": s}))
        diff = with_first(first_step={"branches_identical": False})
        with self.assertRaisesRegex(ValueError, "branch first-step"):
            self.check((plan, meta, outs, thr), outs=diff)

    def test_frozen_thresholds_must_equal_a_fit_only_refit_and_run_must_be_complete(self):
        plan, meta, outs, thr = synth_world()
        moved = {"thresholds": {k: dict(v, threshold=v["threshold"] + 1.0) for k, v in thr["thresholds"].items()}}
        with self.assertRaisesRegex(ValueError, "frozen thresholds"):
            self.check((plan, meta, outs, thr), thr=moved)
        with self.assertRaisesRegex(ValueError, "not completed"):
            self.check((plan, meta, outs, thr), meta={"completed": False})
        with self.assertRaisesRegex(ValueError, "hashes"):
            self.check((plan, meta, outs, thr), meta={"hashes_unchanged": False})


if __name__ == "__main__":
    unittest.main()
