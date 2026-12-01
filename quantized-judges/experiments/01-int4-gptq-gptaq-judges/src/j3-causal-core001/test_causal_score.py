import copy
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for candidate in (CODE / "j3-scale-core001", CODE / "j3-quant-linear001", HERE):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import causal_score as cs
import scale_core as sc
import toy_causal as toy
import oracle_fp64

BINDING = {"CORRECT": [3, 7, 255], "INCORRECT": [5, 9, 12, 255]}
PROMPTS = [[1, 2, 3], [4, 5, 6], [7, 8], [9, 10, 11],
           [12, 13], [14, 15, 16], [17, 18], [19, 20, 21]]


def regularizer(model):
    stored, parents = {}, {}
    for i, m in enumerate([x for x in model.modules() if isinstance(x, toy.ToyQuant)]):
        stored[f"m{i:02d}"] = sc.ste_stored_scale(m.parent, m.a, m.binding)
        parents[f"m{i:02d}"] = m.parent
    return sc.regularizer(stored, parents)


class CausalScoreTest(unittest.TestCase):
    def test_binding_rejections(self):
        cs.validate_binding(BINDING)
        for bad in ({}, {"CORRECT": [1, 2, 3]},
                    {"CORRECT": [1, 2, 3], "INCORRECT": [4, 5, 6, 7]},
                    {"CORRECT": [1, 2, 3], "INCORRECT": [1, 2, 3, 3]},
                    {"CORRECT": [1, 2, 255], "INCORRECT": [3, 4, 5, 6]}):
            with self.assertRaises(ValueError):
                cs.validate_binding(bad)

    def test_alignment_fresh_paths_and_eos(self):
        model = toy.ToyCausal()
        prompt = PROMPTS[0]
        got = cs.score_causal(model, prompt, BINDING)
        self.assertEqual(got["margin"].shape, ())
        self.assertEqual(len(got["correct_logprobs"]), 3)
        self.assertEqual(len(got["incorrect_logprobs"]), 4)
        for name in ("CORRECT", "INCORRECT"):
            cont = BINDING[name]
            ids = prompt + cont[:-1]
            full = model(torch.tensor([ids], dtype=torch.long),
                         torch.ones(1, len(ids), dtype=torch.long),
                         logits_to_keep=None).logits
            pos = torch.arange(len(ids) - len(cont) + 1 - 1,
                               len(ids) - len(cont) + 1 - 1 + len(cont))
            lp = torch.log_softmax(full[0, pos, :].float(), dim=-1)
            want = lp.gather(1, torch.tensor(cont)[:, None]).squeeze(1)
            gotv = got["correct_logprobs" if name == "CORRECT" else "incorrect_logprobs"]
            self.assertTrue(torch.equal(gotv, want))
            self.assertEqual(cont[-1], 255)
        # Deliberately shifted predictor alignment must not compare equal.
        cont = BINDING["CORRECT"]
        ids = prompt + cont[:-1]
        full = model(torch.tensor([ids]), torch.ones(1, len(ids)),
                     logits_to_keep=None).logits
        wrong = torch.log_softmax(full[0, len(prompt) - 2:len(prompt) + 1, :].float(),
                                  dim=-1)
        wrong = wrong.gather(1, torch.tensor(cont)[:, None]).squeeze(1)
        self.assertFalse(torch.equal(got["correct_logprobs"], wrong))
        with self.assertRaises(ValueError):
            cs.validate_binding({"CORRECT": [3, 7, 254],
                                 "INCORRECT": [5, 9, 12, 255]})
        with self.assertRaises(ValueError):
            model(torch.tensor([prompt]), torch.ones(1, len(prompt)),
                  use_cache=True)
        self.assertAlmostEqual(float(got["margin"]),
                               float(got["correct_sum"] - got["incorrect_sum"]), places=6)

    def test_all_fourteen_a_gradients_and_frozen(self):
        model = toy.ToyCausal()
        for p in model.all_a():
            p.data.fill_(0.01)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters()
                  if n == "embed" or ".norm" in n}
        frozen_buf = {n: b.detach().clone() for n, b in model.named_buffers()}
        model.zero_grad(set_to_none=True)
        loss = torch.zeros((), dtype=torch.float32)
        for prompt in PROMPTS:
            loss = loss + cs.margin_loss(cs.score_causal(model, prompt, BINDING)["margin"],
                                         0.5) / 8.0
        loss = loss + 0.001 * regularizer(model)
        loss.backward()
        a = model.all_a()
        self.assertEqual(len(a), 14)
        for p in a:
            self.assertIsNotNone(p.grad)
            self.assertTrue(bool(torch.all(torch.isfinite(p.grad))))
        for n, p in model.named_parameters():
            if n == "embed" or ".norm" in n:
                self.assertTrue(torch.equal(p, frozen[n]))
                self.assertIsNone(p.grad)
        for n, b in model.named_buffers():
            self.assertTrue(torch.equal(b, frozen_buf[n]))

    def test_fp64_manual_vs_dense_full_objective_and_all_a_grads(self):
        for divisor in (1, 32):
            model = toy.ToyCausal(scale_divisor=divisor)
            for p in model.all_a():
                p.data.fill_(0.01)
            mt, mm, ml = oracle_fp64.manual_objective(model)
            dt, dm, dl = oracle_fp64.dense_objective(model)
            self.assertTrue(torch.allclose(mt, dt, rtol=1e-5, atol=1e-6))
            for x, y in zip(mm, dm):
                self.assertTrue(torch.allclose(x, y, rtol=1e-5, atol=1e-6))
            mt.backward()
            dt.backward()
            mods = [m for m in model.modules() if isinstance(m, toy.ToyQuant)]
            self.assertEqual(len(mods), 14)
            for m in mods:
                mg = ml[id(m)][0].grad
                dg = dl[id(m)][0].grad
                self.assertIsNotNone(mg)
                self.assertIsNotNone(dg)
                self.assertTrue(torch.allclose(mg, dg, rtol=1e-5, atol=1e-6))
            if divisor == 32:
                for m in mods:
                    self.assertTrue(bool(torch.all(torch.isfinite(ml[id(m)][0].grad))))
                    self.assertTrue(bool(torch.any(ml[id(m)][0].grad != 0)))

    def test_oracle_stored_regularizer_value_and_gradient_independent(self):
        model = toy.ToyCausal()
        for p in model.all_a():
            p.data.fill_(0.01)
        leaves = {}
        expected_r = 0.0
        expected = {}
        total = 0
        for name, m in sorted(model.named_modules()):
            if not isinstance(m, toy.ToyQuant):
                continue
            a = m.a.detach().double().clone().requires_grad_(True)
            leaves[id(m)] = (a, m.parent.double(), oracle_fp64._codes(m), m.g_idx,
                             m.binding.bounds["L16"].double(),
                             m.binding.bounds["U16"].double())
            p = m.parent.double() * torch.exp(a)
            s16 = torch.maximum(
                torch.minimum(p.to(torch.float16),
                              m.binding.bounds["U16"].to(torch.float16)),
                m.binding.bounds["L16"].to(torch.float16)).double()
            ratio = s16 / m.parent.double()
            expected_r += float(torch.sum(torch.log(ratio) ** 2))
            total += ratio.numel()
            expected[id(m)] = (ratio, p, s16)
        r = oracle_fp64.regularizer_term(model, leaves)
        self.assertAlmostEqual(float(r), 0.001 * expected_r / total, places=12)
        expected = {key: (0.002 / total) * torch.log(ratio) * p / s16
                    for key, (ratio, p, s16) in expected.items()}
        r.backward()
        for name, m in sorted(model.named_modules()):
            if isinstance(m, toy.ToyQuant):
                self.assertTrue(torch.allclose(
                    leaves[id(m)][0].grad, expected[id(m)],
                    rtol=1e-5, atol=1e-6))

    def test_small_scale_contrast_all_fourteen_nonzero(self):
        model = toy.ToyCausal(scale_divisor=32)
        for p in model.all_a():
            p.data.fill_(0.01)
        model.zero_grad(set_to_none=True)
        total = torch.zeros((), dtype=torch.float32)
        for prompt in PROMPTS:
            total = total + cs.margin_loss(
                cs.score_causal(model, prompt, BINDING)["margin"], 0.5) / 8.0
        (total + 0.001 * regularizer(model)).backward()
        for p in model.all_a():
            self.assertIsNotNone(p.grad)
            self.assertTrue(bool(torch.all(torch.isfinite(p.grad))))
            self.assertTrue(bool(torch.any(p.grad != 0)))

    def test_checkpointed_and_microbatch_gradients(self):
        model = toy.ToyCausal()
        for p in model.all_a():
            p.data.fill_(0.01)
        model.zero_grad(set_to_none=True)
        base_margins = []
        for prompt in PROMPTS:
            margin = cs.score_causal(model, prompt, BINDING)["margin"]
            base_margins.append(margin.detach().clone())
            cs.margin_loss(margin, 0.5).div(8.0).backward()
        (0.001 * regularizer(model)).backward()
        base = [p.grad.detach().clone() for p in model.all_a()]
        base_calls = model.layer_calls

        model2 = toy.ToyCausal()
        for p in model2.all_a():
            p.data.fill_(0.01)
        model2.zero_grad(set_to_none=True)
        check_margins = []
        for prompt in PROMPTS:
            margin = cs.score_causal(model2, prompt, BINDING, checkpoint=True)["margin"]
            check_margins.append(margin.detach().clone())
            cs.margin_loss(margin, 0.5).div(8.0).backward()
        (0.001 * regularizer(model2)).backward()
        self.assertEqual(len(base), 14)
        self.assertEqual(len(base_margins), 8)
        self.assertEqual(len(check_margins), 8)
        for mx, my in zip(base_margins, check_margins):
            self.assertTrue(torch.equal(mx, my))
        for x, y in zip(base, [p.grad for p in model2.all_a()]):
            self.assertTrue(torch.allclose(x, y, rtol=1e-5, atol=1e-6))
        self.assertEqual(base_calls, 8 * 2 * 2)
        self.assertEqual(model2.layer_calls, 64)

        model3 = toy.ToyCausal()
        for p in model3.all_a():
            p.data.fill_(0.01)
        model3.zero_grad(set_to_none=True)
        accum = [torch.zeros_like(p) for p in model3.all_a()]
        for prompt in PROMPTS:
            model3.zero_grad(set_to_none=True)
            cs.margin_loss(cs.score_causal(model3, prompt, BINDING)["margin"],
                           0.5).div(8.0).backward()
            for dst, p in zip(accum, model3.all_a()):
                dst.add_(p.grad)
        model3.zero_grad(set_to_none=True)
        (0.001 * regularizer(model3)).backward()
        for x, dst, p in zip(base, accum, model3.all_a()):
            want = dst + p.grad
            self.assertTrue(torch.allclose(x, want, rtol=1e-5, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
