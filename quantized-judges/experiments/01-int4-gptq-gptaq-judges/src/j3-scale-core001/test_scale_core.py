import hashlib
import json
import math
import unittest

import torch

import scale_core as s


def parent(*values):
    return torch.tensor(values, dtype=torch.float16).reshape(1, -1)


class BoundsProjectionTest(unittest.TestCase):
    def test_exact_19_20_21_20_and_adjacent(self):
        p = parent(20.0, 20.0)
        b = s.make_bounds(p)
        self.assertTrue(torch.equal(b["L16"], parent(19.0, 19.0)))
        self.assertTrue(torch.equal(b["U16"], parent(21.0, 21.0)))
        self.assertTrue(torch.allclose(b["alo"], torch.log(torch.tensor([0.95, 0.95]))))
        self.assertTrue(torch.allclose(b["ahi"], torch.log(torch.tensor([1.05, 1.05]))))
        self.assertFalse(bool(torch.all(20.0 * torch.nextafter(
            b["L16"], torch.tensor(-float("inf"), dtype=torch.float16)).double()
            >= 19.0 * p.double())))
        self.assertFalse(bool(torch.all(20.0 * torch.nextafter(
            b["U16"], torch.tensor(float("inf"), dtype=torch.float16)).double()
            <= 21.0 * p.double())))
        self.assertTrue(torch.equal(b["a0"], torch.zeros_like(p, dtype=torch.float32)))
        with self.assertRaises(ValueError):
            s.validate_bounds(p, s.make_bounds(parent(21.0, 21.0)))
        with self.assertRaises(ValueError):
            s.project_scale(p, torch.zeros_like(p, dtype=torch.float32),
                            s.make_bounds(parent(21.0, 21.0)))
        bind = s.make_bound_binding(p)
        self.assertTrue(torch.equal(s.project_scale(
            p, torch.zeros_like(p, dtype=torch.float32), bind)["stored_fp16"], p))
        with self.assertRaises(ValueError):
            s.project_scale(parent(2.0, 2.0),
                            torch.zeros((1, 2), dtype=torch.float32), bind)
        bad = s.make_bounds(p)
        bad["a0"] = torch.ones_like(bad["a0"])
        with self.assertRaises(ValueError):
            s.validate_bounds(p, bad)

    def test_subnormal_max_and_invalid_parents(self):
        lo = torch.nextafter(torch.tensor(0.0, dtype=torch.float16),
                             torch.tensor(float("inf"), dtype=torch.float16))
        for p in (lo.reshape(1, 1), torch.tensor([[torch.finfo(torch.float16).max]],
                                                 dtype=torch.float16)):
            b = s.make_bounds(p)
            self.assertTrue(bool(torch.all(b["L16"] > 0)))
            self.assertTrue(bool(torch.all(torch.isfinite(b["L16"]))))
            self.assertTrue(bool(torch.all(torch.isfinite(b["U16"]))))
        for bad in (torch.tensor([[0.0]], dtype=torch.float16),
                    torch.tensor([[float("nan")]], dtype=torch.float16),
                    torch.tensor([[1.0]], dtype=torch.float32)):
            with self.assertRaises(ValueError):
                s.make_bounds(bad)

    def test_projection_rounding_and_ste_gradient(self):
        p = parent(1.0, 2.0)
        b = s.make_bounds(p)
        a = torch.zeros_like(p, dtype=torch.float32)
        out = s.project_scale(p, a, b)
        self.assertTrue(torch.equal(out["stored_fp16"], p))
        self.assertTrue(torch.equal(out["effective_fp32"],
                                    p.to(torch.bfloat16).to(torch.float32)))
        a2 = torch.tensor([[0.04, -0.04]], dtype=torch.float32, requires_grad=True)
        eff = s.ste_effective_scale(p, a2, b)
        prop = p.to(torch.float32) * torch.exp(a2)
        explicit = prop.to(torch.float16)
        explicit = torch.maximum(torch.minimum(explicit, b["U16"]), b["L16"])
        self.assertTrue(torch.equal(eff.view(torch.int32),
                                    explicit.to(torch.bfloat16).to(torch.float32).view(torch.int32)))
        eff.sum().backward()
        self.assertTrue(torch.equal(a2.grad, prop))
        near = torch.tensor([[math.log(1.00395), math.log(1.00390625)]],
                            dtype=torch.float32)
        direct = (p.to(torch.float32) * torch.exp(near)).to(torch.bfloat16).to(torch.float32)
        double = s.project_scale(p, near, b)["effective_fp32"]
        self.assertFalse(torch.equal(double[0, 0], direct[0, 0]))
        self.assertEqual(float(double[0, 0]), 1.0)
        tiny = torch.tensor([[1e-6, -1e-6]], dtype=torch.float32)
        self.assertTrue(torch.equal(s.clamp_latent(tiny, b), tiny))

    def test_regularizer_gradient_and_bound_no_mask(self):
        p = parent(1.0, 2.0)
        b = s.make_bounds(p)
        a = torch.tensor([[0.04, -0.04]], dtype=torch.float32, requires_grad=True)
        stored = s.ste_stored_scale(p, a, b)
        r = s.regularizer({"x": stored}, {"x": p})
        r.backward()
        prop = p.to(torch.float32) * torch.exp(a)
        want = (2.0 / 2.0) * torch.log(stored / p.to(torch.float32)) * (prop / stored)
        self.assertTrue(torch.allclose(a.grad, want, rtol=0, atol=1e-7))
        self.assertAlmostEqual(s.regularizer_fp64({"x": stored.detach()}, {"x": p}),
                               float(r.detach()), places=7)
        a_bound = b["ahi"].clone().requires_grad_(True)
        stored_bound = s.ste_stored_scale(p, a_bound, b)
        self.assertTrue(torch.equal(stored_bound, b["U16"].to(torch.float32)))
        s.regularizer({"x": stored_bound}, {"x": p}).backward()
        self.assertTrue(bool(torch.all(a_bound.grad != 0)))


class AdamTest(unittest.TestCase):
    def setUp(self):
        self.p = parent(20.0, 20.0)
        self.b = {"x": s.make_bounds(self.p)}
        self.a = {"x": torch.tensor([[0.01, -0.02]], dtype=torch.float32)}
        self.m = {"x": torch.tensor([[0.1, -0.2]], dtype=torch.float32)}
        self.v = {"x": torch.tensor([[0.3, 0.4]], dtype=torch.float32)}
        self.g = {"x": torch.tensor([[0.5, -0.7]], dtype=torch.float32)}

    def test_exact_formula_and_moments_unchanged(self):
        out = s.adam_coherence_step(self.a, self.m, self.v, self.g, 1,
                                    "C_ADAM_0001", self.b)
        c1 = torch.tensor(1.0 - 0.9 ** 1, dtype=torch.float32)
        c2 = torch.tensor(1.0 - 0.999 ** 1, dtype=torch.float32)
        m = 0.9 * self.m["x"] + 0.1 * self.g["x"]
        v = 0.999 * self.v["x"] + 0.001 * (self.g["x"] * self.g["x"])
        u = (m / c1) / (torch.sqrt(v / c2) + s.EPS32)
        want_a = torch.maximum(torch.minimum(self.a["x"] - 1e-4 * u,
                                             self.b["x"]["ahi"]), self.b["x"]["alo"])
        self.assertTrue(torch.equal(out["m"]["x"], m))
        self.assertTrue(torch.equal(out["v"]["x"], v))
        self.assertTrue(torch.equal(out["U"]["x"], u))
        self.assertTrue(torch.equal(out["a"]["x"], want_a))
        self.assertTrue(torch.equal(self.m["x"], torch.tensor([[0.1, -0.2]])))
        self.assertFalse(out["a"]["x"].requires_grad)
        with self.assertRaises(ValueError):
            s.adam_coherence_step(self.a, self.m, self.v,
                                  {"x": torch.full_like(self.g["x"], 1e20)},
                                  1, "C_ADAM_0001", self.b)
        with self.assertRaises(ValueError):
            s.adam_coherence_step(self.a, self.m,
                                  {"x": -self.v["x"]}, self.g,
                                  1, "C_ADAM_0001", self.b)

    def test_coherence_projection_and_alphas(self):
        additive = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        self.assertTrue(torch.allclose(s.coherence_projection(additive), additive))
        u = torch.tensor([[1.0, 2.0], [4.0, 8.0]], dtype=torch.float32)
        p = s.coherence_projection(u)
        self.assertFalse(torch.allclose(p, u))
        self.assertTrue(torch.allclose(s.coherence_projection(p), p))
        for alpha in (0.25, 0.50, 0.75):
            d = (1.0 - alpha) * u + alpha * p
            self.assertFalse(torch.allclose(d, u))
        for pid in s.PROGRAMS:
            out = s.adam_coherence_step(self.a, self.m, self.v, self.g, 1, pid, self.b)
            self.assertEqual(out["alpha"], s.PROGRAMS[pid][1])
            self.assertTrue(torch.equal(out["P"]["x"],
                                        s.coherence_projection(out["U"]["x"])))
        with self.assertRaises(ValueError):
            s.adam_coherence_step(self.a, self.m, self.v, self.g, 1, "UNKNOWN", self.b)

    def test_programs_and_bounds(self):
        self.assertEqual(s.PROGRAMS["C_ADAM_0001"][0], 1e-4)
        self.assertEqual(s.PROGRAMS["C_ADAM_0003"][0], 3e-4)
        self.assertEqual(s.PROGRAMS["C_ADAM_0010"][0], 1e-3)
        high = {"x": torch.full_like(self.a["x"], 10.0)}
        out = s.adam_coherence_step(high, self.m, self.v, self.g, 256,
                                    "C_ADAM_0010", self.b)
        self.assertTrue(bool(torch.all(out["a"]["x"] <= self.b["x"]["ahi"])))
        self.assertTrue(bool(torch.all(out["a"]["x"] >= self.b["x"]["alo"])))
        self.assertTrue(torch.equal(out["m"]["x"],
                                    0.9 * self.m["x"] + 0.1 * self.g["x"]))
        with self.assertRaises(ValueError):
            s.adam_coherence_step(high, self.m, self.v, self.g, 257,
                                  "C_ADAM_0001", self.b)


class ScheduleTest(unittest.TestCase):
    def rows(self):
        out = []
        for i in range(200):
            for v in range(1, 7):
                out.append({"item_id": f"p{i}|v{v}", "problem_id": f"p{i}",
                            "variant_index": v, "ignored": "x"})
        return out

    def test_schedule_2048_wrap_unique_and_hash(self):
        rows = self.rows()
        got = s.make_schedule(rows)
        self.assertEqual(len(got["schedule_ids"]), 2048)
        self.assertEqual(len(set(got["schedule_ids"])), 1200)
        ordered = sorted(rows, key=lambda r: (
            hashlib.sha256(("direct-int4-judge-001|fit-order|" + r["item_id"]).encode()).digest(),
            r["item_id"]))
        self.assertEqual(got["ordered"], [r["item_id"] for r in ordered])
        expected = [ordered[(8 * t + j) % 1200]["item_id"]
                    for t in range(256) for j in range(8)]
        self.assertEqual(got["schedule_ids"], expected)
        compact = json.dumps(expected, separators=(",", ":"), ensure_ascii=False).encode()
        self.assertEqual(got["sha256"], hashlib.sha256(compact).hexdigest())

    def test_schedule_identity_and_uniqueness_rejected(self):
        rows = self.rows()
        bad = [dict(r) for r in rows]
        bad[0]["item_id"] = "wrong"
        with self.assertRaises(ValueError):
            s.make_schedule(bad)
        bad = [dict(r) for r in rows]
        bad[1]["item_id"] = bad[0]["item_id"]
        with self.assertRaises(ValueError):
            s.make_schedule(bad)
        with self.assertRaises(ValueError):
            s.make_schedule(rows[:-1])


if __name__ == "__main__":
    unittest.main()
