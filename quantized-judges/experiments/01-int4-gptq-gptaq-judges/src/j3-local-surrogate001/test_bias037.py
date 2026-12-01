import ast
import hashlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import local_surrogate_037
import quant_linear_037 as ql037

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ["J3_CODE_ROOT"])
BASE = CODE / "j3-quant-linear001" / "quant_linear.py"
LEGACY = CODE / "refs" / "j3-bias-contract037" / "test_quant_linear.py"
with patch.dict(sys.modules, {"quant_linear": ql037}):
    spec = importlib.util.spec_from_file_location("legacy_quant_linear_037", LEGACY)
    _legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_legacy)


class Bias037Tests(_legacy.QuantLinearTest):
    """All legacy gradient/shape/rejection cases against the amended module."""

    def test_forward_matches_independent_loop_decoder_and_bias_frozen(self):
        for k, n in ((128, 64), (256, 128), (128, 192), (128, 256)):
            codes, qweight, qzeros, g_idx, e = _legacy.metadata(k, n, k + n)
            x = torch.randn(2, 3, k, dtype=torch.bfloat16)
            bias = torch.randn(n, dtype=torch.bfloat16)
            bias.requires_grad_(True)
            before = bias.detach().clone()
            got = ql037.quant_linear(x, e, qweight, qzeros, g_idx, bias)
            weight = _legacy.ref_weight(e, codes).to(torch.bfloat16)
            flat = x.reshape(-1, k)
            product = F.linear(flat, weight.t().contiguous(), None)
            ref = (product.float() + bias.float()).to(torch.bfloat16).reshape(2, 3, n)
            self.assertEqual(got.dtype, torch.bfloat16)
            self.assertEqual(product.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(got, ref))
            self.assertTrue(torch.equal(bias.detach(), before))
            got.float().sum().backward()
            self.assertIsNone(bias.grad)
            no_bias = ql037.quant_linear(x, e, qweight, qzeros, g_idx, None)
            old = F.linear(flat, weight.t().contiguous(), None).reshape(2, 3, n)
            self.assertTrue(torch.equal(no_bias, old))

    def test_rounding_boundary_cancellation_is_materialized(self):
        k, n = 128, 64
        codes = torch.full((k, n), 9, dtype=torch.int32)
        qweight = _legacy.pack_codes(codes)
        qzeros = torch.full((1, n // 8), _legacy.packed_zero(), dtype=torch.int32)
        g_idx = torch.arange(k, dtype=torch.int32) // 128
        e = torch.full((1, n), 1.0078125, dtype=torch.float32)
        x = torch.zeros((1, k), dtype=torch.bfloat16)
        x[0, 0] = 1.0078125
        bias = torch.full((n,), -1.015625, dtype=torch.bfloat16)
        got = ql037.quant_linear(x, e, qweight, qzeros, g_idx, bias)
        weight = _legacy.ref_weight(e, codes).to(torch.bfloat16)
        product = F.linear(x, weight.t().contiguous(), None)
        ref = (product + bias).reshape(1, n)
        unrounded = torch.matmul(x.float(), weight.float()) + bias.float()
        self.assertTrue(torch.equal(got, ref))
        self.assertTrue(torch.equal(product, torch.full_like(product, 1.015625)))
        self.assertTrue(bool((got == 0).all()))
        self.assertTrue(bool(torch.any(unrounded != 0)))

    def test_only_forward_ast_delta_and_new_source_binding(self):
        old = ast.parse(BASE.read_text())
        new = ast.parse((HERE / "quant_linear_037.py").read_text())

        def methods(tree):
            out = {}
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    out[node.name] = node
                elif isinstance(node, ast.ClassDef):
                    for child in node.body:
                        if isinstance(child, ast.FunctionDef):
                            out[node.name + "." + child.name] = child
            return out
        old_m, new_m = methods(old), methods(new)
        self.assertEqual(set(old_m), set(new_m))
        for name in old_m:
            if name == "_QuantLinear.forward":
                continue
            self.assertEqual(ast.dump(old_m[name]), ast.dump(new_m[name]), name)
        forward = ast.unparse(new_m["_QuantLinear.forward"])
        self.assertIn("product = F.linear(flat, weight, None)", forward)
        self.assertIn("(product + bias).reshape", forward)
        self.assertIn("F.linear(flat, weight, bias).reshape", forward)
        self.assertIs(local_surrogate_037.ql, ql037)
        self.assertEqual(local_surrogate_037.QUANT_LINEAR_SHA,
                         hashlib.sha256(
                             (HERE / "quant_linear_037.py").read_bytes()).hexdigest())
        old_ls = ast.parse((HERE / "local_surrogate.py").read_text())
        new_ls = ast.parse((HERE / "local_surrogate_037.py").read_text())
        old_fns = {n.name: n for n in old_ls.body if isinstance(n, ast.FunctionDef)}
        new_fns = {n.name: n for n in new_ls.body if isinstance(n, ast.FunctionDef)}
        self.assertEqual(set(old_fns), set(new_fns))
        for name in old_fns:
            self.assertEqual(ast.dump(old_fns[name]), ast.dump(new_fns[name]), name)



