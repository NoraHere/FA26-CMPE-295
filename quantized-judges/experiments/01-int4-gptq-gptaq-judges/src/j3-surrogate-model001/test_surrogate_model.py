import copy
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for candidate in (CODE / "j3-scale-core001", CODE / "j3-quant-linear001", HERE):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import surrogate_model as sm
import scale_core as sc


class Config:
    num_hidden_layers = 2
    hidden_size = 128
    intermediate_size = 256
    num_attention_heads = 4
    num_key_value_heads = 2
    vocab_size = 256
    tie_word_embeddings = True


class FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(128, 128, bias=True)
        self.self_attn.k_proj = nn.Linear(128, 64, bias=True)
        self.self_attn.v_proj = nn.Linear(128, 64, bias=True)
        self.self_attn.o_proj = nn.Linear(128, 128, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(128, 256, bias=False)
        self.mlp.up_proj = nn.Linear(128, 256, bias=False)
        self.mlp.down_proj = nn.Linear(256, 128, bias=False)
        self.input_layernorm = nn.LayerNorm(128, bias=False)
        self.post_attention_layernorm = nn.LayerNorm(128, bias=False)


class FakeInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(256, 128)
        self.layers = nn.ModuleList([FakeLayer(), FakeLayer()])
        self.norm = nn.LayerNorm(128, bias=False)
        self.rotary_emb = nn.Module()
        self.rotary_emb.register_buffer("inv_freq", torch.ones(16, dtype=torch.float32),
                                        persistent=False)


class FakeRotary(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("inv_freq", torch.ones(16, dtype=torch.float32),
                             persistent=False)


class FakeQwen(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = FakeInner()
        self.lm_head = nn.Linear(128, 256, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.config = config


class FakeUntiedQwen(FakeQwen):
    def __init__(self, config):
        super().__init__(config)
        self.lm_head = nn.Linear(128, 256, bias=False)


def pack(codes):
    k, n = codes.shape
    words = [[0] * n for _ in range(k // 8)]
    for i in range(k):
        for j in range(n):
            words[i // 8][j] |= int(codes[i, j]) << (4 * (i % 8))
    return torch.tensor([[w - (1 << 32) if w >= (1 << 31) else w for w in row]
                         for row in words], dtype=torch.int32)


def zeros8(n):
    w = 0
    for i in range(8):
        w |= 8 << (4 * i)
    return w - (1 << 32) if w >= (1 << 31) else w


def make_reader(bounds_out):
    gen = torch.Generator().manual_seed(295)
    model = FakeQwen(Config())
    reader = {}
    for name, p in model.named_parameters():
        if name.endswith(".weight") and any(name.startswith(q + ".") for q in sm._quant_names(Config())):
            continue
        if name == "lm_head.weight":
            continue
        reader[name] = p.detach().to(torch.bfloat16).clone()
    for name, b in model.named_buffers():
        if name.endswith("rotary_emb.inv_freq"):
            continue
        reader[name] = b.detach().clone()
    for name in sm._quant_names(Config()):
        linear = model.get_submodule(name)
        k, n = linear.in_features, linear.out_features
        codes = torch.randint(0, 16, (k, n), generator=gen, dtype=torch.int32)
        reader[f"{name}.qweight"] = pack(codes)
        reader[f"{name}.qzeros"] = torch.full((k // 128, n // 8), zeros8(n),
                                              dtype=torch.int32)
        reader[f"{name}.g_idx"] = torch.arange(k, dtype=torch.int32) // 128
        parent = (torch.rand((k // 128, n), generator=gen, dtype=torch.float32) * 0.5
                  + 0.5).to(torch.float16)
        reader[f"{name}.scales"] = parent
        bounds = sc.make_bounds(parent)
        bounds_out[f"{name}.scales"] = {k: v.clone() for k, v in bounds.items()}
        if linear.bias is not None:
            reader[f"{name}.bias"] = torch.zeros(n, dtype=torch.bfloat16)
    return reader


class SurrogateTest(unittest.TestCase):
    def build(self):
        bounds = {}
        reader = make_reader(bounds)
        return sm.build_surrogate(FakeQwen, Config(), reader, bounds,
                                  sm.PARENT_ID, target_device="cpu",
                                  rotary_factory=FakeRotary), reader, bounds

    def test_structure_forward_gradient_and_tie(self):
        out, reader, bounds = self.build()
        model = out["model"]
        self.assertEqual(len(out["quant_names"]), 14)
        self.assertEqual(len(out["a"]), 14)
        self.assertEqual(len(out["trainable"]), 14)
        for name in out["quant_names"]:
            mod = model.get_submodule(name)
            self.assertIsInstance(mod, sm.QuantScaleLinear)
            self.assertFalse(hasattr(mod, "weight"))
            self.assertTrue(torch.equal(mod.a, torch.zeros_like(mod.a)))
            self.assertEqual(mod.qweight.dtype, torch.int32)
            self.assertEqual(mod.parent.dtype, torch.float16)
            if mod.bias is not None:
                self.assertEqual(mod.bias.dtype, torch.bfloat16)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        self.assertFalse(model.lm_head.weight.requires_grad)
        self.assertEqual(model.model.rotary_emb.inv_freq.dtype, torch.float32)
        for name, p in model.named_parameters():
            self.assertNotEqual(p.device.type, "meta")
            if name.endswith(".a"):
                self.assertEqual(p.dtype, torch.float32)
                self.assertTrue(p.requires_grad)
            else:
                self.assertFalse(p.requires_grad)
        x = torch.randn(2, 3, 128, dtype=torch.bfloat16)
        y = model.model.layers[0].self_attn.q_proj(x)
        self.assertEqual(y.shape, (2, 3, 128))
        self.assertEqual(y.dtype, torch.bfloat16)
        y.float().pow(2).mean().backward()
        a = model.model.layers[0].self_attn.q_proj.a
        self.assertIsNotNone(a.grad)
        self.assertTrue(bool(torch.any(a.grad != 0)))
        self.assertEqual(out["ready_for_fit"], False)
        self.assertEqual(out["counts"]["quantized_modules"], 14)
        self.assertEqual(out["counts"]["source_tensors"], len(reader))
        self.assertEqual(out["counts"]["scale_entries"],
                         sum(v.numel() for v in out["parent"].values()))
        self.assertEqual(out["counts"]["frozen_biases"], 6)
        self.assertEqual(out["counts"]["nonquant_bf16_tensors"],
                         len(reader) - 14 * 4)

    def test_initially_untied_factory_is_retied_from_embedding(self):
        bounds = {}
        reader = make_reader(bounds)
        out = sm.build_surrogate(FakeUntiedQwen, Config(), reader, bounds,
                                 sm.PARENT_ID, rotary_factory=FakeRotary)
        model = out["model"]
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        self.assertFalse(model.lm_head.weight.requires_grad)

    def test_source_and_bounds_fail_closed(self):
        bounds = {}
        reader = make_reader(bounds)
        bad = copy.deepcopy(reader)
        bad["model.layers.0.self_attn.q_proj.qzeros"] = torch.zeros_like(
            bad["model.layers.0.self_attn.q_proj.qzeros"])
        with self.assertRaises(ValueError):
            sm.build_surrogate(FakeQwen, Config(), bad, bounds, sm.PARENT_ID, rotary_factory=FakeRotary)
        bad = copy.deepcopy(reader)
        bad["model.layers.0.self_attn.q_proj.g_idx"][-1] = 1
        with self.assertRaises(ValueError):
            sm.build_surrogate(FakeQwen, Config(), bad, bounds, sm.PARENT_ID, rotary_factory=FakeRotary)
        bad = copy.deepcopy(reader)
        bad["model.layers.0.self_attn.q_proj.qweight"] = bad[
            "model.layers.0.self_attn.q_proj.qweight"].to(torch.int64)
        with self.assertRaises(ValueError):
            sm.build_surrogate(FakeQwen, Config(), bad, bounds, sm.PARENT_ID, rotary_factory=FakeRotary)
        bad = copy.deepcopy(reader)
        bad.pop("model.norm.weight")
        with self.assertRaises(ValueError):
            sm.build_surrogate(FakeQwen, Config(), bad, bounds, sm.PARENT_ID, rotary_factory=FakeRotary)
        bad = copy.deepcopy(reader)
        bad["unexpected"] = torch.zeros(1, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            sm.build_surrogate(FakeQwen, Config(), bad, bounds, sm.PARENT_ID, rotary_factory=FakeRotary)
        bad_bounds = copy.deepcopy(bounds)
        key = sm._quant_names(Config())[0] + ".scales"
        bad_bounds[key]["L16"] = bad_bounds[key]["L16"] + 1
        with self.assertRaises(ValueError):
            sm.build_surrogate(FakeQwen, Config(), reader, bad_bounds, sm.PARENT_ID, rotary_factory=FakeRotary)
        with self.assertRaises(ValueError):
            sm.build_surrogate(FakeQwen, Config(), reader, bounds, "0" * 64, rotary_factory=FakeRotary)

    def test_bounds_parser_small_injected_contract(self):
        from safetensors.torch import save_file
        import json
        with __import__("tempfile").TemporaryDirectory() as tmp:
            root = Path(tmp)
            shape = (2, 4)
            tensors = {}
            hashes = {}
            for key, dtype in (("L16", torch.float16), ("U16", torch.float16),
                               ("alo", torch.float32), ("ahi", torch.float32)):
                t = torch.rand(shape, dtype=dtype)
                tensors[f"m.scales.__bounds__.{key}"] = t
                hashes[key] = sm._raw_sha(t)
            a0 = torch.zeros(shape, dtype=torch.float32)
            hashes["a0"] = sm._raw_sha(a0)
            payload = root / "payload.safetensors"
            save_file(tensors, str(payload))
            packet = {"parent_model_sha256": "p" * 64,
                      "bounds_payload_sha256": sm._sha_file(payload),
                      "tensor_count": 4, "parent_scale_tensors": 1,
                      "parent_entries": 8,
                      "modules": [{"name": "m.scales", "shape": list(shape),
                                   "entries": 8,
                                   "parent_scale_raw_sha256": "r" * 64,
                                   "endpoint_hashes": hashes}]}
            packet_path = root / "packet.json"
            packet_path.write_text(json.dumps(packet), encoding="utf-8")
            out = sm._load_bounds_payload(
                packet_path, payload, expected_packet_sha=sm._sha_file(packet_path),
                expected_payload_sha=sm._sha_file(payload), expected_parent="p" * 64,
                expected_tensors=4, expected_modules=1, expected_entries=8)
            self.assertEqual(out["m.scales"]["L16"].dtype, torch.float16)
            self.assertTrue(torch.equal(out["m.scales"]["a0"], a0))
            self.assertEqual(out["m.scales"]["__raw_sha256__"], "r" * 64)
            bad = dict(packet)
            bad["tensor_count"] = 3
            packet_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                sm._load_bounds_payload(
                    packet_path, payload,
                    expected_packet_sha=sm._sha_file(packet_path),
                    expected_payload_sha=sm._sha_file(payload),
                    expected_parent="p" * 64, expected_tensors=4,
                    expected_modules=1, expected_entries=8)

    def test_checkpointing_private_setter_and_hook_invariance(self):
        class Emb(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(4, 4), requires_grad=False)
                self._require_grads_hooks = ()
        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.gradient_checkpointing = False
        class Head(nn.Module):
            def __init__(self, emb):
                super().__init__()
                self.weight = emb.weight
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(attention_dropout=0.0)
                self.emb = Emb()
                self.layers = nn.ModuleList([Layer(), Layer()])
                self.model = SimpleNamespace(layers=self.layers)
                self.lm_head = Head(self.emb)
                self.a = nn.Parameter(torch.zeros(1), requires_grad=True)
                self.seen = None
                self.trained = False
                self.gradient_checkpointing = None
            def train(self):
                self.trained = True
                return self
            def get_input_embeddings(self):
                return self.emb
            def _set_gradient_checkpointing(self, enable=True,
                                            gradient_checkpointing_func=None,
                                            every_n_layers=1):
                self.seen = (enable, gradient_checkpointing_func, every_n_layers)
                for layer in self.layers:
                    layer.gradient_checkpointing = enable
                    layer._gradient_checkpointing_func = gradient_checkpointing_func
                self.gradient_checkpointing = enable
            def gradient_checkpointing_enable(self, **kwargs):
                raise AssertionError("public enable must not be called")
            def enable_input_require_grads(self):
                raise AssertionError("input require grads must not be called")
        with mock.patch.object(sm, "_verify_pinned_checkpoint_sources",
                               return_value=Layer), \
                mock.patch.object(sm, "_verify_bound_checkpoint_sources"):
            m = M()
            out = sm.configure_checkpointing(m, enabled=True)
            self.assertTrue(m.trained)
            self.assertEqual(m.seen[0], True)
            self.assertEqual(m.seen[2], 1)
            self.assertIs(m.seen[1].func, torch.utils.checkpoint.checkpoint)
            self.assertEqual(m.seen[1].keywords, {"use_reentrant": False,
                                                  "preserve_rng_state": True})
            self.assertTrue(all(l.gradient_checkpointing for l in m.layers))
            self.assertFalse(out["use_reentrant"])
            out2 = sm.configure_checkpointing(m, enabled=False)
            self.assertEqual(m.seen[0], False)
            self.assertFalse(any(l.gradient_checkpointing for l in m.layers))
            m.emb.register_forward_hook(lambda *a: None)
            with self.assertRaises(ValueError):
                sm.configure_checkpointing(m, enabled=True)
            m.config.attention_dropout = 0.1
            with self.assertRaises(ValueError):
                sm.configure_checkpointing(m, enabled=True)
            m.config.attention_dropout = 0.0
            with self.assertRaises(ValueError):
                sm.configure_checkpointing(m, enabled="yes")
            m._require_grads_hook = object()
            with self.assertRaises(ValueError):
                sm.configure_checkpointing(m, enabled=True)

    def test_binding_move_preserves_bits_and_real_loader_guard(self):
        out, reader, bounds = self.build()
        for name in out["quant_names"]:
            mod = out["model"].get_submodule(name)
            moved = sc.BoundBinding(mod.parent)
            self.assertTrue(torch.equal(moved.parent, mod.parent))
            for k in ("L16", "U16", "alo", "ahi", "a0"):
                self.assertTrue(torch.equal(moved.bounds[k], mod.binding.bounds[k]))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertNotIn("transformers", sys.modules)
            with self.assertRaises(RuntimeError):
                sm.load_surrogate()
        with mock.patch.dict(os.environ, {"SLURM_JOB_GPUS": "1"}, clear=True):
            with self.assertRaises(RuntimeError):
                sm.load_surrogate()


if __name__ == "__main__":
    unittest.main()
