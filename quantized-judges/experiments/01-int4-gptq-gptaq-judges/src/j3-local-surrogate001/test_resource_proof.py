import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ["J3_CODE_ROOT"])
for folder in ("j3-scale-core001", "j3-quant-linear001",
               "j3-causal-core001", "j3-surrogate-model001",
               "refs/j3-fit-contract030/frozen"):
    if str(CODE / folder) not in sys.path:
        sys.path.insert(0, str(CODE / folder))

import full_resource_proof
import synthetic_resource_inputs as si


def _small_config():
    return SimpleNamespace(num_hidden_layers=1, hidden_size=256,
                           intermediate_size=384, num_attention_heads=4,
                           num_key_value_heads=2, vocab_size=512)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ResourceTests(unittest.TestCase):
    def test_full_architecture_counts_without_model(self):
        cfg = SimpleNamespace(num_hidden_layers=36, hidden_size=2048,
                              intermediate_size=11008,
                              num_attention_heads=16,
                              num_key_value_heads=2, vocab_size=151936)
        self.assertEqual(si.full_counts(cfg), {
            "source_tensors": 1190, "quantized_modules": 252,
            "scale_entries": 21676032, "frozen_biases": 108,
            "nonquant_bf16_tensors": 182})
        layers, h, i, shapes = si.module_shapes(cfg)
        self.assertEqual(layers, 36)
        self.assertEqual(shapes["self_attn.k_proj"][:2], (2048, 256))
        self.assertEqual(shapes["mlp.down_proj"][:2], (11008, 2048))

    def test_small_generator_codes_zeros_scales_biases_and_chunks(self):
        import torch
        cfg = _small_config()
        reader, bounds, manifest = si.make_reader(cfg, chunk_rows=8)
        reader2, bounds2, manifest2 = si.make_reader(cfg, chunk_rows=16)
        self.assertEqual(manifest["tensor_hashes"], manifest2["tensor_hashes"])
        self.assertEqual(set(reader), set(reader2))
        name = "model.layers.0.mlp.down_proj"
        qweight = reader[name + ".qweight"]
        k, n = 384, 256
        self.assertEqual(tuple(qweight.shape), (k // 8, n))
        codes = torch.stack([
            (qweight[r // 8].long() >> (4 * (r % 8))) & 15
            for r in range(k)])
        self.assertEqual(set(codes.flatten().tolist()), set(range(16)))
        qzeros = reader[name + ".qzeros"]
        nibbles = torch.stack([
            (qzeros[..., j // 8].long() >> (4 * (j % 8))) & 15
            for j in range(8)], dim=-1)
        self.assertTrue(bool((nibbles == 8).all()))
        self.assertTrue(torch.equal(reader[name + ".g_idx"],
                                    torch.arange(k, dtype=torch.int32) // 128))
        scales = reader[name + ".scales"]
        self.assertTrue(bool((scales == 2.0 ** -10).all()))
        self.assertTrue(bool(torch.isfinite(scales).all()))
        self.assertEqual(scales.dtype, torch.float16)
        qname = "model.layers.0.self_attn.q_proj"
        self.assertTrue(torch.equal(reader[qname + ".bias"],
                                    torch.zeros(256, dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(reader["model.norm.weight"],
                                    torch.ones(256, dtype=torch.bfloat16)))
        embed = reader["model.embed_tokens.weight"]
        self.assertEqual(tuple(embed.shape), (512, 256))
        self.assertEqual(embed.dtype, torch.bfloat16)
        self.assertTrue(bool(torch.isfinite(embed).all()))
        self.assertLessEqual(float(embed.abs().max()), 0.1)
        self.assertEqual(len(bounds), 7)
        self.assertEqual(manifest["counts"]["quantized_modules"], 7)

    def test_schedule_metadata_1200_and_first_eight(self):
        ids = si.schedule_metadata()
        self.assertEqual(len(ids), 1200)
        self.assertEqual(ids[:8], [f"INVENTED-{i:02d}" for i in range(8)])
        self.assertEqual(len(set(ids)), 1200)
        manifest = si.input_manifest(vocab=151936)
        self.assertEqual(manifest["schedule_ids"], ids)
        self.assertEqual(manifest["executed_schedule_prefix"], 8)

    def test_context_bindings_are_distinct(self):
        ordered = si.schedule_metadata()
        bindings = full_resource_proof.context_bindings(
            "1" * 64, "2" * 64, "3" * 64, "4" * 64, "5" * 64, "6" * 64,
            ordered)
        self.assertEqual(len(bindings), 11)
        self.assertEqual(bindings["parent_model"], "4" * 64)
        self.assertEqual(bindings["fit_targets"], "2" * 64)
        self.assertEqual(bindings["runtime_profile"], "3" * 64)
        self.assertEqual(bindings["numerical_spec"], "6" * 64)
        self.assertGreaterEqual(len(set(bindings.values())), 7)

    def test_synthetic_provider_shared_trainer_one_update(self):
        import torch
        from torch import nn
        import scale_core as sc
        import trainer_engine as te
        from safetensors.torch import save_file

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(8, 8)
                self.act = nn.Tanh()
                for p in self.parameters():
                    p.requires_grad_(False)

            def forward(self, value):
                return self.act(self.lin(value))

        class FakeModel(nn.Module):
            supports_checkpoint = True

            def __init__(self):
                super().__init__()
                self.vocab_size = 64
                self.config = SimpleNamespace(vocab_size=64)
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([Layer()])
                self.model.embed_tokens = nn.Embedding(
                    64, 8, dtype=torch.bfloat16)
                q = nn.Module()
                q.parent = nn.Parameter(torch.ones(1, 2, dtype=torch.float16),
                                        requires_grad=False)
                q.a = nn.Parameter(torch.zeros(1, 2))
                q.binding = sc.BoundBinding(q.parent)
                self.model.layers[0].self_attn = nn.Module()
                self.model.layers[0].self_attn.q_proj = q

            def forward(self, input_ids, attention_mask, use_cache,
                        past_key_values, return_dict, logits_to_keep,
                        checkpoint=False):
                h = self.model.embed_tokens(input_ids).float()
                h = h + self.model.layers[0].self_attn.q_proj.a.sum() * 0.01
                layer = self.model.layers[0]
                if checkpoint:
                    h = torch.utils.checkpoint.checkpoint(
                        layer, h, use_reentrant=False)
                else:
                    h = layer(h)
                count = len(logits_to_keep)
                logits = h[:, :count, :1].expand(1, count, 64).bfloat16()
                return SimpleNamespace(logits=logits)

        model = FakeModel()
        name = "model.layers.0.self_attn.q_proj.scales"
        loaded = {"model": model,
                  "a": {name: model.model.layers[0].self_attn.q_proj.a},
                  "parent": {name: model.model.layers[0].self_attn.q_proj.parent},
                  "bounds": {name: dict(
                      model.model.layers[0].self_attn.q_proj.binding.bounds)},
                  "counts": {"source_tensors": 1, "quantized_modules": 1,
                             "scale_entries": 2, "frozen_biases": 0,
                             "nonquant_bf16_tensors": 1}}
        rows = [{"item_id": f"INVENTED-{i}", "input_ids": [1, 2, 3, 4],
                 "teacher_margin": 0.5} for i in range(8)]
        inputs = {"program": "A_COHERENCE_050", "rows": rows,
                  "schedule_ids": [r["item_id"] for r in rows] +
                  [f"INVENTED-META-{i:04d}" for i in range(8, 1200)],
                  "suffixes": {"CORRECT": [5, 6, 7],
                               "INCORRECT": [8, 9, 10, 7]}}
        provider = full_resource_proof.SyntheticProvider(
            loaded, inputs, "1" * 64, "2" * 64, "3" * 64, "4" * 64,
            "5" * 64, "6" * 64, device="cpu")
        with tempfile.TemporaryDirectory() as d:
            packet = Path(d) / "parent.safetensors"
            save_file({name: model.model.layers[0].self_attn.q_proj.parent
                       .detach().cpu()}, str(packet))
            root = Path(d) / "trial"
            trainer = te.Trainer(provider, root, Path(d))
            trainer.create(packet)
            result = trainer.run("A_COHERENCE_050", 1)
            self.assertEqual(result["rows_done"], 8)
            snap = te.storage.read_snapshot(
                root, 1, provider.parent_np, provider.bounds_np)
            live = provider.arrays()
            for key, value in live.items():
                self.assertEqual(snap["arrays"][key].tobytes(),
                                 value.tobytes(), key)
            self.assertEqual(provider.ordered[:8],
                             [r["item_id"] for r in rows])
            self.assertEqual(len(provider.ordered), 1200)

    def test_shared_trainer_one_invented_update(self):
        import trainer_engine as te
        model_dir = CODE / "refs" / "j3-trainer-invented-model009b"
        inputs_dir = CODE / "refs" / "j3-trainer-invented009"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "trial"
            provider = te.ToyProvider(model_dir, inputs_dir,
                                      program="C_ADAM_0003")
            trainer = te.Trainer(provider, root, Path(d))
            trainer.create(model_dir / "parent-scales.safetensors")
            result = trainer.run("C_ADAM_0003", 1)
            self.assertEqual(result["rows_done"], 8)
            self.assertEqual(len(list((root / "work").glob("*.json"))), 8)
            _, records = te.jc._read_journal(root / "journal.frames")
            self.assertEqual(sum(r.get("kind") == "COMMIT" for r in records), 1)

    def test_inputs_eight_by_564_and_suffix_bound(self):
        manifest = si.input_manifest(vocab=151936)
        self.assertEqual(len(manifest["rows"]), 8)
        self.assertTrue(all(len(r["input_ids"]) == 564
                            for r in manifest["rows"]))
        self.assertEqual(manifest["max_sequence_positions"], 568)
        self.assertEqual(manifest["suffixes"]["CORRECT"],
                         [52320, 44840, 151645])
        self.assertEqual(manifest["suffixes"]["INCORRECT"],
                         [38439, 868, 44840, 151645])
        self.assertEqual(manifest["inputs_sha256"],
                         si.input_manifest(vocab=151936)["inputs_sha256"])
        self.assertFalse(manifest["scientific_slot"])
        self.assertFalse(manifest["ready_for_fit"])

    def test_missing_or_stale_prepared_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = {"kind": "J3_LOCAL_B_SYNTHETIC_SOURCE_MANIFEST",
                        "actual_parent_bytes": 0, "actual_FIT_targets": 0,
                        "source_tensors": 1, "tensor_index": {},
                        "embedding_chunks": [{"path": "missing.safetensors",
                                              "sha256": "0" * 64}]}
            path = root / "source-manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                si.validate_prepared_source(path)
            (root / "missing.safetensors").write_bytes(b"stale")
            with self.assertRaises(ValueError):
                si.validate_prepared_source(path)

    def test_manifest_selfhash_and_path_escape_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "ok.safetensors").write_bytes(b"x")
            self.assertTrue(si._safe_rel(root, "ok.safetensors").is_file())
            with self.assertRaises(ValueError):
                si._safe_rel(root, "../outside.safetensors")
            manifest = {"kind": "J3_LOCAL_B_SYNTHETIC_SOURCE_MANIFEST"}
            manifest["source_manifest_sha256"] = si._manifest_self_sha(manifest)
            self.assertEqual(manifest["source_manifest_sha256"],
                             si._manifest_self_sha(manifest))
            manifest["source_manifest_sha256"] = "0" * 64
            self.assertNotEqual(manifest["source_manifest_sha256"],
                                si._manifest_self_sha(manifest))

    def test_pending_B_plans_refused_before_model(self):
        plan = {"kind": "J3_LOCAL_B_FULL_RESOURCE_PROOF",
                "ready_for_submission": False, "script_sha256": "PENDING",
                "source_root": "PENDING"}
        with self.assertRaises(ValueError):
            full_resource_proof.validate_plan(plan)
        with self.assertRaises(ValueError):
            full_resource_proof.validate_plan(dict(plan, ready_for_submission=True))
        prep = {"kind": "J3_LOCAL_B_CPU_PREP_PLAN",
                "ready_for_submission": False, "script_sha256": "PENDING"}
        with self.assertRaises(ValueError):
            full_resource_proof.validate_prep_plan(prep)
