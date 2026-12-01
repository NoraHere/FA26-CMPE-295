"""Invented CPU safetensors fixtures only; no checkpoint/model/GPU accesses or package modifications."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bias_export_001 as b


def fixture(root):
    source, raw, derived = root / "source", root / "raw", root / "derived"
    source.mkdir()
    raw.mkdir()
    shapes = {f"model.layers.0.self_attn.{p}_proj.bias": [4] for p in ("q", "k", "v")}
    # 2**-26 survives BF16 exactly but rounds to zero in F16; casting saved F16 back cannot restore it.
    bias = torch.tensor([2**-26, -0.0, 1.0, -2.0], dtype=torch.bfloat16)
    tensors = {n: bias.clone() for n in shapes}
    tensors.update({"model.embed_tokens.weight": torch.ones(2, 4, dtype=torch.bfloat16), "model.layers.0.qweight": torch.arange(8, dtype=torch.int32),
                    "model.layers.0.scales": torch.ones(1, 4, dtype=torch.float16), "model.norm.weight": torch.ones(4, dtype=torch.bfloat16)})
    save_file(tensors, str(source / "model.safetensors"), metadata={"format": "pt", "fixture": "preserve me"})
    raw_tensors = {n: t.to(torch.float16) if n in shapes else t.clone() for n, t in tensors.items()}
    save_file(raw_tensors, str(raw / "model.safetensors"), metadata={"format": "pt", "fixture": "preserve me"})
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    index = {"metadata": {"total_size": total}, "weight_map": {n: "model.safetensors" for n in tensors}}
    for directory in (source, raw):
        (directory / "model.safetensors.index.json").write_text(json.dumps(index))
        (directory / "config.json").write_text('{"fixture":"immutable"}\n')
        (directory / "quant_log.csv").write_text("fixture,not,a,real,solve\n")
    return source, raw, derived, shapes


def mutate_file(directory, mutate, metadata=None):
    path = directory / "model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        tensors, original_meta = {n: f.get_tensor(n) for n in f.keys()}, f.metadata()
    mutate(tensors)
    save_file(tensors, str(path), metadata=original_meta if metadata is None else metadata)


class SerializationTests(unittest.TestCase):
    def test_exact_source_restoration_and_all_nonbias_bytes_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            source, raw, derived, shapes = fixture(Path(td))
            before_raw, before_src = b.file_manifest(raw), b.file_manifest(source)
            proof = b.derive_checkpoint(raw, source, derived, shapes)
            self.assertEqual(len(proof["replacements"]), 3)
            self.assertTrue(all(v["cast_back_changed_values"] == 1 and v["cast_back_max_absolute"] == 2**-26 for v in proof["replacements"]))
            for v in proof["tensors"]:
                if v["name"] in shapes:
                    self.assertEqual(v["derived"], v["source"])
                    self.assertNotEqual(v["raw"]["raw_sha256"], v["source"]["raw_sha256"])
                else:
                    self.assertEqual(v["raw"], v["derived"])
            self.assertEqual(before_raw, b.file_manifest(raw))
            self.assertEqual(before_src, b.file_manifest(source))
            self.assertEqual(proof["raw_before"], proof["raw_after"])
            self.assertEqual(proof["source_before"], proof["source_after"])

    def test_castback_is_rejected_despite_source_correct_dtype(self):
        with tempfile.TemporaryDirectory() as td:
            source, raw, derived, shapes = fixture(Path(td))
            b.derive_checkpoint(raw, source, derived, shapes)
            mutate_file(derived, lambda ts: ts.update({n: b.read_tensor(raw, b.checkpoint_headers(raw)[0], n).to(torch.bfloat16) for n in shapes}))
            with self.assertRaisesRegex(AssertionError, "cast-back is forbidden"):
                b.compare_checkpoints(raw, source, derived, shapes)

    def test_missing_extra_and_duplicate_bias_fail_before_serialization(self):
        for mode in ("missing", "extra", "duplicate"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                source, raw, derived, shapes = fixture(Path(td))
                name = next(iter(shapes))
                if mode == "missing":
                    mutate_file(raw, lambda ts: ts.pop(name))
                elif mode == "extra":
                    mutate_file(raw, lambda ts: ts.update({"unknown.bias": torch.zeros(4, dtype=torch.float16)}))
                else:
                    save_file({name: torch.zeros(4, dtype=torch.float16)}, str(raw / "duplicate.safetensors"))
                with self.assertRaises(AssertionError):
                    b.derive_checkpoint(raw, source, derived, shapes)
                self.assertFalse(derived.exists())

    def test_wrong_cast_nonfinite_wrong_dtype_or_shape_rejected(self):
        values = [torch.full((4,), 8.0, dtype=torch.float16), torch.full((4,), float("inf"), dtype=torch.float16),
                  torch.zeros(4, dtype=torch.bfloat16), torch.zeros(3, dtype=torch.float16)]
        for bad in values:
            with tempfile.TemporaryDirectory() as td:
                source, raw, derived, shapes = fixture(Path(td))
                mutate_file(raw, lambda ts: ts.update({next(iter(shapes)): bad}))
                with self.assertRaises(AssertionError):
                    b.derive_checkpoint(raw, source, derived, shapes)
                self.assertFalse(derived.exists())

    def test_signed_zero_raw_bits_are_not_torch_equal(self):
        source = torch.tensor([-0.0], dtype=torch.bfloat16)
        raw = torch.tensor([0.0], dtype=torch.float16)
        self.assertTrue(torch.equal(raw, source.to(torch.float16)))
        with self.assertRaisesRegex(AssertionError, "exactly"):
            b.check_bias(raw, source, [1])

    def test_every_nonbias_tensor_config_metadata_and_index_tamper_rejected(self):
        for mode in ("packed", "norm", "scale", "config", "metadata", "index"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                source, raw, derived, shapes = fixture(Path(td))
                b.derive_checkpoint(raw, source, derived, shapes)
                if mode in ("packed", "norm", "scale"):
                    key = {"packed": "model.layers.0.qweight", "norm": "model.norm.weight", "scale": "model.layers.0.scales"}[mode]
                    mutate_file(derived, lambda ts: ts.update({key: ts[key] + 1}))
                elif mode == "config":
                    (derived / "config.json").write_text("altered")
                elif mode == "metadata":
                    mutate_file(derived, lambda ts: None, metadata={"format": "pt", "fixture": "changed"})
                else:
                    index = b.read_json(derived / "model.safetensors.index.json")
                    index["metadata"]["total_size"] += 2
                    (derived / "model.safetensors.index.json").write_text(json.dumps(index))
                with self.assertRaises(AssertionError):
                    b.compare_checkpoints(raw, source, derived, shapes)

    def test_existing_alias_output_and_stale_hash_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            source, raw, derived, shapes = fixture(Path(td))
            for output in (raw, source, raw / "child"):
                with self.assertRaises(AssertionError):
                    b.derive_checkpoint(raw, source, output, shapes)
            b.derive_checkpoint(raw, source, derived, shapes)
            with self.assertRaises(AssertionError):
                b.derive_checkpoint(raw, source, derived, shapes)
            with self.assertRaises(AssertionError):
                b.require_hash(derived / "config.json", "stale")

    def test_do_export_rejects_source_nested_output_without_any_write(self):
        with tempfile.TemporaryDirectory() as td:
            source, raw, _, _ = fixture(Path(td))
            before = b.file_manifest(source)
            out = source / "forbidden-output"
            args = SimpleNamespace(inputs="sealed", expect_inputs_sha256="hash", output_dir=str(out))
            with patch.object(b, "load_inputs", return_value={"helper": "unused", "parent_run_dir": str(raw)}), patch.object(b, "load_helper", return_value=None), \
                    patch.object(b, "verify_parent_evidence", return_value={"source": {"dir": str(source)}}):
                with self.assertRaisesRegex(AssertionError, "disjoint"):
                    b.do_export(args)
            self.assertFalse(out.exists())
            self.assertEqual(before, b.file_manifest(source))


class ParentStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = b.load_helper(Path(__file__).resolve().parents[3] / "judge-compression-eval-001/src001/judge_int4_001.py")

    def log(self, error="inventory defect", extra=""):
        rep = repr(ValueError(error))
        return "\n".join([json.dumps({"event": "quantize_start", "freeze_sha256": "f"}), "Traceback (most recent call last):", '  File "fixture.py", line 1',
                          "ValueError: " + error, json.dumps({"event": "quantize_done", "freeze_sha256": "f", "completed": False, "error": rep}), extra])

    def test_only_exact_terminal_failed_inventory_state_is_allowed(self):
        proof = b.parent_log_gate(self.q, self.log(), "f", repr(ValueError("inventory defect")), "inventory defect")
        self.assertEqual(proof["events"][-1]["completed"], False)
        for text in (self.log(error="unrelated failure"), self.log(extra="damp recovery"), self.log(extra="Traceback (most recent call last):"),
                     self.log().replace('"completed": false', '"completed": true'), self.log().replace("ValueError:", "RuntimeError:")):
            with self.assertRaises(AssertionError):
                b.parent_log_gate(self.q, text, "f", repr(ValueError("inventory defect")), "inventory defect")

    def test_root_input_hash_binds_parent_record_without_rewriting_it(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "quantize_record.json"
            b.write_json(path, {"completed": False, "error": "fixture"})
            sealed = b.sha_file(path)
            b.require_hash(path, sealed)
            self.assertIs(b.read_json(path)["completed"], False)
            path.write_text('{"completed":true}')
            with self.assertRaises(AssertionError):
                b.require_hash(path, sealed)


class NativeBiasTests(unittest.TestCase):
    def fake_loaded(self):
        bias = torch.tensor([2**-26, 1.0], dtype=torch.bfloat16)
        holder = SimpleNamespace(bias=bias)
        hf = SimpleNamespace(get_submodule=lambda name: holder)
        replacements = [{"name": "model.layers.0.self_attn.q_proj.bias", "source": b.tensor_fact(bias)}]
        return hf, holder, replacements

    def test_before_observer_rejects_loaded_change_without_calling_forward(self):
        hf, holder, replacements = self.fake_loaded()
        holder.bias = holder.bias.to(torch.float16).to(torch.bfloat16)
        calls = []
        with self.assertRaisesRegex(AssertionError, "exact source"):
            b.guarded_native_sequence(hf, replacements, lambda: calls.append("forward"), require_cuda=False)
        self.assertEqual(calls, [])

    def test_after_observer_rejects_forward_time_bias_mutation(self):
        hf, holder, replacements = self.fake_loaded()
        def sequence():
            holder.bias = holder.bias + 1
            return "forward completed"
        with self.assertRaisesRegex(AssertionError, "exact source"):
            b.guarded_native_sequence(hf, replacements, sequence, require_cuda=False)

    def test_observer_dtype_meta_and_source_hash_guards(self):
        hf, holder, replacements = self.fake_loaded()
        before, result, after = b.guarded_native_sequence(hf, replacements, lambda: "completed", require_cuda=False)
        self.assertEqual(before, after)
        self.assertEqual(result, "completed")
        for value in (holder.bias.to(torch.float16), torch.empty(2, dtype=torch.bfloat16, device="meta"), torch.ones(3, dtype=torch.bfloat16)):
            holder.bias = value
            with self.assertRaises(AssertionError):
                b.observe_biases(hf, replacements, require_cuda=False)


class NativeAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = b.load_helper(Path(__file__).resolve().parents[3] / "judge-compression-eval-001/src001/judge_int4_001.py")

    def valid(self):
        shapes = b.bias_shapes({"hidden_size": 4, "num_attention_heads": 1, "num_key_value_heads": 1})
        source = b.tensor_fact(torch.ones(4, dtype=torch.bfloat16))
        replacement = [{"name": n, "source": copy.deepcopy(source)} for n in sorted(shapes)]
        bias_facts = [{"name": v["name"], **v["source"], "device": "cuda:0", "is_meta": False} for v in replacement]
        events = [{"name": "gptq_marlin_gemm_bf16", "device_type": "CPU", "count": 252, "device_time_us": 1.0},
                  {"name": "void Marlin<fixture>", "device_type": "CUDA", "count": 1, "device_time_us": 1.0}]
        infos = [{"name": name, "cls": "MarlinLinear", "is_quant_linear": True, "qweight_dtype": "torch.int32", "bits": 4, "group_size": 128}
                 for name in self.q.expected_quantized_names()]
        params = [{"name": "model.embed_tokens.weight", "dtype": "torch.bfloat16", "device": "cuda:0"}]
        emb = torch.ones(1, 4, dtype=torch.bfloat16)
        export = {"arm": "original", "derived_files": {"model.safetensors": {"bytes": 1, "sha256": "f"}},
                  "parent_facts": {"config": {"vocab_size": 1, "hidden_size": 4}, "record": {"tie_proof": {"source_embedding_sha256": "e" * 64}}}}
        native = {"run_id": b.RUN_ID, "kind": "derived_bias_native_proof", "arm": "original", "accepted": False, "completed": True,
                  "export_proof_sha256": "export", "script_sha256": b.sha_file(b.__file__), "helper_sha256": b.HELPER_SHA, "seed": 295, "parity_tolerance": 0.02,
                  "files_before": export["derived_files"], "files_after": export["derived_files"], "hooks_absent": True, "attn_implementation": "sdpa",
                  "module_infos": infos, "module_inventory": self.q.check_module_inventory(infos, self.q.expected_quantized_names()),
                  "high_precision_parameters": params, "high_precision": self.q.check_high_precision(params), "kv_cache": {"key_dtypes": ["torch.bfloat16"], "value_dtypes": ["torch.bfloat16"]},
                  "tied_embedding": {"tie_word_embeddings": True, "alias": self.q.embedding_alias_facts(emb, emb), "embedding_sha256": "e" * 64}, "tied_embedding_errors": [],
                  "profile_events": events, "native_execution_proof": self.q.analyze_profile(events), "parity_errors": [],
                  "mathematical_parity": {"status": "passed", "relative_frobenius_error": 0.001, "tolerance": 0.02, "saved_scales_dtype": "torch.float16", "marlin_runtime_scales_dtype": "torch.bfloat16"},
                  "native_identity": {"loaded_binary_sha256": {"fixture.so": "a"}, "source_sha256": {"fixture.py": "b"}},
                  "runtime": {"gpu": [{"name": "fixture"}], "torch_cuda": "fixture", "nvidia_smi": "fixture"}, "versions": {"fixture": "1"}, "tie_api_sources": {"fixture.py": {"sha256": "a"}},
                  "bias_before": bias_facts, "bias_after": copy.deepcopy(bias_facts)}
        return export, {"replacements": replacement}, native

    def test_complete_new_kind_native_proof_is_eligible(self):
        export, tensor_proof, native = self.valid()
        b.native_gate(self.q, native, export, tensor_proof, "export", require_completed=True)
        self.assertEqual(b.ACCEPTANCE_KIND, "gptq_bf16_bias_export_acceptance")
        self.assertFalse(native["accepted"])

    def test_incomplete_native_wrong_export_dtype_kernel_parity_and_bias_rejected(self):
        export, tensor_proof, native = self.valid()
        changes = [lambda r: r.update(completed=False), lambda r: r.update(export_proof_sha256="wrong"), lambda r: r.update(helper_sha256="wrong"),
                   lambda r: r.update(native_identity={}), lambda r: r.update(profile_events=[]), lambda r: r.update(bias_before=[]),
                   lambda r: r["bias_after"][0].update(raw_sha256="modified"), lambda r: r["bias_before"][0].update(dtype="torch.float16"),
                   lambda r: r["mathematical_parity"].update(tolerance=0.1), lambda r: r["kv_cache"].update(key_dtypes=["torch.float16"])]
        for change in changes:
            bad = copy.deepcopy(native)
            change(bad)
            with self.assertRaises((AssertionError, ValueError)):
                b.native_gate(self.q, bad, export, tensor_proof, "export", require_completed=True)

    def test_modified_parent_cannot_emit_acceptance_or_create_output(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "accept"
            args = SimpleNamespace(derived_dir="fixture", expect_export_sha256="export", output_dir=str(out))
            with patch.object(b, "verify_export", side_effect=AssertionError("parent record hash changed")):
                with self.assertRaisesRegex(AssertionError, "parent record"):
                    b.do_accept(args)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
