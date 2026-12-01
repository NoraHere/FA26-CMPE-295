import contextlib
import copy
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

import m3_summary
import m3_worker


def _row(iid, delta=0.0, margin_delta=0.0, logits="a"):
    correct = [-0.1 + delta, -0.2 + delta, -0.3 + delta]
    incorrect = [-0.05 + delta, -0.15 + delta, -0.25 + delta, -0.35 + delta]
    margin = sum(correct) - sum(incorrect) + margin_delta
    return {"item_id": iid, "problem_id": iid.split("|")[0], "variant_index": 1,
            "input_ids": [1, 2, 11, 13],
            "token_sha256": "0" * 64,
            "suffix": {"CORRECT": correct, "INCORRECT": incorrect},
            "margin": margin, "logits_sha256": {"CORRECT": logits * 64,
                                                "INCORRECT": logits * 64}}


def _full(n=1200, delta=0.0):
    return [_row(f"p{i:04d}|v1", delta=delta) for i in range(n)]


def _repeats(delta=0.0):
    native = [_row(f"p{i:04d}|v1") for i in range(24)]
    surrogate = [_row(f"p{i:04d}|v1", delta=delta) for i in range(24)]
    return {"native": [copy.deepcopy(native), copy.deepcopy(native)],
            "surrogate": [copy.deepcopy(surrogate), copy.deepcopy(surrogate)]}


def _reference(rows):
    ref_rows = [{"item_id": r["item_id"], "problem_id": r["problem_id"],
                 "variant_index": r["variant_index"], "token_sha256": r["token_sha256"],
                 "score": {"CORRECT": {"logprobs": list(r["suffix"]["CORRECT"]),
                                       "sum": sum(r["suffix"]["CORRECT"])},
                           "INCORRECT": {"logprobs": list(r["suffix"]["INCORRECT"]),
                                         "sum": sum(r["suffix"]["INCORRECT"])},
                           "margin": r["margin"]}}
                for r in rows]
    return {"kind": "ROOT_M3_EXISTING_WIKI_NATIVE_FIT_TOKEN_REFERENCE_NO_LABELS",
            "fit_targets_sha256": "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84",
            "rows": ref_rows}


def _plan():
    return {"fit_targets_sha256": "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84",
            "fit_plan_sha256": "7388a833d11e73e4da31be7af1b35f22dbe89908db57c00ca12243c49ffe94b9",
            "reference_sha256": "1" * 64, "source_hashes": {"s": "2" * 64},
            "model_filemap": {"m": "3" * 64}, "bounds_packet_sha256": "4" * 64,
            "bounds_payload_sha256": "5" * 64, "m1_receipt_sha256": "6" * 64,
            "m2_receipt_sha256": "7" * 64, "runtime_profile_sha256": "8" * 64,
            "stage_plan_sha256": "9" * 64}


class M3Tests(unittest.TestCase):
    def test_summary_pass_and_exact_counts(self):
        out = m3_summary.summarize(_full(), _full(), _repeats(), "9" * 64)
        self.assertEqual(out["status"], "M3_SUMMARY_PASS")
        self.assertEqual(out["surrogate_paths"], 2496)
        self.assertEqual(out["native_paths"], 96)
        self.assertEqual(out["scored_paths"], 2592)
        self.assertEqual(out["full"]["tokens"], 8400)
        self.assertFalse(out["ready_for_fit"])
        ledger = m3_worker.build_ledger(_plan())
        self.assertEqual(ledger["scored_paths"], 2592)
        self.assertIsNone(ledger["auxiliary_total"])
        self.assertEqual(ledger["auxiliary_status"], "UNKNOWN_PENDING_ACTUAL_HELPER_DERIVATION")

    def test_full_and_repeat_gate_failures(self):
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full(delta=0.3), _full(), _repeats(), "9" * 64)
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full(), _full(), _repeats(delta=0.3), "9" * 64)
        bad = _repeats()
        bad["surrogate"][1][0]["logits_sha256"] = {"CORRECT": "b" * 64,
                                                   "INCORRECT": "b" * 64}
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full(), _full(), bad, "9" * 64)
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full()[:-1], _full(), _repeats(), "9" * 64)
        outlier = _repeats()
        for p in (0, 1):
            outlier["surrogate"][p][0]["suffix"]["CORRECT"][0] += 1.2
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full(), _full(), outlier, "9" * 64)
        reversed_ref = list(reversed(_full()))
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full(), reversed_ref, _repeats(), "9" * 64)
        bad_token = _full()
        bad_token[0]["token_sha256"] = "1" * 64
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full(), bad_token, _repeats(), "9" * 64)
        bad_dtype = _repeats()
        bad_dtype["surrogate"][1][0]["logits_dtype"] = {"CORRECT": "torch.float32",
                                                        "INCORRECT": "torch.bfloat16"}
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full(), _full(), bad_dtype, "9" * 64)
        bad_shape = _repeats()
        bad_shape["surrogate"][1][0]["logits_shape"] = {"CORRECT": [1, 3, 256],
                                                        "INCORRECT": [1, 5, 256]}
        with self.assertRaises(ValueError):
            m3_summary.summarize(_full(), _full(), bad_shape, "9" * 64)

    def test_reference_schema_and_worker_plan(self):
        ref = {"kind": "ROOT_M3_EXISTING_WIKI_NATIVE_FIT_TOKEN_REFERENCE_NO_LABELS",
               "fit_targets_sha256": "8b051e2cdc0529a2f24fb2b5c292268b28e10852090edd607c22a886c5f2dc84",
               "rows": []}
        for row in _full():
            ref["rows"].append({"item_id": row["item_id"], "problem_id": row["problem_id"],
                                "variant_index": 1, "token_sha256": "0" * 64,
                                "score": {"CORRECT": {"logprobs": row["suffix"]["CORRECT"],
                                                      "sum": sum(row["suffix"]["CORRECT"])},
                                          "INCORRECT": {"logprobs": row["suffix"]["INCORRECT"],
                                                        "sum": sum(row["suffix"]["INCORRECT"])},
                                          "margin": row["margin"]}})
        m3_worker.validate_reference(ref)
        m3_worker.validate_plan(_plan())
        bad = _plan()
        bad["fit_targets_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            m3_worker.validate_plan(bad)

    def test_logits_tap_records_existing_calls_without_extra_forward(self):
        class Fake:
            vocab_size = 256
            config = type("C", (), {"vocab_size": 256})()
            supports_checkpoint = False
            def __init__(self):
                self.calls = 0
            def __call__(self, **kwargs):
                self.calls += 1
                n = len(kwargs["logits_to_keep"])
                logits = torch.zeros((1, n, 256), dtype=torch.bfloat16)
                return type("O", (), {"logits": logits})()
        model = Fake()
        tap = m3_worker._LogitsTap(model)
        row = _row("p0000|v1")
        out = m3_worker._score_row(tap, row, {"CORRECT": [3, 7, 255],
                                              "INCORRECT": [5, 9, 12, 255]},
                                   "cpu", False)
        self.assertEqual(model.calls, 2)
        self.assertEqual(len(tap.records), 2)
        self.assertEqual(set(out["logits_sha256"]), {"CORRECT", "INCORRECT"})
        self.assertEqual(out["logits_dtype"]["CORRECT"], "torch.bfloat16")
        self.assertEqual(out["logits_dtype"]["INCORRECT"], "torch.bfloat16")

    def test_native_phase_with_mocked_lazy_helpers(self):
        import m3_native

        class Tensor:
            shape = (1, 1)
            def to(self, *a, **k): return self
            def tolist(self): return [[1, 2, 3]]
            def __getitem__(self, key): return Tensor()
        class Tokenizer:
            chat_template = "x"
            def __call__(self, *a, **k): return {"input_ids": Tensor(), "attention_mask": Tensor()}
            def batch_decode(self, *a, **k): return ["x"]
        class GC:
            def to_dict(self): return {"do_sample": False}
        class Model:
            config = types.SimpleNamespace(_attn_implementation="eager")
            def __call__(self, **k):
                return types.SimpleNamespace(past_key_values=object())
            def generate(self, **k): return Tensor()
            def parameters(self):
                yield types.SimpleNamespace(dtype="bfloat16")
        class Counter:
            def __init__(self, model):
                self.trace = {"native_prefill": {"completed": 1},
                              "native_generate": {"completed": 7},
                              "native_repeat_teacher_p1": {"completed": 48},
                              "native_repeat_teacher_p2": {"completed": 48}}
            @contextlib.contextmanager
            def phase(self, name):
                yield
            def close(self): pass
        score = {"CORRECT": {"logprobs": [0.0, 0.0, 0.0], "sum": 0.0},
                 "INCORRECT": {"logprobs": [0.0, 0.0, 0.0, 0.0], "sum": 0.0},
                 "margin": 0.0, "zero_threshold_verdict": "x"}
        n = types.SimpleNamespace(EXPECTED_BINARY_SHA="0" * 64)
        n.rec = types.SimpleNamespace(EXPECTED_BINARY_SHA="0" * 64,
                                      _check_slurm=lambda e: None,
                                      _gpu_health=lambda t: {"uuid": "u"},
                                      _preload=lambda *a: {},
                                      _profile_matches=lambda *a: None,
                                      LIBRARY_FILE="x", REQUIRED_OPS=[])
        n.q = types.SimpleNamespace(import_gptq_api=lambda: "api",
                                    SMOKE_PROMPT="Compute 2 + 2.",
                                    package_versions=lambda: {},
                                    aggregate_profile_events=lambda x: [],
                                    raw_profile_events=lambda x: [],
                                    analyze_profile=lambda x: {"passed": True},
                                    loaded_native_identity=lambda: {},
                                    parity_check=lambda *a: {},
                                    parity_errors=lambda x: [],
                                    PARAM_35_DOWN="d")
        n.ce = types.SimpleNamespace(w4_package_fingerprint=lambda: "f",
                                     load_w4=lambda *a: ({"model": Model(), "gc": GC(),
                                                          "info": {}, "w4_model": object()},
                                                         {"module_inventory": {},
                                                          "high_precision": {},
                                                          "tied_embedding": {},
                                                          "tied_embedding_errors": [],
                                                          "runtime_scale_dtypes": {}}),
                                     observe_cache_tensors=lambda *a: {"n_layers": 36, "error": None},
                                     check_live_bf16_cuda=lambda x: None,
                                     sha_json=lambda x: "0" * 64,
                                     observed_profile=lambda *a: {"p": 1},
                                     profile_mismatches=lambda *a: [])
        n.b = types.SimpleNamespace(assert_no_hooks=lambda m: None,
                                    observe_biases=lambda *a, **k: [],
                                    file_manifest=lambda p: {})
        n.forward_counter = types.SimpleNamespace(ForwardCounter=Counter)
        n.jb = types.SimpleNamespace(runtime_metadata=lambda: {})
        n.margin_score = types.SimpleNamespace(score_pair=lambda *a: copy.deepcopy(score))
        packet_obj = {"profile_spec": {"path": None, "sha256": "0" * 64},
                      "model_dir": "m", "export_packet": {"paths": {"source_dir": "."}},
                      "export_record": {"sha256": "0" * 64},
                      "source_manifest": {"sha256": "0" * 64},
                      "tensor_proof": {"sha256": "0" * 64}}
        n.load_packet = lambda *a: packet_obj
        n.verify_native = lambda *a: {"export": {"export_packet": packet_obj["export_packet"],
                                                 "embedding": "0" * 64,
                                                 "proof": {"replacements": []}}}
        class FakeTorch:
            cuda = types.SimpleNamespace(synchronize=lambda *a: None)
            @staticmethod
            def inference_mode(): return contextlib.nullcontext()
            @staticmethod
            def are_deterministic_algorithms_enabled(): return False
        class Prof:
            def __enter__(self): return self
            def __exit__(self, *a): return False
        profiler = types.ModuleType("torch.profiler")
        profiler.ProfilerActivity = types.SimpleNamespace(CPU="cpu", CUDA="cuda")
        profiler.profile = lambda **k: Prof()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fit = root / "fit.json"; fit.write_text("{}")
            plan = root / "plan.json"; plan.write_text("{}")
            packet = root / "packet.json"; packet.write_text("{}")
            accepted = root / "accepted.json"; accepted.write_text("{}")
            profile = root / "profile.json"; profile.write_text("{}")
            packet_obj["profile_spec"]["path"] = str(profile)
            paths = {"native_packet": str(packet), "accepted_native_record": str(accepted),
                     "profile_spec": str(profile), "fit_targets": str(fit),
                     "fit_plan": str(plan), "out_dir": str(root / "out"),
                     "repeat_ids": [f"p{i:04d}|v1" for i in range(24)]}
            plan_obj = {"native_packet_sha256": hashlib.sha256(packet.read_bytes()).hexdigest(),
                        "accepted_native_record_sha256": hashlib.sha256(accepted.read_bytes()).hexdigest(),
                        "fit_targets_sha256": "0" * 64, "fit_plan_sha256": "0" * 64}
            rows = {i: {"item_id": i, "problem_id": i.split("|")[0], "variant_index": 1,
                        "input_ids": [1, 2, 11, 13], "token_sha256": "0" * 64}
                    for i in paths["repeat_ids"]}
            scale_stages = []
            def observe(*args):
                scale_stages.append(args[3])
                return {"ok": 1}
            with mock.patch.object(m3_native, "_bootstrap", return_value=n), \
                 mock.patch.object(m3_native, "validate_plan", side_effect=lambda p: p), \
                 mock.patch.object(m3_native, "validate_paths", side_effect=lambda p: p), \
                 mock.patch.object(m3_native, "_fit_rows", return_value=rows), \
                 mock.patch.object(m3_native, "_verify_marlin_source", return_value={}), \
                 mock.patch.object(m3_native, "_quant_modules", return_value=[]), \
                 mock.patch.object(m3_native, "_load_saved_scales", return_value={}), \
                 mock.patch.object(m3_native, "_observe_runtime_scales", side_effect=observe), \
                 mock.patch.object(m3_native.importlib, "import_module",
                                   side_effect=lambda name: FakeTorch() if name == "torch" else
                                   types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(
                                       from_pretrained=lambda *a, **k: Tokenizer()))), \
                 mock.patch.dict(sys.modules, {"torch.profiler": profiler,
                                               "margin_score": types.SimpleNamespace(
                                                   score_pair=lambda *a: copy.deepcopy(score)),
                                               "scale_binding": types.SimpleNamespace()}):
                out = m3_native.native_phase(plan_obj, paths)
        self.assertEqual(out["scored_paths"], 96)
        self.assertEqual(out["token_logprobs"], 336)
        self.assertEqual(out["model_forwards"], 104)
        self.assertEqual(out["generation_forwards"], 7)
        self.assertEqual(scale_stages, ["pre_first", "after_first_forward",
                                        "after_all_requests_parity"])
        self.assertFalse(out["ready_for_fit"])

    def test_source_order_differs_from_training_order(self):
        rows = _full()
        for row in rows:
            compact = json.dumps(row["input_ids"], separators=(",", ":")).encode()
            row["token_sha256"] = hashlib.sha256(compact).hexdigest()
        ids = [r["item_id"] for r in rows]
        fit = {"rows": rows}
        plan = {"ordered_fit_ids": list(reversed(ids)),
                "qualification_repeat_ids": ids[:24]}
        reference = _reference(rows)
        out_rows, repeat_ids, by_id = m3_worker.validate_input_documents(
            fit, plan, reference)
        self.assertEqual([r["item_id"] for r in out_rows], ids)
        self.assertEqual(repeat_ids, ids[:24])
        self.assertEqual(set(by_id), set(ids))
        bad_repeat = dict(plan, qualification_repeat_ids=list(reversed(ids))[:24])
        with self.assertRaises(ValueError):
            m3_worker.validate_input_documents(fit, bad_repeat, reference)
        bad_ref = copy.deepcopy(reference)
        bad_ref["rows"] = list(reversed(bad_ref["rows"]))
        with self.assertRaises(ValueError):
            m3_worker.validate_input_documents(fit, plan, bad_ref)
        bad_token = copy.deepcopy(fit)
        bad_token["rows"][0]["token_sha256"] = "1" * 64
        with self.assertRaises(ValueError):
            m3_worker.validate_input_documents(bad_token, plan, reference)

    def test_external_hashes_and_immutable_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = {}
            hashes = {}
            for label in ("fit_targets", "fit_plan", "bounds_packet",
                          "bounds_payload", "reference", "runtime_profile"):
                path = root / f"{label}.json"
                path.write_bytes(label.encode())
                paths[label] = str(path)
                hashes[label] = hashlib.sha256(path.read_bytes()).hexdigest()
            inputs = root / "input.bin"
            inputs.write_bytes(b"input")
            paths["file_hashes"] = hashes
            paths["input_files"] = {str(inputs): hashlib.sha256(inputs.read_bytes()).hexdigest()}
            plan = {"fit_targets_sha256": hashes["fit_targets"],
                    "fit_plan_sha256": hashes["fit_plan"],
                    "bounds_packet_sha256": hashes["bounds_packet"],
                    "bounds_payload_sha256": hashes["bounds_payload"],
                    "reference_sha256": hashes["reference"],
                    "runtime_profile_sha256": hashes["runtime_profile"]}
            before = m3_worker._check_external_hashes(plan, paths)
            inputs.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                m3_worker._check_external_hashes(plan, paths)
            self.assertEqual(len(before), 1)

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.embed_tokens = torch.nn.Module()
                self.model.embed_tokens.weight = torch.nn.Parameter(
                    torch.zeros(2, 2, dtype=torch.bfloat16), requires_grad=False)
                self.lm_head = torch.nn.Module()
                self.lm_head.weight = self.model.embed_tokens.weight
                self.extra = torch.nn.Parameter(torch.ones(2), requires_grad=False)
                self.register_buffer("buf", torch.arange(3, dtype=torch.bfloat16))
        model = FakeModel()
        loaded = {"a": {"m": torch.zeros(2, dtype=torch.float32)},
                  "parent": {"m": torch.zeros(2, dtype=torch.float16)},
                  "bounds": {"m": {"L16": torch.zeros(2, dtype=torch.float16),
                                   "U16": torch.zeros(2, dtype=torch.float16),
                                   "alo": torch.zeros(2, dtype=torch.float32),
                                   "ahi": torch.zeros(2, dtype=torch.float32)}}}
        pre = m3_worker._snapshot_immutable(model, loaded)
        loaded["parent"]["m"][0] = 1
        post = m3_worker._snapshot_immutable(model, loaded)
        self.assertNotEqual(pre, post)

        import scale_core
        parent = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16)
        bounds = scale_core.BoundBinding(parent).bounds
        tiny = {"a": {"m": torch.zeros_like(parent, dtype=torch.float32)},
                "parent": {"m": parent.clone()}, "bounds": {"m": bounds}}
        self.assertEqual(len(m3_worker._snapshot_stored_s16(tiny, scale_core)), 1)
        tiny["parent"]["m"][0, 0] += 1
        with self.assertRaises(ValueError):
            m3_worker._snapshot_stored_s16(tiny, scale_core)

    def test_native_module_cpu_import_and_contract(self):
        import m3_native
        self.assertTrue(callable(m3_native.native_phase))
        self.assertEqual(m3_native.SCORED_PATHS, 96)
        with self.assertRaises(ValueError):
            m3_native.validate_paths({})

    def test_summarize_cli_files(self):
        with tempfile.TemporaryDirectory() as d:
            rows = _full()
            for row in rows:
                compact = json.dumps(row["input_ids"], separators=(",", ":")).encode()
                row["token_sha256"] = hashlib.sha256(compact).hexdigest()
            reference = _reference(rows)
            plan = dict(_plan(), reference_sha256=hashlib.sha256(
                json.dumps(reference).encode()).hexdigest())
            repeats = _repeats()
            token_by_id = {r["item_id"]: r["token_sha256"] for r in rows}
            for backend in ("native", "surrogate"):
                for pass_rows in repeats[backend]:
                    for row in pass_rows:
                        row["token_sha256"] = token_by_id[row["item_id"]]
            objects = (("s.json", rows), ("c.json", reference),
                       ("r.json", repeats), ("p.json", plan),
                       ("fp.json", {"qualification_repeat_ids":
                                    [r["item_id"] for r in rows[:24]]}))
            paths = []
            for name, obj in objects:
                p = Path(d) / name
                p.write_text(json.dumps(obj))
                paths.append(p)
            def fake_sha(path):
                if Path(path).name == "fp.json":
                    return plan["fit_plan_sha256"]
                return hashlib.sha256(Path(path).read_bytes()).hexdigest()
            with mock.patch.object(m3_worker, "_sha_file", side_effect=fake_sha):
                out = m3_worker.summarize_files(paths[0], paths[1], paths[2],
                                                paths[3], paths[4])
            self.assertEqual(out["scored_paths"], 2592)


if __name__ == "__main__":
    unittest.main()
