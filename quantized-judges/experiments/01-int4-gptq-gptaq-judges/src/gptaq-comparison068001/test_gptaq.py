"""Invented CPU fixtures for GPTAQ solve/export/runtime adapters."""
import hashlib
import json
import shutil
import types
import unittest
import uuid
from pathlib import Path

import gptaq_adapter as ga
import gptaq_runner as gr
import judge_int4_001 as q

collector = gr.collector


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def _sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _write(p, obj):
    Path(p).write_text(json.dumps(obj, sort_keys=True))


def _items(n_groups=300):
    out = []
    for g in range(n_groups):
        for v in range(1, 7):
            iid = f"fixture-group-{g}|v{v}"
            n = g * 6 + v
            text = f"INVENTED PROMPT {n}"
            ids = [10, n]
            out.append({"item_id": iid, "problem_id": f"p{g:04d}",
                        "partition": "CHECK055", "variant_index": v,
                        "audit_correct": v <= 3, "input_ids": ids,
                        "text": text, "prompt_sha256": _sha_text(text),
                        "token_sha256": _sha_ids(ids)})
    return out


def fake_api():
    class T:
        int32 = "int32"
        float32 = "float32"

    class M:
        GPTQ = "gptq"

    class F:
        GPTQ_V2 = "gptq_v2"

    class H:
        def __init__(self, **kw):
            self.kw = kw

    return types.SimpleNamespace(torch=T, METHOD=M, FORMAT=F,
                                 HessianConfig=H)


class FakeGPTAQ:
    def __init__(self, alpha, device):
        self.alpha, self.device = alpha, device


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is False
        return f"INVENTED PROMPT {ids[-1]}"

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(
            input_ids=[10, int(text.rsplit(" ", 1)[1])])


class FakeBackend:
    def __init__(self, packet, tokenizer, items, profile):
        self.packet = packet
        self.cache = {"fixture": True}
        self.gc_before = {"do_sample": False, "num_beams": 1,
                          "max_new_tokens": 16}
        self.observed_before = {"common": "fixture", "w4": "same"}
        self.tokenizer_files = {"tokenizer.json": _sha_file(
            Path(packet["bf16_source_dir"]) / "tokenizer.json")}

    def check_profile(self, profile):
        return []

    def generate(self, item, phase):
        label = "CORRECT" if item["audit_correct"] else "INCORRECT"
        return {"text": label, "token_ids": list(item["input_ids"]),
                "finish_reason": "eos", "stop_reason": "eos"}

    def finish(self):
        return {"generation_config": dict(self.gc_before),
                "observed_profile": dict(self.observed_before),
                "physical_forward_trace": {"phases": ["fixture"]},
                "tokenizer_files": self.tokenizer_files,
                "native": {"fixture": True}}


def _packet(root, arm="GPTAQ_WIKI_REPLAY"):
    root = Path(root)
    src = root / "src"
    model = root / "model"
    bf = root / "bf16"
    for d in (src, model, bf):
        d.mkdir(parents=True, exist_ok=True)
    (src / "s.txt").write_text("invented source")
    (model / "config.json").write_text('{"invented": true}')
    (bf / "tokenizer.json").write_text("{}")
    req = root / "requests.json"
    _write(req, _items())
    prof = root / "profile.json"
    _write(prof, {"expect": {"tokenizer_files_sha256": {
        "tokenizer.json": _sha_file(bf / "tokenizer.json")}}, "w4_expect": {}})
    proof = root / "proof.json"
    _write(proof, {"replacements": [{"name": "invented", "source": {}}]})
    record = root / "artifact.json"
    model_files = {"config.json": {
        "sha256": _sha_file(model / "config.json"),
        "bytes": (model / "config.json").stat().st_size}}
    _write(record, {"run_id": "gptaq-comparison068-001",
                    "kind": "gptaq_artifact",
                    "arm": gr.DOMAIN_BY_NATIVE[arm],
                    "completed": True, "accepted_for_native": False,
                    "canonical_model_dir": str(model.resolve()),
                    "canonical_files": model_files,
                    "bias_proof": {"path": str(proof.resolve()),
                                   "sha256": _sha_file(proof)}})
    pkt = {
        "schema": "gptaq-arm-packet-v1",
        "run_id": "gptaq-comparison068-001", "arm": arm,
        "requests": {"path": str(req.resolve()), "sha256": _sha_file(req)},
        "source_root": str(src.resolve()),
        "source_files_sha256": {"s.txt": _sha_file(src / "s.txt")},
        "model_dir": str(model.resolve()), "model_files": model_files,
        "bf16_source_dir": str(bf.resolve()),
        "source_embedding_sha256": "a" * 64,
        "profile_spec": {"path": str(prof.resolve()), "sha256": _sha_file(prof)},
        "artifact_proof": {"path": str(proof.resolve()), "sha256": _sha_file(proof)},
        "artifact_record": {"path": str(record.resolve()), "sha256": _sha_file(record)},
        "seed": 295, "max_context": 2048,
        "primary_count": 1800, "repeat_count": 16,
    }
    p = root / "packet.json"
    _write(p, pkt)
    return p


def _runner_child(cmd, cwd):
    args = cmd[1:]
    packet = args[args.index("--packet") + 1]
    sha = args[args.index("--packet-sha") + 1]
    out = args[args.index("--out") + 1]
    gr.run(packet, sha, out,
           backend_factory=lambda p, t, i, pr: FakeBackend(p, t, i, pr),
           health=lambda: None,
           tokenizer_loader=lambda p: FakeTokenizer())
    return 0


class GptaqTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / ("gptaq-test-" + uuid.uuid4().hex)
        self.root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_gptaq_kwargs_only_gptaq_changes(self):
        api = fake_api()
        base = q.build_gptq_kwargs(api, "scratch")
        got = ga.build_gptaq_kwargs(api, "scratch", gptaq_cls=FakeGPTAQ)
        self.assertIsNone(base["gptaq"])
        self.assertEqual(got["gptaq"].alpha, 0.25)
        self.assertEqual(got["gptaq"].device, "cpu")
        for key in base:
            if key == "gptaq":
                continue
            if key == "hessian":
                self.assertEqual(got[key].kw, base[key].kw)
            else:
                self.assertEqual(got[key], base[key])
        self.assertEqual(set(got), set(base))

    def test_actual_freeze_injection_restores_original_builder(self):
        api = fake_api()
        seen = {}
        original_freeze = ga.j2_solve.QSolveBackend.freeze
        original_builder = ga.q.build_gptq_kwargs

        def fake_freeze(self, ctx, out, scratch, progress=None):
            seen["kwargs"] = ga.q.build_gptq_kwargs(api, "scratch")
            return {"freeze": {"effective_config": {"gptaq": "seen"}}}

        ga.j2_solve.QSolveBackend.freeze = fake_freeze
        try:
            backend = ga.GPTAQBackend({}, "WIKI_REPLAY", gptaq_cls=FakeGPTAQ)
            state = backend.freeze(None, None, None)
        finally:
            ga.j2_solve.QSolveBackend.freeze = original_freeze
        self.assertIs(ga.q.build_gptq_kwargs, original_builder)
        self.assertEqual(seen["kwargs"]["gptaq"].alpha, 0.25)
        self.assertEqual(seen["kwargs"]["gptaq"].device, "cpu")
        self.assertEqual(state["freeze"]["run_id"], "gptaq-comparison068-001")
        self.assertIn("restored", state["freeze"]["gptaq"]["injection"])

    def test_source_embedding_join_uses_tie_proof(self):
        raw = {"tie_proof": {"source_embedding_sha256": "a" * 64},
               "saved_embedding_matches_source": True}
        self.assertEqual(ga.source_embedding_from_raw(raw), "a" * 64)
        bad = dict(raw, saved_embedding_matches_source=False)
        with self.assertRaises(ValueError):
            ga.source_embedding_from_raw(bad)

    def test_prepare_dataset_wrapper_rows_and_restoration(self):
        rows = [{"input_ids": [i] * 2048, "attention_mask": [1] * 2048}
                for i in range(2)]

        class FakeBase:
            def prepare_dataset(self, *args, **kwargs):
                return [{"input_ids": [row["input_ids"]],
                         "attention_mask": [row["attention_mask"]]}
                        for row in rows]

        original = FakeBase.prepare_dataset
        with ga.validate_prepare_dataset(rows, base_cls=FakeBase) as calls:
            FakeBase().prepare_dataset()
        self.assertIs(FakeBase.prepare_dataset, original)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["rows"], 2)
        self.assertTrue(calls[0]["all_one_masks"])

        class BadBase(FakeBase):
            def prepare_dataset(self, *args, **kwargs):
                return [{"input_ids": [[9] * 2048],
                         "attention_mask": [[1] * 2048]}]
        with self.assertRaises(ValueError):
            with ga.validate_prepare_dataset(rows, base_cls=BadBase):
                BadBase().prepare_dataset()

    def test_calibration_rows_order_masks(self):
        rows = [{"input_ids": [i % 100] * 2048,
                 "attention_mask": [1] * 2048} for i in range(128)]
        hashes = [q.jb.token_hash(row["input_ids"]) for row in rows]
        prov = {"rows": 128, "seq_len": 2048, "row_token_hashes": hashes,
                "rows_digest": q.rows_digest(hashes),
                "plan_file_sha256": "a" * 64, "canonical_sha256": "b" * 64}
        cal = types.SimpleNamespace(rows=rows, provenance=prov)
        facts = ga.validate_shared_calibration(cal)
        self.assertEqual(facts["rows"], 128)
        self.assertTrue(facts["all_one_masks"])
        bad = types.SimpleNamespace(rows=[dict(r) for r in rows], provenance=prov)
        bad.rows[0]["attention_mask"] = [0] * 2048
        with self.assertRaises(ValueError):
            ga.validate_shared_calibration(bad)

    def test_exclusive_outputs_and_artifact_record_binding(self):
        out = self.root / "exists"
        out.mkdir()
        with self.assertRaises(FileExistsError):
            ga._new_outputs(out, self.root / "scratch")
        p = _packet(self.root / "packet")
        doc = json.loads(p.read_text())
        rec = json.loads(Path(doc["artifact_record"]["path"]).read_text())
        rec["arm"] = "GPTAQ_JUDGE_MIX"
        rp = self.root / "packet" / "bad-artifact.json"
        _write(rp, rec)
        doc["artifact_record"] = {"path": str(rp.resolve()), "sha256": _sha_file(rp)}
        with self.assertRaises(ValueError):
            gr.validate_packet(doc)

    def test_whole_gptaq_arm_flow_and_repeat(self):
        p = _packet(self.root / "run")
        out = self.root / "run" / "out"
        receipt = gr.run(p, _sha_file(p), out,
                         backend_factory=lambda p, t, i, pr: FakeBackend(p, t, i, pr),
                         health=lambda: None,
                         tokenizer_loader=lambda p: FakeTokenizer())
        self.assertEqual(receipt["counts"]["primary"], 1800)
        self.assertEqual(receipt["counts"]["repeat"], 16)
        rows = [json.loads(x) for x in
                (out / "native" / "primary.jsonl").read_text().splitlines()]
        reps = [json.loads(x) for x in
                (out / "native" / "repeat.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1800)
        self.assertEqual(len(reps), 16)
        self.assertEqual([r["item_id"] for r in reps],
                         [f"fixture-group-{g // 6}|v{g % 6 + 1}" for g in range(16)])
        for a, b in zip(rows[:16], reps):
            self.assertEqual(a["decoder_text"], b["decoder_text"])
            self.assertEqual(a["output_token_sha256"], b["output_token_sha256"])

    def test_repeat_mismatch_preserves_raw_and_packet_tamper(self):
        out = self.root / "repeat"
        def gen(item, phase):
            ids = [7] if phase == "repeat" else [8]
            return {"text": "CORRECT", "token_ids": ids,
                    "finish_reason": "eos", "stop_reason": "eos"}
        with self.assertRaises(ValueError):
            collector.collect(_items(), gen, out, lambda t: "CORRECT", _sha_ids)
        err = json.loads((out / "collector-error.json").read_text())
        self.assertEqual(err["counts"]["primary"], 1800)
        self.assertEqual(err["counts"]["repeat"], 0)
        self.assertTrue((out / "repeat.jsonl").exists())
        p = _packet(self.root / "tamper")
        doc = json.loads(p.read_text())
        (self.root / "tamper" / "model" / "config.json").write_text("changed")
        with self.assertRaises(ValueError):
            gr.validate_packet(doc)


if __name__ == "__main__":
    unittest.main()
