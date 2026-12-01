"""Invented CPU fixtures for CHECK055; no model, CUDA, GPTQ, or torch import.

The whole-batch fixture drives the ACTUAL runner.run glue in-process via an
injected CPU backend_factory plus health/tokenizer_loader callables; only
those two production-external effects are injected.  The batch operator's
child seam invokes the real runner API (never the production subprocess CLI).
No native or quality PASS is claimed from these stubs.
"""
import hashlib
import json
import shutil
import types
import unittest
import uuid
from pathlib import Path

import batch_operator
import collector
import runner


def _sha_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def _sha_bytes(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _write(p, obj):
    Path(p).write_text(json.dumps(obj, sort_keys=True))


def expected_ids(n):
    return [f"fixture-group-{g // 6}|v{g % 6 + 1}" for g in range(n)]


def items(n_groups=300):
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


def packet_tree(root, arm):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    shared = root.parent / "shared"
    src = shared / "src"
    model = shared / "model"
    bf = shared / "bf16"
    for d in (src, model, bf):
        d.mkdir(parents=True, exist_ok=True)
    (src / "s.txt").write_text("invented source")
    (model / "config.json").write_text('{"invented": true}')
    (bf / "tokenizer.json").write_text("{}")
    req = root / "requests.json"
    _write(req, items())
    prof = root / "profile.json"
    _write(prof, {"expect": {}, "w4_expect": {}})
    prov = root / "prov.json"
    _write(prov, {"invented": True})
    refs = {}
    for name in ("native_export_proof", "native_accepted_record",
                 "native_packet"):
        p = root / f"{name}.json"
        _write(p, {"invented": name})
        refs[name] = {"path": str(p), "sha256": _sha_bytes(p)}
    pkt = {
        "schema": "conventional-check055-v1",
        "run_id": "conventional-check055-001", "arm": arm,
        "requests": {"path": str(req), "sha256": _sha_bytes(req)},
        "source_root": str(src.resolve()),
        "source_files_sha256": {"s.txt": _sha_bytes(src / "s.txt")},
        "model_dir": str(model.resolve()),
        "model_files": {"config.json": {
            "sha256": _sha_bytes(model / "config.json"),
            "bytes": (model / "config.json").stat().st_size}},
        "bf16_source_dir": str(bf.resolve()),
        "source_embedding_sha256": "a" * 64,
        "profile_spec": {"path": str(prof), "sha256": _sha_bytes(prof)},
        "source_provenance": {"path": str(prov), "sha256": _sha_bytes(prov)},
        "native_export_proof": refs["native_export_proof"] if arm != "bf16" else None,
        "native_accepted_record": refs["native_accepted_record"] if arm != "bf16" else None,
        "native_packet": refs["native_packet"] if arm != "bf16" else None,
        "seed": 295, "max_context": 2048,
        "primary_count": 1800, "repeat_count": 16,
    }
    p = root / f"packet-{arm}.json"
    _write(p, pkt)
    return p


class _FakeTokenizer:
    """decode(ids) -> item text; encode(text) -> ids: real _token_join works."""

    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is False, "control tokens must stay visible"
        return f"INVENTED PROMPT {ids[-1]}"

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(
            input_ids=[10, int(text.rsplit(" ", 1)[1])])


class _FakeBackend:
    """CPU backend: actual before/after observations; no native PASS claim."""

    def __init__(self, packet, tokenizer, items, profile):
        self.packet = packet
        self.cache = {"fixture": True}
        self.gc_before = {"do_sample": False, "num_beams": 1,
                          "max_new_tokens": 16}
        observed = {"python": "fixture", "gpu": "fixture"}
        if packet["arm"] != "bf16":
            # w4_* extras differ per arm: only the stripped common projection
            # may be compared across precisions.
            observed = dict(observed, **{
                "w4_package_fingerprint": f"stub-{packet['arm']}"})
        self.observed_before = observed
        self.tokenizer_files = {
            name: _sha_bytes(Path(packet["bf16_source_dir"]) / name)
            for name in ("tokenizer.json",)}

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
                "native": {"stub": True}}


def _runner_child(cmd, cwd):
    """Batch-operator child seam: execute the ACTUAL runner.run in-process."""
    args = cmd[1:]
    packet = args[args.index("--packet") + 1]
    packet_sha = args[args.index("--packet-sha") + 1]
    out = args[args.index("--out") + 1]
    runner.run(packet, packet_sha, out,
               backend_factory=lambda p, t, i, pr: _FakeBackend(p, t, i, pr),
               health=lambda: None,
               tokenizer_loader=lambda packet: _FakeTokenizer())
    return 0


class ConventionalTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / ("test-work-" + uuid.uuid4().hex)
        self.root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_whole_three_arm_batch_runs_actual_runner_glue(self):
        packets = [packet_tree(self.root / a, a) for a in batch_operator.ARMS]
        final = batch_operator.run_batch(
            packets, Path(__file__).parent / "runner.py",
            self.root / "out", child=_runner_child)
        self.assertTrue(final["complete"])
        self.assertNotIn("arm", final["common"])
        for arm in batch_operator.ARMS:
            arm_dir = self.root / "out" / f"run-{arm}"
            rows = [json.loads(x) for x in
                    (arm_dir / "native" / "primary.jsonl").read_text().splitlines()]
            reps = [json.loads(x) for x in
                    (arm_dir / "native" / "repeat.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 1800)
            self.assertEqual(len(reps), 16)
            self.assertEqual([r["item_id"] for r in rows[:16]], expected_ids(16))
            self.assertEqual([r["item_id"] for r in reps], expected_ids(16))
            for a, b in zip(rows[:16], reps):
                self.assertEqual(a["decoder_text"], b["decoder_text"])
                self.assertEqual(a["output_token_sha256"], b["output_token_sha256"])
                self.assertEqual(a["token_ids"], b["token_ids"])
            counts = json.loads(
                (arm_dir / "process-counts.json").read_text())
            self.assertEqual((counts["primary"], counts["repeat"]), (1800, 16))
            self.assertEqual(counts["aux_cache_prefills"], 1)
            receipt = json.loads(
                (arm_dir / "process-receipt.json").read_text())
            self.assertTrue(receipt["generation_config"])
            self.assertIn("observed_common",
                           json.dumps(final["common"]))
        # w4_* extras differed per arm; only the stripped common compared equal.
        self.assertTrue((self.root / "out" / "operator-result.json").is_file())

    def test_operator_stops_at_first_child_failure(self):
        packets = [packet_tree(self.root / a, a) for a in batch_operator.ARMS]
        state = {"n": 0}

        def failing(cmd, cwd):
            state["n"] += 1
            if state["n"] == 2:
                return 1
            return _runner_child(cmd, cwd)
        with self.assertRaises(RuntimeError):
            batch_operator.run_batch(
                packets, Path(__file__).parent / "runner.py",
                self.root / "out", child=failing)
        err = json.loads(
            (self.root / "out" / "operator-error.json").read_text())
        self.assertEqual(err["completed_arms"], ["bf16"])
        self.assertTrue(err["no_retry"])
        self.assertFalse((self.root / "out" / "run-WIKI_REPLAY").exists())
        self.assertFalse(
            (self.root / "out" / "operator-result.json").exists())

    def test_invalid_label_is_retained_not_repaired(self):
        its = items()
        out = self.root / "inv"

        def gen(item, phase):
            return {"text": "MAYBE", "token_ids": [7],
                    "finish_reason": "stop", "stop_reason": "stop"}
        res = collector.collect(
            its, gen, out, lambda t: t if t in ("CORRECT", "INCORRECT") else "INVALID",
            _sha_ids)
        self.assertEqual(res["counts"]["primary"], 1800)
        self.assertEqual({r["parsed_label"] for r in res["primary"]},
                         {"INVALID"})
        self.assertEqual(
            len((out / "primary.jsonl").read_text().splitlines()), 1800)

    def test_repeat_mismatch_stops_and_preserves_raw(self):
        its = items()
        out = self.root / "mismatch"

        def gen(item, phase):
            ids = [7] if phase == "repeat" else [8]
            return {"text": "CORRECT", "token_ids": ids,
                    "finish_reason": "eos", "stop_reason": "eos"}
        with self.assertRaises(ValueError):
            collector.collect(its, gen, out, lambda t: "CORRECT", _sha_ids)
        err = json.loads((out / "collector-error.json").read_text())
        self.assertEqual(err["counts"]["primary"], 1800)
        self.assertEqual(err["counts"]["repeat"], 0)
        self.assertEqual(
            len((out / "primary.jsonl").read_text().splitlines()), 1800)
        self.assertTrue((out / "repeat.jsonl").exists())

    def test_packet_validation_rejects_tampering(self):
        bad_ids = items()
        bad_ids[0]["item_id"] = 0
        with self.assertRaises(ValueError):
            collector.validate_items(bad_ids)
        p = packet_tree(self.root / "x", "WIKI_REPLAY")
        doc = json.loads(p.read_text())
        (self.root / "shared" / "src" / "s.txt").write_text("changed")
        with self.assertRaises(ValueError):
            runner.validate_packet(doc)
        b = packet_tree(self.root / "y", "bf16")
        d2 = json.loads(b.read_text())
        d2["native_packet"] = {"path": "x", "sha256": "0" * 64}
        with self.assertRaises(ValueError):
            runner.validate_packet(d2)
        w = packet_tree(self.root / "z", "JUDGE_MIX")
        d3 = json.loads(w.read_text())
        d3["native_packet"] = None
        with self.assertRaises(ValueError):
            runner.validate_packet(d3)


if __name__ == "__main__":
    unittest.main()
