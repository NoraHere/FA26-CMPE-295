import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import fixtures
import local_native_readiness as native


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plan(root, venv):
    return {"schema": native.PLAN_SCHEMA, "venv": str(venv), "root": str(root),
            "shapes": [list(x) for x in native.SHAPES], "tolerance": native.TOL,
            "tiny_config": {}, "prompt": [1, 2], "suffixes": {"CORRECT": [3]}}


def _source(root, binary):
    return {"schema": native.SOURCE_SCHEMA, "source_root": str(root),
            "versions": {"torch": "2.14.1+cu130", "gptqmodel": "7.8.0",
                         "transformers": "5.20.2", "safetensors": "0.8.0"},
            "gpu": {"name": "NVIDIA GeForce RTX 5070", "capability": [12, 0]},
            "source_pins": {"pin.py": hashlib.sha256(b"pin").hexdigest()},
            "build": {"binary_path": str(binary),
                                         "binary_sha256": _sha(binary)}}


class FixtureTests(unittest.TestCase):
    def test_pack_roundtrip_and_bf16_rounding(self):
        rng = np.random.default_rng(7)
        codes = rng.integers(0, 16, size=(16, 5), dtype=np.uint8)
        packed = fixtures.pack_codes(codes)
        self.assertEqual(packed.shape, (2, 5))
        self.assertTrue(np.array_equal(fixtures.unpack_codes(packed), codes))
        x = np.array([1.0, 1e-8, -0.0, 3.1415927], dtype=np.float32)
        bits = fixtures._f32_to_bf16_bits(x)
        back = fixtures.bf16_bits_to_f32(bits)
        self.assertEqual(bits.dtype, np.uint16)
        self.assertEqual(float(back[0]), 1.0)
        self.assertLess(abs(float(back[1])), 2e-8)
        self.assertEqual(float(back[2]), 0.0)

    def test_symmetric_zero_and_nonsquare_reference(self):
        with tempfile.TemporaryDirectory() as td:
            for k, n in ((128, 128), (128, 8)):
                root = Path(td) / f"K{k}N{n}"
                root.mkdir()
                codes = np.full((k, n), 8, dtype=np.uint8)
                g_idx = np.zeros(k, dtype=np.int32)
                scales = np.ones((k // 128, n), dtype=np.float16)
                scales_bf16 = fixtures._f16_to_bf16_bits(scales)
                bias = np.zeros(n, dtype=np.uint16)
                x = np.ones((1, k), dtype=np.uint16)
                np.save(root / "codes.npy", codes)
                np.save(root / "g_idx.npy", g_idx)
                np.save(root / "scales_f16.npy", scales)
                np.save(root / "scales_bf16_bits.npy", scales_bf16)
                np.save(root / "bias_bf16_bits.npy", bias)
                np.save(root / "input_m1_bf16_bits.npy", x)
                ref, weight = fixtures.reference(td, f"K{k}N{n}", 1)
                self.assertEqual(weight.shape, (n, k))
                self.assertTrue(np.array_equal(ref, np.zeros((1, n), dtype=np.float32)))

    def test_scales_and_bias_discriminator(self):
        s = fixtures._scales(256, 4)
        self.assertEqual(s.dtype, np.float16)
        self.assertTrue(np.all(s > 0))
        b = fixtures._bias(8)
        self.assertEqual(b.shape, (8,))
        self.assertNotEqual(int(b[0]), 0)
        self.assertGreater(len(set(int(v) for v in b)), 1)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "run"
        self.root.mkdir()
        self.venv = self.base / "venv"
        self.venv.mkdir()
        self.src = self.base / "src"
        self.src.mkdir()
        (self.src / "pin.py").write_bytes(b"pin")
        self.binary = self.base / "marlin.so"
        self.binary.write_bytes(b"invented binary")
        self.plan = self.base / "plan.json"
        self.source = self.base / "source.json"
        self.plan.write_text(json.dumps(_plan(self.root, self.venv)), encoding="utf-8")
        self.source.write_text(json.dumps(_source(self.src, self.binary)), encoding="utf-8")
        self.plan_sha = _sha(self.plan)
        self.source_sha = _sha(self.source)
        self.patches = [mock.patch.object(native, "VENV", str(self.venv)),
                        mock.patch.object(native, "ROOT", str(self.base)),
                        mock.patch.object(sys, "prefix", str(self.venv))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_guard_accepts_sealed_local_plan(self):
        plan, source = native._guard(self.plan, self.plan_sha, self.source,
                                     self.source_sha, require_gpu=False)
        self.assertEqual(plan["tolerance"], native.TOL)
        self.assertEqual(source["versions"]["gptqmodel"], "7.8.0")

    def test_guard_rejects_slurm_foreign_venv_and_changed_sha(self):
        with mock.patch.dict("os.environ", {"SLURM_JOB_ID": "1"}):
            with self.assertRaises(ValueError):
                native._guard(self.plan, self.plan_sha, self.source, self.source_sha, False)
        p = json.loads(self.plan.read_text())
        p["venv"] = str(self.base / "other")
        self.plan.write_text(json.dumps(p), encoding="utf-8")
        with self.assertRaises(ValueError):
            native._guard(self.plan, _sha(self.plan), self.source, self.source_sha, False)
        with self.assertRaises(ValueError):
            native._guard(self.plan, self.plan_sha, self.source, self.source_sha, False)

    def test_guard_rejects_wrong_shapes_tolerance_gpu_source(self):
        p = json.loads(self.plan.read_text())
        p["shapes"] = [[1, 1]]
        self.plan.write_text(json.dumps(p), encoding="utf-8")
        with self.assertRaises(ValueError):
            native._guard(self.plan, _sha(self.plan), self.source, self.source_sha, False)
        self.plan.write_text(json.dumps(_plan(self.root, self.venv)), encoding="utf-8")
        s = json.loads(self.source.read_text())
        s["gpu"] = {"name": "A100", "capability": [8, 0]}
        self.source.write_text(json.dumps(s), encoding="utf-8")
        with self.assertRaises(ValueError):
            native._guard(self.plan, _sha(self.plan), self.source, _sha(self.source), False)

    def test_source_check_rejects_binary_and_pin_changes(self):
        s = json.loads(self.source.read_text())
        native._source_check(s)
        self.binary.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            native._source_check(s)
        self.binary.write_bytes(b"invented binary")
        s["source_pins"] = {"missing.py": "0" * 64}
        with self.assertRaises(ValueError):
            native._source_check(s)
        s["source_pins"] = {"pin.py": hashlib.sha256(b"pin").hexdigest()}
        s["build"]["binary_path"] = str(self.base / "not-yet-built.so")
        native._source_check(s, require_binary=False)
        with self.assertRaises(ValueError):
            native._source_check(s)

    def test_worker_result_schema_counts(self):
        d = self.base / "worker"
        d.mkdir()
        (d / "result.json").write_text(json.dumps({
            "schema": native.WORKER_SCHEMA, "native_gemm_forwards": 24,
            "cases": [{}] * 8, "worker_id": "w"}), encoding="utf-8")
        self.assertEqual(native._load_worker(d)["native_gemm_forwards"], 24)
        (d / "result.json").write_text(json.dumps({
            "schema": native.WORKER_SCHEMA, "native_gemm_forwards": 23,
            "cases": [{}] * 8, "worker_id": "w"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            native._load_worker(d)

    def test_finalize_requires_48_and_cache(self):
        d = self.base / "validation.json"
        d.write_text(json.dumps({"schema": native.RESULT_SCHEMA,
                                 "native_gemm_forwards": 48,
                                 "cache_checked": False}), encoding="utf-8")
        with self.assertRaises(ValueError):
            native.finalize(d, self.base / "result.json")
        d.write_text(json.dumps({"schema": native.RESULT_SCHEMA,
                                 "native_gemm_forwards": 48,
                                 "cache_checked": True}), encoding="utf-8")
        proof = native.finalize(d, self.base / "result.json")
        self.assertEqual(proof["status"], "LOCAL_INVENTED_MARLIN_SM120_READINESS_PASS")
        self.assertFalse(proof["ready_for_real_fit"])


if __name__ == "__main__":
    unittest.main()
