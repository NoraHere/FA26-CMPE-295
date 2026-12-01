import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("J3_CODE_ROOT", HERE.parent))
for sub in ("native-evidence-first001", "j3-byte-export001"):
    if str(CODE / sub) not in sys.path:
        sys.path.insert(0, str(CODE / sub))

import materialize as mat


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _names():
    return sorted(f"model.layers.{i}.mlp.down_proj.scales" for i in range(24, 36))


def _parent(path):
    values = np.linspace(0.01, 0.02, 8, dtype=np.float32).reshape(2, 4)
    tensors = {n: values.astype(np.float16) for n in _names()}
    save_file(tensors, str(path))
    return tensors


class MaterializeTests(unittest.TestCase):
    def test_bf16_cast_uses_numeric_f16_not_bit_shift(self):
        vals = np.array([1.0, 2.0, -2.0, 1.0009765625], dtype=np.float16)
        self.assertEqual(mat._bf16_bits(vals).tolist(),
                         [0x3F80, 0x4000, 0xC000, 0x3F80])

    def test_fixed_names_and_deterministic_mixed_sign(self):
        names = _names()
        self.assertEqual(mat.canonical_names(names), names)
        for bad in (names[:11], names[:11] + ["model.layers.23.mlp.down_proj.scales"]):
            with self.assertRaises(ValueError):
                mat.canonical_names(bad)
        f1, f2 = mat.r_factors(names), mat.r_factors(list(reversed(names)))
        self.assertEqual(f1, f2)
        self.assertEqual(sum(v == 1.02 for v in f1.values()), 6)
        self.assertEqual(sum(v == 0.98 for v in f1.values()), 6)
        self.assertNotEqual(mat.arm_factors("Dplus", names),
                            mat.arm_factors("Dminus", names))

    def test_materialize_arms_changed_and_finite(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            parent = d / "parent.safetensors"
            _parent(parent)
            for arm in ("Dplus", "Dminus", "R"):
                packet = d / f"{arm}.safetensors"
                receipt = d / f"{arm}.json"
                r = mat.materialize_packet(parent, _sha(parent), _names(), arm,
                                           packet, receipt)
                self.assertTrue(packet.is_file())
                self.assertEqual(r["packet_sha256"], _sha(packet))
                self.assertGreater(r["changed_stored_total"], 0)
                self.assertGreater(r["changed_effective_bf16_total"], 0)
                self.assertEqual(len(r["tensors"]), 12)
                self.assertFalse(r["ready_for_native"])
                self.assertTrue(all(v["changed_effective_bf16"] > 0
                                    for v in r["tensors"].values()))

    def test_materialize_rejects_wrong_parent_and_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            parent = d / "parent.safetensors"
            _parent(parent)
            with self.assertRaises(ValueError):
                mat.materialize_packet(parent, "0" * 64, _names(), "Dplus",
                                       d / "p.safetensors", d / "p.json")
            mat.materialize_packet(parent, _sha(parent), _names(), "Dplus",
                                   d / "p.safetensors", d / "p.json")
            with self.assertRaises(FileExistsError):
                mat.materialize_packet(parent, _sha(parent), _names(), "Dplus",
                                       d / "p.safetensors", d / "p.json")

    def test_candidate_auth_not_prior_acceptance_alone(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            parent = d / "parent.safetensors"
            _parent(parent)
            packet = d / "packet.safetensors"
            mr = mat.materialize_packet(parent, _sha(parent), _names(),
                                        "Dplus", packet, d / "packet.json")
            record = d / "old-record.json"
            record.write_text(json.dumps({"accepted_for_native": True}))
            candidate = d / "candidate.safetensors"
            patch = mat.patch_artifact(parent, _sha(parent), packet, _sha(packet),
                                       _names(), candidate, d)
            auth = mat.authorize_candidate(
                parent, _sha(parent), record, _sha(record), candidate,
                _sha(candidate), patch, _names(), "Dplus", mr)
            self.assertFalse(auth["prior_j2_native_acceptance_claimed"])
            # Prior record alone never supplies candidate artifact authorization.
            with self.assertRaises(ValueError):
                mat.authorize_candidate(parent, _sha(parent), record, _sha(record),
                                        parent, _sha(parent), patch, _names(),
                                        "Dplus", mr)
            bad = dict(mr, arm="Dminus")
            with self.assertRaises(ValueError):
                mat.authorize_candidate(
                    parent, _sha(parent), record, _sha(record), candidate,
                    _sha(candidate), patch, _names(), "Dplus", bad)

    def test_descriptive_uses_native_margins(self):
        rows = [{"margin": float(i)} for i in range(24)]
        teachers = [float(i) for i in range(24)]
        out = mat.descriptive(rows, teachers)
        self.assertEqual(out["b"], 0.0)
        self.assertEqual(out["D"], 0.0)
        rows[0]["margin"] += 1.0
        self.assertGreater(mat.descriptive(rows, teachers)["D"], 0.0)
        with self.assertRaises(ValueError):
            mat.descriptive(rows[:23], teachers[:23])

    def test_imports_are_cpu_safe(self):
        import subprocess
        code = (
            "import sys; import materialize, native_arm; "
            "bad=[m for m in ('torch','transformers','gptqmodel') if m in sys.modules]; "
            "assert not bad, bad")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(CODE / "native-evidence-first001") + os.pathsep + \
            str(CODE / "j3-byte-export001")
        r = subprocess.run([sys.executable, "-c", code], cwd=str(HERE), env=env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
