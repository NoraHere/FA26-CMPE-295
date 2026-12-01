import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "refs" / "native-evidence049" / "operator113299.py"
NEW = HERE / "operator_run002.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _fake_torch():
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(max_memory_allocated=lambda: 1,
                                   max_memory_reserved=lambda: 2)
    return t


def _fixture(base, run="run002"):
    for arm in ("P", "Dplus"):
        paths = base / run / arm / "paths.json"
        _write(paths, {"out_dir": str(base / run / arm / "native")})
    _write(base / run / "native-plan.json", {})
    _write(base / "inputs" / "expected-artifacts.json", {
        "parent_map": {"model.safetensors": {"bytes": 1, "sha256": "a" * 64}},
        "arms": {"Dplus": {"filemap": {"model.safetensors": {"sha256": "b" * 64}},
                            "packet_sha256": "c" * 64}}})


class OperatorReceiptTests(unittest.TestCase):
    def _fake_modules(self, raw_writer, arm_calls):
        m3 = types.ModuleType("m3_native")
        def native_phase(plan, paths):
            raw_writer(Path(paths["out_dir"]) / "native_raw_receipt.json")
            return {"scored_paths": 96}
        m3.native_phase = native_phase
        na = types.ModuleType("native_arm_final")
        def run_arm(*args, **kwargs):
            arm_calls.append(args)
            return {"scored_paths": 96}
        na.run_arm = run_arm
        return {"m3_native": m3, "native_arm_final": na}

    def test_old_duplicate_write_fails(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            _fixture(base, "run001")
            old = _load("old_operator", OLD)
            old.BASE = base
            sys.modules["torch"] = _fake_torch()
            old_mods = self._fake_modules(lambda p: _write(p, {"owner": "native"}), [])
            old_m3 = sys.modules.get("m3_native")
            sys.modules["m3_native"] = old_mods["m3_native"]
            try:
                with self.assertRaises(FileExistsError):
                    old.child("P")
            finally:
                if old_m3 is None: sys.modules.pop("m3_native", None)
                else: sys.modules["m3_native"] = old_m3
                sys.modules.pop("torch", None)

    def test_new_preserves_raw_and_writes_phase_result(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            _fixture(base, "run002")
            new = _load("new_operator", NEW)
            new.BASE = base
            new.ARTIFACT_ROOT = base / "models"
            sys.modules["torch"] = _fake_torch()
            calls = []
            mods = self._fake_modules(lambda p: _write(p, {"owner": "native"}), calls)
            old_m3 = sys.modules.get("m3_native")
            sys.modules["m3_native"] = mods["m3_native"]
            try:
                new.child("P")
            finally:
                if old_m3 is None: sys.modules.pop("m3_native", None)
                else: sys.modules["m3_native"] = old_m3
                sys.modules.pop("torch", None)
            raw = base / "run002" / "P" / "native" / "native_raw_receipt.json"
            self.assertEqual(json.loads(raw.read_text()), {"owner": "native"})
            phase = base / "run002" / "P" / "phase-result.json"
            self.assertEqual(json.loads(phase.read_text()), {"scored_paths": 96})
            self.assertTrue((base / "run002" / "P" / "process.json").is_file())

    def test_new_candidate_uses_direct_artifact_root(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            _fixture(base, "run002")
            new = _load("new_operator2", NEW)
            new.BASE = base
            new.ARTIFACT_ROOT = base / "models"
            sys.modules["torch"] = _fake_torch()
            calls = []
            mods = self._fake_modules(lambda p: _write(p, {"owner": "native"}), calls)
            old_m3, old_na = sys.modules.get("m3_native"), sys.modules.get("native_arm_final")
            sys.modules["m3_native"] = mods["m3_native"]
            sys.modules["native_arm_final"] = mods["native_arm_final"]
            try:
                new.child("Dplus")
            finally:
                for name, old in (("m3_native", old_m3), ("native_arm_final", old_na)):
                    if old is None: sys.modules.pop(name, None)
                    else: sys.modules[name] = old
                sys.modules.pop("torch", None)
            self.assertEqual(len(calls), 1)
            self.assertEqual(Path(calls[0][5]), base / "models" / "Dplus")
            self.assertEqual(Path(calls[0][9]), base / "models" / "Dplus-byte-patch.json")
            self.assertTrue((base / "run002" / "Dplus" / "phase-result.json").is_file())


if __name__ == "__main__":
    unittest.main()
