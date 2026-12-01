import ast
import json
import os
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

import local_guard
import local_surrogate
import tiny_local_proof

HERE = Path(__file__).resolve().parent
OLD = Path(os.environ["J3_CODE_ROOT"]) / "refs" / "j3-fit-contract030" / "frozen" / "allocated_surrogate.py"
ALLOWED_DELTAS = {
    "_require_allocation", "_require_local_profile",
    "set_allocation_observation", "set_local_profile",
    "_verify_pinned_checkpoint_sources", "load_surrogate",
}


def _observation(root):
    files = {}
    for rel, want in local_guard.SOURCE_PINS.items():
        path = Path(root) / Path(rel).name
        path.write_text("fixture " + rel)
        files[rel] = {"path": str(path), "sha256": want}
    return {
        "kind": local_guard.PROFILE_KIND, "slurm_context": False,
        "native_marlin_required": False, "python": local_guard.PYTHON_VERSION,
        "torch": local_guard.TORCH_VERSION,
        "transformers": local_guard.TRANSFORMERS_VERSION,
        "gptqmodel": local_guard.GPTQMODEL_VERSION,
        "cuda": local_guard.CUDA_VERSION, "device_count": 1,
        "device_name": local_guard.DEVICE_NAME,
        "capability": list(local_guard.CAPABILITY),
        "torch_total_memory_bytes": 12820480000,
        "nvml_total_memory_mib": 12227,
        "uuid": "GPU-4999a46f-c726-ff58-f320-62476e9b46d2",
        "driver": "fixture-driver", "packages": dict(local_guard.PACKAGES),
        "source_imports": files,
        "runtime_flags": {"cudnn_benchmark": False, "cudnn_deterministic": False,
                          "cuda_autocast_enabled": False, "cpu_autocast_enabled": False,
                          "torch_deterministic_algorithms": False},
    }


def _fake_sha(mapping):
    return lambda path: mapping[Path(path).name]


class LocalGuardTests(unittest.TestCase):
    def test_positive_profile_and_fail_closed_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            obs = _observation(d)
            mapping = {Path(rel).name: want
                       for rel, want in local_guard.SOURCE_PINS.items()}
            expected = {
                "kind": "J3_LOCAL_PROFILE_EXPECTED", "slurm_context": False,
                "native_marlin_required": False,
                "python": local_guard.PYTHON_VERSION,
                "torch": local_guard.TORCH_VERSION,
                "transformers": local_guard.TRANSFORMERS_VERSION,
                "gptqmodel": local_guard.GPTQMODEL_VERSION,
                "cuda": local_guard.CUDA_VERSION,
                "device_name": local_guard.DEVICE_NAME,
                "uuid": "4999a46f-c726-ff58-f320-62476e9b46d2",
                "driver": "fixture-driver",
                "capability": list(local_guard.CAPABILITY),
                "total_memory_mib": 12227,
                "source_pins": dict(local_guard.SOURCE_PINS),
                "packages": dict(local_guard.PACKAGES),
            }
            old_sha = local_guard._sha_file
            local_guard._sha_file = _fake_sha(mapping)
            try:
                validated = local_guard.validate_local_profile(obs, expected)
                self.assertEqual(validated["uuid_canonical"],
                                 local_guard.canonical_uuid(expected["uuid"]))
                local_surrogate.set_local_profile(obs, expected)
                self.assertEqual(local_surrogate._require_local_profile(),
                                 validated)
            finally:
                local_guard._sha_file = old_sha
            for key, value in (("device_name", "NVIDIA A100-PCIE-40GB"),
                               ("capability", [8, 0]),
                               ("uuid", "GPU-foreign"),
                               ("torch", "2.13.0"),
                               ("cuda", "12.8")):
                bad = json.loads(json.dumps(obs))
                bad[key] = value
                with self.assertRaises(ValueError):
                    local_guard.validate_local_profile(bad)
            bad = json.loads(json.dumps(obs))
            bad["source_imports"]["transformers/modeling_layers.py"]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                local_guard.validate_local_profile(bad)
            foreign = dict(expected, uuid="GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
            with self.assertRaises(ValueError):
                local_guard.validate_local_profile(obs, foreign)
            self.assertNotEqual(obs["torch_total_memory_bytes"],
                                obs["nvml_total_memory_mib"])
            wrong_nvml = dict(expected, total_memory_mib=12228)
            with self.assertRaises(ValueError):
                local_guard.validate_local_profile(obs, wrong_nvml)
            wrong_name = dict(expected, device_name="NVIDIA A100-PCIE-40GB")
            with self.assertRaises(ValueError):
                local_guard.validate_local_profile(obs, wrong_name)
            wrong_sm = dict(expected, capability=[8, 0])
            with self.assertRaises(ValueError):
                local_guard.validate_local_profile(obs, wrong_sm)
            os.environ["SLURM_JOB_ID"] = "123"
            try:
                with self.assertRaises(ValueError):
                    local_guard.validate_local_profile(obs)
            finally:
                os.environ.pop("SLURM_JOB_ID", None)

    def test_positive_profile_reaches_checkpoint_guard_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            obs = _observation(d)
            mapping = {Path(rel).name: want
                       for rel, want in local_guard.SOURCE_PINS.items()}
            old_guard_sha = local_guard._sha_file
            old_surrogate_sha = local_surrogate._sha_file
            old_getsource = local_surrogate.inspect.getsourcefile
            old_dist = local_surrogate.importlib.metadata.distribution
            fake_layer = type("GradientCheckpointingLayer", (), {})
            fake_layers = types.ModuleType("transformers.modeling_layers")
            fake_layers.GradientCheckpointingLayer = fake_layer
            fake_models = types.ModuleType("transformers.models")
            fake_models.__path__ = []
            fake_qwen_pkg = types.ModuleType("transformers.models.qwen2")
            fake_qwen_pkg.__path__ = []
            fake_qwen = types.ModuleType(
                "transformers.models.qwen2.modeling_qwen2")
            fake_qwen.Qwen2ForCausalLM = object
            fake_qwen_pkg.modeling_qwen2 = fake_qwen
            fake_tf = types.ModuleType("transformers")
            fake_tf.__path__ = []
            fake_modules = {
                "transformers": fake_tf,
                "transformers.modeling_layers": fake_layers,
                "transformers.models": fake_models,
                "transformers.models.qwen2": fake_qwen_pkg,
                "transformers.models.qwen2.modeling_qwen2": fake_qwen,
            }
            local_guard._sha_file = _fake_sha(mapping)
            local_surrogate._sha_file = _fake_sha(mapping)
            local_surrogate.inspect.getsourcefile = lambda obj: str(
                Path(d) / "modeling_layers.py")
            local_surrogate.importlib.metadata.distribution = lambda name: \
                types.SimpleNamespace(
                    locate_file=lambda rel: Path(d) / Path(rel).name)
            try:
                with unittest.mock.patch.dict(sys.modules, fake_modules):
                    local_surrogate.set_local_profile(obs)
                    self.assertIs(
                        local_surrogate._verify_pinned_checkpoint_sources(),
                        fake_layer)
            finally:
                local_guard._sha_file = old_guard_sha
                local_surrogate._sha_file = old_surrogate_sha
                local_surrogate.inspect.getsourcefile = old_getsource
                local_surrogate.importlib.metadata.distribution = old_dist

    def test_loader_and_checkpoint_require_local_profile_first(self):
        local_surrogate._LOCAL_RECEIPT = None
        local_surrogate._LOCAL_OBSERVATION = None
        with self.assertRaises(RuntimeError):
            local_surrogate._require_local_profile()
        with self.assertRaises(RuntimeError):
            local_surrogate._verify_pinned_checkpoint_sources()
        with self.assertRaises(RuntimeError):
            local_surrogate.load_surrogate("a", "b", "c")

    def test_expected_complete_and_placeholder_profiles(self):
        complete = {
            "kind": "J3_LOCAL_PROFILE_EXPECTED", "slurm_context": False,
            "native_marlin_required": False,
            "python": local_guard.PYTHON_VERSION,
            "torch": local_guard.TORCH_VERSION,
            "transformers": local_guard.TRANSFORMERS_VERSION,
            "gptqmodel": local_guard.GPTQMODEL_VERSION,
            "cuda": local_guard.CUDA_VERSION,
            "device_name": local_guard.DEVICE_NAME,
            "uuid": "4999a46f-c726-ff58-f320-62476e9b46d2",
            "driver": "610.88", "capability": [12, 0],
            "total_memory_mib": 12227,
            "source_pins": dict(local_guard.SOURCE_PINS),
            "packages": dict(local_guard.PACKAGES),
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "expected.json"
            path.write_text(json.dumps(complete))
            self.assertEqual(local_guard.load_expected(path), complete)
            path.write_text(json.dumps(dict(complete, python="PENDING")))
            with self.assertRaises(ValueError):
                local_guard.load_expected(path)
            missing = dict(complete)
            missing.pop("driver")
            path.write_text(json.dumps(missing))
            with self.assertRaises(ValueError):
                local_guard.load_expected(path)
            path.write_text(json.dumps(dict(complete, source_pins={})))
            with self.assertRaises(ValueError):
                local_guard.load_expected(path)


def _strip_leading_guards(fn):
    """Remove only the allocation/env guard prefix, then compare the rest."""
    fn = ast.parse(ast.unparse(fn)).body[0]
    if fn.body and isinstance(fn.body[0], ast.Expr) and \
            isinstance(fn.body[0].value, ast.Constant) and \
            isinstance(fn.body[0].value.value, str):
        fn.body.pop(0)
    while fn.body:
        first = fn.body[0]
        guard = False
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Call):
            target = ast.unparse(first.value.func)
            guard = target in ("_require_allocation", "_require_local_profile")
        if isinstance(first, ast.If) and "SLURM" in ast.unparse(first.test):
            guard = True
        if not guard:
            break
        fn.body.pop(0)
    return ast.dump(fn)


class CountGateTests(unittest.TestCase):
    def test_independent_path_and_call_counts(self):
        self.assertTrue(tiny_local_proof.path_count_gate(34, 34, 34))
        for paths, calls in ((34, 33), (33, 34), (35, 35), (33, 33)):
            self.assertFalse(tiny_local_proof.path_count_gate(paths, calls, 34))


class SourceParityTests(unittest.TestCase):
    def test_preserved_function_asts_and_no_forbidden_imports(self):
        old = ast.parse(OLD.read_text())
        new = ast.parse((HERE / "local_surrogate.py").read_text())
        old_fns = {n.name: n for n in old.body if isinstance(n, ast.FunctionDef)}
        new_fns = {n.name: n for n in new.body if isinstance(n, ast.FunctionDef)}
        for name in old_fns:
            if name in {"_require_allocation", "set_allocation_observation"}:
                continue
            self.assertIn(name, new_fns)
            self.assertEqual(_strip_leading_guards(old_fns[name]),
                             _strip_leading_guards(new_fns[name]), name)
        self.assertEqual(local_guard.SOURCE_PINS, {
            k: v for entries in local_surrogate.SOURCE_PINS.values()
            for k, v in entries.items()})
        forbidden = {"subprocess", "ctypes", "socket", "requests", "urllib"}
        for path in (HERE / "local_guard.py", HERE / "local_surrogate.py",
                     HERE / "tiny_local_proof.py"):
            tree = ast.parse(path.read_text())
            names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.add(node.module.split(".")[0])
            self.assertFalse(names & forbidden, (path.name, names & forbidden))
        tree = ast.parse((HERE / "tiny_local_proof.py").read_text())
        self.assertFalse(any(isinstance(n, ast.Import) and
                             any(a.name in ("torch", "transformers", "gptqmodel")
                                 for a in n.names) for n in tree.body))


from test_resource_proof import ResourceTests  # noqa: E402,F401
from test_bias037 import Bias037Tests  # noqa: E402,F401


if __name__ == "__main__":
    unittest.main()
