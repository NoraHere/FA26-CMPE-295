import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import prepare_local_env as env


CORE = {"torch": "2.14.1+cu130", "transformers": "5.20.2",
        "gptqmodel": "7.8.0", "safetensors": "0.8.0"}


def _lock():
    names = [f"pkg{i:02d}" for i in range(89)] + list(CORE)
    return {"kind": "HPC_STDLIB_ONLY_INTERPRETER_AND_DIST_METADATA",
            "python_version": "3.11.13 (main, Jun  1 2026, 00:00:00) [GCC 11.5.0]",
            "python_version_info": [3, 11, 13],
            "python_executable": "/hpc/python",
            "python_executable_sha256": "0" * 64,
            "packages": [{"name": n, "version": CORE.get(n, "1.0.0"), "requires": []}
                         for n in names],
            "torch_imported": False, "transformers_imported": False}


def _wheel(path, name, version, tag="py3-none-any"):
    _wheel_multi(path, name, version, [tag])


def _wheel_multi(path, name, version, tags, nested=False):
    dist = name.replace("-", "_")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{dist}-{version}.dist-info/METADATA",
                    f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        body = "Wheel-Version: 1.0\nGenerator: invented\nRoot-Is-Purelib: true\n"
        body += "".join(f"Tag: {tag}\n" for tag in tags)
        zf.writestr(f"{dist}-{version}.dist-info/WHEEL", body)
        if nested:
            zf.writestr("vendor/vendored.dist-info/METADATA",
                        "Metadata-Version: 2.1\nName: vendored\nVersion: 9.9.9\n")
            zf.writestr("vendor/vendored.dist-info/WHEEL",
                        "Wheel-Version: 1.0\nTag: py3-none-any\n")


def _args(tmp, lock, wheels, plan, venv, runroot, addendum, target_receipt):
    return SimpleNamespace(lock=str(lock), wheel_dir=str(wheels),
                           python=str(tmp / "allowed" / "python"),
                           venv=str(venv), run_root=str(runroot), plan=str(plan),
                           addendum=str(addendum), local_python_version="3.11.15",
                           glibc_receipt=str(target_receipt), glibc="2.43",
                           allowed_root=[str(tmp / "allowed")])


class LocalEnvTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.allowed = self.root / "allowed"
        self.allowed.mkdir()
        self.wheels = self.allowed / "wheels"
        self.wheels.mkdir()
        self.lock = self.allowed / "lock.json"
        self.lock.write_text(json.dumps(_lock()), encoding="utf-8")
        self.python = self.allowed / "python"
        self.python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.python.chmod(0o755)
        self.addendum = self.allowed / "addendum007.txt"
        self.addendum.write_text("invented addendum007", encoding="utf-8")
        self._addendum_patch = mock.patch.object(
            env, "ADDENDUM_SHA", env._sha_file(self.addendum))
        self._addendum_patch.start()
        self.target_receipt = self.allowed / "target.json"
        self.target_receipt.write_text(json.dumps({
            "schema": "j3-local-target-metadata-v1",
            "python_path": str(self.python.resolve()),
            "python_sha256": env._sha_file(self.python),
            "python_version": "3.11.15",
            "glibc": "2.43",
            "soabi": "cpython-311-x86_64-linux-gnu",
        }), encoding="utf-8")
        self._write_all_wheels()
        self.venv = self.allowed / "venv"
        self.runroot = self.allowed / "run"
        self.plan = self.allowed / "plan.json"

    def tearDown(self):
        self._addendum_patch.stop()
        self.tmp.cleanup()

    def _write_all_wheels(self):
        for pkg in _lock()["packages"]:
            _wheel(self.wheels / f"{pkg['name']}-{pkg['version']}-py3-none-any.whl",
                   pkg["name"], pkg["version"])

    def _args(self):
        return _args(self.root, self.lock, self.wheels, self.plan, self.venv,
                     self.runroot, self.addendum, self.target_receipt)

    def _ready_plan(self):
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        return plan

    def _fake_run(self, cmd, env=None):
        if "venv" in cmd:
            v = Path(cmd[-1])
            (v / "bin").mkdir(parents=True, exist_ok=True)
            (v / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
            (v / "bin" / "python").chmod(0o755)
            return {"cmd": cmd, "returncode": 0, "stdout": "", "stderr": ""}
        if "-c" in cmd and "-S" in cmd and "sys.version_info" in cmd[-1]:
            return {"cmd": cmd, "returncode": 0,
                    "stdout": json.dumps({"version": [3, 11, 15], "executable": cmd[0]}) + "\n",
                    "stderr": ""}
        if "-c" in cmd and "importlib.metadata" in cmd[-1]:
            installed = [[p["name"].upper() if i == 0 else p["name"], p["version"]]
                         for i, p in enumerate(_lock()["packages"])]
            installed += [["pip", "24.0"], ["setuptools", "70.0"]]
            return {"cmd": cmd, "returncode": 0, "stdout": json.dumps(installed) + "\n",
                    "stderr": ""}
        return {"cmd": cmd, "returncode": 0, "stdout": "", "stderr": ""}

    def test_plan_ready_deterministic_and_no_environment_mutation(self):
        plan = self._ready_plan()
        self.assertEqual(plan["status"], "PLAN_READY")
        self.assertEqual(len(plan["packages"]), 93)
        self.assertFalse(self.venv.exists())
        self.assertFalse(self.runroot.exists())
        self.assertTrue(self.plan.is_file())
        first = self.plan.read_bytes()
        self.plan.unlink()
        plan2 = self._ready_plan()
        self.assertEqual(env._canonical(plan), env._canonical(plan2))
        self.assertEqual(first, env._canonical(plan2))

    def test_missing_exact_version_is_incomplete(self):
        missing = _lock()["packages"][0]
        (self.wheels / f"{missing['name']}-{missing['version']}-py3-none-any.whl").unlink()
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_INCOMPLETE")
        self.assertEqual(plan["missing"][0]["name"], missing["name"])

    def test_wrong_abi_is_incomplete(self):
        pkg = _lock()["packages"][0]
        (self.wheels / f"{pkg['name']}-{pkg['version']}-py3-none-any.whl").unlink()
        _wheel(self.wheels / f"{pkg['name']}-{pkg['version']}-cp312-cp312-linux_x86_64.whl",
               pkg["name"], pkg["version"], "cp312-cp312-linux_x86_64")
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_INCOMPLETE")

    def test_ambiguous_same_version_rejected(self):
        pkg = _lock()["packages"][0]
        _wheel(self.wheels / f"{pkg['name']}-{pkg['version']}-1-py3-none-any.whl",
               pkg["name"], pkg["version"])
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_INCOMPLETE")
        self.assertTrue(any("ambiguous" in r["reason"] for r in plan["rejected"]))

    def test_newer_abi3_too_new_glibc_and_filename_tag_mismatch_rejected(self):
        pkg = _lock()["packages"][0]
        pure = self.wheels / f"{pkg['name']}-{pkg['version']}-py3-none-any.whl"
        pure.unlink()
        _wheel(self.wheels / f"{pkg['name']}-{pkg['version']}-cp312-abi3-manylinux_2_17_x86_64.whl",
               pkg["name"], pkg["version"], "cp312-abi3-manylinux_2_17_x86_64")
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_INCOMPLETE")
        self.plan.unlink()
        # Replace with too-new glibc.
        for p in self.wheels.glob(f"{pkg['name']}-{pkg['version']}-*.whl"):
            p.unlink()
        _wheel(self.wheels / f"{pkg['name']}-{pkg['version']}-cp311-cp311-manylinux_2_99_x86_64.whl",
               pkg["name"], pkg["version"], "cp311-cp311-manylinux_2_99_x86_64")
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_INCOMPLETE")
        self.plan.unlink()
        # Filename says cp311 but WHEEL metadata says py3-none-any.
        for p in self.wheels.glob(f"{pkg['name']}-{pkg['version']}-*.whl"):
            p.unlink()
        _wheel(self.wheels / f"{pkg['name']}-{pkg['version']}-cp311-cp311-linux_x86_64.whl",
               pkg["name"], pkg["version"], "py3-none-any")
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_INCOMPLETE")

    def test_generic_py311_and_nested_vendor_root_identity(self):
        first, second = _lock()["packages"][0], _lock()["packages"][1]
        (self.wheels / f"{first['name']}-{first['version']}-py3-none-any.whl").unlink()
        _wheel_multi(self.wheels / f"{first['name']}-{first['version']}-py311-none-any.whl",
                     first["name"], first["version"], ["py311-none-any"])
        (self.wheels / f"{second['name']}-{second['version']}-py3-none-any.whl").unlink()
        _wheel_multi(self.wheels / f"{second['name']}-{second['version']}-py3-none-any.whl",
                     second["name"], second["version"], ["py3-none-any"], nested=True)
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_READY")

    def test_filename_cp312_cannot_be_bypassed_by_extra_metadata_cp311(self):
        pkg = _lock()["packages"][0]
        (self.wheels / f"{pkg['name']}-{pkg['version']}-py3-none-any.whl").unlink()
        _wheel_multi(self.wheels / f"{pkg['name']}-{pkg['version']}-cp312-cp312-linux_x86_64.whl",
                     pkg["name"], pkg["version"],
                     ["cp312-cp312-linux_x86_64", "cp311-cp311-linux_x86_64"])
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_INCOMPLETE")

    def test_compressed_platform_and_pure_py2py3_tags_accepted(self):
        first, second = _lock()["packages"][0], _lock()["packages"][1]
        (self.wheels / f"{first['name']}-{first['version']}-py3-none-any.whl").unlink()
        _wheel_multi(
            self.wheels / f"{first['name']}-{first['version']}-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
            first["name"], first["version"],
            ["cp311-cp311-manylinux2014_x86_64",
             "cp311-cp311-manylinux_2_17_x86_64",
             "cp311-cp311-manylinux_2_28_x86_64"])
        (self.wheels / f"{second['name']}-{second['version']}-py3-none-any.whl").unlink()
        _wheel_multi(self.wheels / f"{second['name']}-{second['version']}-py2.py3-none-any.whl",
                     second["name"], second["version"], ["py2-none-any", "py3-none-any"])
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_READY")

    def test_valid_older_abi3_accepted(self):
        pkg = _lock()["packages"][0]
        (self.wheels / f"{pkg['name']}-{pkg['version']}-py3-none-any.whl").unlink()
        _wheel(self.wheels / f"{pkg['name']}-{pkg['version']}-cp310-abi3-manylinux_2_17_x86_64.whl",
               pkg["name"], pkg["version"], "cp310-abi3-manylinux_2_17_x86_64")
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_READY")

    def test_known_core_hash_mismatch_rejected(self):
        with mock.patch.object(env, "KNOWN_CORE_HASHES",
                               {"transformers": "f" * 64}):
            plan = env.plan_command(self._args())
        self.assertEqual(plan["status"], "PLAN_INCOMPLETE")
        self.assertTrue(any("known core" in m["reason"] for m in plan["missing"]))

    def test_modified_plan_wheel_and_existing_roots_refused(self):
        plan = self._ready_plan()
        digest = env._plan_sha(plan)
        args = self._args()
        args.plan_sha256 = digest
        with mock.patch.object(env, "_run", side_effect=AssertionError("must not execute")):
            Path(args.plan).write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                env.apply_command(args)
        # Restore a valid plan and mutate a wheel instead.
        self.plan.unlink()
        plan = self._ready_plan()
        args = self._args()
        args.plan_sha256 = env._plan_sha(plan)
        wheel = Path(next(iter(plan["wheels"].values()))["path"])
        wheel.write_bytes(b"changed")
        with mock.patch.object(env, "_run", side_effect=AssertionError("must not execute")):
            with self.assertRaises(ValueError):
                env.apply_command(args)
        # Existing venv is refused before execution.
        self.venv.mkdir()
        self.plan.unlink()
        plan = self._ready_plan()
        args = self._args()
        args.plan_sha256 = env._plan_sha(plan)
        with mock.patch.object(env, "_run", side_effect=AssertionError("must not execute")):
            with self.assertRaises(ValueError):
                env.apply_command(args)

    def test_symlink_escape_refused(self):
        plan = self._ready_plan()
        args = self._args()
        args.plan_sha256 = env._plan_sha(plan)
        outside = self.root / "outside"
        outside.mkdir()
        (self.allowed / "link").symlink_to(outside, target_is_directory=True)
        args.run_root = str(self.allowed / "link" / "run")
        with mock.patch.object(env, "_run", side_effect=AssertionError("must not execute")):
            with self.assertRaises(ValueError):
                env.apply_command(args)

    def test_bad_plan_never_executes(self):
        pkg = _lock()["packages"][0]
        (self.wheels / f"{pkg['name']}-{pkg['version']}-py3-none-any.whl").unlink()
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan = env.plan_command(self._args())
        args = self._args()
        args.plan_sha256 = env._plan_sha(plan)
        with mock.patch.object(env, "_run", side_effect=AssertionError("must not execute")):
            with self.assertRaises(ValueError):
                env.apply_command(args)
        self.assertFalse(self.venv.exists())
        self.assertFalse(self.runroot.exists())

    def test_apply_success_and_partial_failure_kept(self):
        plan = self._ready_plan()
        args = self._args()
        args.plan_sha256 = env._plan_sha(plan)
        with mock.patch.object(env, "_run", side_effect=self._fake_run):
            success = env.apply_command(args)
        self.assertEqual(success["status"], "ENVIRONMENT_PREPARED_NOT_GPU_QUALIFIED")
        self.assertFalse(success["ready_for_fit"])
        self.assertTrue((self.runroot / ".started.json").is_file())
        self.assertTrue((self.runroot / "success.json").is_file())
        self.assertTrue(self.venv.is_dir())
        # A second apply refuses the existing root/venv.
        with self.assertRaises(ValueError):
            env.apply_command(args)

        # Fresh fixture for a dependency failure after partial install.
        self.runroot2 = self.allowed / "run2"
        self.venv2 = self.allowed / "venv2"
        self.plan2 = self.allowed / "plan2.json"
        args2 = _args(self.root, self.lock, self.wheels, self.plan2, self.venv2,
                      self.runroot2, self.addendum, self.target_receipt)
        with mock.patch.object(env, "KNOWN_CORE_HASHES", {}):
            plan2 = env.plan_command(args2)
        args2.plan_sha256 = env._plan_sha(plan2)
        def failing(cmd, env=None):
            result = self._fake_run(cmd, env=env)
            if "-c" in cmd and "importlib" in cmd[-1]:
                result["stdout"] = json.dumps([["pkg00", "9.9.9"]]) + "\n"
            return result
        with mock.patch.object(env, "_run", side_effect=failing):
            with self.assertRaises(RuntimeError):
                env.apply_command(args2)
        self.assertTrue((self.runroot2 / "failure.json").is_file())
        self.assertTrue(self.venv2.is_dir())
        self.assertFalse((self.runroot2 / "success.json").exists())


if __name__ == "__main__":
    unittest.main()
