import ast
import sys
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
CHECKER = CODE / "refs" / "judge_compression_eval_001.py"


def _run_arm_nodes(path):
    tree = ast.parse(Path(path).read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_arm")
    assign = next(n for n in ast.walk(fn) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "profile" for t in n.targets)
                  and isinstance(n.value, ast.Call)
                  and isinstance(n.value.func, ast.Name)
                  and n.value.func.id == "_load")
    imp = next(n for n in ast.walk(fn) if isinstance(n, ast.ImportFrom)
               and n.module == "torch.profiler")
    prof_with = next(n for n in ast.walk(fn) if isinstance(n, ast.With)
                     and isinstance(n.items[0].context_expr, ast.Call)
                     and isinstance(n.items[0].context_expr.func, ast.Name)
                     and n.items[0].context_expr.func.id in ("profile", "torch_profile"))
    # Keep the actual assignment/import/context call; model body is not executed.
    prof_with.body = [ast.Pass()]
    return assign, imp, prof_with


def _real_checker():
    tree = ast.parse(CHECKER.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "profile_mismatches")
    ns = {"profile_evidence_errors": lambda profile, is_w4: []}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(CHECKER), "exec"), ns)
    return ns["profile_mismatches"]


def _execute(path, spec):
    assign, imp, prof_with = _run_arm_nodes(path)
    fake_torch = types.ModuleType("torch")
    fake_prof = types.ModuleType("torch.profiler")
    class Activity:
        CPU, CUDA = "cpu", "cuda"
    class FakeProfiler:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return object()
        def __exit__(self, *exc):
            return False
    fake_prof.ProfilerActivity = Activity
    fake_prof.profile = FakeProfiler
    fake_torch.profiler = fake_prof
    old = {k: sys.modules.get(k) for k in ("torch", "torch.profiler")}
    sys.modules["torch"], sys.modules["torch.profiler"] = fake_torch, fake_prof
    try:
        module = ast.fix_missing_locations(
            ast.Module(body=[assign, imp, prof_with], type_ignores=[]))
        ns = {"_load": lambda _: spec, "paths": {"profile_spec": "invented-profile.json"}}
        exec(compile(module, str(path), "exec"), ns)
        return ns
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class ProfileBindingTests(unittest.TestCase):
    def test_final_alias_keeps_profile_dictionary_and_real_checker_works(self):
        spec = {"expect": {"x": 1}, "w4_expect": {}}
        ns = _execute(HERE / "native_arm_final.py", spec)
        self.assertIs(ns["profile"], spec)
        self.assertIn("torch_profile", ns)
        self.assertEqual(_real_checker()({"x": 1}, ns["profile"], False), [])

    def test_old_unaliased_source_fails_the_same_binding(self):
        spec = {"expect": {"x": 1}, "w4_expect": {}}
        ns = _execute(HERE / "native_arm.py", spec)
        self.assertIsNot(ns["profile"], spec)
        with self.assertRaises(AttributeError):
            _real_checker()({"x": 1}, ns["profile"], False)

    def test_alias_diff_is_exactly_two_source_lines(self):
        old = (HERE / "native_arm.py").read_text().splitlines()
        new = (HERE / "native_arm_final.py").read_text().splitlines()
        diff = [(a, b) for a, b in zip(old, new) if a != b]
        self.assertEqual(diff, [
            ("            from torch.profiler import ProfilerActivity, profile",
             "            from torch.profiler import ProfilerActivity, profile as torch_profile"),
            ("            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:",
             "            with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:"),
        ])


if __name__ == "__main__":
    unittest.main()
