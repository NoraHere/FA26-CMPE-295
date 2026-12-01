"""CPU fixtures for native_guard_gate (synthetic plan/captures only). Not executed by the author."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import native_guard_gate as gg  # noqa: E402

EDITED = [5, 100]


def make_plan(ids=None):
    ids = ids or (["gsm8k-main-train-3217"] + gg.GUARD_IDS)
    rows = []
    for ident in ids:
        for kind in ("numeric", "numeric", "marker_probe"):
            rows.append({"row": len(rows), "example_id": ident, "kind": kind})
    return {"examples": [{"id": i} for i in ids], "rows": rows}


def tensors(plan, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(plan["rows"])
    x = torch.randn(n, 64, generator=g)
    yb = torch.randn(n, gg.N_OUT, generator=g) * 10
    return x, yb


def rows_of(plan, ident, kind="numeric"):
    return [r["row"] for r in plan["rows"] if r["example_id"] == ident and r["kind"] == kind]


class GateLogic(unittest.TestCase):
    def setUp(self):
        self.plan = make_plan()
        self.x, self.yb = tensors(self.plan)

    def gate(self, yc, x_cand=None, yb=None, plan=None, cols=EDITED):
        return gg.evaluate_gate(plan or self.plan, self.x, self.x if x_cand is None else x_cand,
                                self.yb if yb is None else yb, yc, cols)

    def test_pass_when_only_edited_columns_change_slightly(self):
        yc = self.yb.clone()
        yc[:, EDITED] += 0.5
        rep = self.gate(yc)
        self.assertTrue(rep["passed"], rep["failures"])
        self.assertTrue(rep["input_equal_exact"] and rep["unedited_columns_exactly_unchanged"])
        self.assertEqual(set(rep["guards"]), set(gg.GUARD_IDS))
        for g in rep["guards"].values():
            self.assertEqual(g["numeric_rows"], 2)
            self.assertLessEqual(g["relative_perturbation"], gg.THRESHOLD)
            self.assertEqual(g["outputs_per_row"], 2048)

    def test_unedited_column_change_fails_without_tolerance(self):
        yc = self.yb.clone()
        yc[0, 7] = torch.nextafter(yc[0, 7], torch.tensor(float("inf")))   # one ulp, unedited column
        rep = self.gate(yc)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["unedited_columns_exactly_unchanged"])
        self.assertEqual(rep["unedited_columns_changed_elements"], 1)

    def test_large_guard_perturbation_fails_and_marker_rows_are_ignored(self):
        guard = gg.GUARD_IDS[0]
        yc = self.yb.clone()
        yc[rows_of(self.plan, guard, "marker_probe"), 5] += 1e6     # marker row only: must not count
        self.assertTrue(self.gate(yc)["passed"])
        yc = self.yb.clone()
        yc[rows_of(self.plan, guard)[0], 5] += 1e4                  # numeric row: violates 0.005
        rep = self.gate(yc)
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["guards"][guard]["passed"])
        self.assertTrue(all(rep["guards"][g]["passed"] for g in gg.GUARD_IDS[1:]))

    def test_non_guard_examples_are_not_checked(self):
        yc = self.yb.clone()
        yc[rows_of(self.plan, "gsm8k-main-train-3217"), 5] += 1e6   # a target row, not a hard guard
        self.assertTrue(self.gate(yc)["passed"])

    def test_threshold_is_inclusive_and_zero_baseline_has_no_epsilon(self):
        yb = torch.zeros_like(self.yb)
        guard = gg.GUARD_IDS[0]
        r0 = rows_of(self.plan, guard)[0]
        yb[r0, 5] = 200.0
        yc = yb.clone()
        yc[r0, 5] += 1.0                                            # 1/200 == 0.005 exactly
        rep = self.gate(yc, yb=yb)
        self.assertTrue(rep["passed"], rep["failures"])
        self.assertEqual(rep["guards"][guard]["relative_perturbation"], 0.005)
        yc[r0, 5] += 0.001
        self.assertFalse(self.gate(yc, yb=yb)["passed"])
        # a different guard has an all-zero baseline: zero difference passes, any difference fails
        other = gg.GUARD_IDS[1]
        self.assertEqual(rep["guards"][other]["relative_perturbation"], 0.0)
        yc2 = yb.clone()
        yc2[rows_of(self.plan, other)[0], 100] = 1e-12
        rep2 = self.gate(yc2, yb=yb)
        self.assertFalse(rep2["passed"])
        self.assertIsNone(rep2["guards"][other]["relative_perturbation"])
        self.assertFalse(rep2["guards"][other]["passed"])

    def test_precondition_failures(self):
        yc = self.yb.clone()
        x2 = self.x.clone()
        x2[1, 1] += 1e-6
        self.assertFalse(self.gate(yc, x_cand=x2)["passed"])                    # inputs not exactly equal
        self.assertFalse(self.gate(yc, x_cand=self.x.double())["passed"])       # dtype differs
        bad = yc.clone()
        bad[3, 3] = float("nan")
        self.assertFalse(self.gate(bad)["passed"])                              # non-finite
        bad[3, 3] = float("inf")
        self.assertFalse(self.gate(bad)["passed"])
        self.assertFalse(self.gate(yc[:, :2047])["passed"])                     # wrong output width
        self.assertFalse(self.gate(yc[:-1])["passed"])                          # wrong row count
        self.assertFalse(self.gate(yc, cols=[])["passed"])                      # no edited columns
        self.assertFalse(self.gate(yc, cols=[2048])["passed"])                  # out of range

    def test_missing_guard_rows_fail(self):
        plan = make_plan(ids=["gsm8k-main-train-3217"] + gg.GUARD_IDS[:-1])     # 4315 absent
        x, yb = tensors(plan)
        yc = yb.clone()
        yc[:, EDITED] += 0.5
        rep = gg.evaluate_gate(plan, x, x, yb, yc, EDITED)
        self.assertFalse(rep["passed"])
        self.assertIn("gsm8k-main-train-4315: no numeric plan rows", rep["failures"])

    def test_guard_ids_are_the_six_frozen_ids(self):
        self.assertEqual(gg.GUARD_IDS, [f"gsm8k-main-train-{n}" for n in (3307, 1945, 926, 3628, 1657, 4315)])
        self.assertEqual((gg.LAYER, gg.N_OUT, gg.THRESHOLD), (25, 2048, 0.005))


class GateCli(unittest.TestCase):
    def build(self, root: Path, plan_sha_in_summary=None, edit_unedited=False):
        from common import sha256_file
        from safetensors.torch import save_file
        plan = make_plan()
        (root / "plan.json").write_text(json.dumps(plan))
        plan_sha = sha256_file(root / "plan.json")
        x, yb = tensors(plan)
        yc = yb.clone()
        yc[:, EDITED] += 0.5
        if edit_unedited:
            yc[0, 9] += 1.0
        for name, y in (("base", yb), ("cand", yc)):
            d = root / name
            d.mkdir()
            save_file({gg.KEY_IN: x.to(torch.bfloat16), gg.KEY_OUT: y.to(torch.bfloat16)}, str(d / "capture.safetensors"))
            (d / "capture_summary.json").write_text(json.dumps({
                "plan_sha256": plan_sha_in_summary or plan_sha, "capture_sha256": sha256_file(d / "capture.safetensors"),
                "label": name}))
        (root / "rec.json").write_text(json.dumps({"module": gg.MODULE, "run_id": "R",
                                                   "actual_edits": [{"output": o} for o in EDITED]}))
        return ["--plan", str(root / "plan.json"), "--base-capture", str(root / "base"), "--cand-capture", str(root / "cand"),
                "--patch-record", str(root / "rec.json"), "--out", str(root / "report.json")]

    def test_cli_pass_writes_new_report_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            argv = self.build(Path(t))
            self.assertEqual(gg.main(argv), 0)
            rep = json.loads((Path(t) / "report.json").read_text())
            self.assertTrue(rep["passed"])
            for k in ("plan_sha256", "patch_record_sha256", "baseline", "candidate", "outputs_finite", "guards"):
                self.assertIn(k, rep)
            self.assertEqual(rep["baseline"]["capture_sha256"], rep["baseline"]["summary_capture_sha256"])
            with self.assertRaises(FileExistsError):
                gg.main(argv)

    def test_cli_nonzero_exit_on_plan_hash_mismatch_and_on_unedited_change(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(gg.main(self.build(Path(t), plan_sha_in_summary="0" * 64)), 1)
            rep = json.loads((Path(t) / "report.json").read_text())
            self.assertFalse(rep["passed"])
            self.assertTrue(any("plan_sha256" in f for f in rep["failures"]))
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(gg.main(self.build(Path(t), edit_unedited=True)), 1)
            rep = json.loads((Path(t) / "report.json").read_text())
            self.assertFalse(rep["unedited_columns_exactly_unchanged"])


if __name__ == "__main__":
    unittest.main()
