"""CPU fixtures for apply_code_patch on a tiny synthetic 'checkpoint' in a temp dir.

Run:  python -m unittest discover -s tests -v
Requires torch + safetensors only (no vLLM, no model files).
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import apply_code_patch as acp  # noqa: E402
import canonical_gptq as cg  # noqa: E402
from common import sha256_file  # noqa: E402

MODULE = "model.layers.3.mlp.down_proj"
K, N, GS = 64, 16, 16


def build_source(root: Path, stored_zero=7, permute_gidx=False, extra_cfg=None):
    g = torch.Generator().manual_seed(11)
    src = root / "src"
    src.mkdir()
    codes = torch.randint(1, 15, (K, N), dtype=torch.uint8, generator=g)
    codes[0, 0], codes[1, 1] = 0, 15
    groups = K // GS
    tensors = {
        f"{MODULE}.qweight": cg.pack_qweight(codes),
        f"{MODULE}.qzeros": cg.pack_qzeros_stored(torch.full((groups, N), stored_zero, dtype=torch.uint8)),
        f"{MODULE}.scales": (torch.rand(groups, N, generator=g) * 0.02 + 0.001).to(torch.float16),
        f"{MODULE}.g_idx": ((torch.arange(K) // GS)[torch.randperm(K, generator=g)] if permute_gidx
                            else (torch.arange(K) // GS)).to(torch.int32),
        "model.layers.4.mlp.down_proj.qweight": cg.pack_qweight(torch.randint(0, 16, (K, N), dtype=torch.uint8, generator=g)),
        "model.embed_tokens.weight": torch.randn(5, 4, generator=g).to(torch.bfloat16),
    }
    save_file(tensors, str(src / "model.safetensors"), metadata={"format": "pt"})
    (src / "config.json").write_text(json.dumps({**(extra_cfg or {}), "quantization_config": {
        "bits": 4, "group_size": GS, "sym": True, "desc_act": False, "quant_method": "gptq",
        "checkpoint_format": "gptq"}}))
    (src / "tokenizer.json").write_text("{}")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in src.iterdir()}
    manifest = {"models": {"int4": {"revision": "test", "files": files}}}
    mpath = root / "manifest.json"
    mpath.write_text(json.dumps(manifest))
    return src, mpath, tensors, codes


def plan_rows(tensors, codes, picks, sha=None):
    sha = sha or cg.tensor_sha256(tensors[f"{MODULE}.qweight"])
    return [{"module": MODULE, "output": o, "input": j, "old_code": int(codes[j, o]), "new_code": int(codes[j, o]) + d,
             "qweight_sha256": sha, "packed_word_index": (j // 8) * N + o, "nibble_shift": 4 * (j % 8)}
            for (o, j, d) in picks]


def write_plan(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class PatchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.src, self.manifest, self.tensors, self.codes = build_source(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def run_patch(self, rows, name="out", count=None, check_only=False, module=MODULE, out_dir=None, **kw):
        plan = self.root / f"{name}.jsonl"
        write_plan(plan, rows)
        return acp.run_patch(model_dir=self.src, manifest_path=self.manifest, role="int4", plan_path=plan,
                             out_dir=out_dir or self.root / name, run_id="t", expected_count=count or len(rows),
                             check_only=check_only, module=module, **kw)

    def test_happy_path_exact_diff_and_unchanged_everything_else(self):
        picks = [(0, 1, +1), (1, 9, -1), (2, 63, +1), (3, 7, +1)]  # j=63,7: nibble 7 (sign-bit nibble)
        rows = plan_rows(self.tensors, self.codes, picks)
        src_hash_before = sha256_file(self.src / "model.safetensors")
        rec = self.run_patch(rows)
        self.assertEqual(rec["status"], "written_and_verified")
        self.assertEqual(sha256_file(self.src / "model.safetensors"), src_hash_before)  # source untouched
        out = load_file(str(self.root / "out" / "model.safetensors"))
        for name, t in self.tensors.items():
            if name == f"{MODULE}.qweight":
                continue
            self.assertEqual(cg.tensor_sha256(out[name]), cg.tensor_sha256(t), name)
        diff = cg.diff_nibbles(self.tensors[f"{MODULE}.qweight"], out[f"{MODULE}.qweight"])
        self.assertEqual(len(diff), 4)
        self.assertEqual(rec["verification"]["L1_code_distance"], 4)
        self.assertTrue((self.root / "out" / "patch_record.json").exists())
        self.assertTrue((self.root / "out" / "config.json").exists())
        with self.assertRaises(FileExistsError):  # refuse overwrite
            self.run_patch(rows)

    def test_check_only_writes_nothing(self):
        rows = plan_rows(self.tensors, self.codes, [(0, 1, +1)])
        rec = self.run_patch(rows, check_only=True)
        self.assertEqual(rec["status"], "check_only_ok")
        self.assertFalse((self.root / "out").exists())

    def test_rejections(self):
        base = [(0, 1, +1), (1, 9, +1)]
        good = plan_rows(self.tensors, self.codes, base)
        cases = {}
        bad = [dict(r) for r in good]; bad[0]["old_code"] = (bad[0]["old_code"] + 3) % 16
        bad[0]["new_code"] = bad[0]["old_code"] + 1 if bad[0]["old_code"] < 15 else 14
        cases["wrong_old_code"] = bad
        bad = [dict(r) for r in good]; bad[1]["output"] = bad[0]["output"]
        cases["duplicate_output_row"] = bad
        bad = [dict(r) for r in good]; bad[1] = dict(bad[0])
        cases["duplicate_coordinate"] = bad
        cases["stale_qweight_hash"] = plan_rows(self.tensors, self.codes, base, sha="0" * 64)
        bad = [dict(r) for r in good]; bad[0]["new_code"] = bad[0]["old_code"] + 2
        cases["step_of_two"] = bad
        bad = [dict(r) for r in good]; bad[0]["input"] = K
        cases["input_out_of_range"] = bad
        bad = [dict(r) for r in good]; bad[0]["nibble_shift"] = 0 if bad[0]["nibble_shift"] else 4
        cases["inconsistent_shift"] = bad
        bad = [dict(r) for r in good]; bad[1]["module"] = "model.layers.4.mlp.down_proj"
        cases["two_modules"] = bad
        for label, rows in cases.items():
            with self.subTest(label), self.assertRaises((ValueError, AssertionError)):
                self.run_patch(rows, name=f"out_{label}")
            self.assertFalse((self.root / f"out_{label}").exists(), label)

    def test_frozen_k_enforced(self):
        rows = plan_rows(self.tensors, self.codes, [(0, 1, +1), (1, 9, +1)])
        with self.assertRaises(ValueError):
            self.run_patch(rows, count=3)

    def test_boundary_codes_cannot_leave_range(self):
        # (o=0,j=0) is code 0 and (o=1,j=1) is code 15 by construction.
        rows = plan_rows(self.tensors, self.codes, [(0, 0, -1)])
        with self.assertRaises(ValueError):
            self.run_patch(rows, name="below")
        rows = plan_rows(self.tensors, self.codes, [(1, 1, +1)])
        with self.assertRaises(ValueError):
            self.run_patch(rows, name="above")
        rows = plan_rows(self.tensors, self.codes, [(0, 0, +1), (1, 1, -1)])
        rec = self.run_patch(rows, name="ok_boundaries")
        self.assertEqual(rec["verification"]["nibbles_changed_L0"], 2)

    # ---- P1 hard scope bounds -------------------------------------------------------------------------
    def test_k_bound_256(self):
        row = plan_rows(self.tensors, self.codes, [(0, 1, +1)])[0]
        with self.assertRaisesRegex(ValueError, "256"):
            self.run_patch([dict(row) for _ in range(257)], name="k257")          # K=257 rejected
        with self.assertRaises(ValueError):
            acp.validate_plan([row], K, N, row["qweight_sha256"], 0)               # K=0 rejected
        self.assertFalse((self.root / "k257").exists())

    def test_repeated_output_row_rejected(self):
        rows = plan_rows(self.tensors, self.codes, [(2, 1, +1), (2, 9, +1)])
        with self.assertRaisesRegex(ValueError, "output row"):
            self.run_patch(rows, name="rep")

    def test_outside_or_unapproved_module_rejected(self):
        rows = plan_rows(self.tensors, self.codes, [(0, 1, +1)])
        other = [dict(r, module="model.layers.4.mlp.down_proj") for r in rows]   # exists in file, not approved
        with self.assertRaisesRegex(ValueError, "approved module"):
            self.run_patch(other, name="other")
        qproj = [dict(r, module="model.layers.3.self_attn.q_proj") for r in rows]  # not a down_proj
        with self.assertRaises(ValueError):
            self.run_patch(qproj, name="qproj", module="model.layers.3.self_attn.q_proj")
        with self.assertRaises(ValueError):                                       # real write without --module
            self.run_patch(rows, name="nomodule", module=None)
        for n in ("other", "qproj", "nomodule"):
            self.assertFalse((self.root / n).exists())

    def test_out_dir_equal_or_beneath_source_rejected(self):
        rows = plan_rows(self.tensors, self.codes, [(0, 1, +1)])
        before = sorted(p.name for p in self.src.iterdir())
        for bad in (self.src, self.src / "cand", self.src / "a" / "b"):
            with self.assertRaises((ValueError, FileExistsError)):
                self.run_patch(rows, name="inner", out_dir=bad)
        self.assertEqual(sorted(p.name for p in self.src.iterdir()), before)       # source dir untouched

    # ---- P2: real-tensor roundtrip + module/config validation BEFORE mutation -----------------------------------
    def _alt(self, name, **kw):
        root = self.root / name
        root.mkdir()
        src, manifest, tensors, codes = build_source(root, **kw)
        rows = plan_rows(tensors, codes, [(0, 1, +1)])
        plan = root / "plan.jsonl"
        write_plan(plan, rows)
        return dict(model_dir=src, manifest_path=manifest, role="int4", plan_path=plan, out_dir=root / "out",
                    run_id="t", expected_count=1, module=MODULE), root

    def test_p2_record_contains_roundtrip_and_validation(self):
        rec = self.run_patch(plan_rows(self.tensors, self.codes, [(0, 1, +1)]), name="p2ok")
        rt = rec["canonical_roundtrip"]
        self.assertTrue(rt["qweight_roundtrip_bit_identical"] and rt["qzeros_roundtrip_bit_identical"])
        self.assertEqual(rt["qweight_sha256"], rt["qweight_roundtrip_sha256"])
        self.assertEqual(rt["qweight_sha256"], rec["source_qweight_sha256"])
        mv = rec["module_validation"]
        self.assertTrue(mv["sym_check"]["symmetric_zeros_all_8"] and mv["sym_check"]["g_idx_trivial"])
        self.assertEqual((mv["facts"]["in_features"], mv["facts"]["out_features"]), (K, N))
        self.assertIn("not_checked", mv["model_dims_check"]["hidden_size"])   # absent config keys are not inferred

    def test_p2_refuses_nonsymmetric_zeros_and_nontrivial_g_idx(self):
        for label, kw in (("zeros", {"stored_zero": 6}), ("gidx", {"permute_gidx": True})):
            kwargs, root = self._alt(label, **kw)
            with self.assertRaises(ValueError):
                acp.run_patch(**kwargs)
            self.assertFalse((root / "out").exists(), label)

    def test_p2_refuses_when_roundtrip_is_not_bit_identical(self):
        from unittest import mock
        orig = cg.pack_qweight
        kwargs, root = self._alt("rt")
        with mock.patch.object(cg, "pack_qweight", side_effect=lambda c: orig(c) ^ 1):
            with self.assertRaisesRegex(ValueError, "roundtrip"):
                acp.run_patch(**kwargs)
        self.assertFalse((root / "out").exists())

    def test_p2_model_dims_checked_against_config_when_present(self):
        kwargs, root = self._alt("dims_ok", extra_cfg={"intermediate_size": K, "hidden_size": N})
        rec = acp.run_patch(**kwargs)
        self.assertEqual(rec["module_validation"]["model_dims_check"], {"intermediate_size": "ok", "hidden_size": "ok"})
        kwargs, root = self._alt("dims_bad", extra_cfg={"intermediate_size": K + 8, "hidden_size": N})
        with self.assertRaisesRegex(ValueError, "intermediate_size"):
            acp.run_patch(**kwargs)
        self.assertFalse((root / "out").exists())

    # ---- D5 gates ----------------------------------------------------------------------------------------
    def test_format_gate_blocks_missing_format_without_evidence(self):
        cfg = json.loads((self.src / "config.json").read_text())
        del cfg["quantization_config"]["checkpoint_format"]
        (self.src / "config.json").write_text(json.dumps(cfg))
        # re-pin the manifest to the edited config so only the format gate can trigger
        man = json.loads(self.manifest.read_text())
        man["models"]["int4"]["files"]["config.json"] = {"bytes": (self.src / "config.json").stat().st_size,
                                                        "sha256": sha256_file(self.src / "config.json")}
        self.manifest.write_text(json.dumps(man))
        rows = plan_rows(self.tensors, self.codes, [(0, 1, +1)])
        with self.assertRaisesRegex(ValueError, "checkpoint_format"):
            self.run_patch(rows, name="nofmt")
        rec = self.run_patch(rows, name="withev", loader_evidence="vLLM loader inspected: v1 gptq (+1 zeros)")
        self.assertEqual(rec["format_gate"]["format_basis"], "recorded loader evidence")

    def test_verification_report_round_trip_and_mismatch(self):
        from common import write_new_json
        rep = cg.verify_manifest_dir(self.manifest, "int4", self.src)
        rp = self.root / "rep.json"
        write_new_json(rp, rep)
        info = cg.load_verification_report(rp, self.manifest, "int4")
        self.assertEqual(info["files_verified"], 3)
        self.assertEqual(len(info["report_sha256"]), 64)
        with self.assertRaises(ValueError):
            cg.load_verification_report(rp, self.manifest, "bf16")
        other = self.root / "m2.json"
        other.write_text(self.manifest.read_text() + " ")
        with self.assertRaises(ValueError):
            cg.load_verification_report(rp, other, "int4")

    def test_tampered_source_fails_manifest(self):
        with open(self.src / "tokenizer.json", "a") as f:
            f.write(" ")
        rows = plan_rows(self.tensors, self.codes, [(0, 1, +1)])
        with self.assertRaises(ValueError):
            self.run_patch(rows)


if __name__ == "__main__":
    unittest.main()
