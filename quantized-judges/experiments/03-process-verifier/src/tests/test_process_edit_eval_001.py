"""Focused CPU fixtures for process_edit_eval_001.py. Tiny INVENTED tensors / metadata / toy models only: no real weights, no GPU, no model calls, no CONF.
Run:  python -m unittest discover -s work/process-edit-001/eval-code/tests -p test_process_edit_eval_001.py -v
(skips visibly when torch / safetensors / the exact frozen sources are unavailable)"""
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
    from safetensors.torch import load_file, save_file
    from safetensors import safe_open
    import process_edit_eval_001 as ev
    SKIP = None
except Exception as exc:                                                        # noqa: BLE001 -- visible skip, never a silent pass
    torch, ev, SKIP = None, None, f"unavailable: {exc!r}"
need = unittest.skipIf(SKIP is not None, f"fixtures skipped, {SKIP}")

PARAM = "model.layers.35.mlp.down_proj.weight"


def write(path, data: bytes):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)


def factors_and_manifest(cid="agent-a025", seed=0, W=None):
    """Invented 8x6 BF16 target; scale 2**-k halved until the rounded update is strictly within the 1% cap and changes values."""
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(8, 6, generator=g) * 0.1).to(torch.bfloat16) if W is None else W
    u64, v64 = torch.randn(8, generator=g).double(), torch.randn(6, generator=g).double()
    u32, v32 = u64.float(), v64.float()
    D32 = torch.outer(u32, v32)
    s = 1.0
    while True:
        Wn = ev.pe.apply_scale(W, D32, s)
        chk = ev.pe.independent_cap_check(W, Wn)
        if chk["within_cap"] and chk["changed_values"] >= 1:
            break
        s /= 2
        assert s > 1e-12
    wnorm = float(torch.linalg.vector_norm(W.double()))
    method = cid.split("-")[0]
    man = {"run_id": ev.pe.RUN_ID, "kind": "edit_proposal", "method": method, "amplitude": ev.AMP_OF[cid], "candidate_id": cid, "param": ev.PARAM, "layer": ev.LAYER, "status": "ok",
           "failure": None, "factors_file": f"{method}_factors.safetensors", "factors_file_sha256": "a" * 64, "source_param_sha256": ev.pe.tensor_sha(W), "cap_ratio": ev.pe.CAP_RATIO,
           "common": {"w_fro_norm": wnorm, "cap_ratio": ev.pe.CAP_RATIO, "cap_C": chk["cap_C"], "d_fro_norm_fp32_outer": 1.0, "u32_sha256": ev.pe.tensor_sha(u32),
                      "v32_sha256": ev.pe.tensor_sha(v32), "d32_sha256": ev.pe.tensor_sha(D32)},
           "scale": {"fp32_hex": ev.pe.f32_hex(s), "value": s, "value_hex": s.hex()}, "cap": chk, "expected_param_sha256": ev.pe.tensor_sha(Wn), "duplicate_of": None}
    return W, Wn, {"u64": u64, "v64": v64, "u32": u32, "v32": v32}, man


def make_source(root: Path, W):
    """Invented 'SPARE' directory: config, index, README, two shards (target in shard1 next to other tensors), tokenizer stub."""
    save_file({"model.embed.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4).to(torch.bfloat16), PARAM: W.clone(), "model.other.bias": torch.ones(4, dtype=torch.float32)},
              str(root / "shard1.safetensors"), metadata={"format": "pt", "note": "invented"})
    save_file({"lm_head.weight": torch.full((2, 2), 3.0, dtype=torch.bfloat16)}, str(root / "shard2.safetensors"), metadata={"format": "pt"})
    write(root / "model.safetensors.index.json", json.dumps({"weight_map": {PARAM: "shard1.safetensors", "model.embed.weight": "shard1.safetensors",
                                                                           "model.other.bias": "shard1.safetensors", "lm_head.weight": "shard2.safetensors"}}).encode())
    write(root / "config.json", b'{"invented": true}')
    write(root / "README.md", b"invented card")
    write(root / "tokenizer.json", b"{}")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": ev.pe.file_sha(p)} for p in sorted(root.iterdir())}
    return {"model_manifest": {"repo": "invented/repo", "revision": "r0", "files": files, "license_status": "unverified", "model_calls": 0},
            "model_files_sha256": {n: v["sha256"] for n, v in files.items()}}


def fake_chain(W, ids_ok, extra=None):
    """Minimal in-memory stand-in for verify_chain output (ids_ok: cid list sharing one artifact). agent-a100 failed, control-* missing."""
    mans, factors = {}, None
    for cid in ids_ok:
        _, Wn, factors, mans[cid] = factors_and_manifest(cid, 0, W)
    art = next(iter(mans.values()))["expected_param_sha256"]
    status = {c: "missing" for c in ev.EXPECTED_IDS}
    status.update({c: "ok" for c in ids_ok})
    status["agent-a100"] = "failed"
    mans["agent-a100"] = {"status": "failed", "failure": "invented failed proposal"}
    chain = {"capture": {"record_sha256": "c" * 64, "record": {"placement": {"runtime_sha256": "d" * 64}, "model": {"w_sha256": ev.pe.tensor_sha(W)}}}, "freeze_sha": "f" * 64,
             "freeze": {"files": {"agent_factors.safetensors": "1" * 64, "control_factors.safetensors": "2" * 64}}, "manifests": mans,
             "manifest_sha": {c: "9" * 64 for c in mans}, "status": status, "unique": {art: list(ids_ok)}, "failures": {"agent-a100": "invented failed proposal"},
             "_factors": {"agent": factors, "control": factors}}
    if extra:
        chain.update(extra)
    return chain, art


def toy_plan(n_traj=20):
    """Invented plan with the exact keys pv.trajectories / repeat_trajectories / step_records / validate_raw read."""
    groups = []
    for i in range(n_traj):
        subset = ev.pv.SUBSETS[i % 2]
        k = 2 + i % 3
        t = {"trajectory_id": f"t{i}", "group_hash": f"g{i // 2}", "subset": subset, "source_id": f"s{i}", "source_row_index": i, "source_row_sha256": f"{i:064x}",
             "source_label": -1 if i % 4 == 0 else 1, "input_sha256": f"{i + 100:064x}", "step_text_sha256": [f"{i * 10 + j:064x}" for j in range(k)],
             "tag_positions": [3 + 2 * j for j in range(k)], "known_labels": [True] * (k - 1) + [bool(i % 4 == 0)], "n_tokens": 20}
        groups.append({"trajectories": [t]})
    return {"development_groups": groups, "model_manifest_sha256": "e" * 64}


class FakeModel(torch.nn.Module if torch else object):
    """model.layers.1.mlp.down_proj (p->d) and model.norm exist; forward embeds ids to [1,L,p], applies down_proj then norm; the 'logits' are the first two norm outputs."""
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
        for layer in self.model.layers:
            layer.mlp = torch.nn.Module()
            layer.mlp.down_proj = torch.nn.Linear(6, 8, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            self.model.layers[1].mlp.down_proj.weight.copy_((torch.randn(8, 6, generator=g) * 0.1).to(torch.bfloat16))
        self.model.norm = torch.nn.Identity()
        self.table = (torch.randn(50, 6, generator=g)).to(torch.bfloat16)

    def forward(self, ids):
        a = self.table[ids]
        return self.model.norm(self.model.layers[1].mlp.down_proj(a))


def toy_runner(model):
    def score(t):
        with torch.no_grad():
            out = model(torch.tensor([[(i * 7 + t["source_row_index"]) % 50 for i in range(30)]], dtype=torch.long))
        return [[float(out[0, p, 0]), float(out[0, p, 1])] for p in t["tag_positions"]]
    return score


def run_passes(model, plan):
    obs = ev.pe.Observer(1)
    obs.install(model)
    score = toy_runner(model)
    row_fn = lambda t, lg, phase: ev.pv.step_records(t, lg, ev.pe.BASELINE_PLAN_SHA, plan["model_manifest_sha256"], phase)  # noqa: E731
    return ev.execute_dev_passes(plan, score, row_fn, obs, model), obs


@need
class ReproductionTests(unittest.TestCase):
    def test_exact_reproduction_and_mismatch_rejection(self):
        W, Wn, f, man = factors_and_manifest()
        got, facts = ev.reproduce_tensor(W, man, f)
        self.assertTrue(torch.equal(got, Wn))
        self.assertEqual(facts["after_raw_sha256"], man["expected_param_sha256"])
        self.assertEqual(facts["torch_threads"], 4)
        for mutate in (lambda m: m.__setitem__("expected_param_sha256", "0" * 64),                       # final tensor hash
                       lambda m: m["common"].__setitem__("d32_sha256", "0" * 64),                          # D hash
                       lambda m: m["common"].__setitem__("u32_sha256", "0" * 64),                          # factor hash
                       lambda m: m["scale"].__setitem__("fp32_hex", "00000000"),                           # scale FP32 hex disagrees
                       lambda m: m["scale"].__setitem__("value", m["scale"]["value"] / 2),                 # scale value disagrees
                       lambda m: m["cap"].__setitem__("actual_norm", m["cap"]["actual_norm"] * 1.0000001),  # frozen cap fact must be exact
                       lambda m: m.__setitem__("source_param_sha256", "0" * 64)):                          # pinned source tensor
            bad = copy.deepcopy(man)
            mutate(bad)
            with self.assertRaises(AssertionError):
                ev.reproduce_tensor(W, bad, f)

    def test_cap_violation_and_unchanged_update_rejected(self):
        W, Wn, f, man = factors_and_manifest()
        big = dict(man)
        big["scale"] = {"fp32_hex": ev.pe.f32_hex(1.0), "value": 1.0, "value_hex": (1.0).hex()}
        big["expected_param_sha256"] = ev.pe.tensor_sha(ev.pe.apply_scale(W, torch.outer(f["u32"], f["v32"]), 1.0))
        with self.assertRaises(AssertionError):                                                            # 1.0 breaks the strict 1% cap
            ev.reproduce_tensor(W, big, f)
        tiny = copy.deepcopy(man)
        tiny["scale"] = {"fp32_hex": ev.pe.f32_hex(2.0 ** -40), "value": 2.0 ** -40, "value_hex": (2.0 ** -40).hex()}
        tiny["expected_param_sha256"] = ev.pe.tensor_sha(W)
        with self.assertRaises(AssertionError):                                                            # update that changes nothing
            ev.reproduce_tensor(W, tiny, f)

    def test_manifest_errors(self):
        W, _, _, man = factors_and_manifest()
        rec = {"model": {"w_sha256": ev.pe.tensor_sha(W)}}
        self.assertEqual(ev.manifest_errors(man, "agent-a025", rec), [])
        for key, value in (("param", "model.layers.34.mlp.down_proj.weight"), ("amplitude", 0.3), ("method", "control"), ("layer", 34), ("cap_ratio", 0.02)):
            bad = copy.deepcopy(man)
            bad[key] = value
            self.assertTrue(ev.manifest_errors(bad, "agent-a025", rec), key)
        self.assertTrue(ev.manifest_errors(man, "agent-a025", {"model": {"w_sha256": "0" * 64}}))          # pinned source differs from the capture
        failed = {"status": "failed", **{k: man[k] for k in ("run_id", "kind", "method", "candidate_id", "param", "layer", "amplitude", "cap_ratio")}}
        self.assertEqual(ev.manifest_errors(failed, "agent-a025", rec), [])                                # failed stays failed (never materialized)
        self.assertEqual(len(ev.EXPECTED_IDS), 6)


@need
class ShardTests(unittest.TestCase):
    def test_one_tensor_patch_reread_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            W, Wn, _, _ = factors_and_manifest()
            make_source(root, W)
            src, dst = root / "shard1.safetensors", root / "out.safetensors"
            info = ev.save_patched_shard(src, dst, PARAM, Wn)
            self.assertEqual(info["payload_bytes"], Wn.numel() * 2)
            proof = ev.compare_shards(src, dst, PARAM)
            self.assertTrue(proof["header_identical"] and proof["bytes_equal_outside_target"] and proof["target_changed"] and proof["metadata_preserved"])
            with safe_open(str(dst), framework="pt") as a, safe_open(str(src), framework="pt") as b:
                self.assertEqual(a.metadata(), b.metadata())
                self.assertEqual(set(a.keys()), set(b.keys()))
                for k in a.keys():
                    if k == PARAM:
                        self.assertTrue(torch.equal(a.get_tensor(k), Wn))
                    else:
                        self.assertTrue(torch.equal(a.get_tensor(k), b.get_tensor(k)))
                        self.assertEqual(a.get_tensor(k).dtype, b.get_tensor(k).dtype)
            tampered = root / "tampered.safetensors"
            tampered.write_bytes(dst.read_bytes())
            n, _, header = ev.read_st_header(tampered)
            other = 8 + n + header["model.other.bias"]["data_offsets"][0]                                 # first byte of ANOTHER tensor
            with open(tampered, "r+b") as f:
                f.seek(other)
                first = f.read(1)
                f.seek(other)
                f.write(bytes([first[0] ^ 1]))
            with self.assertRaises(AssertionError):
                ev.compare_shards(src, tampered, PARAM)
            same = root / "same.safetensors"
            same.write_bytes(src.read_bytes())
            with self.assertRaises(AssertionError):                                                       # target unchanged is rejected
                ev.compare_shards(src, same, PARAM)
            with self.assertRaises(AssertionError):                                                       # wrong shape / dtype replacement
                ev.save_patched_shard(src, root / "bad.safetensors", PARAM, Wn[:4].contiguous())
            with self.assertRaises(AssertionError):
                ev.save_patched_shard(src, root / "bad2.safetensors", PARAM, Wn.float())

    def test_output_containment_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "src"
            src.mkdir()
            write(src / "a.txt", b"x")
            ev.check_output_dir(src, root / "new", ["a.txt"])
            with self.assertRaises(AssertionError):                                                       # output inside the source tree
                ev.check_output_dir(src, src / "inside", ["a.txt"])
            for existing in (src, root):                                                                  # preexisting outputs (including the source itself)
                with self.assertRaises(FileExistsError):
                    ev.check_output_dir(src, existing, ["a.txt"])
            os.symlink(src / "a.txt", src / "link.txt")
            with self.assertRaises(AssertionError):
                ev.check_output_dir(src, root / "new2", ["link.txt"])


@need
class MaterializeSealTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "src"
        self.src.mkdir()
        self.W, self.Wn, _, _ = factors_and_manifest()
        self.plan = make_source(self.src, self.W)
        self.L = ev.Layout(self.root / "eval")

    def tearDown(self):
        self.tmp.cleanup()

    def materialize(self, ids=("agent-a025", "agent-a050")):
        chain, art = fake_chain(self.W, list(ids))
        r = ev.materialize_artifact(chain, self.plan, self.src, self.L, art, chain["unique"][art])
        return chain, art, r

    def test_materialize_one_tensor_with_aliases_and_source_preserved(self):
        before = {p.name: p.read_bytes() for p in self.src.iterdir()}
        chain, art, r = self.materialize()
        self.assertEqual(r["status"], "ok", r.get("error"))
        self.assertEqual(r["aliases"], ["agent-a025", "agent-a050"])                                       # one artifact, both identities retained
        self.assertEqual(r["target"]["after_raw_sha256"], art)
        self.assertEqual({p.name: p.read_bytes() for p in self.src.iterdir()}, before)                     # original untouched
        out = self.L.model(art)
        for name in before:
            self.assertFalse(os.path.samefile(out / name, self.src / name))                                # ordinary copies, no hardlink
            self.assertEqual(os.stat(out / name).st_nlink, 1)
            if name != "shard1.safetensors":
                self.assertEqual((out / name).read_bytes(), before[name])                                  # every non-target file byte-identical
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(before))                            # receipts are OUTSIDE the model directory
        saved = load_file(str(out / "shard1.safetensors"))[PARAM]
        self.assertEqual(ev.pe.tensor_sha(saved), art)
        derived = json.loads(self.L.derived(art).read_text())
        self.assertTrue(derived["derived"] and "DERIVED" in derived["label"])
        self.assertEqual(derived["files"], r["output_files"])
        self.assertNotEqual(derived["files"]["shard1.safetensors"]["sha256"], self.plan["model_manifest"]["files"]["shard1.safetensors"]["sha256"])
        self.assertIn("Internal research only", r["license_note"])
        with self.assertRaises(FileExistsError):                                                           # never overwrites
            self.materialize()

    def test_mismatch_stops_identity_with_failed_receipt_and_no_output(self):
        chain, art = fake_chain(self.W, ["agent-a025"])
        chain["manifests"]["agent-a025"]["expected_param_sha256"] = "0" * 64
        r = ev.materialize_artifact(chain, self.plan, self.src, self.L, art, ["agent-a025"])
        self.assertEqual(r["status"], "failed")
        self.assertFalse(self.L.model(art).exists())
        self.assertFalse(self.L.derived(art).exists())
        self.assertTrue(self.L.receipt(art).is_file())

    def test_source_swap_and_symlink_fail_closed(self):
        chain, art = fake_chain(self.W, ["agent-a025"])
        (self.src / "config.json").write_bytes(b'{"tampered": true}')
        r = ev.materialize_artifact(chain, self.plan, self.src, self.L, art, ["agent-a025"])
        self.assertEqual(r["status"], "failed")
        self.assertFalse(self.L.model(art).exists())

    def seal(self, **kw):
        chain, art, r = self.materialize()
        return chain, art, ev.seal_collection(chain, self.plan, self.L, **kw)

    def test_seal_binds_all_six_identities_before_outcomes(self):
        chain, art, coll = self.seal()
        self.assertEqual(set(coll["identities"]), set(ev.EXPECTED_IDS))
        self.assertEqual(coll["identities"]["agent-a025"]["shares_artifact_with"], ["agent-a050"])
        self.assertEqual(coll["identities"]["agent-a100"]["fit_status"], "failed")
        self.assertEqual(coll["identities"]["control-a050"]["fit_status"], "missing")                       # fit failure stays inconclusive, no replacement
        self.assertIn("inconclusive", coll["identities"]["control-a050"]["failure"])
        self.assertEqual(len(coll["artifacts"]), 1)
        self.assertEqual(coll["artifacts"][art]["status"], "materialized")
        self.assertEqual(coll["companion_sha256"], ev.pe.file_sha(ev.__file__))
        self.assertEqual(coll["request_plan_sha256"], ev.pe.BASELINE_PLAN_SHA)

    def test_seal_blocks_early_native_outcomes_missing_receipt_and_foreign_entries(self):
        chain, art, r = self.materialize()
        (self.L.root / "runs" / art).mkdir(parents=True)                                                   # a native run already exists
        with self.assertRaises(AssertionError):
            ev.seal_collection(chain, self.plan, self.L)
        (self.L.root / "runs" / art).rmdir()
        (self.L.root / "runs").rmdir()
        foreign = self.L.root / "models" / ("b" * 64)
        foreign.mkdir()
        with self.assertRaises(AssertionError):                                                            # not one of the frozen unique artifacts
            ev.seal_collection(chain, self.plan, self.L)
        foreign.rmdir()
        saved = self.L.receipt(art).read_bytes()
        self.L.receipt(art).unlink()
        with self.assertRaises(AssertionError):                                                            # available artifact without a receipt
            ev.seal_collection(chain, self.plan, self.L)
        self.L.receipt(art).write_bytes(saved)
        other, _ = fake_chain(self.W, ["agent-a025", "agent-a050"], {"freeze_sha": "0" * 64})              # receipt bound to a different fit freeze
        with self.assertRaises(AssertionError):
            ev.seal_collection(other, self.plan, self.L)
        coll = ev.seal_collection(chain, self.plan, self.L)                                                # and the clean case still seals
        self.assertEqual(coll["artifacts"][art]["aliases"], ["agent-a025", "agent-a050"])

    def test_seal_detects_modified_model_file(self):
        chain, art, r = self.materialize()
        with open(self.L.model(art) / "config.json", "ab") as f:
            f.write(b" ")
        with self.assertRaises(AssertionError):
            ev.seal_collection(chain, self.plan, self.L)

    def test_failed_materialization_is_sealed_as_failed_not_hidden(self):
        chain, art = fake_chain(self.W, ["agent-a025"])                                                    # CONSISTENT verified chain; the failure is an injected I/O error
        before = {p.name: p.read_bytes() for p in self.src.iterdir()}
        with mock.patch.object(ev, "save_patched_shard", side_effect=OSError("injected disk failure")):
            r = ev.materialize_artifact(chain, self.plan, self.src, self.L, art, ["agent-a025"])
        self.assertEqual(r["status"], "failed")                                                            # normal disjoint root still gets its failed receipt
        self.assertIn("injected disk failure", r["error"])
        self.assertTrue(self.L.receipt(art).is_file())
        self.assertFalse(self.L.derived(art).exists())
        self.assertEqual({p.name: p.read_bytes() for p in self.src.iterdir()}, before)
        coll = ev.seal_collection(chain, self.plan, self.L)
        self.assertEqual(coll["artifacts"][art]["status"], "materialization_failed")
        self.assertEqual(coll["artifacts"][art]["aliases"], ["agent-a025"])                                 # its original identity is retained, never regrouped
        self.assertEqual(coll["identities"]["agent-a025"]["artifact_sha256"], art)

    def test_inconsistent_chain_grouping_is_rejected_explicitly_never_repaired(self):
        chain, art = fake_chain(self.W, ["agent-a025"])
        chain["manifests"]["agent-a025"]["expected_param_sha256"] = "0" * 64                              # stale unique key: verify_chain would reject this chain
        with self.assertRaisesRegex(AssertionError, "grouping"):
            ev.seal_collection(chain, self.plan, self.L)
        with self.assertRaisesRegex(AssertionError, "grouping"):
            ev.check_chain_grouping(chain)
        self.assertEqual(chain["unique"], {art: ["agent-a025"]})                                           # untouched
        with self.assertRaises(AssertionError):                                                            # aliases must equal the frozen grouping
            ev.materialize_artifact(chain, self.plan, self.src, self.L, art, ["agent-a025", "agent-a050"])
        self.assertFalse((self.L.root).exists())

    def assert_nothing_written(self, *roots):
        for r in roots:
            for sub in ev.EVAL_SUBDIRS:
                self.assertFalse((Path(r) / sub).exists(), f"{r}/{sub} was created")

    def test_destination_inside_source_writes_nothing_into_the_checkpoint(self):
        chain, art = fake_chain(self.W, ["agent-a025"])
        before = {p.name: p.read_bytes() for p in self.src.iterdir()}
        inside = ev.Layout(self.src / "evalroot")
        with self.assertRaises(AssertionError):                                                            # no failed receipt either: the destination is unsafe
            ev.materialize_artifact(chain, self.plan, self.src, inside, art, ["agent-a025"])
        self.assertEqual(sorted(p.name for p in self.src.iterdir()), sorted(before))                       # file set unchanged
        self.assertEqual({p.name: p.read_bytes() for p in self.src.iterdir()}, before)
        parent = ev.Layout(self.root)                                                                      # eval root CONTAINING the source (other direction)
        with self.assertRaises(AssertionError):
            ev.materialize_artifact(chain, self.plan, self.src, parent, art, ["agent-a025"])
        self.assert_nothing_written(self.root)
        with self.assertRaises(AssertionError):
            ev.check_destination(self.src, self.src, self.plan["model_manifest"]["files"])

    def test_symlinked_output_parent_eval_root_and_source_ancestry_reject_before_any_output(self):
        chain, art = fake_chain(self.W, ["agent-a025"])
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        (self.root / "eval").mkdir()
        os.symlink(elsewhere, self.root / "eval" / "models")                                               # existing symlinked output parent
        with self.assertRaises(AssertionError):
            ev.materialize_artifact(chain, self.plan, self.src, self.L, art, ["agent-a025"])
        self.assertEqual(list(elsewhere.iterdir()), [])
        self.assertFalse((self.root / "eval" / "receipts").exists())
        os.symlink(self.root / "eval", self.root / "evlink")                                               # symlinked eval-root ancestry
        with self.assertRaises(AssertionError):
            ev.materialize_artifact(chain, self.plan, self.src, ev.Layout(self.root / "evlink" / "x"), art, ["agent-a025"])
        os.symlink(self.src, self.root / "srclink")                                                        # symlinked source ancestry
        with self.assertRaises(AssertionError):
            ev.materialize_artifact(chain, self.plan, self.root / "srclink", self.L, art, ["agent-a025"])
        self.assertEqual(list(elsewhere.iterdir()), [])
        self.assertFalse((self.root / "eval" / "receipts").exists())

    def test_hardlinked_source_file_rejects_before_any_output(self):
        chain, art = fake_chain(self.W, ["agent-a025"])
        os.link(self.src / "config.json", self.root / "second-name")                                      # st_nlink == 2 on a pinned source file
        with self.assertRaises(AssertionError):
            ev.materialize_artifact(chain, self.plan, self.src, self.L, art, ["agent-a025"])
        self.assertFalse(self.L.root.exists())
        with self.assertRaises(AssertionError):
            ev.verify_dir_files(self.src, self.plan["model_manifest"]["files"], exact=False)

    def test_index_selected_shard_must_be_a_pinned_plain_filename(self):
        chain, art = fake_chain(self.W, ["agent-a025"])
        for bad in ("../shard1.safetensors", "config.json", "sub/shard1.safetensors", "missing.safetensors"):
            idx = json.loads((self.src / "model.safetensors.index.json").read_text())
            idx["weight_map"][PARAM] = bad
            (self.src / "model.safetensors.index.json").write_text(json.dumps(idx))
            files = {p.name: {"bytes": p.stat().st_size, "sha256": ev.pe.file_sha(p)} for p in sorted(self.src.iterdir())}      # re-pinned so ONLY the shard rule can reject
            plan = {"model_manifest": {**self.plan["model_manifest"], "files": files}, "model_files_sha256": {n: v["sha256"] for n, v in files.items()}}
            L = ev.Layout(self.root / ("eval-" + str(abs(hash(bad)))))
            r = ev.materialize_artifact(chain, plan, self.src, L, art, ["agent-a025"])
            self.assertEqual(r["status"], "failed", bad)
            self.assertIn("pinned plain", r["error"])
            self.assertFalse(L.model(art).exists())

    def test_load_collection_requires_exact_hash_and_binding(self):
        chain, art, coll = self.seal()
        sha = ev.pe.write_json(self.L.collection, coll)
        self.assertEqual(ev.load_collection(self.L, sha, chain)["artifacts"][art]["aliases"], ["agent-a025", "agent-a050"])
        with self.assertRaises(AssertionError):
            ev.load_collection(self.L, "0" * 64, chain)
        other, _ = fake_chain(self.W, ["agent-a025", "agent-a050"], {"freeze_sha": "0" * 64})
        with self.assertRaises(AssertionError):
            ev.load_collection(self.L, sha, other)
        with self.assertRaises(AssertionError):                                                            # unsealed directory
            ev.load_collection(ev.Layout(self.root / "nowhere"), sha, chain)


@need
class SummaryBindingTests(unittest.TestCase):
    """Summarize consumes freshly revalidated, bound records: a copied / stale / edited validation or run never reaches the scores."""
    CSHA = "c" * 64

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "src"
        self.src.mkdir()
        self.W, _, _, _ = factors_and_manifest()
        plan0 = make_source(self.src, self.W)
        self.plan = {**plan0, **toy_plan(), "model_manifest_sha256": "2" * 64}
        self.chain, self.art = fake_chain(self.W, ["agent-a025", "agent-a050"])
        self.L = ev.Layout(self.root / "eval")
        r = ev.materialize_artifact(self.chain, self.plan, self.src, self.L, self.art, self.chain["unique"][self.art])
        self.assertEqual(r["status"], "ok", r.get("error"))
        self.coll = ev.seal_collection(self.chain, self.plan, self.L)
        self.build_run()

    def tearDown(self):
        self.tmp.cleanup()

    def build_run(self):
        derived = json.loads(self.L.derived(self.art).read_text())
        dsha = ev.pe.file_sha(self.L.derived(self.art))
        view, rel = ev.make_loader_view(self.plan, derived, dsha)
        out, _ = run_passes(FakeModel(), view)
        primary, repeat = ev.strip_row_id(out["primary"]), ev.strip_row_id(out["repeat"])
        cap_rt = {"python": "3.12", "seed": 295, "model_files_sha256": self.plan["model_files_sha256"]}
        self.chain["capture"].update(rows=[{k: r[k] for k in ("trajectory_id", "step_index", "tag_position", "input_sha256")} for r in primary], tensors={"x": out["x"]})
        self.chain["capture"]["record"]["runtime"] = cap_rt
        run = self.L.run(self.art)
        run.mkdir(parents=True)
        ev.pe.write_jsonl(run / "development_primary.jsonl", primary)
        ev.pe.write_jsonl(run / "development_repeat.jsonl", repeat)
        save_file({"x": out["x"].contiguous(), "h": out["h"].contiguous()}, str(run / "observed_x.safetensors"))
        rec = {"run_id": ev.RUN_ID, "kind": "native_dev_run", "completed": True, "artifact_sha256": self.art, "aliases": self.chain["unique"][self.art], "collection_sha256": self.CSHA,
               "request_plan_sha256": ev.pe.BASELINE_PLAN_SHA, "derived_manifest_sha256": dsha, "companion_sha256": ev.pe.file_sha(ev.__file__), "loaded_target_sha256": self.art,
               "hooks_absent_after": True, "source_unchanged": True, "loader_view": rel,
               "runtime": dict(cap_rt, model_files_sha256={n: v["sha256"] for n, v in derived["files"].items()}),
               "files": {n: ev.pe.file_sha(run / n) for n in ("development_primary.jsonl", "development_repeat.jsonl", "observed_x.safetensors")}}
        ev.pe.write_json(run / "development_run.json", rec)
        self.fresh = ev.validate_run(self.chain, self.plan, self.coll, self.L, self.art, self.CSHA)
        self.assertTrue(self.fresh["valid"], self.fresh["errors"])
        self.put_validation(self.fresh)

    def put_validation(self, rec):
        p = self.L.validation(self.art)
        if p.exists():
            p.unlink()
        ev.pe.write_json(p, rec)

    def revalidate(self):
        return ev.revalidate_for_summary(self.chain, self.plan, self.coll, self.L, self.art, self.CSHA)

    def test_unchanged_records_revalidate_cleanly_with_bindings(self):
        fresh, errs = self.revalidate()
        self.assertEqual(errs, [])
        for key in ("development_run_sha256", "receipt_sha256", "derived_manifest_sha256", "files"):
            self.assertIsNotNone(fresh[key], key)
        self.assertEqual(fresh["development_run_sha256"], ev.pe.file_sha(self.L.run(self.art) / "development_run.json"))
        self.assertEqual(set(fresh["files"]), {"development_primary.jsonl", "development_repeat.jsonl", "observed_x.safetensors"})

    def test_wrong_artifact_or_collection_validation_is_rejected(self):
        for key, value in (("artifact_sha256", "b" * 64), ("collection_sha256", "d" * 64), ("aliases", ["agent-a025"]), ("kind", "other")):
            self.put_validation(dict(self.fresh, **{key: value}))
            _, errs = self.revalidate()
            self.assertTrue(errs, key)
        self.put_validation(dict(self.fresh, valid=False, errors=["stale"]))                              # a stored boolean alone never decides
        _, errs = self.revalidate()
        self.assertTrue(any("not valid" in e for e in errs))
        self.put_validation(dict(self.fresh, valid=True))
        self.assertEqual(self.revalidate()[1], [])

    def test_raw_output_altered_after_successful_validation_is_rejected(self):
        p = self.L.run(self.art) / "development_primary.jsonl"
        rows = ev.pe.read_jsonl(p)
        rows[0]["logit_plus"] = rows[0]["logit_plus"] + 0.5
        rows[0].update(ev.pv.score_logits(rows[0]["logit_minus"], rows[0]["logit_plus"]))                   # internally consistent but not the run's recorded bytes
        p.unlink()
        ev.pe.write_jsonl(p, rows)
        fresh, errs = self.revalidate()
        self.assertFalse(fresh["valid"])
        self.assertTrue(any("fresh revalidation failed" in e for e in errs))

    def test_run_record_altered_after_validation_is_rejected(self):
        p = self.L.run(self.art) / "development_run.json"
        rec = json.loads(p.read_text())
        rec["note"] = "edited after validation"
        p.unlink()
        ev.pe.write_json(p, rec)
        _, errs = self.revalidate()
        self.assertTrue(any("development_run_sha256" in e for e in errs), errs)

    def test_summarize_refuses_existing_summary_or_final_before_any_work(self):
        from types import SimpleNamespace
        ns = SimpleNamespace(eval_dir=str(self.L.root))                                                    # no chain / baseline arguments are even touched
        for name in ("summary.json", "final_program_manifest.json"):
            p = self.L.root / name
            p.write_text("{}")
            with self.assertRaises(FileExistsError):
                ev.do_summarize(ns)
            p.unlink()


@need
class LoaderViewRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"model_manifest": {"repo": "r", "revision": "v", "files": {"a": {"bytes": 1, "sha256": "1" * 64}}}, "model_files_sha256": {"a": "1" * 64},
                     "model_manifest_sha256": "2" * 64, "tokenizer": {"tag_id": 1802}, "max_context": 99, "development_groups": [{"trajectories": []}]}
        self.derived = {"repo": "r", "revision": "v", "files": {"a": {"bytes": 1, "sha256": "3" * 64}}, "derived": True}

    def test_view_changes_only_three_keys_and_never_the_original(self):
        original = copy.deepcopy(self.plan)
        view, rel = ev.make_loader_view(self.plan, self.derived, "4" * 64)
        self.assertEqual(self.plan, original)                                                              # original plan object untouched
        self.assertEqual({k for k in view if view[k] != original[k]}, set(ev.LOADER_KEYS))
        self.assertEqual(view["model_files_sha256"], {"a": "3" * 64})
        self.assertEqual(view["model_manifest_sha256"], "4" * 64)
        self.assertEqual(view["tokenizer"], original["tokenizer"])
        self.assertEqual(view["max_context"], 99)
        self.assertEqual(rel["request_plan_sha256"], ev.pe.BASELINE_PLAN_SHA)
        self.assertEqual(rel["changed_keys"], list(ev.LOADER_KEYS))
        view["tokenizer"]["tag_id"] = 5                                                                    # deep copy: mutating the view never reaches the original
        self.assertEqual(self.plan["tokenizer"]["tag_id"], 1802)

    def test_runtime_must_equal_capture_except_derived_file_map(self):
        cap_rt = {"python": "3.12", "gpu": [{"name": "g"}], "seed": 295, "model_files_sha256": {"a": "1" * 64}}
        derived_map = {"a": "3" * 64}
        rt = dict(cap_rt, model_files_sha256=derived_map)
        receipt = ev.check_runtime_equals_capture(rt, cap_rt, derived_map)
        self.assertEqual(receipt["differs_only_in"], ["model_files_sha256"])
        self.assertEqual(receipt["original_model_files_sha256"], {"a": "1" * 64})
        for key, value in (("python", "3.13"), ("seed", 1), ("gpu", []), ("extra_field", 1)):             # no other field may be exempted
            with self.assertRaises(AssertionError):
                ev.check_runtime_equals_capture(dict(rt, **{key: value}), cap_rt, derived_map)
        with self.assertRaises(AssertionError):                                                            # missing recorded field
            ev.check_runtime_equals_capture({k: v for k, v in rt.items() if k != "seed"}, cap_rt, derived_map)
        with self.assertRaises(AssertionError):                                                            # map must be the verified derived map
            ev.check_runtime_equals_capture(dict(rt, model_files_sha256={"a": "9" * 64}), cap_rt, derived_map)
        with self.assertRaises(AssertionError):                                                            # an unchanged map cannot describe edited files
            ev.check_runtime_equals_capture(cap_rt, cap_rt, cap_rt["model_files_sha256"])


@need
class DevPassTests(unittest.TestCase):
    def test_loaded_target_hash_gate(self):
        W, Wn, _, man = factors_and_manifest()
        self.assertEqual(ev.verify_loaded_target(Wn, man["expected_param_sha256"]), man["expected_param_sha256"])
        with self.assertRaises(AssertionError):
            ev.verify_loaded_target(W, man["expected_param_sha256"])

    def test_passes_all_x_repeats_and_hook_removal(self):
        plan = toy_plan()
        model = FakeModel()
        out, obs = run_passes(model, plan)
        self.assertTrue(out["hooks_absent_after"])
        self.assertEqual(obs.handles, [])
        ev.pe.assert_no_hooks(model)                                                                       # absent before/for the repeat pass
        n = sum(len(t["known_labels"]) for t in ev.pv.trajectories(plan))
        self.assertEqual((len(out["primary"]), tuple(out["x"].shape)), (n, (n, 6)))
        self.assertEqual(len(out["repeat"]), sum(len(t["known_labels"]) for t in ev.pv.repeat_trajectories(plan)))
        cap_rows = [{k: r[k] for k in ("trajectory_id", "step_index", "tag_position", "input_sha256")} for r in out["primary"]]
        same = ev.compare_x_rows(out["primary"], out["x"], cap_rows, out["x"].clone())
        self.assertTrue(same["equal"] and same["n_mismatch_rows"] == 0 and same["n_rows"] == n)
        flipped = out["x"].clone()
        flipped[n // 2, 0] = (flipped[n // 2, 0].float() + 1.0).to(torch.bfloat16)                          # ONE changed value in ONE row
        bad = ev.compare_x_rows(out["primary"], out["x"], cap_rows, flipped)
        self.assertFalse(bad["equal"])
        self.assertEqual(bad["first_mismatch_rows"], [n // 2])
        self.assertFalse(ev.compare_x_rows(out["primary"], out["x"], list(reversed(cap_rows)), out["x"])["equal"])     # identity / order
        self.assertFalse(ev.compare_x_rows(out["primary"], out["x"], cap_rows[:-1], out["x"][:-1])["equal"])
        self.assertFalse(ev.compare_x_rows(out["primary"], out["x"], cap_rows, out["x"].float())["equal"])             # dtype
        other, _ = run_passes(FakeModel(seed=1), plan)                                                     # a different loaded weight changes X (or logits) -> rejected
        self.assertFalse(ev.compare_x_rows(other["primary"], other["x"], cap_rows, out["x"])["equal"])

    def test_leftover_hook_fails_closed(self):
        model = FakeModel()
        obs = ev.pe.Observer(1)
        obs.install(model)
        stray = model.model.layers[0].mlp.down_proj.register_forward_pre_hook(lambda m, a: None)
        plan = toy_plan(4)
        score = toy_runner(model)
        row_fn = lambda t, lg, phase: ev.pv.step_records(t, lg, ev.pe.BASELINE_PLAN_SHA, "e" * 64, phase)  # noqa: E731
        with self.assertRaises(AssertionError):
            ev.execute_dev_passes(plan, score, row_fn, obs, model)
        stray.remove()

    def test_complete_joins_and_exact_own_primary_repeats(self):
        plan = toy_plan()
        out, _ = run_passes(FakeModel(), plan)
        primary, repeat = ev.strip_row_id(out["primary"]), ev.strip_row_id(out["repeat"])
        ok = ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, primary, repeat)
        self.assertTrue(ok["passed"], ok["errors"])
        self.assertEqual(ok["counts"], {"primary": len(primary), "repeat": len(repeat)})
        self.assertFalse(ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, primary[:-1], repeat)["passed"])           # missing primary row
        self.assertFalse(ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, primary, repeat[:-1])["passed"])           # missing repeat row
        self.assertFalse(ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, primary, repeat + [repeat[0]])["passed"])  # duplicate repeat row
        self.assertFalse(ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, primary[1:] + primary[:1], repeat)["passed"])  # order is part of the join
        drift = copy.deepcopy(repeat)
        drift[0]["logit_plus"] = drift[0]["logit_plus"] + 0.001                                            # repeat differs from ITS OWN primary (scores re-derived consistently)
        drift[0].update(ev.pv.score_logits(drift[0]["logit_minus"], drift[0]["logit_plus"]))
        self.assertFalse(ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, primary, drift)["passed"])
        forged = copy.deepcopy(primary)
        forged[0]["margin"] = forged[0]["margin"] + 1.0                                                    # score arithmetic is recomputed
        self.assertFalse(ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, forged, repeat)["passed"])
        cap_rows = [{k: r[k] for k in ("trajectory_id", "step_index", "tag_position", "input_sha256")} for r in primary]
        self.assertTrue(ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, primary, repeat, cap_rows)["passed"])
        cap_rows[3] = dict(cap_rows[3], tag_position=cap_rows[3]["tag_position"] + 1)
        self.assertFalse(ev.validate_dev_outputs(plan, ev.pe.BASELINE_PLAN_SHA, primary, repeat, cap_rows)["passed"])
        self.assertFalse(ev.validate_dev_outputs(plan, "0" * 64, primary, repeat)["passed"])               # wrong request-plan hash in the rows


@need
class SelectionTests(unittest.TestCase):
    def art(self, aliases, fp, fn, norm=1.0):
        return {"artifact_sha256": "".join(aliases)[:8], "aliases": aliases, "valid": True, "fp": fp, "fn": fn, "actual_norm": norm}

    def test_aliases_count_once_and_ties_use_frozen_order(self):
        arts = [self.art(["agent-a025", "agent-a050"], 100, 60), self.art(["agent-a100"], 100, 60, norm=0.5)]
        cands = ev.method_candidates("agent", arts)
        self.assertEqual(len(cands), 2)                                                                    # shared artifact = one candidate, represented by smallest amplitude
        self.assertEqual(cands[0]["amplitude"], 0.25)
        self.assertEqual(cands[0]["identities"], ["agent-a025", "agent-a050"])
        out = ev.method_outcome("agent", cands, {c: "ok" for c in ev.EXPECTED_IDS}, [])
        self.assertEqual(out["status"], "ELIGIBLE_SELECTED")
        self.assertEqual(out["selected"]["amplitude"], 1.0)                                                # equal BA/FP/FN -> smaller actual norm wins
        self.assertEqual(ev.method_candidates("control", arts), [])

    def test_strict_ba_and_class_guards_close_the_family(self):
        status = {c: "ok" for c in ev.EXPECTED_IDS}
        for fp, fn in ((144, 10), (10, 86), (143, 85)):                                                   # FP, FN guards and BA must be STRICTLY above 941/1463
            out = ev.method_outcome("agent", ev.method_candidates("agent", [self.art(["agent-a050"], fp, fn)]), status, [])
            self.assertEqual(out["status"], "FAMILY_CLOSED_NO_ELIGIBLE", (fp, fn))
            self.assertIsNone(out["selected"])
            self.assertEqual(out["descriptive_best_valid"]["id"], "agent-a0")                              # retained descriptively only
        ba_equal = None
        for fp in range(0, 144):                                                                          # find an exact-rational BA tie with the floor (if any) and prove it is rejected
            for fn in range(0, 86):
                if ev.pe.exact_ba(fp, fn) == ev.pe.ELIG_BA_FLOOR:
                    ba_equal = (fp, fn)
        if ba_equal:
            self.assertFalse(ev.pe.dev_eligible(*ba_equal)["eligible"])
        self.assertTrue(ev.pe.dev_eligible(0, 0)["eligible"])

    def test_partial_valid_plus_failure_is_incomplete_not_a_complete_negative(self):
        ok = {c: "ok" for c in ev.EXPECTED_IDS}
        failed = dict(ok, **{"agent-a100": "failed"})
        arts = [self.art(["agent-a025"], 144, 10)]                                                         # one valid ineligible artifact
        complete = ev.method_outcome("agent", ev.method_candidates("agent", arts), ok, [])
        self.assertEqual((complete["status"], complete["family_complete"]), ("FAMILY_CLOSED_NO_ELIGIBLE", True))   # unchanged fully evaluated negative
        partial = ev.method_outcome("agent", ev.method_candidates("agent", arts), failed, [])                       # failed proposal alongside
        self.assertEqual(partial["status"], "NO_ELIGIBLE_AMONG_VALID_FAMILY_INCOMPLETE")
        self.assertFalse(partial["family_complete"])
        self.assertEqual(partial["failed_identities"], ["agent-a100"])
        self.assertEqual(partial["descriptive_best_valid"]["id"], "agent-a0")
        self.assertIn("not a complete negative", partial["note"])
        self.assertIsNone(partial["selected"])
        integ = [{"artifact_sha256": "x" * 64, "aliases": ["agent-a050"], "errors": ["injected"]}, {"artifact_sha256": "y" * 64, "aliases": ["control-a050"], "errors": ["other method"]}]
        by_run = ev.method_outcome("agent", ev.method_candidates("agent", arts), ok, integ)                          # native run / materialization failure
        self.assertEqual((by_run["status"], by_run["failed_identities"]), ("NO_ELIGIBLE_AMONG_VALID_FAMILY_INCOMPLETE", ["agent-a050"]))
        eligible = ev.method_outcome("agent", ev.method_candidates("agent", [self.art(["agent-a025"], 100, 60)]), failed, [])
        self.assertEqual(eligible["status"], "ELIGIBLE_SELECTED")                                           # own eligibility is still reported (exact rules unchanged)
        self.assertFalse(eligible["family_complete"])
        self.assertIn("INCOMPLETE", eligible["note"])
        clean = ev.method_outcome("control", ev.method_candidates("control", [self.art(["control-a025"], 100, 60)]), ok, [])
        self.assertTrue(clean["family_complete"])
        both = ev.decide(eligible, dict(clean, selected={"id": "other"}))
        self.assertTrue(both["final_program_manifest"])
        self.assertEqual(both["incomplete_families"], ["agent"])
        self.assertIn("DISCLOSURE", both["reason"])

    def test_missing_fit_failed_and_invalid_artifacts_are_never_zero_comparators(self):
        status = {c: "missing" if c.startswith("control") else "ok" for c in ev.EXPECTED_IDS}
        self.assertEqual(ev.method_outcome("control", [], status, [])["status"], "INCONCLUSIVE_FIT_FAILURE")
        invalid = self.art(["agent-a025"], 0, 0)
        invalid["valid"] = False
        self.assertEqual(ev.method_candidates("agent", [invalid]), [])
        status2 = {c: "failed" for c in ev.EXPECTED_IDS}
        self.assertEqual(ev.method_outcome("agent", [], status2, [])["status"], "INCONCLUSIVE_NO_VALID_CANDIDATE")

    def test_decision_boundary_never_opens_confirmation(self):
        sel = lambda i: {"status": "ELIGIBLE_SELECTED", "selected": {"id": i}}  # noqa: E731
        closed = {"status": "FAMILY_CLOSED_NO_ELIGIBLE", "selected": None}
        self.assertEqual(ev.decide(closed, sel("c"))["decision"], "STOP_BEFORE_CONFIRMATION")
        d = ev.decide(sel("a"), closed)
        self.assertEqual(d["decision"], "AGENT_ELIGIBLE_CONTROL_NOT_ELIGIBLE")
        self.assertFalse(d["final_program_manifest"])
        self.assertEqual(ev.decide(sel("a"), sel("a"))["decision"], "SHARED_ARTIFACT_NOT_INDEPENDENT")
        both = ev.decide(sel("a"), sel("c"))
        self.assertTrue(both["final_program_manifest"])
        self.assertIn("closed", both["reason"])

    def test_diagnostics_are_measured_only(self):
        native = torch.tensor([1.0, -1.0, 0.5, 0.0], dtype=torch.float64)
        pred = torch.tensor([1.0, 0.5, 0.5, 0.25], dtype=torch.float64)
        d = ev.prediction_diagnostics(native, pred)
        self.assertEqual((d["n"], d["sign_disagreements"], d["max_abs"]), (4, 2, 1.5))                    # tie (0.0) is negative; margin>0 is positive
        self.assertFalse(any(k in d for k in ("eligible", "selected")))


@need
class StaticContractTests(unittest.TestCase):
    def test_frozen_sources_pinned_and_no_confirmation_surface(self):
        self.assertEqual(ev.pe.file_sha(ev.pe.__file__), ev.PE_SHA)
        self.assertEqual(ev.pe.file_sha(ev.pv.__file__), ev.PV_SHA)
        self.assertIs(ev.pe._PV, ev.pv)
        self.assertEqual(ev.pe.MAX_THREADS, 4)
        text = Path(ev.__file__).read_text(encoding="utf-8")
        for forbidden in ("research-sealed", "confirmation_reader", "open_confirmation", "--conf"):
            self.assertNotIn(forbidden, text)
        with self.assertRaises(SystemExit):                                                                # only the five phases exist
            ev.main(["not-a-phase"])
        self.assertIn("Internal research only", ev.LICENSE_NOTE)

    def test_wrong_hash_refuses_import(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.py"
            p.write_text("VALUE = 1\n")
            with self.assertRaises(AssertionError):
                ev.load_frozen("unused_frozen_module", str(p), "0" * 64)


if __name__ == "__main__":
    unittest.main()
