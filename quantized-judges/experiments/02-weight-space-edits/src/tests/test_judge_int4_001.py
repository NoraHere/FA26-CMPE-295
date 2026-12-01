"""Focused CPU fixtures for judge_int4_001. Fake tokenizer / fake config dataclass / mock module and profiler records only: no GPU, no model, no gptqmodel,
no torch. NOTHING here is a kernel test, and nothing was executed by the author."""
import dataclasses
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import judge_baseline_001 as jb  # noqa: E402
import judge_int4_001 as q  # noqa: E402

COORD = Path("WORK_DIR/judge-int4-001/coordination")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class FakeTok:
    """Char-level tokenizer: id = ord(c); add_special_tokens=True would prepend id 0 (BOS) so any leak is visible."""
    all_special_ids = [0]

    def __call__(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        return {"input_ids": ([0] + ids) if add_special_tokens else ids}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i in self.all_special_ids))


def make_prov(selected, skipped=(), specials=(0,), seq_len=8):
    hashes = [s["token_sha256"] for s in selected]
    return {"selected_windows": [{k: v for k, v in s.items() if k != "ids"} for s in selected], "skipped_windows": list(skipped),
            "rows_sha256": q.rows_digest(hashes), "total_attended_tokens": len(selected) * seq_len, "special_token_ids": list(specials)}


SMALL_TEXTS = ["aaaaaa", "zzzzzz", "bbbbbb", "cccccc", "dddddd"]   # joined: every entry + '\n\n' is exactly 8 chars => 8-token windows align with entries


class CalibrationTests(unittest.TestCase):
    def build(self, questions=("zzzzzz",), n_rows=3):
        norms = {q.sha_text(q.normalize(x)): q.normalize(x) for x in questions}
        return q.build_calibration(SMALL_TEXTS, FakeTok(), norms, n_rows=n_rows, seq_len=8)

    def test_join_and_complete_windows(self):
        joined, st = q.join_texts(["a", "", "bb", " "])
        self.assertEqual(joined, "a\n\nbb\n\n ")
        self.assertEqual((st["n_nonempty"], st["n_whitespace_only_kept"]), (3, 1))
        ws = q.make_windows(list(range(19)), 8)
        self.assertEqual(ws, [list(range(8)), list(range(8, 16))])           # non-overlapping, partial tail dropped

    def test_order_skip_count_and_no_bos(self):
        sel, skipped, st = self.build()
        self.assertEqual([s["window_index"] for s in sel], [0, 2, 3])
        self.assertEqual([s["row"] for s in sel], [0, 1, 2])
        self.assertEqual([s["window_index"] for s in skipped], [1])
        self.assertTrue(skipped[0]["matched_question_sha256"])
        self.assertEqual(st["n_complete_windows"], 4)
        self.assertTrue(all(0 not in s["ids"] for s in sel))                    # add_special_tokens=False reached the tokenizer
        self.assertTrue(all(len(s["ids"]) == 8 for s in sel))
        self.assertEqual(len({tuple(s["ids"]) for s in sel}), 3)                 # three distinct non-overlapping windows

    def test_normalized_question_match_is_case_and_space_insensitive(self):
        norms = {q.sha_text(q.normalize(" ZZZZZZ  ")): q.normalize(" ZZZZZZ  ")}
        _, skipped, _ = q.build_calibration(SMALL_TEXTS, FakeTok(), norms, n_rows=3, seq_len=8)
        self.assertEqual([s["window_index"] for s in skipped], [1])

    def test_not_enough_windows_after_skips_fails(self):
        with self.assertRaises(ValueError):
            self.build(n_rows=4)                                                 # only 3 usable of 4 complete windows

    def test_validate_accepts_then_rejects_tampering(self):
        sel, skipped, _ = self.build()
        doc, prov = q.rows_document(sel, 8), make_prov(sel, skipped)
        rows = q.validate_calibration(doc, prov, 3, 8)
        self.assertEqual(len(rows), 3)
        bad = json.loads(json.dumps(doc)); bad["input_ids"][1][0] += 1
        with self.assertRaises(ValueError):
            q.validate_calibration(bad, prov, 3, 8)                              # token changed
        bad = json.loads(json.dumps(doc)); bad["input_ids"][0], bad["input_ids"][1] = bad["input_ids"][1], bad["input_ids"][0]
        with self.assertRaises(ValueError):
            q.validate_calibration(bad, prov, 3, 8)                              # order changed
        bad = json.loads(json.dumps(doc)); bad["attention_mask"][2][3] = 0
        with self.assertRaises(ValueError):
            q.validate_calibration(bad, prov, 3, 8)                              # mask not all ones
        bad = json.loads(json.dumps(doc)); bad["input_ids"].pop()
        with self.assertRaises(ValueError):
            q.validate_calibration(bad, prov, 3, 8)                              # count
        bad = json.loads(json.dumps(doc)); bad["labels"] = bad["input_ids"]
        with self.assertRaises(ValueError):
            q.validate_calibration(bad, prov, 3, 8)                              # labels are not allowed
        p2 = json.loads(json.dumps(prov)); p2["skipped_windows"] = []
        with self.assertRaises(ValueError):
            q.validate_calibration(doc, p2, 3, 8)                                # window 1 neither selected nor skipped

    def test_bos_in_rows_is_rejected_even_with_consistent_hashes(self):
        sel, skipped, _ = self.build()
        sel[0]["ids"] = [0] + sel[0]["ids"][:-1]
        sel[0]["token_sha256"] = jb.token_hash(sel[0]["ids"])
        with self.assertRaisesRegex(ValueError, "special"):
            q.validate_calibration(q.rows_document(sel, 8), make_prov(sel, skipped), 3, 8)

    def test_load_calibration_detects_file_tamper_and_tokenizer_mismatch(self):
        sel, skipped, _ = self.build()
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "calibration_rows.json").write_text(json.dumps(q.rows_document(sel, 8)), encoding="utf-8")
            prov = {**make_prov(sel, skipped), "run_id": q.RUN_ID, "rows_file_sha256": jb.sha256_file(d / "calibration_rows.json"),
                    "tokenizer_files_sha256": {"tokenizer.json": "aa"}}
            (d / "calibration_provenance.json").write_text(json.dumps(prov), encoding="utf-8")
            rows, _, _ = q.load_calibration(d, None, 3, 8)
            self.assertEqual(len(rows), 3)
            q.load_calibration(d, {"files": {"tokenizer.json": {"sha256": "aa"}, "m.safetensors": {"sha256": "zz"}}}, 3, 8)
            with self.assertRaises(AssertionError):
                q.load_calibration(d, {"files": {"tokenizer.json": {"sha256": "bb"}}}, 3, 8)
            (d / "calibration_rows.json").write_text(json.dumps(q.rows_document(sel, 8)) + " ", encoding="utf-8")
            with self.assertRaises(AssertionError):
                q.load_calibration(d, None, 3, 8)

    def test_prepare_end_to_end_with_fake_tokenizer_and_fresh_dir(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src, mdir = t / "src", t / "model"
            src.mkdir(); mdir.mkdir()
            readme, parquet = b"readme", b"parquet-bytes"
            (src / "README.md").write_bytes(readme); (src / "train-00000-of-00001.parquet").write_bytes(parquet)
            manifest = {"repo": "r", "revision": "rev", "config": "c", "split": "train", "license_tags": ["x"], "files": {
                "README.md": {"local_path": "/elsewhere/README.md", "bytes": len(readme), "sha256": sha(readme)},
                "wikitext-2-raw-v1/train-00000-of-00001.parquet": {"local_path": "/elsewhere/train-00000-of-00001.parquet", "bytes": len(parquet), "sha256": sha(parquet)}}}
            (t / "wm.json").write_text(json.dumps(manifest), encoding="utf-8")
            pinned = {k: manifest[k] for k in ("repo", "revision", "config", "split")}
            pinned["files"] = {rel: {"bytes": e["bytes"], "sha256": e["sha256"]} for rel, e in manifest["files"].items()}
            with self.assertRaises(AssertionError):                                    # the DEFAULT pin is the real WikiText-2 raw-v1 train source
                q.verify_wikitext_source(manifest, src)
            for k, v in (("revision", "other"), ("split", "validation"), ("config", "wikitext-103-raw-v1"), ("repo", "x/y")):
                with self.assertRaises(AssertionError, msg=k):
                    q.verify_wikitext_source({**manifest, k: v}, src, pinned)
            with self.assertRaises(AssertionError):                                    # an extra file in the manifest is not the pinned set
                q.verify_wikitext_source({**manifest, "files": {**manifest["files"], "x.parquet": manifest["files"]["README.md"]}}, src, pinned)
            tok = b'{"fake": 1}'
            (mdir / "tokenizer.json").write_bytes(tok)
            bm = {"models": {jb.MODEL_ROLE: {"files": {"tokenizer.json": {"bytes": len(tok), "sha256": sha(tok)},
                                                       "model-00001.safetensors": {"bytes": 1, "sha256": "00"}}}}}
            (t / "bm.json").write_text(json.dumps(bm), encoding="utf-8")
            (t / "panel.jsonl").write_text(json.dumps({"question": "the quick brown fox"}) + "\n", encoding="utf-8")
            texts = [("".join(chr(97 + (i * 7 + j * 13) % 26) for j in range(1000))) for i in range(300)]
            texts[5] = texts[5][:100] + "The  Quick brown fox" + texts[5][120:]   # entry 5 starts at 5 * 1002 = 5010 => inside window 2 (4096..6143)
            out = t / "cal"
            a = SimpleNamespace(source_dir=str(src), source_manifest=str(t / "wm.json"), base_manifest=str(t / "bm.json"), model_dir=str(mdir),
                                output_dir=str(out), question_file=[str(t / "panel.jsonl")])
            self.assertEqual(q.do_prepare_calibration(a, tokenizer=FakeTok(), texts=texts, pinned=pinned), 0)
            prov = json.loads((out / "calibration_provenance.json").read_text(encoding="utf-8"))
            self.assertEqual([s["window_index"] for s in prov["skipped_windows"]], [2])
            self.assertEqual(len(prov["selected_windows"]), 128)
            self.assertEqual(prov["total_attended_tokens"], 262144)
            self.assertTrue(all("ids" not in s for s in prov["selected_windows"]))
            rows, _, _ = q.load_calibration(out, bm["models"][jb.MODEL_ROLE])
            self.assertEqual((len(rows), len(rows[0]["input_ids"])), (128, 2048))
            with self.assertRaises(FileExistsError):
                q.do_prepare_calibration(a, tokenizer=FakeTok(), texts=texts, pinned=pinned)       # never overwrite
            (src / "README.md").write_bytes(b"READMe")                              # same size, different bytes
            a.output_dir = str(t / "cal2")
            with self.assertRaises(AssertionError):
                q.do_prepare_calibration(a, tokenizer=FakeTok(), texts=texts, pinned=pinned)
            self.assertFalse((t / "cal2").exists())                                 # failed verification leaves nothing behind

    @unittest.skipUnless((COORD / "wikitext-source-manifest.json").is_file(), "coordination file absent")
    def test_staged_manifest_is_the_hardcoded_pin(self):
        m = json.loads((COORD / "wikitext-source-manifest.json").read_text(encoding="utf-8"))
        pin = q.PINNED_WIKITEXT
        self.assertEqual({k: m[k] for k in ("repo", "revision", "config", "split")}, {k: pin[k] for k in ("repo", "revision", "config", "split")})
        self.assertEqual({r: {"bytes": e["bytes"], "sha256": e["sha256"]} for r, e in m["files"].items()}, pin["files"])

    def test_question_file_required_and_nonempty(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "e.jsonl"
            p.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                q.load_question_norms([str(p)])
            p.write_text(json.dumps({"no_question": 1}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                q.load_question_norms([str(p)])


class FakeDtype:
    def __init__(self, n):
        self.n = n

    def __str__(self):
        return self.n


FakeDtype.__name__ = "dtype"


@dataclasses.dataclass
class FakeHessian:
    staging_dtype: object = None
    chunk_size: object = None
    chunk_bytes: object = None
    dedup_shared_inputs: bool = True


FAKE_API = SimpleNamespace(torch=SimpleNamespace(int32=FakeDtype("torch.int32"), float32=FakeDtype("torch.float32")), METHOD=SimpleNamespace(GPTQ="gptq"),
                           FORMAT=SimpleNamespace(GPTQ_V2="gptq_v2"), HessianConfig=FakeHessian)


class ConfigTests(unittest.TestCase):
    def test_astra_overrides_are_explicit(self):
        kw = q.build_gptq_kwargs(FAKE_API, "/s")
        self.assertIsNone(kw["fallback"])
        self.assertIs(kw["act_group_aware"], False)
        self.assertEqual(kw["damp_auto_increment"], 0.0)
        self.assertEqual(kw["damp_percent"], 0.01)
        self.assertEqual((kw["bits"], kw["group_size"], kw["sym"], kw["desc_act"]), (4, 128, True, False))
        self.assertEqual((kw["format"], kw["pack_impl"], kw["device"], str(kw["pack_dtype"])), ("gptq_v2", "cpu", "cuda:0", "torch.int32"))
        self.assertFalse(kw["hessian"].dedup_shared_inputs)
        self.assertEqual(str(kw["hessian"].staging_dtype), "torch.float32")
        self.assertIs(kw["auto_forward_data_parallel"], False)
        self.assertEqual(kw["offload_to_disk_path"], "/s")

    def test_unknown_or_missing_field_is_not_silently_ignored(self):
        kw = q.build_gptq_kwargs(FAKE_API, "/s")
        Full = dataclasses.make_dataclass("Full", [(k, object, None) for k in kw])
        Full(**kw)
        Fewer = dataclasses.make_dataclass("Fewer", [(k, object, None) for k in kw if k != "gsq_training"])
        with self.assertRaises(TypeError):
            Fewer(**kw)                                                          # a field the installed config does not know => hard error

    @unittest.skipUnless((COORD / "w4-effective-config-proposed.json").is_file(), "coordination file absent")
    def test_builder_agrees_with_root_proposal_on_every_shared_key(self):
        prop = json.loads((COORD / "w4-effective-config-proposed.json").read_text(encoding="utf-8"))["dataclass"]
        kw = q.build_gptq_kwargs(FAKE_API, "TASK_SPECIFIC_NEW_SCRATCH")
        for k, v in kw.items():
            if k == "mse":
                continue                                                         # proposal holds the normalized MSE sub-config; checked by check_config on the real object
            self.assertIn(k, prop, f"{k} is not a field of the proposed effective config")
            self.assertEqual(q.diff_json(q.json_state(v), prop[k], k), [], k)

    def make(self, **over):
        fields = {"bits": 4, "damp_auto_increment": 0.0, "fallback": None, "hessian": FakeHessian(FakeDtype("torch.float32"), None, None, False),
                  "offload_to_disk_path": "/s"}
        fields.update(over)
        cls = dataclasses.make_dataclass("Cfg", [(k, object, None) for k in fields], namespace={
            "to_dict": lambda self: {"bits": self.bits, "meta": {"offload_to_disk_path": self.offload_to_disk_path}}})
        return cls(**fields)

    PROPOSED = {"status": q.PROPOSED_STATUS, "dataclass": {"bits": 4, "damp_auto_increment": 0.0, "fallback": None, "offload_to_disk_path": "TASK_SPECIFIC_NEW_SCRATCH",
                                                           "hessian": {"staging_dtype": "torch.float32", "chunk_size": None, "chunk_bytes": None, "dedup_shared_inputs": False}},
                "export_config": {"bits": 4, "meta": {"offload_to_disk_path": "TASK_SPECIFIC_NEW_SCRATCH"}}}

    def test_check_config(self):
        out = q.check_config(self.make(), self.PROPOSED, "/s")
        self.assertEqual(out["dataclass"]["bits"], 4)
        for over in ({"damp_auto_increment": 0.5}, {"fallback": "smooth"}, {"bits": 8}, {"offload_to_disk_path": "/elsewhere"},
                     {"hessian": FakeHessian(FakeDtype("torch.float32"), None, None, True)}, {"hessian": object()}):
            with self.assertRaises(AssertionError, msg=str(over)):
                q.check_config(self.make(**over), self.PROPOSED, "/s")
        with self.assertRaisesRegex(AssertionError, "unexpected field"):
            q.check_config(self.make(extra_new_option=1), self.PROPOSED, "/s")  # extra field in the installed config is a difference, not ignored
        with self.assertRaises(AssertionError):
            q.check_config(self.make(), {**self.PROPOSED, "status": "OTHER"}, "/s")

    def algo_cfg(self, **over):
        fields = {"bits": 4, "act_group_aware": False, "fallback": None, "hessian": FakeHessian(FakeDtype("torch.float32"), None, None, False),
                  "preprocessors": [], "smoother": None, "device": "cuda:0", "offload_to_disk_path": "TASK_SPECIFIC_NEW_SCRATCH", "meta": {}}
        fields.update(over)

        def to_dict(s):
            return {"bits": s.bits, "group_size": 128, "desc_act": False, "lm_head": False, "method": "gptq", "quant_method": "gptq", "format": "gptq_v2",
                    "checkpoint_format": "gptq_v2", "pack_dtype": "int32", "sym": True,
                    "meta": {"fallback": s.fallback, "gptaq": None, "mse": 0.0, "mock_quantization": False, "act_group_aware": s.act_group_aware,
                             "hessian": {"chunk_size": None, "chunk_bytes": None, "staging_dtype": "float32", "dedup_shared_inputs": s.hessian.dedup_shared_inputs},
                             "offload_to_disk_path": s.offload_to_disk_path}}
        return dataclasses.make_dataclass("AlgoCfg", [(k, object, None) for k in fields], namespace={"to_dict": to_dict})(**fields)

    def algo_proposed(self):
        base = self.algo_cfg()
        return {"status": q.PROPOSED_STATUS, "dataclass": q.json_state(base), "export_config": q.json_state(base.to_dict())}

    def test_effective_algorithm_is_enforced_after_load_before_quantize(self):
        prop = self.algo_proposed()
        res = q.check_effective_now(self.algo_cfg(offload_to_disk_path="/s"), prop, "/s", "after load")
        self.assertEqual(res["algorithm_differences"], [])
        # documented operational metadata (device / scratch / bookkeeping) may differ and is RECORDED, not hidden
        res = q.check_effective_now(self.algo_cfg(offload_to_disk_path="/s", device="cuda:1", meta={"quantizer": "x"}), prop, "/s", "after load")
        self.assertTrue(res["operational_differences"])
        # every algorithm field is enforced
        for over in ({"act_group_aware": True}, {"bits": 8}, {"fallback": "smooth"}, {"hessian": FakeHessian(FakeDtype("torch.float32"), None, None, True)},
                     {"hessian": FakeHessian(FakeDtype("torch.float16"), None, None, False)}, {"preprocessors": ["x"]}, {"smoother": object()}, {"new_transform": 1}):
            with self.assertRaises(AssertionError, msg=str(over)):
                q.check_effective_now(self.algo_cfg(offload_to_disk_path="/s", **over), prop, "/s", "after load")
        with self.assertRaisesRegex(AssertionError, "after quantize"):
            q.check_effective_now(self.algo_cfg(offload_to_disk_path="/s", act_group_aware=True), prop, "/s", "after quantize")

    def test_saved_config_must_be_a_real_gptq_v2_recipe(self):
        exp = self.algo_proposed()["export_config"]
        self.assertIn("checked_top", q.check_saved_config(json.loads(json.dumps(exp)), exp))
        self.assertEqual(q.check_saved_config({**exp, "quantizer": ["gptqmodel:7.8"]}, exp)["extra_top_keys"], ["quantizer"])   # bookkeeping recorded, not required
        bad_cases = {"missing": None, "empty": {}, "gptq v1 format": {**exp, "format": "gptq", "checkpoint_format": "gptq"},
                     "no checkpoint_format": {k: v for k, v in exp.items() if k != "checkpoint_format"},
                     "wrong method": {**exp, "method": "awq", "quant_method": "awq"}, "wrong bits": {**exp, "bits": 8}, "wrong group": {**exp, "group_size": 64},
                     "asym": {**exp, "sym": False}, "desc_act": {**exp, "desc_act": True},
                     "act_group_aware": {**exp, "meta": {**exp["meta"], "act_group_aware": True}},
                     "fallback": {**exp, "meta": {**exp["meta"], "fallback": "rtn"}},
                     "hessian dedup": {**exp, "meta": {**exp["meta"], "hessian": {**exp["meta"]["hessian"], "dedup_shared_inputs": True}}},
                     "no meta algo": {**exp, "meta": {}}}
        for name, bad in bad_cases.items():
            with self.assertRaises(AssertionError if bad in (None, {}) else ValueError, msg=name):
                q.check_saved_config(bad, exp)

    def test_diff_json_distinguishes_bool_from_int(self):
        self.assertEqual(q.diff_json({"a": 0}, {"a": 0.0}), [])
        self.assertTrue(q.diff_json({"a": True}, {"a": 1}))
        self.assertTrue(q.diff_json({"a": None}, {"a": 0}))
        self.assertTrue(q.diff_json({"a": [1, 2]}, {"a": [1]}))

    def test_package_source_hashes(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "x.py").write_text("one", encoding="utf-8")
            want = {"x.py": sha(b"one")}
            self.assertTrue(q.verify_package_sources(t, False, want)["all_match"])
            (Path(t) / "x.py").write_text("two", encoding="utf-8")
            with self.assertRaises(AssertionError):
                q.verify_package_sources(t, False, want)
            self.assertFalse(q.verify_package_sources(t, True, want)["all_match"])    # recorded, only when explicitly allowed

    def test_reviewed_hash_table_matches_astra_review(self):
        f = COORD / "w4-api-review.txt"
        if not f.is_file():
            self.skipTest("coordination file absent")
        text = f.read_text(encoding="utf-8")
        for rel, h in q.REVIEWED_SOURCE_SHA256.items():
            self.assertIn(f"{rel} {h}", text)

    def test_new_path_and_dir_record(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            with self.assertRaises(FileExistsError):
                q.new_path(t)
            self.assertEqual(q.new_path(t / "new"), t / "new")
            (t / "f").write_bytes(b"1")
            rec = {"f": sha(b"1")}
            self.assertEqual(q.verify_dir_record(t, rec), rec)
            (t / "extra").write_bytes(b"2")
            with self.assertRaises(AssertionError):
                q.verify_dir_record(t, rec)
            (t / "extra").unlink(); (t / "f").write_bytes(b"changed")
            with self.assertRaises(AssertionError):
                q.verify_dir_record(t, rec)

    def test_quantize_refuses_existing_output_before_anything_else(self):
        with tempfile.TemporaryDirectory() as t:
            a = SimpleNamespace(output_dir=t, scratch_dir=str(Path(t) / "s"))
            with self.assertRaises(FileExistsError):
                q.do_quantize(a)

    def test_cli_requires_materialization_for_candidate2(self):
        with self.assertRaises(SystemExit):
            q.main(["quantize", "--parent", "candidate2", "--model-dir", "m", "--base-manifest", "b", "--calibration-dir", "c", "--proposed-config", "p",
                    "--output-dir", "o", "--scratch-dir", "s"])


def tiny_cfg():
    return {"hidden_size": 256, "intermediate_size": 512, "num_attention_heads": 4, "num_key_value_heads": 2, "tie_word_embeddings": True}


def make_meta(n_layers=2, cfg=None, skip=(), keep_weight=(), tied=True, exc_dtype="BF16"):
    cfg = cfg or tiny_cfg()
    dims = q.linear_dims(cfg)
    meta = {}
    for name in q.expected_quantized_names(n_layers):
        in_f, out_f = dims[name.split(".", 3)[3]]
        if name in keep_weight:
            meta[f"{name}.weight"] = {"dtype": "BF16", "shape": [out_f, in_f]}
        if name in skip or name in keep_weight:
            continue
        meta[f"{name}.qweight"] = {"dtype": "I32", "shape": [in_f // 8, out_f]}
        meta[f"{name}.qzeros"] = {"dtype": "I32", "shape": [in_f // 128, out_f // 8]}
        meta[f"{name}.scales"] = {"dtype": "F16", "shape": [in_f // 128, out_f]}
        meta[f"{name}.g_idx"] = {"dtype": "I32", "shape": [in_f]}
    for n in q.expected_exception_names(n_layers, tied):
        meta[n] = {"dtype": exc_dtype, "shape": [8]}
    return meta


class InventoryTests(unittest.TestCase):
    def test_full_252_with_layer35_down_quantized(self):
        names = q.expected_quantized_names()
        self.assertEqual(len(names), 252)
        self.assertIn("model.layers.35.mlp.down_proj", names)
        res = q.check_inventory(make_meta(36), tiny_cfg())
        self.assertEqual((res["n_quantized_modules"], res["layer35_down_quantized"]), (252, True))

    def test_layer35_down_left_bf16_is_rejected(self):
        n = "model.layers.35.mlp.down_proj"
        with self.assertRaisesRegex(ValueError, "BF16 exception|not allowed|differs"):
            q.check_inventory(make_meta(36, keep_weight=(n,)), tiny_cfg())

    def test_missing_module_and_bad_dtype_and_extra_tensor(self):
        with self.assertRaises(ValueError):
            q.check_inventory(make_meta(2, skip=("model.layers.1.self_attn.k_proj",)), tiny_cfg(), n_layers=2)
        m = make_meta(2); m["model.layers.0.mlp.up_proj.qweight"]["dtype"] = "I8"
        with self.assertRaises(ValueError):
            q.check_inventory(m, tiny_cfg(), n_layers=2)
        m = make_meta(2); m["model.layers.0.mlp.up_proj.qweight"]["shape"] = [31, 512]
        with self.assertRaises(ValueError):
            q.check_inventory(m, tiny_cfg(), n_layers=2)
        m = make_meta(2); m["lm_head.weight"] = {"dtype": "BF16", "shape": [8]}      # tied model must not carry a separate head
        with self.assertRaises(ValueError):
            q.check_inventory(m, tiny_cfg(), n_layers=2)
        with self.assertRaises(ValueError):
            q.check_inventory(make_meta(2, exc_dtype="F16"), tiny_cfg(), n_layers=2)  # exceptions must be BF16
        self.assertTrue(q.check_inventory(make_meta(2), tiny_cfg(), n_layers=2)["tied"])

    def test_tied_36_layer_exception_set_is_exercised(self):
        tied = q.expected_exception_names(36, True)                                  # the normal Qwen2.5-3B path: used to raise TypeError
        self.assertEqual(len(tied), 2 + 36 * 5)
        self.assertNotIn("lm_head.weight", tied)
        self.assertIn("model.embed_tokens.weight", tied)
        self.assertEqual(q.expected_exception_names(36, False) - tied, {"lm_head.weight"})
        self.assertTrue(q.check_inventory(make_meta(36, tied=True), tiny_cfg())["tied"])
        self.assertFalse(q.check_inventory(make_meta(36, tied=False), {**tiny_cfg(), "tie_word_embeddings": False})["tied"])

    def test_content_stats_fail_closed(self):
        ok = lambda n: {"scales_finite_positive": True, "g_idx_canonical": True, "qzeros_v2_zero8": True}
        q.check_inventory(make_meta(2), tiny_cfg(), ok, n_layers=2)
        for bad in ("scales_finite_positive", "g_idx_canonical", "qzeros_v2_zero8"):      # e.g. uniform but wrong zero point is qzeros_v2_zero8 False
            with self.assertRaises(ValueError):
                q.check_inventory(make_meta(2), tiny_cfg(), lambda n, b=bad: {**ok(n), b: False}, n_layers=2)
        with self.assertRaises(ValueError):                                              # a stats function that omits the zero check cannot pass
            q.check_inventory(make_meta(2), tiny_cfg(), lambda n: {"scales_finite_positive": True, "g_idx_canonical": True, "qzeros_uniform": True}, n_layers=2)

    def test_v2_zero_constant_is_packed_0x88888888(self):
        self.assertEqual(q.V2_SYM4_ZERO_PACKED_SIGNED & 0xFFFFFFFF, 0x88888888)
        self.assertLess(q.V2_SYM4_ZERO_PACKED_SIGNED, 0)                                # as a signed int32 tensor value

    def test_logical_params_from_config_matches_qwen25_3b(self):
        cfg = {"hidden_size": 2048, "intermediate_size": 11008, "num_attention_heads": 16, "num_key_value_heads": 2, "vocab_size": 151936,
               "num_hidden_layers": 36, "tie_word_embeddings": True}
        self.assertEqual(q.logical_params_from_config(cfg), 3085938688)
        self.assertEqual(q.logical_params_from_config({**cfg, "tie_word_embeddings": False}), 3085938688 + 151936 * 2048)

    def test_effective_bits_use_all_saved_files_and_label_safetensors_separately(self):
        files = {"model.safetensors": 900, "quantize_config.json": 60, "config.json": 40}
        r = q.byte_accounting(make_meta(2), files, 500)
        self.assertEqual(r["all_saved_files_bytes"], 1000)
        self.assertEqual(r["safetensors_files_bytes"], 900)
        self.assertEqual(r["non_safetensors_files_bytes"], 100)
        self.assertEqual(r["effective_bits_per_logical_parameter_all_saved_files"], 16.0)
        self.assertEqual(r["effective_bits_per_logical_parameter_safetensors_only"], 14.4)
        self.assertGreater(r["tensor_payload_bytes_quantized"], 0)
        self.assertGreater(r["high_precision_exception_fraction_of_tensor_payload"], 0)
        for bad in (0, None, -3):                                                       # the logical count can never be silently omitted
            with self.assertRaises(ValueError):
                q.byte_accounting(make_meta(2), files, bad)


def good_rows(samples="262144", damp="0.01000", loss="0.01230"):
    rows = []
    for i in range(36):
        for m in q.LAYER_MODULES:
            rows.append({"process": "gptq", "layer": i, "module": m, "loss": loss, "samples": samples, "damp": damp, "time": "1.0", "fwd_time": "0.5"})
    return rows


class LogAndRecordTests(unittest.TestCase):
    def test_clean_log_has_no_hits(self):
        self.assertEqual(q.scan_log_text("INFO quantize layer 3 loss: 0.0123 damp: 0.01000 samples: 262144\nGPU util 91%"), {})

    def test_each_documented_fallback_event_is_detected(self):
        samples = ["Hessian Cholesky failed for layer 3", "applying Hessian diagonal floor", "Hessian remained non positive-definite after", "damp recovery attempt 1",
                   "Hessian contains non-finite values", "CUDA OOM during Hessian; falling back to CPU", "zero scale found and bypassed", "fail safe mode engaged",
                   "mock quantization retry", "loss: 999999999", "Traceback (most recent call last):", "torch.OutOfMemoryError: CUDA out of memory"]
        for s in samples:
            self.assertTrue(q.scan_log_text(s), s)

    def test_module_rows_accept_252_clean(self):
        self.assertEqual(q.validate_module_rows(good_rows(), q.expected_quantized_names()), [])

    def test_module_rows_reject_missing_duplicate_sentinel_nan_damp_samples_label(self):
        names = q.expected_quantized_names()
        rows = good_rows()
        self.assertTrue(q.validate_module_rows(rows[:-1], names))                                   # missing module
        self.assertTrue(q.validate_module_rows(rows + [rows[0]], names))                            # duplicate
        for bad in ({"loss": "999999999"}, {"loss": "nan"}, {"loss": "inf"}, {"loss": "-1.0"}, {"loss": "fallback"}, {"damp": "0.02000"}, {"damp": "0.00000"},
                    {"samples": "131072"}, {"samples": "0"}):
            r2 = good_rows(); r2[100] = {**r2[100], **bad}
            self.assertTrue(q.validate_module_rows(r2, names), bad)
        r2 = good_rows(); r2[0] = {**r2[0], "module": "self_attn.rotary"}
        self.assertTrue(q.validate_module_rows(r2, names))

    def test_flatten_rows_handles_shapes_without_guessing(self):
        self.assertEqual(len(q.flatten_rows({"gptq": good_rows()})), 252)
        self.assertEqual(len(q.flatten_rows(good_rows())), 252)
        self.assertEqual(q.flatten_rows(None), [])
        self.assertTrue(q.validate_module_rows(q.flatten_rows("surprise"), q.expected_quantized_names()))

    def run_ctx(self):
        F = "f" * 64
        rec = {"completed": True, "freeze_sha256": F, "sources_unchanged": True, "inventory_ok": True, "config_verified_before_load": True, "all_252_replaced": True,
               "quantized_module_names": sorted(q.expected_quantized_names()), "saved_files_sha256": {"model.safetensors": "aa"},
               "tie_proof_ok": True, "saved_embedding_matches_source": True, "saved_embedding_sha256": "ee" * 32, "tie_proof": {"ok": True, "source_embedding_sha256": "ee" * 32},
               "runtime": {"gpu": [{"name": "X"}], "torch_cuda": "12.4", "nvidia_smi": "550.1, X, 80000 MiB"},
               "logical_parameters": {"dense_model": 500, "from_config": 500}, "saved_file_bytes": {"model.safetensors": 900, "config.json": 100},
               "byte_accounting": {"files": {"model.safetensors": 900, "config.json": 100}, "all_saved_files_bytes": 1000, "logical_parameters": 500}}
        log = "\n".join([json.dumps({"event": "quantize_start", "freeze_sha256": F}), "INFO fine",
                         json.dumps({"event": "quantize_done", "freeze_sha256": F, "completed": True, "error": None})])
        return F, rec, good_rows(), log, {"model.safetensors": "aa"}

    def test_log_events_require_exactly_start_then_done_completed(self):
        F = "f" * 64
        start = {"event": "quantize_start", "freeze_sha256": F}
        done = {"event": "quantize_done", "freeze_sha256": F, "completed": True, "error": None}
        other = {"event": "something_else", "freeze_sha256": F}
        self.assertEqual(q.check_log_events([start, other, done], F), [])
        for bad in ([start, other], [other, other], [], [done, start], [start, done, done], [start, start, done],          # missing done + unrelated event cannot pass
                    [start, {**done, "completed": False}], [start, {**done, "error": "x"}], [start, {**done, "freeze_sha256": "0" * 64}],
                    [{**start, "freeze_sha256": "0" * 64}, done]):
            self.assertTrue(q.check_log_events(bad, F), bad)
        F2, rec, rows, log, saved = self.run_ctx()
        no_done = "\n".join(ln for ln in log.splitlines() if "quantize_done" not in ln) + "\n" + json.dumps(other)
        self.assertFalse(q.validate_run(rec, F2, rows, no_done, saved)["accepted"])

    def test_tied_embedding_proof_is_required_for_acceptance(self):
        F, rec, rows, log, saved = self.run_ctx()
        self.assertTrue(q.validate_run(rec, F, rows, log, saved)["accepted"])
        for bad in ({"tie_proof_ok": False}, {"saved_embedding_matches_source": False}, {"saved_embedding_sha256": "00" * 32},
                    {"tie_proof": {"ok": True}}, {"tie_proof": {"ok": False, "source_embedding_sha256": "ee" * 32}}, {"tie_proof": None}):
            self.assertFalse(q.validate_run({**rec, **bad}, F, rows, log, saved)["accepted"], bad)
        for k in ("tie_proof_ok", "saved_embedding_matches_source", "tie_proof", "saved_embedding_sha256"):
            self.assertFalse(q.validate_run({kk: v for kk, v in rec.items() if kk != k}, F, rows, log, saved)["accepted"], k)

    def test_runtime_and_storage_accounting_are_required_for_acceptance(self):
        F, rec, rows, log, saved = self.run_ctx()
        for k in ("runtime", "logical_parameters", "byte_accounting", "saved_file_bytes"):
            r2 = {k2: v for k2, v in rec.items() if k2 != k}
            self.assertFalse(q.validate_run(r2, F, rows, log, saved)["accepted"], k)
        self.assertFalse(q.validate_run({**rec, "logical_parameters": {"dense_model": 500, "from_config": 499}}, F, rows, log, saved)["accepted"])
        self.assertFalse(q.validate_run({**rec, "runtime": {**rec["runtime"], "nvidia_smi": "unavailable: x"}}, F, rows, log, saved)["accepted"])
        bad_ba = {**rec["byte_accounting"], "all_saved_files_bytes": 900}                      # safetensors-only bytes mislabeled as total
        self.assertFalse(q.validate_run({**rec, "byte_accounting": bad_ba}, F, rows, log, saved)["accepted"])

    def test_accepted_requires_everything(self):
        F, rec, rows, log, saved = self.run_ctx()
        self.assertTrue(q.validate_run(rec, F, rows, log, saved)["accepted"])
        self.assertFalse(q.validate_run({**rec, "completed": False}, F, rows, log, saved)["accepted"])
        self.assertFalse(q.validate_run({**rec, "error": "boom"}, F, rows, log, saved)["accepted"])
        self.assertFalse(q.validate_run(rec, "0" * 64, rows, log, saved)["accepted"])                 # different frozen config
        self.assertFalse(q.validate_run({**rec, "inventory_ok": False}, F, rows, log, saved)["accepted"])
        self.assertFalse(q.validate_run({**rec, "quantized_module_names": rec["quantized_module_names"][1:]}, F, rows, log, saved)["accepted"])
        self.assertFalse(q.validate_run(rec, F, rows[:-1], log, saved)["accepted"])
        self.assertFalse(q.validate_run(rec, F, rows, log + "\nHessian diagonal floor applied", saved)["accepted"])  # exit 0 is not enough
        self.assertFalse(q.validate_run(rec, F, rows, "INFO only, no events", saved)["accepted"])        # truncated / wrong log
        self.assertFalse(q.validate_run(rec, F, rows, log, {"model.safetensors": "bb"})["accepted"])     # saved files changed after the run


def mock_infos(n_other=0, dtype="torch.int32", bits=4, drop=0):
    names = q.expected_quantized_names()[drop:]
    infos = [{"name": n, "cls": "MarlinLinear", "is_quant_linear": True, "qweight_dtype": dtype, "bits": bits, "group_size": 128} for n in names]
    for i in range(n_other):
        infos[i]["cls"] = "TorchLinear"
    return infos


class NativeProofTests(unittest.TestCase):
    """Pure analyzers over MOCK module / profiler records. This is NOT a kernel test and proves nothing about a GPU."""

    def test_module_inventory(self):
        self.assertEqual(q.check_module_inventory(mock_infos(), q.expected_quantized_names())["n_marlin_modules"], 252)
        for bad in (mock_infos(n_other=1), mock_infos(dtype="torch.int8"), mock_infos(bits=8), mock_infos(drop=1)):
            with self.assertRaises(ValueError):
                q.check_module_inventory(bad, q.expected_quantized_names())

    def test_high_precision_exceptions_same_precision(self):
        ok = [{"name": "model.embed_tokens.weight", "dtype": "torch.bfloat16", "device": "cuda:0"}]
        self.assertEqual(q.check_high_precision(ok)["dtypes"], ["torch.bfloat16"])
        for bad in ({"dtype": "torch.float16"}, {"device": "cpu"}):
            with self.assertRaises(AssertionError):
                q.check_high_precision([{**ok[0], **bad}])

    OP = {"name": "gptq_marlin_gemm_bf16", "device_type": "CPU", "count": 252 * 16, "device_time_us": 5000.0}     # CPU custom-op row WITH aggregated child device time
    KERNEL = {"name": "void Marlin<256,1,8,8,4,8>(...)", "device_type": "CUDA", "count": 4000, "device_time_us": 1234.0}

    def test_profile_needs_marlin_op_and_actual_cuda_kernel_event(self):
        r = q.analyze_profile([self.OP, self.KERNEL, {"name": "aten::mm", "device_type": "CPU", "count": 5, "device_time_us": 3.0}])
        self.assertTrue(r["passed"])
        self.assertEqual((r["marlin_op_calls"], r["marlin_cuda_kernel_events"]), (4032, 4000))
        self.assertIn("CUDA", r["device_types_seen"])
        self.assertTrue(r["relevant_events"] and all("marlin" in e["name"].lower() for e in r["relevant_events"]))   # raw names/types/counts/times kept
        self.assertEqual(r["top_cuda_events_by_time"][0]["device_type"], "CUDA")
        # the review's trap: a CPU gptq_marlin_gemm row with nonzero device time but NO CUDA event must fail
        r = q.analyze_profile([self.OP])
        self.assertFalse(r["passed"])
        self.assertEqual(r["marlin_cuda_kernel_events"], 0)
        self.assertFalse(q.analyze_profile([self.OP, {**self.KERNEL, "device_type": "CPU"}])["passed"])             # 'marlin' name on a CPU row is not a kernel
        self.assertFalse(q.analyze_profile([self.OP, {**self.KERNEL, "device_type": "UNKNOWN"}])["passed"])
        self.assertFalse(q.analyze_profile([self.OP, {k: v for k, v in self.KERNEL.items() if k != "device_type"}])["passed"])
        self.assertFalse(q.analyze_profile([self.OP, {**self.KERNEL, "device_time_us": 0.0}])["passed"])             # CUDA row without device time
        self.assertFalse(q.analyze_profile([self.KERNEL])["passed"])                                               # kernel without the torch op
        self.assertFalse(q.analyze_profile([{**self.OP, "count": 3}, self.KERNEL])["passed"])                      # not once per quantized module
        self.assertFalse(q.analyze_profile([{"name": "aten::linear", "device_type": "CPU", "count": 999, "device_time_us": 9.0},
                                            {"name": "ampere_bf16_gemm", "device_type": "CUDA", "count": 999, "device_time_us": 99.0}])["passed"])   # fallback / no Marlin

    def test_raw_events_are_aggregated_by_name_and_device_type_from_prof_events(self):
        class DT:                                                                                        # mimics torch.autograd.DeviceType members
            def __init__(self, name): self.name = name
        raw = [SimpleNamespace(name="gptq_marlin_gemm_bf16", device_type=DT("CPU"), device_time_total=2.0),
               SimpleNamespace(name="gptq_marlin_gemm_bf16", device_type=DT("CPU"), device_time_total=3.0),
               SimpleNamespace(name="void Marlin<>", device_type=DT("CUDA"), device_time_total=7.0),
               SimpleNamespace(name="old_api_kernel", device_type=DT("CUDA"), device_time_total=None, cuda_time_total=4.0)]
        agg = q.aggregate_profile_events(q.raw_profile_events(SimpleNamespace(events=lambda: raw)))
        by = {(e["name"], e["device_type"]): e for e in agg}
        self.assertEqual(by[("gptq_marlin_gemm_bf16", "CPU")]["count"], 2)
        self.assertEqual(by[("gptq_marlin_gemm_bf16", "CPU")]["device_time_us"], 5.0)
        self.assertEqual(by[("void Marlin<>", "CUDA")]["device_time_us"], 7.0)
        self.assertEqual(by[("old_api_kernel", "CUDA")]["device_time_us"], 4.0)                         # deprecated cuda_time_total fallback
        self.assertEqual(q.norm_device_type("DeviceType.CUDA"), "CUDA")
        self.assertEqual(q.norm_device_type(None), "UNKNOWN")

    def test_bound_completion_requires_a_passed_parity(self):
        good = {"status": "passed", "relative_frobenius_error": 0.004, "tolerance": 0.02, "saved_scales_dtype": "torch.float16",
                "marlin_runtime_scales_dtype": "torch.bfloat16"}
        self.assertEqual(q.parity_errors(good), [])
        self.assertTrue(q.native_completion(True, q.parity_errors(good), True))
        for bad in ({"status": "failed"}, {"status": "error: RuntimeError('x')"}, {"status": "skipped_not_gptq_v2"}, {"status": "not_run"},
                    {"relative_frobenius_error": float("nan")}, {"relative_frobenius_error": float("inf")}, {"relative_frobenius_error": 0.05},
                    {"relative_frobenius_error": None}, {"tolerance": 0.5}, {"saved_scales_dtype": None}, {"marlin_runtime_scales_dtype": ""}):
            errs = q.parity_errors({**good, **bad})
            self.assertTrue(errs, bad)
            self.assertFalse(q.native_completion(True, errs, True), bad)                                # every non-passed status makes the bound proof incomplete
        self.assertTrue(q.parity_errors(None))
        self.assertTrue(q.parity_errors(good, 0.5))                                                    # a loosened tolerance is itself an error
        self.assertFalse(q.native_completion(False, [], True))                                         # changed model files
        self.assertTrue(q.native_completion(True, ["parity omitted"], False))                          # unbound official smoke may omit parity

    def test_reload_proof_refuses_a_changed_parity_tolerance(self):
        a = SimpleNamespace(parity_tolerance=0.1, output_dir="/nonexistent-never-created")
        with self.assertRaisesRegex(ValueError, "fixed parity tolerance"):
            q.do_native(a, True)

    def test_kv_cache_must_be_bf16(self):
        q.check_kv({"key_dtypes": ["torch.bfloat16"], "value_dtypes": ["torch.bfloat16"]})
        for bad in ({"key_dtypes": ["torch.float16"], "value_dtypes": ["torch.bfloat16"]}, {"error": "x"}, {}):
            with self.assertRaises(AssertionError):
                q.check_kv(bad)


try:
    import torch as _torch
except ImportError:   # pragma: no cover
    _torch = None
import importlib.util  # noqa: E402
import inspect  # noqa: E402
import os  # noqa: E402

REQUIRE_REAL_GPTQ = os.environ.get("JUDGE_INT4_REQUIRE_REAL_GPTQ") == "1"   # root sets this in the quantization environment: a missing package is then a FAILURE, not a skip


@unittest.skipIf(_torch is None, "torch not available")
class TorchDeviceSerializationTests(unittest.TestCase):
    """json_state must serialize REAL torch.device objects canonically (index preserved) and keep everything else fail-closed. No CUDA is touched: a
    torch.device is only a descriptor (cuda:1 is constructed, never used)."""

    def test_real_devices_get_canonical_strings_with_index(self):
        for spec, want in (("cpu", "cpu"), ("cuda", "cuda"), ("cuda:0", "cuda:0"), ("cuda:1", "cuda:1")):
            self.assertEqual(q.json_state(_torch.device(spec)), want, spec)
        self.assertEqual(len({q.json_state(_torch.device(s)) for s in ("cpu", "cuda", "cuda:0", "cuda:1")}), 4)       # nothing collapses
        self.assertTrue(q.diff_json(q.json_state(_torch.device("cuda:0")), "cuda", "/device"))                          # index is a real difference
        self.assertTrue(q.diff_json(q.json_state(_torch.device("cuda:1")), "cuda:0", "/device"))
        self.assertEqual(q.diff_json(q.json_state(_torch.device("cpu")), "cpu"), [])
        self.assertEqual(q.json_state({"d": [_torch.device("cuda:1")]}), {"d": ["cuda:1"]})                              # nested

    def test_unknown_and_lookalike_objects_stay_unserializable(self):
        class device:                                                  # same NAME as torch.device, but not the real type
            def __str__(self):
                return "cpu"
        for obj in (device(), object(), _torch.nn.Linear(1, 1), _torch.zeros(1), {1, 2}):
            st = q.json_state(obj)
            self.assertIsInstance(st, dict, type(obj))
            self.assertIn("__unserializable__", st)
            self.assertTrue(q.diff_json(st, "cpu"), type(obj))                                                          # and therefore fails any comparison
        self.assertEqual(q.json_state(_torch.float32), "torch.float32")                                                # dtype handling unchanged

    def test_helper_does_not_import_torch_or_gptqmodel(self):
        src = inspect.getsource(q.json_state)
        self.assertNotIn("import torch", src)
        self.assertNotIn("gptqmodel", src)
        self.assertIn("sys.modules.get", src)

    def test_check_config_accepts_a_device_valued_field_only_when_it_equals_the_proposal(self):
        proposed = {"status": q.PROPOSED_STATUS, "dataclass": {"calibration_data_device": "cpu", "bits": 4, "offload_to_disk_path": "TASK_SPECIFIC_NEW_SCRATCH"},
                    "export_config": {"bits": 4, "meta": {"offload_to_disk_path": "TASK_SPECIFIC_NEW_SCRATCH"}}}

        def cfg(device):
            C = dataclasses.make_dataclass("C", [("calibration_data_device", object, None), ("bits", object, None), ("offload_to_disk_path", object, None)],
                                           namespace={"to_dict": lambda s: {"bits": 4, "meta": {"offload_to_disk_path": "/s"}}})
            return C(calibration_data_device=device, bits=4, offload_to_disk_path="/s")
        q.check_config(cfg(_torch.device("cpu")), proposed, "/s")
        for bad in (_torch.device("cuda:0"), _torch.device("cuda"), object()):
            with self.assertRaises(AssertionError):
                q.check_config(cfg(bad), proposed, "/s")


@unittest.skipUnless(importlib.util.find_spec("gptqmodel") is not None or REQUIRE_REAL_GPTQ, "installed gptqmodel not available")
class RealInstalledGPTQConfigTests(unittest.TestCase):
    """Constructs the REAL GPTQConfig from the installed package and checks it against the frozen proposal. No model is loaded and no model / CUDA method is
    called (importing the package is the same step the quantize command performs). In the quantization environment root sets JUDGE_INT4_REQUIRE_REAL_GPTQ=1 so
    that a missing package or proposal FAILS instead of skipping."""

    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("gptqmodel") is None:
            raise AssertionError("gptqmodel is not installed but JUDGE_INT4_REQUIRE_REAL_GPTQ=1")
        if "gptqmodel" in sys.modules and os.environ.get("GPTQMODEL_DISABLE_GPTQ_CUDA") != "1":
            raise AssertionError("gptqmodel was imported before the solver-disable flag was set; run this test class in a fresh process")
        os.environ["GPTQMODEL_DISABLE_GPTQ_CUDA"] = "1"                         # BEFORE the first import of the package
        proposal = COORD / "w4-effective-config-proposed.json"
        if not proposal.is_file():
            raise AssertionError(f"{proposal} is missing (frozen proposal required)")
        cls.proposed = json.loads(proposal.read_text(encoding="utf-8"))
        cls.api = q.import_gptq_api()
        cls.scratch = tempfile.mkdtemp(prefix="int4-config-check-")           # a fresh scratch STRING; the config object is never used to quantize

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.scratch, ignore_errors=True)

    def real_cfg(self, **over):
        cfg = self.api.GPTQConfig(**q.build_gptq_kwargs(self.api, self.scratch))
        for k, v in over.items():
            setattr(cfg, k, v)
        return cfg

    @staticmethod
    def contains_marker(obj):
        if isinstance(obj, dict):
            return "__unserializable__" in obj or any(RealInstalledGPTQConfigTests.contains_marker(v) for v in obj.values())
        if isinstance(obj, list):
            return any(RealInstalledGPTQConfigTests.contains_marker(v) for v in obj)
        return False

    def test_real_config_equals_the_frozen_proposal_on_dataclass_and_export(self):
        res = q.check_config(self.real_cfg(), self.proposed, self.scratch)                # AssertionError on ANY dataclass or export difference
        want_dc, want_ex = q.expected_state(self.proposed, self.scratch)
        self.assertEqual(q.diff_json(res["dataclass"], want_dc), [])                    # full equality, restated explicitly
        self.assertEqual(q.diff_json(res["export_config"], want_ex), [])
        self.assertEqual(res["dataclass"]["calibration_data_device"], "cpu")            # the canonical torch.device('cpu') the package builds, serialized as 'cpu'
        self.assertFalse(self.contains_marker(res["dataclass"]) or self.contains_marker(res["export_config"]))   # nothing fell back to the unserializable marker

    def test_real_config_device_object_is_an_actual_torch_device(self):
        d = self.real_cfg().calibration_data_device
        self.assertIsInstance(d, _torch.device)                                          # the exact object that used to fail the first attempt
        self.assertEqual(q.json_state(d), "cpu")

    def test_changed_algorithm_fields_fail_against_the_proposal(self):
        for field, value in (("act_group_aware", True), ("damp_auto_increment", 0.5), ("damp_percent", 0.1), ("desc_act", True), ("static_groups", True),
                             ("true_sequential", False), ("group_size", 64), ("bits", 8), ("sym", False), ("mock_quantization", True)):
            with self.assertRaises(AssertionError, msg=field):
                q.check_config(self.real_cfg(**{field: value}), self.proposed, self.scratch)
        h = self.real_cfg()
        h.hessian.dedup_shared_inputs = True
        with self.assertRaises(AssertionError):
            q.check_config(h, self.proposed, self.scratch)
        with self.assertRaises(AssertionError):                                          # a different calibration device is a real difference, index included
            q.check_config(self.real_cfg(calibration_data_device=_torch.device("cuda:0")), self.proposed, self.scratch)
        with self.assertRaises(AssertionError):
            q.check_config(self.real_cfg(), self.proposed, self.scratch + "-other")      # only the SAME scratch substitution is allowed

    def test_effective_algorithm_check_agrees_on_the_real_config(self):
        res = q.check_effective_now(self.real_cfg(), self.proposed, self.scratch, "constructor-only check")
        self.assertEqual(res["algorithm_differences"], [])
        with self.assertRaises(AssertionError):
            q.check_effective_now(self.real_cfg(act_group_aware=True), self.proposed, self.scratch, "constructor-only check")


import ast  # noqa: E402


def call_keywords(func, attr: str) -> list:
    """Keyword-name lists of every call `<x>.attr(...)` inside `func` (None stands for a **kwargs expansion)."""
    tree = ast.parse(inspect.getsource(func).replace("\r", ""))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attr:
            out.append([kw.arg for kw in node.keywords])
    return out


class FakeModelConstructor:
    """Stands in for Qwen2ForCausalLM.__init__: it does NOT accept local_files_only (the real failure of attempt 002)."""

    def __init__(self, config=None, dtype=None, attn_implementation=None, trust_remote_code=None):
        self.args = (dtype, attn_implementation, trust_remote_code)


def fake_gptq_load(path, quantize_config=None, **kwargs):
    """Mimics GPTQModel.load -> from_pretrained: every unknown keyword stays in model_init_kwargs and reaches the model constructor (as local_files_only did)."""
    return FakeModelConstructor(**kwargs)


class DenseLoaderTests(unittest.TestCase):
    TORCHLIKE = SimpleNamespace(bfloat16="torch.bfloat16")

    def test_offline_env_is_forced_even_when_inherited_zero_and_recorded(self):
        for inherited in ({}, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "0"},
                          {"HF_HUB_OFFLINE": "false", "TRANSFORMERS_OFFLINE": "1"}, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}):
            env = dict(inherited)
            rec = q.enforce_offline_env(env, loaded_modules={})
            self.assertEqual(env["HF_HUB_OFFLINE"], "1", inherited)                   # setdefault would have kept the inherited '0'
            self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1", inherited)
            self.assertEqual(rec["enforced"], {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
            self.assertEqual(rec["inherited"], {"HF_HUB_OFFLINE": inherited.get("HF_HUB_OFFLINE"), "TRANSFORMERS_OFFLINE": inherited.get("TRANSFORMERS_OFFLINE")})

    def test_offline_enforcement_refuses_when_hf_already_imported_with_online_values(self):
        env = {"HF_HUB_OFFLINE": "0"}
        with self.assertRaisesRegex(RuntimeError, "fresh process"):
            q.enforce_offline_env(env, loaded_modules={"transformers": object()})
        self.assertEqual(env, {"HF_HUB_OFFLINE": "0"})                                # refused before touching anything
        env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        q.enforce_offline_env(env, loaded_modules={"transformers": object(), "huggingface_hub": object()})   # already offline: fine

    def test_source_dir_is_resolved_to_an_existing_absolute_local_directory(self):
        with tempfile.TemporaryDirectory() as t:
            real = Path(t) / "real"
            real.mkdir()
            (real / "config.json").write_text("{}", encoding="utf-8")
            link = Path(t) / "link"
            link.symlink_to(real)
            r = q.resolve_source_dir(link)
            self.assertTrue(r.is_absolute())
            self.assertEqual(r, real.resolve())
            cwd = os.getcwd()
            try:
                os.chdir(t)
                self.assertEqual(q.resolve_source_dir("real"), real.resolve())          # relative input -> absolute
            finally:
                os.chdir(cwd)
            with self.assertRaises(FileNotFoundError):
                q.resolve_source_dir(Path(t) / "missing")
            (Path(t) / "empty").mkdir()
            with self.assertRaises(AssertionError):
                q.resolve_source_dir(Path(t) / "empty")                                    # no config.json: not a model dir (and not a hub id)

    def test_dense_call_has_no_local_files_only_and_keeps_everything_else(self):
        cfg = object()
        args, kwargs = q.dense_load_call(self.TORCHLIKE, cfg, "/abs/model")
        self.assertEqual(args, ("/abs/model",))
        self.assertNotIn("local_files_only", kwargs)
        self.assertEqual(set(kwargs), {"quantize_config", "dtype", "attn_implementation", "trust_remote_code"})
        self.assertIs(kwargs["quantize_config"], cfg)
        self.assertEqual((kwargs["dtype"], kwargs["attn_implementation"], kwargs["trust_remote_code"]), ("torch.bfloat16", "sdpa", False))
        with self.assertRaises(AssertionError):
            q.dense_load_call(self.TORCHLIKE, cfg, "relative/model")

    def test_constructor_argument_leak_is_caught(self):
        args, kwargs = q.dense_load_call(self.TORCHLIKE, object(), "/abs/model")
        kw = {k: v for k, v in kwargs.items() if k != "quantize_config"}
        self.assertIsInstance(fake_gptq_load(*args, quantize_config=kwargs["quantize_config"], **kw), FakeModelConstructor)     # the fixed call reaches the constructor cleanly
        with self.assertRaises(TypeError):                                                                                       # the OLD call (local_files_only=True) is the failure
            fake_gptq_load(*args, quantize_config=kwargs["quantize_config"], local_files_only=True, **kw)

    def test_caller_source_dense_vs_tokenizer_vs_native(self):
        quant = call_keywords(q.do_quantize, "load")
        self.assertEqual(len(quant), 1)                                              # exactly one GPTQModel.load in quantize
        self.assertNotIn("local_files_only", quant[0])                               # the dense load passes NO local_files_only (only a **kwargs expansion)
        self.assertEqual(quant[0], [None])
        for kws in call_keywords(q.do_quantize, "from_pretrained"):                  # tokenizer loading keeps local_files_only
            self.assertIn("local_files_only", kws)
        native = call_keywords(q.do_native, "load")
        self.assertEqual(len(native), 1)
        for needed in ("backend", "dtype", "attn_implementation", "trust_remote_code", "local_files_only"):
            self.assertIn(needed, native[0])                                         # quantized native reload path unchanged
        for kws in call_keywords(q.do_native, "from_pretrained"):
            self.assertIn("local_files_only", kws)
        src = inspect.getsource(q.do_quantize)
        self.assertNotIn("setdefault", src)
        self.assertLess(src.index("enforce_offline_env("), src.index("import_gptq_api("))   # offline is enforced BEFORE the package imports
        self.assertIn("freeze_load_info(resolved_dir, offline)", src)

    def test_freeze_record_does_not_claim_local_files_only_for_the_dense_load(self):
        info = q.freeze_load_info(Path("/abs/model"), {"inherited": {"HF_HUB_OFFLINE": "0"}, "enforced": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}})
        self.assertNotIn("local_files_only", info["dense_loader_kwargs"])
        self.assertEqual(info["dense_loader_omitted_kwargs"], ["local_files_only"])
        self.assertEqual(info["dense_loader_path"], "/abs/model")
        self.assertEqual(info["tokenizer_kwargs"], {"local_files_only": True})
        self.assertEqual((info["dense_loader_kwargs"]["dtype"], info["dense_loader_kwargs"]["attn_implementation"], info["dense_loader_kwargs"]["trust_remote_code"]),
                         ("torch.bfloat16", "sdpa", False))
        self.assertEqual(info["offline_env"]["enforced"]["TRANSFORMERS_OFFLINE"], "1")
        json.dumps(info)                                                              # serializable as written to the freeze


try:
    import safetensors.torch as _st
except ImportError:   # pragma: no cover
    _st = None

TV, TH = 6, 4                                       # tiny vocab / hidden


def _make_tiny_lm(device="meta", mapping=None, tie_flag=True, extra_alias=False):
    """A tiny stand-in for Qwen2ForCausalLM: model.embed_tokens (bf16 [TV,TH]) + a SEPARATE lm_head Parameter, exactly the untied meta shell of attempt 003."""
    nn = _torch.nn

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(TV, TH, dtype=_torch.bfloat16)

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.lm_head = nn.Linear(TH, TV, bias=False, dtype=_torch.bfloat16)
            if extra_alias:
                self.extra_a, self.extra_b = nn.Linear(2, 2, bias=False, dtype=_torch.bfloat16), nn.Linear(2, 2, bias=False, dtype=_torch.bfloat16)
                self.extra_b.weight = self.extra_a.weight
            self.config = SimpleNamespace(tie_word_embeddings=tie_flag)
            self.mapping = {"lm_head.weight": "model.embed_tokens.weight"} if mapping is None else mapping

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def tie_weights(self):
            self.lm_head.weight = self.model.embed_tokens.weight

        def get_expanded_tied_weights_keys(self, all_submodels=False):
            assert all_submodels is True                                # Astra: the actual mapping with all_submodels=True
            return dict(self.mapping)
    with _torch.device(device):
        return LM()


class FakeTurtle:
    """Mimics LazyTurtle.materialize_submodule: copies the source tensor into the target submodule on CPU and (optionally) calls tie_weights, as the package does."""

    def __init__(self, source, lazy=True, tie=True, value_shift=0):
        self.source, self.is_lazy_checkpoint_source, self.tie, self.shift, self.calls = source, lazy, tie, value_shift, []

    def materialize_submodule(self, *, target_model, target_submodule, device, module_path=None, recurse=True, tie_weights=True, **kw):
        self.calls.append({"module_path": module_path, "recurse": recurse, "tie_weights": tie_weights, "device": str(device), "submodule_is_embedding": target_submodule is target_model.get_input_embeddings()})
        w = self.source.clone()
        if self.shift:
            w = (w.float() + self.shift).to(_torch.bfloat16)
        target_submodule.weight = _torch.nn.Parameter(w, requires_grad=False)
        if tie_weights and self.tie:
            target_model.tie_weights()
        return target_submodule


def _make_tiny_source(root: Path, emb, with_head=False, dtype=None):
    t = {"model.embed_tokens.weight": emb if dtype is None else emb.to(dtype), "model.norm.weight": _torch.ones(TH, dtype=_torch.bfloat16)}
    if with_head:
        t["lm_head.weight"] = emb.clone()
    root.mkdir(parents=True, exist_ok=True)
    _st.save_file(t, str(root / "model-00001.safetensors"), metadata={"format": "pt"})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model-00001.safetensors" for n in t}}), encoding="utf-8")
    return root


@unittest.skipIf(_torch is None or _st is None, "torch/safetensors not available")
class TiedShellTests(unittest.TestCase):
    CFG = {"vocab_size": TV, "hidden_size": TH}
    EXPECTED = TV * TH                                   # logical count of the tiny model: ONE embedding matrix

    def setUp(self):
        g = _torch.Generator().manual_seed(5)
        self.emb = _torch.randn(TV, TH, generator=g).to(_torch.bfloat16)
        self.sha = q.tensor_sha(self.emb)
        self._td = tempfile.TemporaryDirectory()
        self.src = _make_tiny_source(Path(self._td.name) / "src", self.emb)

    def tearDown(self):
        self._td.cleanup()

    def run_establish(self, hf, turtle, src=None, expected=None):
        model = SimpleNamespace(model=hf, turtle_model=turtle)
        return q.establish_tied_embeddings(model, self.src if src is None else src, self.CFG, self.EXPECTED if expected is None else expected, _torch)

    # ---- what is NOT a tied deployment
    def test_distinct_meta_shell_parameters_are_not_a_tie_and_double_count(self):
        hf = _make_tiny_lm()
        e, h = hf.get_input_embeddings().weight, hf.get_output_embeddings().weight
        f = q.embedding_alias_facts(e, h)
        self.assertEqual((f["same_object"], f["both_non_meta"], f["storage_ptr_equal"]), (False, False, False))
        self.assertEqual(sum(p.numel() for p in hf.parameters()), 2 * self.EXPECTED)          # the 3,397,103,616-style overcount
        self.assertEqual(q.alias_groups(q.param_records(hf)), [])
        hf.lm_head.weight = hf.model.embed_tokens.weight                                       # aliased, but still meta: data_ptr 0 on both proves nothing
        f = q.embedding_alias_facts(hf.get_input_embeddings().weight, hf.get_output_embeddings().weight)
        self.assertTrue(f["same_object"])
        self.assertFalse(f["both_non_meta"])
        self.assertFalse(f["storage_ptr_equal"])
        post = {"alias": f, "embedding_sha256": None, "alias_groups": q.alias_groups(q.param_records(hf)), "count_distinct_objects": self.EXPECTED}
        with self.assertRaises(ValueError):
            q.check_tie_postconditions(post, self.sha, TV, TH, self.EXPECTED)

    def test_real_alias_facts_on_cpu_tensors(self):
        a = _torch.randn(TV, TH).to(_torch.bfloat16)
        f = q.embedding_alias_facts(a, a)
        self.assertTrue(f["same_object"] and f["both_non_meta"] and f["storage_ptr_equal"] and f["storage_offset_equal"])
        f = q.embedding_alias_facts(a, a.clone())
        self.assertFalse(f["same_object"] or f["storage_ptr_equal"])
        f = q.embedding_alias_facts(a, a.view(-1)[TH:].view(TV - 1, TH))                      # same storage, different offset
        self.assertTrue(f["storage_ptr_equal"])
        self.assertFalse(f["storage_offset_equal"] or f["same_object"])

    # ---- successful repair
    def test_materialize_and_tie_gives_one_object_source_hash_and_exact_count(self):
        hf, turtle = _make_tiny_lm(), FakeTurtle(self.emb)
        res = self.run_establish(hf, turtle)
        self.assertTrue(res["ok"])
        self.assertEqual(res["action"], "materialize")
        self.assertEqual((res["raw_shell_count_before_tie"], res["logical_count_after_tie"]), (2 * self.EXPECTED, self.EXPECTED))
        self.assertEqual(res["source_embedding_sha256"], self.sha)
        self.assertEqual(res["post"]["embedding_sha256"], self.sha)
        self.assertIs(hf.get_output_embeddings().weight, hf.get_input_embeddings().weight)
        self.assertEqual(res["post"]["alias_groups"], [["lm_head.weight", "model.embed_tokens.weight"]])
        self.assertTrue(res["pre"]["both_meta"])
        self.assertEqual(res["pre"]["expanded_tied_weights_keys"], {"lm_head.weight": "model.embed_tokens.weight"})
        self.assertEqual(res["pre"]["turtle_class"], "FakeTurtle")
        self.assertTrue(res["pre"]["turtle_is_lazy_checkpoint_source"])
        self.assertEqual(turtle.calls, [{"module_path": "model.embed_tokens", "recurse": True, "tie_weights": True, "device": "cpu", "submodule_is_embedding": True}])   # ONE bounded call
        self.assertTrue(res["pre"]["parameters"])                                                                                           # names/shapes/dtypes/devices recorded
        json.dumps(res)                                                                                                                     # serializable into the record

    def test_non_meta_head_equal_to_source_is_allowed_to_proceed(self):
        hf = _make_tiny_lm(device="cpu")
        hf.model.embed_tokens.weight = _torch.nn.Parameter(_torch.empty(TV, TH, dtype=_torch.bfloat16, device="meta"))
        hf.lm_head.weight = _torch.nn.Parameter(self.emb.clone())
        res = self.run_establish(hf, FakeTurtle(self.emb))
        self.assertEqual(res["pre"]["head_sha256"], self.sha)
        self.assertTrue(res["ok"])

    def test_already_tied_non_meta_embedding_still_requires_source_equality(self):
        hf = _make_tiny_lm(device="cpu")
        hf.model.embed_tokens.weight.data.copy_(self.emb)
        hf.tie_weights()
        turtle = FakeTurtle(self.emb)
        res = self.run_establish(hf, turtle)
        self.assertEqual((res["action"], turtle.calls), ("already_tied", []))
        hf2 = _make_tiny_lm(device="cpu")
        hf2.model.embed_tokens.weight.data.copy_((self.emb.float() + 1).to(_torch.bfloat16))
        hf2.tie_weights()
        with self.assertRaises(ValueError):
            self.run_establish(hf2, FakeTurtle(self.emb))

    # ---- fail-closed premises: each stops BEFORE any materialization
    def test_preconditions_fail_before_touching_the_shell(self):
        cases = {"wrong mapping": dict(hf=_make_tiny_lm(mapping={"lm_head.weight": "model.other.weight"})),
                 "extra mapping": dict(hf=_make_tiny_lm(mapping={"lm_head.weight": "model.embed_tokens.weight", "x.weight": "y.weight"})),
                 "empty mapping": dict(hf=_make_tiny_lm(mapping={})),
                 "tie flag false": dict(hf=_make_tiny_lm(tie_flag=False)),
                 "not a lazy turtle": dict(hf=_make_tiny_lm(), turtle=FakeTurtle(self.emb, lazy=False)),
                 "no turtle": dict(hf=_make_tiny_lm(), turtle=None),
                 "unexpected other tied group": dict(hf=_make_tiny_lm(extra_alias=True)),
                 "source stores a head": dict(hf=_make_tiny_lm(), src=_make_tiny_source(Path(self._td.name) / "withhead", self.emb, with_head=True)),
                 "source embedding not bf16": dict(hf=_make_tiny_lm(), src=_make_tiny_source(Path(self._td.name) / "f32", self.emb, dtype=_torch.float32))}
        for name, c in cases.items():
            turtle = c["turtle"] if "turtle" in c else FakeTurtle(self.emb)
            with self.assertRaises((ValueError, AssertionError), msg=name):
                self.run_establish(c["hf"], turtle, src=c.get("src"))
            if turtle is not None:
                self.assertEqual(turtle.calls, [], name)                                                  # nothing was materialized
            self.assertTrue(c["hf"].get_input_embeddings().weight.is_meta, name)

    def test_unequal_existing_head_is_never_overridden(self):
        hf = _make_tiny_lm(device="cpu")
        hf.model.embed_tokens.weight = _torch.nn.Parameter(_torch.empty(TV, TH, dtype=_torch.bfloat16, device="meta"))
        other = (self.emb.float() + 3).to(_torch.bfloat16)
        hf.lm_head.weight = _torch.nn.Parameter(other.clone())
        turtle = FakeTurtle(self.emb)
        with self.assertRaisesRegex(ValueError, "NOT equal"):
            self.run_establish(hf, turtle)
        self.assertEqual(turtle.calls, [])
        self.assertTrue(_torch.equal(hf.lm_head.weight.data, other))                                      # untouched

    def test_postconditions_fail_on_value_mismatch_missing_tie_and_count_mismatch(self):
        # Exercise the actual safetensors reader with distinct source values, not an injected expected hash.
        changed_source = _make_tiny_source(Path(self._td.name) / "changed-source", (self.emb.float() + 2).to(_torch.bfloat16))
        self.assertNotEqual(q.source_embedding_sha(changed_source, q.source_embedding_header(changed_source)), self.sha)
        with self.assertRaisesRegex(ValueError, "differs from the original source embedding"):
            self.run_establish(_make_tiny_lm(), FakeTurtle(self.emb), src=changed_source)
        with self.assertRaisesRegex(ValueError, "differs from the original source embedding"):
            self.run_establish(_make_tiny_lm(), FakeTurtle(self.emb, value_shift=1))                      # materialized values != source
        with self.assertRaises(ValueError):
            self.run_establish(_make_tiny_lm(), FakeTurtle(self.emb, tie=False))                          # package did not tie: head stays a separate meta object
        with self.assertRaisesRegex(ValueError, "logical parameter count"):
            self.run_establish(_make_tiny_lm(), FakeTurtle(self.emb), expected=self.EXPECTED + 1)         # residual count mismatch is never waved through
        with self.assertRaisesRegex(ValueError, "logical parameter count"):
            self.run_establish(_make_tiny_lm(), FakeTurtle(self.emb), expected=2 * self.EXPECTED)         # nor is the doubled shell count accepted as 'expected'

    def test_declared_mapping_api_must_exist(self):
        hf = _make_tiny_lm()
        hf.get_expanded_tied_weights_keys = None
        with self.assertRaisesRegex(AssertionError, "get_expanded_tied_weights_keys"):
            self.run_establish(hf, FakeTurtle(self.emb))

    def test_source_header_reads_no_tensor_data_and_flags_head(self):
        h = q.source_embedding_header(self.src)
        self.assertEqual((h["embedding_in_index"], h["head_in_index"], h["dtype"], h["shape"]), (True, False, "BF16", [TV, TH]))
        h2 = q.source_embedding_header(_make_tiny_source(Path(self._td.name) / "wh", self.emb, with_head=True))
        self.assertTrue(h2["head_in_index"] and h2["head_in_shard_header"])

    # ---- saved embedding / reload gate
    def test_saved_tensor_sha_matches_source_sha(self):
        meta, _ = q.saved_headers(self.src)
        self.assertEqual(q.saved_tensor_sha(self.src, meta, "model.embed_tokens.weight"), self.sha)

    def test_reload_gate_needs_flag_alias_and_source_hash(self):
        a = self.emb
        good = {"tie_word_embeddings": True, "alias": q.embedding_alias_facts(a, a), "embedding_sha256": self.sha}
        self.assertEqual(q.check_reload_tie(good, self.sha, TV, TH), [])
        self.assertTrue(q.check_reload_tie({**good, "tie_word_embeddings": False}, self.sha, TV, TH))
        self.assertTrue(q.check_reload_tie({**good, "alias": q.embedding_alias_facts(a, a.clone())}, self.sha, TV, TH))     # two equal copies are NOT a tie
        self.assertTrue(q.check_reload_tie({**good, "embedding_sha256": "0" * 64}, self.sha, TV, TH))
        self.assertTrue(q.check_reload_tie(good, None, TV, TH))                                                              # accepted record without the source hash
        self.assertTrue(q.check_reload_tie(good, self.sha, TV + 1, TH))
        meta_t = _torch.empty(TV, TH, dtype=_torch.bfloat16, device="meta")
        self.assertTrue(q.check_reload_tie({**good, "alias": q.embedding_alias_facts(meta_t, meta_t)}, self.sha, TV, TH))

    def test_reload_tie_facts_on_a_real_tied_module(self):
        hf = _make_tiny_lm(device="cpu")
        hf.model.embed_tokens.weight.data.copy_(self.emb)
        hf.tie_weights()
        facts = q.reload_tie_facts(hf)
        self.assertEqual(q.check_reload_tie(facts, self.sha, TV, TH), [])
        hf.lm_head.weight = _torch.nn.Parameter(hf.model.embed_tokens.weight.detach().clone())      # untied copy with equal values
        self.assertTrue(q.check_reload_tie(q.reload_tie_facts(hf), self.sha, TV, TH))

    def test_wiring_in_the_commands(self):
        src = inspect.getsource(q.do_quantize)
        self.assertLess(src.index("establish_tied_embeddings("), src.index("model.quantize("))      # before the solve
        self.assertLess(src.index("establish_tied_embeddings("), src.index("sum(p.numel() for p in hf.parameters())"))
        self.assertIn("saved_embedding_matches_source", src)
        self.assertIn("check_reload_tie(", inspect.getsource(q.do_native))
        self.assertIn("source_embedding_sha256", inspect.getsource(q.do_validate_log))


if __name__ == "__main__":
    unittest.main()
