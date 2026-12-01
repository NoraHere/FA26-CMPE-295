"""Invented CPU tests for operating point 060; no model/CUDA/GPTQ load."""
import copy
import hashlib
import json
import math
import shutil
import struct
import types
import unittest
import uuid
from pathlib import Path

import batch_operator
import collector
import derived_bias
import runner

CONTRACT = derived_bias.CONTRACT_SHA256
TARGET = derived_bias.TARGET


def _sha_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _write(p, obj):
    Path(p).write_text(json.dumps(obj, sort_keys=True))


def expected_ids(n):
    return [f"fit-group-{g // 6}|v{g % 6 + 1}" for g in range(n)]


def items(n_groups=200):
    out = []
    for g in range(n_groups):
        for v in range(1, 7):
            iid = f"fit-group-{g}|v{v}"
            n = g * 6 + v
            text = f"INVENTED FIT PROMPT {n}"
            ids = [10, n]
            out.append({"item_id": iid, "problem_id": f"p{g:04d}",
                        "partition": "FIT", "variant_index": v,
                        "audit_correct": v <= 3, "input_ids": ids,
                        "text": text, "prompt_sha256": _sha_text(text),
                        "token_sha256": _sha_ids(ids),
                        "partition_question_index": g,
                        "capture_fit": {"invented": n},
                        "continuations": {"CORRECT": [52320],
                                          "INCORRECT": [38439]}})
    return out


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is False
        return f"INVENTED FIT PROMPT {ids[-1]}"

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(
            input_ids=[10, int(text.rsplit(" ", 1)[1])])


def fake_rows(its):
    rows = []
    for item in its:
        label = "CORRECT" if item["audit_correct"] else "INCORRECT"
        rows.append({"item_id": item["item_id"],
                     "token_ids": list(item["input_ids"]),
                     "decoder_text": label, "parsed_label": label,
                     "finish_reason": "eos", "stop_reason": "eos"})
    return rows


class FakeBackend:
    def __init__(self, packet, tokenizer, its, profile):
        self.packet = packet
        self.cache = {"fixture": True}
        self.gc_before = {"do_sample": False, "num_beams": 1,
                          "max_new_tokens": 16}
        self.observed_before = {"common": "fixture", "w4_package": "same"}
        self.tokenizer_files = {"tokenizer.json": _sha_file(
            Path(packet["bf16_source_dir"]) / "tokenizer.json")}

    def check_profile(self, profile):
        return []

    def generate(self, item, phase):
        label = "CORRECT" if item["audit_correct"] else "INCORRECT"
        return {"text": label, "token_ids": list(item["input_ids"]),
                "finish_reason": "eos", "stop_reason": "eos"}

    def finish(self):
        return {"generation_config": dict(self.gc_before),
                "observed_profile": dict(self.observed_before),
                "physical_forward_trace": {"phases": ["fixture"]},
                "tokenizer_files": self.tokenizer_files,
                "native": {"derived_bias": {"fixture": True}}}


def _runner_child(cmd, cwd):
    args = cmd[1:]
    packet = args[args.index("--packet") + 1]
    sha = args[args.index("--packet-sha") + 1]
    out = args[args.index("--out") + 1]
    runner.run(packet, sha, out,
               backend_factory=lambda p, t, i, pr: FakeBackend(p, t, i, pr),
               health=lambda: None,
               tokenizer_loader=lambda p: FakeTokenizer())
    return 0


def _synthetic_model(path, target_block, parent_block=None):
    names = derived_bias.bias_names()
    for layer in range(36):
        for kind in ("q", "k", "v"):
            name = f"model.layers.{layer}.self_attn.{kind}_proj.bias"
            if name not in names:
                names.append(name)
    names = list(dict.fromkeys(names))
    fillers = [f"filler.{i}" for i in range(1190 - len(names))]
    payloads = {}
    for name in names:
        size = 4096 if name.endswith("q_proj.bias") else 512
        payloads[name] = bytes(size)
    for name in fillers:
        payloads[name] = bytes(2)
    payloads[TARGET] = target_block
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name in sorted(payloads):
        data = payloads[name]
        header[name] = {"dtype": "BF16", "shape": [len(data) // 2],
                        "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw = struct.pack("<Q", len(raw_header)) + raw_header + b"".join(
        payloads[name] for name in sorted(payloads))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(raw)
    target_offset = 8 + len(raw_header) + header[TARGET]["data_offsets"][0]
    return raw, header, target_offset


def _configs(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in derived_bias.NON_MODEL_FILES:
        (directory / name).write_text(f"invented {name}")
        out[name] = _sha_file(directory / name)
    return out


class OperatingPointTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / ("op060-test-" + uuid.uuid4().hex)
        self.root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _packets(self, continuity=None):
        shared = self.root / "shared"
        for d in ("src", "bf16", "parent"):
            (shared / d).mkdir(parents=True, exist_ok=True)
        (shared / "src" / "s.txt").write_text("invented source")
        (shared / "bf16" / "tokenizer.json").write_text("{}")
        parent_dir = shared / "parent"
        parent_model = parent_dir / "model.safetensors"
        parent_model.write_bytes(b"parent-model")
        parent_config = _configs(parent_dir)
        parent_files = {"model.safetensors": {
            "sha256": _sha_file(parent_model), "bytes": parent_model.stat().st_size}}
        parent_files.update({k: {"sha256": v, "bytes": (parent_dir / k).stat().st_size}
                             for k, v in parent_config.items()})
        report = {"contract_sha256": CONTRACT, "target": TARGET,
                  "target_dtype": "BF16", "target_shape": [256],
                  "source_file_hashes": {"parent": parent_files["model.safetensors"]["sha256"]},
                  "r": 1.0, "arms": []}
        candidate_dirs = {}
        for label in ("alpha005", "alpha010", "alpha020"):
            d = shared / label
            d.mkdir(parents=True, exist_ok=True)
            m = d / "model.safetensors"
            m.write_bytes(("candidate-" + label).encode())
            cfg = _configs(d)
            files = {"model.safetensors": {"sha256": _sha_file(m),
                                           "bytes": m.stat().st_size}}
            files.update({k: {"sha256": v, "bytes": (d / k).stat().st_size}
                          for k, v in cfg.items()})
            candidate_dirs[label] = (d, files)
            report["arms"].append({"label": label,
                                   "model_sha256": files["model.safetensors"]["sha256"],
                                   "model_bytes": files["model.safetensors"]["bytes"],
                                   "patch_sha256": "0" * 64})
        report_path = shared / "report.json"
        _write(report_path, report)
        prov = shared / "prov.json"
        _write(prov, {"invented": "source manifest"})
        proof = shared / "proof.json"
        _write(proof, {"invented": "tensor proof"})
        native_packet = shared / "native-packet.json"
        _write(native_packet, {"arm": "JUDGE_MIX",
                               "model_dir": str(parent_dir.resolve()),
                               "tensor_proof": {"path": str(proof.resolve()),
                                                "sha256": _sha_file(proof)},
                               "source_manifest": {"path": str(prov.resolve()),
                                                   "sha256": _sha_file(prov)}})
        record = shared / "record.json"
        _write(record, {"calibration_arm": "JUDGE_MIX",
                        "model_dir": str(parent_dir.resolve())})
        its = items()
        req = shared / "requests.json"
        _write(req, its)
        if continuity is None:
            continuity = fake_rows(its)
        cont = shared / "continuity.json"
        _write(cont, continuity)
        profile = shared / "profile.json"
        _write(profile, {"expect": {"tokenizer_files_sha256": {
            "tokenizer.json": _sha_file(shared / "bf16" / "tokenizer.json")}},
            "w4_expect": {}})
        refs = {
            "requests": {"path": str(req.resolve()), "sha256": _sha_file(req)},
            "profile_spec": {"path": str(profile.resolve()), "sha256": _sha_file(profile)},
            "source_provenance": {"path": str(prov.resolve()), "sha256": _sha_file(prov)},
            "native_export_proof": {"path": str(proof.resolve()), "sha256": _sha_file(proof)},
            "native_accepted_record": {"path": str(record.resolve()), "sha256": _sha_file(record)},
            "native_packet": {"path": str(native_packet.resolve()), "sha256": _sha_file(native_packet)},
            "preparation_report": {"path": str(report_path.resolve()), "sha256": _sha_file(report_path)},
            "parent_continuity": {"path": str(cont.resolve()), "sha256": _sha_file(cont)},
        }
        packets = []
        for arm in batch_operator.ARMS:
            if arm == "JUDGE_MIX":
                model_dir, model_files = parent_dir, parent_files
            else:
                model_dir, model_files = candidate_dirs[arm]
            pkt = {
                "schema": "operating-point060-v1",
                "run_id": "operating-point060-001", "arm": arm,
                "requests": refs["requests"],
                "source_root": str((shared / "src").resolve()),
                "source_files_sha256": {"s.txt": _sha_file(shared / "src" / "s.txt")},
                "model_dir": str(model_dir.resolve()),
                "model_files": model_files,
                "bf16_source_dir": str((shared / "bf16").resolve()),
                "source_embedding_sha256": "a" * 64,
                "profile_spec": refs["profile_spec"],
                "source_provenance": refs["source_provenance"],
                "native_export_proof": refs["native_export_proof"],
                "native_accepted_record": refs["native_accepted_record"],
                "native_packet": refs["native_packet"],
                "seed": 295, "max_context": 2048,
                "primary_count": 1200, "repeat_count": 16,
                "parent_model_dir": str(parent_dir.resolve()),
                "parent_model_files": parent_files,
                "preparation_report": refs["preparation_report"],
                "parent_continuity": refs["parent_continuity"],
            }
            p = shared / f"packet-{arm}.json"
            _write(p, pkt)
            packets.append(p)
        return packets

    def test_whole_four_arm_flow_and_parent_continuity(self):
        packets = self._packets()
        final = batch_operator.run_batch(
            packets, Path(__file__).parent / "runner.py",
            self.root / "out", child=_runner_child)
        self.assertTrue(final["complete"])
        self.assertTrue(final["parent_continuity_verified"])
        self.assertNotIn("arm", final["common"])
        for arm in batch_operator.ARMS:
            arm_dir = self.root / "out" / f"run-{arm}"
            rows = [json.loads(x) for x in
                    (arm_dir / "native" / "primary.jsonl").read_text().splitlines()]
            reps = [json.loads(x) for x in
                    (arm_dir / "native" / "repeat.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 1200)
            self.assertEqual(len(reps), 16)
            self.assertEqual([r["item_id"] for r in rows[:16]], expected_ids(16))
            self.assertEqual([r["item_id"] for r in reps], expected_ids(16))
            self.assertEqual(rows[0]["partition"], "FIT")
            self.assertIn("capture_fit", rows[0])
            counts = json.loads((arm_dir / "process-counts.json").read_text())
            self.assertEqual((counts["primary"], counts["repeat"]), (1200, 16))
            self.assertEqual(counts["aux_cache_prefills"], 1)

    def test_parent_continuity_mismatch_blocks_candidates(self):
        its = items()
        bad = fake_rows(its)
        bad[7]["token_ids"] = [999]
        packets = self._packets(continuity=bad)
        with self.assertRaises(RuntimeError):
            batch_operator.run_batch(
                packets, Path(__file__).parent / "runner.py",
                self.root / "out", child=_runner_child)
        fail = json.loads((self.root / "out" / "continuity-failure.json").read_text())
        self.assertEqual(fail["mismatch"]["index"], 7)
        self.assertFalse(fail["candidates_started"])
        self.assertFalse((self.root / "out" / "run-alpha005").exists())
        err = json.loads((self.root / "out" / "operator-error.json").read_text())
        self.assertEqual(err["completed_arms"], ["JUDGE_MIX"])

    def test_derived_byte_verifier_and_tamper(self):
        parent_dir = self.root / "derived" / "parent"
        cand_dir = self.root / "derived" / "alpha005"
        parent_block = bytes(512)
        cand_block = bytearray(512)
        cand_block[0:2] = struct.pack("<H", 1)
        parent_raw, header, offset = _synthetic_model(
            parent_dir / "model.safetensors", parent_block)
        cand_raw, _, cand_offset = _synthetic_model(
            cand_dir / "model.safetensors", bytes(cand_block))
        self.assertEqual(offset, cand_offset)
        parent_cfg = _configs(parent_dir)
        cand_cfg = _configs(cand_dir)
        parent_sha, cand_sha = _sha_file(parent_dir / "model.safetensors"), \
            _sha_file(cand_dir / "model.safetensors")
        block = cand_raw[offset:offset + 512]
        parent_block = parent_raw[offset:offset + 512]
        pvals = [struct.unpack("<f", struct.pack("<I", u << 16))[0]
                 for u in struct.unpack("<256H", parent_block)]
        cvals = [struct.unpack("<f", struct.pack("<I", u << 16))[0]
                 for u in struct.unpack("<256H", block)]
        changed_entries = sum(a != b for a, b in zip(pvals, cvals))
        changed_bytes = sum(a != b for a, b in zip(parent_block, block))
        maximum = max(abs(a - b) for a, b in zip(pvals, cvals))
        ratio = math.sqrt(math.fsum((a - b) ** 2
                                    for a, b in zip(pvals, cvals)))
        complement = hashlib.sha256(
            parent_raw[:offset] + parent_raw[offset + 512:]).hexdigest()
        report = {"contract_sha256": CONTRACT, "target": TARGET,
                  "target_dtype": "BF16", "target_shape": [256],
                  "tensor_offset": offset, "parent_bias_sha256": _sha_bytes(parent_block),
                  "r": 1.0, "source_file_hashes": {"parent": parent_sha},
                  "arms": []}
        arm = {"label": "alpha005", "model_sha256": cand_sha,
               "model_bytes": len(cand_raw),
               "patch_sha256": _sha_bytes(block),
               "changed_entries": changed_entries,
               "changed_bytes": changed_bytes,
               "actual_delta_norm_ratio": ratio,
               "maximum_absolute_change": maximum,
               "complement_sha256": complement,
               "full_complement_equal": True,
               "configuration_hashes": cand_cfg}
        report["arms"] = [arm, dict(arm, label="alpha010"),
                          dict(arm, label="alpha020")]
        evidence = derived_bias.verify_candidate(
            parent_dir / "model.safetensors",
            cand_dir / "model.safetensors", report, "alpha005")
        self.assertEqual(evidence["changed_entries"], changed_entries)
        self.assertTrue(evidence["other1189_tensor_payloads_unchanged"])
        bad = bytearray((cand_dir / "model.safetensors").read_bytes())
        bad[offset + 512 + 10] ^= 1
        (cand_dir / "model.safetensors").write_bytes(bad)
        with self.assertRaises(ValueError):
            derived_bias.verify_candidate(
                parent_dir / "model.safetensors",
                cand_dir / "model.safetensors", report, "alpha005")
        wrong = dict(report)
        wrong["arms"] = [dict(report["arms"][0], patch_sha256="0" * 64),
                         report["arms"][1], report["arms"][2]]
        with self.assertRaises(ValueError):
            derived_bias.verify_candidate(
                parent_dir / "model.safetensors",
                cand_dir / "model.safetensors", wrong, "alpha005")

    def test_derive_expected_replacement_full_proof_schema(self):
        rows = []
        for i, name in enumerate(derived_bias.bias_names()):
            n = 2048 if name.endswith("q_proj.bias") else 256
            source = {"dtype": "torch.bfloat16", "shape": [n],
                      "raw_sha256": f"{i:064x}", "payload_bytes": n * 2}
            rows.append({
                "cast_back_changed_values": i,
                "cast_back_max_absolute": i / 1024.0,
                "derived": {"dtype": "torch.bfloat16", "shape": [n],
                            "raw_sha256": f"{i + 1:064x}",
                            "payload_bytes": n * 2},
                "name": name,
                "raw": {"dtype": "torch.float16", "shape": [n],
                        "raw_sha256": f"{i + 2:064x}",
                        "payload_bytes": n * 2},
                "raw_max": 1.0 + i, "raw_min": -1.0 - i,
                "source": source,
                "source_max": 2.0 + i, "source_min": -2.0 - i,
            })
        before = copy.deepcopy(rows)
        expected = derived_bias.derive_expected_replacements(rows, "b" * 64)
        self.assertEqual(rows, before)
        self.assertEqual(len(expected), 108)
        self.assertEqual({row["name"] for row in expected},
                         set(derived_bias.bias_names()))
        for row, original in zip(expected, rows):
            self.assertEqual(set(row), {"name", "source"})
            self.assertEqual(row["name"], original["name"])
            if row["name"] == TARGET:
                self.assertEqual(row["source"]["raw_sha256"], "b" * 64)
                self.assertEqual(row["source"]["dtype"], original["source"]["dtype"])
                self.assertEqual(row["source"]["shape"], original["source"]["shape"])
                self.assertEqual(row["source"]["payload_bytes"],
                                 original["source"]["payload_bytes"])
            else:
                self.assertEqual(row["source"], original["source"])

    def test_packet_binding_and_token_tamper(self):
        packets = self._packets()
        doc = json.loads(packets[1].read_text())
        doc["native_packet"] = doc["native_export_proof"]
        with self.assertRaises(ValueError):
            runner.validate_packet(doc)
        bad = json.loads(packets[1].read_text())
        req = json.loads(Path(bad["requests"]["path"]).read_text())
        req[0], req[1] = req[1], req[0]
        p = self.root / "shared" / "bad-requests.json"
        _write(p, req)
        bad["requests"] = {"path": str(p.resolve()), "sha256": _sha_file(p)}
        with self.assertRaises(ValueError):
            runner.validate_packet(bad)
        token_bad = json.loads(packets[1].read_text())
        req = json.loads(Path(token_bad["requests"]["path"]).read_text())
        req[0]["input_ids"] = [10, 999999]
        p = self.root / "shared" / "token-bad.json"
        _write(p, req)
        token_bad["requests"] = {"path": str(p.resolve()), "sha256": _sha_file(p)}
        with self.assertRaises(ValueError):
            runner.validate_packet(token_bad)

    def test_repeat_mismatch_retains_raw(self):
        its = items()
        out = self.root / "repeat"
        def gen(item, phase):
            ids = [7] if phase == "repeat" else [8]
            return {"text": "CORRECT", "token_ids": ids,
                    "finish_reason": "eos", "stop_reason": "eos"}
        with self.assertRaises(ValueError):
            collector.collect(its, gen, out, lambda t: "CORRECT", _sha_ids)
        err = json.loads((out / "collector-error.json").read_text())
        self.assertEqual(err["counts"]["primary"], 1200)
        self.assertEqual(err["counts"]["repeat"], 0)
        self.assertEqual(len((out / "primary.jsonl").read_text().splitlines()), 1200)
        self.assertTrue((out / "repeat.jsonl").exists())

    def test_missing_generation_config_and_bad_native_parent(self):
        packets = self._packets()
        p = packets[0]
        doc = json.loads(p.read_text())
        native = json.loads(Path(doc["native_packet"]["path"]).read_text())
        native["model_dir"] = str(self.root / "other")
        np = self.root / "shared" / "bad-native.json"
        _write(np, native)
        doc["native_packet"] = {"path": str(np.resolve()), "sha256": _sha_file(np)}
        with self.assertRaises(ValueError):
            runner.validate_packet(doc)
        receipt = {"generation_config": {}, "observed_profile": {"x": 1},
                   "tokenizer_files": {"a": "b"}}
        with self.assertRaises(ValueError):
            batch_operator._common(doc, receipt)


if __name__ == "__main__":
    unittest.main()
