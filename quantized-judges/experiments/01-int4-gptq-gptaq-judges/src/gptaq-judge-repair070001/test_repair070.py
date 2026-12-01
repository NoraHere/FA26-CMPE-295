"""Invented CPU fixtures for repair070 processor/allocation/runner glue."""
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

import allocation
import binding
import processor
import runner


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha_text(t):
    return hashlib.sha256(t.encode()).hexdigest()


def _sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _write(p, obj):
    Path(p).write_text(json.dumps(obj, sort_keys=True))


def _items(n_groups, partition):
    out = []
    for g in range(n_groups):
        for v in range(1, 7):
            iid = f"{partition}-group-{g}|v{v}"
            n = g * 6 + v
            text = f"INVENTED {partition} PROMPT {n}"
            ids = [10, n]
            out.append({"item_id": iid, "problem_id": f"p{g:04d}",
                        "partition": partition, "variant_index": v,
                        "audit_correct": v <= 3, "input_ids": ids,
                        "text": text, "prompt_sha256": _sha_text(text),
                        "token_sha256": _sha_ids(ids)})
    return out


def _configs(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in binding.db.NON_MODEL_FILES:
        (directory / name).write_text(f"invented {name}")
        out[name] = _sha_file(directory / name)
    return out


def _synthetic_model(path, target_block):
    names = binding.db.bias_names()
    fillers = [f"filler.{i}" for i in range(1190 - len(names))]
    payloads = {}
    for name in names:
        payloads[name] = bytes(4096 if name.endswith("q_proj.bias") else 512)
    for name in fillers:
        payloads[name] = bytes(2)
    payloads[binding.TARGET] = target_block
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
    target_offset = 8 + len(raw_header) + header[binding.TARGET]["data_offsets"][0]
    return raw, target_offset


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is False
        return f"INVENTED {self.partition} PROMPT {ids[-1]}"

    def __init__(self, partition="FIT"):
        self.partition = partition

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=[10, int(text.rsplit(" ", 1)[1])])


class FakeBackend:
    def __init__(self, packet, tokenizer, items, profile):
        self.packet = packet
        self.cache = {"fixture": True}
        self.gc_before = {"do_sample": False, "num_beams": 1,
                          "max_new_tokens": 16}
        self.observed_before = {"common": "fixture", "w4": "same"}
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
                "external_logits_processor": None,
                "native": {"fixture": True}}


def _parent_packet(root):
    root = Path(root)
    src = root / "src"
    model = root / "parent"
    bf = root / "bf16"
    for d in (src, model, bf):
        d.mkdir(parents=True, exist_ok=True)
    (src / "s.txt").write_text("invented source")
    (model / "config.json").write_text('{"invented": true}')
    (model / "model.safetensors").write_text("invented model bytes")
    (bf / "tokenizer.json").write_text("{}")
    req = root / "parent-requests.json"
    _write(req, _items(300, "CHECK055"))
    prof = root / "profile.json"
    _write(prof, {"expect": {"tokenizer_files_sha256": {
        "tokenizer.json": _sha_file(bf / "tokenizer.json")}}, "w4_expect": {}})
    proof = root / "parent-proof.json"
    _write(proof, {"replacements": [{"name": "fixture", "source": {}}]})
    model_files = {"config.json": {
        "sha256": _sha_file(model / "config.json"),
        "bytes": (model / "config.json").stat().st_size},
        "model.safetensors": {
            "sha256": _sha_file(model / "model.safetensors"),
            "bytes": (model / "model.safetensors").stat().st_size}}
    record = root / "parent-artifact.json"
    _write(record, {"run_id": "gptaq-comparison068-001",
                    "kind": "gptaq_artifact", "arm": "JUDGE_MIX",
                    "completed": True, "accepted_for_native": False,
                    "canonical_model_dir": str(model.resolve()),
                    "canonical_files": model_files,
                    "bias_proof": {"path": str(proof.resolve()),
                                   "sha256": _sha_file(proof)}})
    pkt = {
        "schema": "gptaq-arm-packet-v1",
        "run_id": "gptaq-comparison068-001", "arm": "GPTAQ_JUDGE_MIX",
        "requests": {"path": str(req.resolve()), "sha256": _sha_file(req)},
        "source_root": str(src.resolve()),
        "source_files_sha256": {"s.txt": _sha_file(src / "s.txt")},
        "model_dir": str(model.resolve()), "model_files": model_files,
        "bf16_source_dir": str(bf.resolve()),
        "source_embedding_sha256": "a" * 64,
        "profile_spec": {"path": str(prof.resolve()), "sha256": _sha_file(prof)},
        "artifact_proof": {"path": str(proof.resolve()), "sha256": _sha_file(proof)},
        "artifact_record": {"path": str(record.resolve()), "sha256": _sha_file(record)},
        "seed": 295, "max_context": 2048,
        "primary_count": 1800, "repeat_count": 16,
    }
    p = root / "parent-packet.json"
    _write(p, pkt)
    return p, model_files


def _arm_packet(root, parent_path, arm="P"):
    root = Path(root)
    src = root / "src"
    model = root / "parent"
    bf = root / "bf16"
    req = root / "requests-1200.json"
    _write(req, _items(200, "FIT"))
    prof = root / "profile.json"
    parent_doc = json.loads(Path(parent_path).read_text())
    parent_model_files = parent_doc["model_files"]
    pkt = {
        "schema": "gptaq-judge-repair070-arm-packet-v1",
        "run_id": "gptaq-judge-repair070-001", "arm": arm,
        "requests": {"path": str(req.resolve()), "sha256": _sha_file(req)},
        "source_root": str(src.resolve()),
        "source_files_sha256": {"s.txt": _sha_file(src / "s.txt")},
        "parent_packet": {"path": str(Path(parent_path).resolve()),
                          "sha256": _sha_file(parent_path)},
        "model_dir": str(model.resolve()), "model_files": parent_model_files,
        "bf16_source_dir": str(bf.resolve()),
        "source_embedding_sha256": "a" * 64,
        "profile_spec": {"path": str(prof.resolve()), "sha256": _sha_file(prof)},
        "preparation_report": None, "child": None,
        "control": ({"alpha": 0.05, "beta": 2.06971541124029}
                    if arm == "C05" else None),
        "seed": 295, "max_context": 2048,
        "primary_count": 1200, "repeat_count": 16,
    }
    p = root / f"arm-{arm}.json"
    _write(p, pkt)
    return p


def _f32(v):
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _bf16(v):
    bits = struct.unpack("<I", struct.pack("<f", _f32(v)))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return struct.unpack("<f", struct.pack("<I", rounded << 16))[0]


class _DType:
    def __init__(self, name, cast):
        self.name, self.cast = name, cast


class _FTensor:
    def __init__(self, value, dtype, device=None):
        self.value, self.dtype = dtype.cast(value), dtype
        self.device = device

    def _binary(self, other, sign):
        other = other.value if isinstance(other, _FTensor) else other
        return _FTensor(self.value + sign * float(other), self.dtype, self.device)

    def __add__(self, other):
        return self._binary(other, 1)

    def __sub__(self, other):
        return self._binary(other, -1)

    def to(self, dtype):
        return _FTensor(self.value, dtype, self.device)


class _FakeTorch(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.float32 = _DType("float32", _f32)
        self.bfloat16 = _DType("bfloat16", _bf16)

    def as_tensor(self, value, dtype=None, device=None):
        return _FTensor(value, dtype or self.float32, device)


class Scores:
    dtype = "float32"
    shape = (1, 60000)

    def __init__(self, vals):
        self.vals = list(vals)

    def clone(self):
        return Scores(self.vals)

    def __getitem__(self, key):
        r, c = key
        return self.vals[c]

    def __setitem__(self, key, value):
        r, c = key
        self.vals[c] = value


class FloatScores(Scores):
    def __init__(self, vals, dtype):
        super().__init__(vals)
        self.dtype = dtype
        self.device = None

    def clone(self):
        return FloatScores(self.vals, self.dtype)

    def to(self, dtype):
        return FloatScores([dtype.cast(v) for v in self.vals], dtype)

    def __getitem__(self, key):
        r, c = key
        return _FTensor(self.vals[c], self.dtype)

    def __setitem__(self, key, value):
        r, c = key
        self.vals[c] = self.dtype.cast(
            value.value if isinstance(value, _FTensor) else value)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / ("repair070-test-" + uuid.uuid4().hex)
        self.root.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _score_torch(self):
        try:
            import torch
            return torch, None
        except ImportError:
            fake = _FakeTorch()
            return fake, fake

    def test_first_token_processor_exact_two_scores_and_reset(self):
        torch, fake = self._score_torch()
        beta = 2.06971541124029
        edge = 0.000597200938500464
        ids = types.SimpleNamespace(shape=(1, 7))
        vals = [1.0] * 60000
        vals[processor.POS] = edge
        vals[processor.NEG] = edge
        if fake is None:
            scores = torch.tensor([vals], dtype=torch.bfloat16)
            original = scores.clone()
            mask = torch.ones(60000, dtype=torch.bool)
            mask[[processor.POS, processor.NEG]] = False
        else:
            scores = FloatScores(vals, torch.bfloat16)
            original = scores.clone()
            mask = None
        old = sys.modules.get("torch")
        if fake is not None:
            sys.modules["torch"] = fake
        try:
            p = processor.FirstTokenLogitBias(7, beta)
            out = p(ids, scores)
            delta = torch.as_tensor(beta / 2.0, dtype=torch.float32)
            want_pos = (scores[0, processor.POS].to(torch.float32)
                        + delta).to(torch.bfloat16)
            want_neg = (scores[0, processor.NEG].to(torch.float32)
                        - delta).to(torch.bfloat16)
            got_pos = out[0, processor.POS]
            got_neg = out[0, processor.NEG]
            if fake is not None:
                got_pos, got_neg = got_pos.value, got_neg.value
                want_pos, want_neg = want_pos.value, want_neg.value
                for i, (a, b) in enumerate(zip(out.vals, original.vals)):
                    if i not in (processor.POS, processor.NEG):
                        self.assertEqual(a, b)
            else:
                got_pos, got_neg = float(got_pos), float(got_neg)
                want_pos, want_neg = float(want_pos), float(want_neg)
                self.assertTrue(torch.equal(out[0, mask], original[0, mask]))
            self.assertEqual(got_pos, want_pos)
            self.assertEqual(got_neg, want_neg)
            self.assertTrue(p.done)
            later = p(types.SimpleNamespace(shape=(1, 8)), scores.clone())
            if fake is not None:
                self.assertEqual(later.vals, scores.vals)
            else:
                self.assertTrue(torch.equal(later, scores))
            q = processor.FirstTokenLogitBias(7, beta)
            again = q(ids, scores.clone())
            self.assertEqual(float(again[0, processor.POS].value
                                   if fake else again[0, processor.POS]), want_pos)
        finally:
            if fake is not None:
                if old is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = old

    def test_allocation_nonzero_physical_and_mismatch(self):
        inv = [{"index": "0", "uuid": "GPU-a", "name": "A100"},
               {"index": "1", "uuid": "GPU-b", "name": "A100"}]
        facts = allocation.resolve_allocation(
            "1", "0", inv, ["GPU-b"], 1,
            allocation.A100_NAME, [8, 0], allocation.A100_MEMORY_BYTES,
            "job", "cs001")
        self.assertEqual(facts["allocated_uuid"], "GPU-b")
        self.assertEqual(facts["visible_representation"], "logical_renumbered_cuda0")
        direct = allocation.resolve_allocation(
            "1", "1", inv, ["GPU-b"], 1,
            allocation.A100_NAME, [8, 0], allocation.A100_MEMORY_BYTES,
            "job", "cs001.hpc.coe")
        self.assertEqual(direct["visible_representation"], "host_index_or_uuid")
        with self.assertRaises(RuntimeError):
            allocation.resolve_allocation(
                "1", "0", inv, ["GPU-a"], 1,
                allocation.A100_NAME, [8, 0], allocation.A100_MEMORY_BYTES,
                "job", "cs001")
        with self.assertRaises(RuntimeError):
            allocation.resolve_allocation(
                "1", "2", inv, ["GPU-b"], 1,
                allocation.A100_NAME, [8, 0], allocation.A100_MEMORY_BYTES,
                "job", "cs001")
        canonical = "fa125ab5-fc9d-33f8-fafc-e2598693a52d"
        prefixed = [{"index": "1", "uuid": "GPU-" + canonical,
                     "name": allocation.A100_NAME}]
        joined = allocation.resolve_allocation(
            "1", "GPU-" + canonical, prefixed, [canonical], 1,
            allocation.A100_NAME, [8, 0], allocation.A100_MEMORY_BYTES,
            "job", "cs001")
        self.assertEqual(joined["allocated_uuid"], "GPU-" + canonical)
        self.assertEqual(joined["torch_uuid"], canonical)
        self.assertEqual(joined["allocated_uuid_canonical"], canonical)
        self.assertEqual(joined["visible_uuid_canonical"], canonical)
        with self.assertRaises(RuntimeError):
            allocation.resolve_allocation(
                "1", "GPU-" + canonical, prefixed,
                ["deadbeef-fc9d-33f8-fafc-e2598693a52d"], 1,
                allocation.A100_NAME, [8, 0], allocation.A100_MEMORY_BYTES,
                "job", "cs001")

    def test_allocation_guard_rejects_mismatch_before_health(self):
        class Cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def device_count():
                return 1

            @staticmethod
            def get_device_properties(i):
                return types.SimpleNamespace(
                    uuid="GPU-a", total_memory=allocation.A100_MEMORY_BYTES)

            @staticmethod
            def get_device_name(i):
                return allocation.A100_NAME

            @staticmethod
            def get_device_capability(i):
                return (8, 0)

        fake = types.SimpleNamespace(cuda=Cuda)
        inv = [{"index": "1", "uuid": "GPU-b", "name": "A100"}]
        env = {"SLURM_JOB_ID": "job", "SLURM_JOB_GPUS": "1",
               "CUDA_VISIBLE_DEVICES": "0"}
        before = {k: os.environ.get(k) for k in env}
        try:
            os.environ.update(env)
            with mock.patch.object(allocation.socket, "gethostname",
                                   return_value="cs001"):
                with self.assertRaises(RuntimeError):
                    allocation.guard(fake, inventory=inv, health=True)
        finally:
            for k, v in before.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual({k: os.environ.get(k) for k in env}, before)

    def test_child_byte_binding_and_outside_tamper(self):
        parent_dir = self.root / "bytes" / "parent"
        child_dir = self.root / "bytes" / "W05"
        parent_block = bytes(512)
        child_block = bytearray(512)
        child_block[0:2] = struct.pack("<H", 1)
        parent_raw, offset = _synthetic_model(
            parent_dir / "model.safetensors", parent_block)
        child_raw, child_offset = _synthetic_model(
            child_dir / "model.safetensors", bytes(child_block))
        self.assertEqual(offset, child_offset)
        _configs(parent_dir)
        cfg = _configs(child_dir)
        parent_sha = _sha_file(parent_dir / "model.safetensors")
        child_sha = _sha_file(child_dir / "model.safetensors")
        block = child_raw[offset:offset + 512]
        pblock = parent_raw[offset:offset + 512]
        pvals = [struct.unpack("<f", struct.pack("<I", u << 16))[0]
                 for u in struct.unpack("<256H", pblock)]
        cvals = [struct.unpack("<f", struct.pack("<I", u << 16))[0]
                 for u in struct.unpack("<256H", block)]
        changed_entries = sum(a != b for a, b in zip(pvals, cvals))
        changed_bytes = sum(a != b for a, b in zip(pblock, block))
        maximum = max(abs(a - b) for a, b in zip(pvals, cvals))
        ratio = math.sqrt(math.fsum((a - b) ** 2
                                    for a, b in zip(pvals, cvals)))
        complement = hashlib.sha256(
            parent_raw[:offset] + parent_raw[offset + 512:]).hexdigest()
        arm = {"label": "W05", "model_sha256": child_sha,
               "model_bytes": len(child_raw),
               "patch_sha256": _sha_bytes(block),
               "changed_entries": changed_entries,
               "changed_bytes": changed_bytes,
               "actual_delta_norm_ratio": ratio,
               "maximum_absolute_change": maximum,
               "complement_sha256": complement,
               "full_complement_equal": True,
               "configuration_hashes": cfg}
        report = {"contract_sha256": binding.CONTRACT_SHA256,
                  "target": binding.TARGET, "target_dtype": "BF16",
                  "target_shape": [256], "tensor_offset": offset,
                  "parent_bias_sha256": _sha_bytes(pblock), "r": 1.0,
                  "source_file_hashes": {"parent": parent_sha},
                  "arms": [arm, dict(arm, label="W10"),
                           dict(arm, label="W20")]}
        evidence = binding.verify_child(
            parent_dir / "model.safetensors",
            child_dir / "model.safetensors", report, "W05")
        self.assertEqual(evidence["changed_entries"], changed_entries)
        self.assertTrue(evidence["other1189_tensor_payloads_unchanged"])
        bad = bytearray((child_dir / "model.safetensors").read_bytes())
        bad[offset + 512 + 10] ^= 1
        (child_dir / "model.safetensors").write_bytes(bad)
        with self.assertRaises(ValueError):
            binding.verify_child(
                parent_dir / "model.safetensors",
                child_dir / "model.safetensors", report, "W05")

    def test_guard_valid_physical1_cvd0_preserves_raw_inventory(self):
        class Cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def device_count():
                return 1

            @staticmethod
            def get_device_properties(i):
                return types.SimpleNamespace(
                    uuid="GPU-b", total_memory=allocation.A100_MEMORY_BYTES)

            @staticmethod
            def get_device_name(i):
                return allocation.A100_NAME

            @staticmethod
            def get_device_capability(i):
                return (8, 0)

        fake = types.SimpleNamespace(cuda=Cuda)
        raw = "1, GPU-b, NVIDIA A100-PCIE-40GB\n"
        inv = {"raw": raw, "rows": [{"index": "1", "uuid": "GPU-b",
                                     "name": allocation.A100_NAME}]}
        env = {"SLURM_JOB_ID": "job", "SLURM_JOB_GPUS": "1",
               "CUDA_VISIBLE_DEVICES": "0"}
        before = {k: os.environ.get(k) for k in env}
        evidence = {}
        try:
            os.environ.update(env)
            with mock.patch.object(allocation.socket, "gethostname",
                                   return_value="cs001"):
                facts = allocation.guard(
                    fake, inventory=inv, health=False, evidence=evidence)
        finally:
            for k, v in before.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(facts["allocated_uuid"], "GPU-b")
        self.assertEqual(facts["visible_representation"],
                         "logical_renumbered_cuda0")
        self.assertEqual(facts["inventory_raw"], raw)
        self.assertEqual(evidence["status"], "passed")
        self.assertEqual({k: os.environ.get(k) for k in env}, before)

    def test_guard_canonical_uuid_mismatch_before_health(self):
        class Cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def device_count():
                return 1

            @staticmethod
            def get_device_properties(i):
                return types.SimpleNamespace(
                    uuid="deadbeef-fc9d-33f8-fafc-e2598693a52d",
                    total_memory=allocation.A100_MEMORY_BYTES)

            @staticmethod
            def get_device_name(i):
                return allocation.A100_NAME

            @staticmethod
            def get_device_capability(i):
                return (8, 0)

        fake = types.SimpleNamespace(cuda=Cuda)
        inv = [{"index": "1",
                "uuid": "GPU-fa125ab5-fc9d-33f8-fafc-e2598693a52d",
                "name": allocation.A100_NAME}]
        env = {"SLURM_JOB_ID": "job", "SLURM_JOB_GPUS": "1",
               "CUDA_VISIBLE_DEVICES": "0"}
        before = {k: os.environ.get(k) for k in env}
        try:
            os.environ.update(env)
            with mock.patch.object(allocation.socket, "gethostname",
                                   return_value="cs001"):
                with self.assertRaises(RuntimeError):
                    allocation.guard(fake, inventory=inv, health=True)
        finally:
            for k, v in before.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual({k: os.environ.get(k) for k in env}, before)

    def test_actual_runner_collector_1200_and_control_binding(self):
        parent, parent_files = _parent_packet(self.root)
        original_sha, original_bytes = runner.PARENT_SHA, runner.PARENT_BYTES
        runner.PARENT_SHA = parent_files["model.safetensors"]["sha256"]
        runner.PARENT_BYTES = parent_files["model.safetensors"]["bytes"]
        try:
            with mock.patch.object(runner.parent068, "validate_packet", lambda doc: doc):
                for arm in ("P", "C05"):
                    p = _arm_packet(self.root, parent, arm)
                    out = self.root / f"out-{arm}"
                    receipt = runner.run(
                        p, _sha_file(p), out,
                        backend_factory=lambda p, t, i, pr: FakeBackend(p, t, i, pr),
                        health=lambda: {"fixture": True},
                        tokenizer_loader=lambda p: FakeTokenizer())
                    self.assertEqual(receipt["counts"]["primary"], 1200)
                    self.assertEqual(receipt["counts"]["repeat"], 16)
                    self.assertFalse((out / "native" / "collector-error.json").exists())
        finally:
            runner.PARENT_SHA, runner.PARENT_BYTES = original_sha, original_bytes


if __name__ == "__main__":
    unittest.main()
