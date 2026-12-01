"""Seven-arm native runner for GPTAQ judge repair 070."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for sub in ("", "gptaq-judge-repair070001", "gptaq-comparison068001",
            "operating-point060001", "refs", "j3-m3-qualification004",
            "scale-binding001"):
    p = str(CODE / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import gptaq_runner as parent068
import binding
import processor

PACKET_KEYS = {
    "schema", "run_id", "arm", "requests", "source_root",
    "source_files_sha256", "parent_packet", "model_dir", "model_files",
    "bf16_source_dir", "source_embedding_sha256", "profile_spec",
    "preparation_report", "child", "control", "seed", "max_context",
    "primary_count", "repeat_count",
}
ARMS = ("P", "W05", "W10", "W20", "C05", "C10", "C20")
CHILD_ARMS = ("W05", "W10", "W20")
CONTROL_ARMS = ("C05", "C10", "C20")
BETAS = {"C05": 2.06971541124029, "C10": 4.13943082248058,
         "C20": 8.27886164496116}
ALPHAS = {"W05": 0.05, "W10": 0.10, "W20": 0.20,
          "C05": 0.05, "C10": 0.10, "C20": 0.20}
PARENT_SHA = "d6745456fa16dabd03b25c23622ca1530dfbd19ac5a45b22e6f22f3bd9373d16"
PARENT_BYTES = 2067756632
RUN_ID = "gptaq-judge-repair070-001"


def _load_060_collector():
    path = CODE / "operating-point060001" / "collector.py"
    spec = importlib.util.spec_from_file_location("repair070_060_collector", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


collector = _load_060_collector()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hex(v):
    return isinstance(v, str) and len(v) == 64 and all(
        c in "0123456789abcdef" for c in v)


def _ref(v):
    if not isinstance(v, dict) or set(v) != {"path", "sha256"}:
        raise ValueError("packet ref fields differ")
    p = Path(v["path"])
    if not p.is_absolute() or not p.is_file() or not _hex(v["sha256"]) or \
            _sha(p) != v["sha256"]:
        raise ValueError("packet ref file/hash differs")


def _ordinary(path, kind):
    from bias_export_001 import validated_path
    try:
        lexical, resolved = validated_path(path)
    except Exception as exc:
        raise ValueError(f"{kind} path rejected: {exc}") from exc
    if not resolved.is_dir():
        raise ValueError(f"{kind} is not a directory")
    return lexical


def _file_map(directory, mapping, label):
    lex = _ordinary(directory, label)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{label} file map is empty")
    for name, entry in mapping.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"{label} map traversal")
        p = lex / name
        if not p.is_file() or p.is_symlink() or not isinstance(entry, dict) or \
                set(entry) != {"sha256", "bytes"} or \
                p.stat().st_size != entry["bytes"] or _sha(p) != entry["sha256"]:
            raise ValueError(f"{label} file differs: {name}")


def _source_map(directory, mapping):
    lex = _ordinary(directory, "source")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("source file map is empty")
    for name, want in mapping.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("source map traversal")
        p = lex / name
        if not p.is_file() or p.is_symlink() or not _hex(want) or _sha(p) != want:
            raise ValueError(f"source file differs: {name}")


def validate_packet(packet):
    if not isinstance(packet, dict) or set(packet) != PACKET_KEYS:
        raise ValueError("repair070 packet fields differ")
    if packet["schema"] != "gptaq-judge-repair070-arm-packet-v1" or \
            packet["run_id"] != RUN_ID or packet["arm"] not in ARMS:
        raise ValueError("repair070 identity/arm differs")
    if packet["primary_count"] != 1200 or packet["repeat_count"] != 16 or \
            packet["seed"] != 295 or packet["max_context"] != 2048:
        raise ValueError("repair070 counts/seed/context differ")
    for key in ("requests", "parent_packet", "profile_spec"):
        _ref(packet[key])
    if packet["preparation_report"] is not None:
        _ref(packet["preparation_report"])
    _source_map(packet["source_root"], packet["source_files_sha256"])
    _file_map(packet["model_dir"], packet["model_files"], "selected model")
    _ordinary(packet["bf16_source_dir"], "bf16 source dir")
    if not _hex(packet["source_embedding_sha256"]):
        raise ValueError("source embedding hash invalid")
    parent_doc = _load(packet["parent_packet"]["path"])
    parent068.validate_packet(parent_doc)
    if parent_doc.get("arm") != "GPTAQ_JUDGE_MIX":
        raise ValueError("parent packet arm is not GPTAQ_JUDGE_MIX")
    parent_entry = parent_doc["model_files"].get("model.safetensors", {})
    if parent_entry.get("sha256") != PARENT_SHA or \
            parent_entry.get("bytes") != PARENT_BYTES:
        raise ValueError("parent model SHA/size differs from 070 contract")
    parent_dir = Path(parent_doc["model_dir"]).resolve()
    if packet["arm"] in ("P",) + CONTROL_ARMS:
        if packet["child"] is not None or packet["control"] is not None and \
                packet["arm"] == "P":
            raise ValueError("P must not carry child/control")
        if Path(packet["model_dir"]).resolve() != parent_dir or \
                packet["model_files"] != parent_doc["model_files"]:
            raise ValueError("P/C model is not the unchanged parent")
    if packet["arm"] in CONTROL_ARMS:
        control = packet["control"]
        if not isinstance(control, dict) or set(control) != {"alpha", "beta"} or \
                control["alpha"] != ALPHAS[packet["arm"]] or \
                control["beta"] != BETAS[packet["arm"]] or \
                packet["child"] is not None or packet["preparation_report"] is not None:
            raise ValueError("control arm processor identity differs")
    if packet["arm"] in CHILD_ARMS:
        if packet["control"] is not None or packet["preparation_report"] is None or \
                not isinstance(packet["child"], dict) or \
                set(packet["child"]) != {"label"} or \
                packet["child"]["label"] != packet["arm"]:
            raise ValueError("child arm binding differs")
        report = _load(packet["preparation_report"]["path"])
        arm = {a.get("label"): a for a in report.get("arms", [])}.get(packet["arm"])
        if arm is None:
            raise ValueError("child report arm missing")
        entry = packet["model_files"].get("model.safetensors", {})
        if entry.get("sha256") != arm.get("model_sha256") or \
                entry.get("bytes") != arm.get("model_bytes"):
            raise ValueError("child model SHA/size differs from report")
        binding.verify_child(parent_dir / "model.safetensors",
                             Path(packet["model_dir"]) / "model.safetensors",
                             report, packet["arm"])
    requests = _load(packet["requests"]["path"])
    collector.validate_items(requests)
    return packet


def _parse_label(text):
    if not isinstance(text, str):
        return "INVALID"
    value = text.strip()
    return value if value in ("CORRECT", "INCORRECT") else "INVALID"


def _token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _load_tokenizer(packet):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        str(packet["bf16_source_dir"]), local_files_only=True)


def _token_join(items, tokenizer):
    for item in items:
        if tokenizer.decode(item["input_ids"], skip_special_tokens=False) != item["text"]:
            raise ValueError(f"tokenizer decoded text differs: {item['item_id']}")
        if tokenizer(item["text"], add_special_tokens=False).input_ids != item["input_ids"]:
            raise ValueError(f"tokenizer encode differs: {item['item_id']}")
    return True


def generate_one(hf, ids, logits_processor=None):
    """judge_baseline.hf_generate_one plus optional external logits_processor."""
    torch, model = hf["torch"], hf["model"]
    n = len(ids)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    kwargs = {}
    if logits_processor is not None:
        kwargs["logits_processor"] = [logits_processor]
    with torch.inference_mode():
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                             generation_config=hf["gc"], **kwargs)
    seq = out[0].tolist()
    if seq[:n] != ids:
        raise RuntimeError("generate() sequence does not start with prompt ids")
    new = seq[n:]
    finish, stop = hf["jb"].finish_reason_for(new, hf["eos_ids"])
    return {"text": hf["tokenizer"].decode(new, skip_special_tokens=True),
            "token_ids": new, "finish_reason": finish, "stop_reason": stop,
            "prompt_token_ids": list(ids)}


class Backend:
    def __init__(self, packet, tokenizer, items, profile):
        self.packet, self.items, self.profile = packet, items, profile
        self.tokenizer = tokenizer
        self.gc_before = self.gc_after = None
        self.observed_before = self.observed_after = None
        self.cache = None
        self.counter = None
        self._first_scale = False
        self._prepared = False
        self.control_config = None
        self.parent_proof = None

    def prepare(self):
        import torch
        import judge_baseline_001 as jb
        import judge_compression_eval_001 as ce
        import m3_native as mn
        import scale_binding as sb
        import bias_export_001 as be
        import forward_counter
        self.torch, self.jb, self.ce = torch, jb, ce
        self.mn, self.sb, self.be = mn, sb, be
        pins = {
            "judge_baseline_001.py":
                ("0a825b863dcbd426f9ed7e2227ba2af7c1083a34fe96821a3f5682b52ecbf814", jb.__file__),
            "judge_compression_eval_001.py":
                ("e0481bd0578860b260564330b120a2f2269ac5f822a760190dcba6141988dc9f", ce.__file__),
            "m3_native.py":
                ("fd1af79acb5691db76d2ef1df862d856a316c4acd7fc9582413b222e3069d118", mn.__file__),
            "bias_export_001.py":
                ("6f4aa673372b3b4ecda8611f805a4c54d49f489a69c4ca4f5af6a71c5c63de39", be.__file__),
            "forward_counter.py":
                ("dba1290aee1d99718e03a6bdbe9de0ec5da6b7dbfbe1e39337ef4f5c9611d76b", forward_counter.__file__),
        }
        for name, (want, path) in pins.items():
            if _sha(path) != want:
                raise ValueError(f"loaded helper differs from pinned closure: {name}")
        want_tok = (self.profile.get("expect") or {}).get(
            "tokenizer_files_sha256") or {}
        try:
            self.tokenizer_files = {
                name: _sha(Path(self.packet["bf16_source_dir"]) / name)
                for name in want_tok}
        except FileNotFoundError as exc:
            raise ValueError(f"actual tokenizer file missing: {exc.filename}") from exc
        if self.tokenizer_files != want_tok:
            raise ValueError("actual tokenizer files differ from profile")
        parent_doc = _load(self.packet["parent_packet"]["path"])
        self.parent_proof = _load(parent_doc["artifact_proof"]["path"])
        replacements = self.parent_proof.get("replacements")
        if not isinstance(replacements, list) or len(replacements) != 108:
            raise ValueError("parent artifact proof does not expose exactly108 rows")
        if self.packet["arm"] in CHILD_ARMS:
            report = _load(self.packet["preparation_report"]["path"])
            child = binding.verify_child(
                Path(parent_doc["model_dir"]) / "model.safetensors",
                Path(self.packet["model_dir"]) / "model.safetensors",
                report, self.packet["arm"])
            self.expected = binding.db.derive_expected_replacements(
                replacements, child["candidate_target_sha256"])
            self.child_evidence = child
        else:
            self.expected = replacements
            self.child_evidence = None
        self.hf, self.native = self.ce.load_w4(
            self.packet["model_dir"], self.tokenizer,
            {"source_embedding_sha256": self.packet["source_embedding_sha256"]},
            torch)
        self.bias_before = self.be.observe_biases(
            self.hf["model"], self.expected, require_cuda=True)
        self.native["expected_replacements"] = self.expected
        self.native["child_expectation"] = {
            "status": ("derived_from_parent_artifact_proof"
                       if self.packet["arm"] in CHILD_ARMS
                       else "parent_artifact_proof"),
            "label": self.packet["arm"],
            "derived": self.packet["arm"] in CHILD_ARMS,
            "parent_replacement_rows": len(replacements),
            "expected_rows": len(self.expected),
        }
        self.native["bias_observations_before"] = self.bias_before
        api = self.ce.q.import_gptq_api()
        self.modules = self.mn._quant_modules(self.hf["model"], api)
        self.pins = self.mn._verify_marlin_source(self.sb)
        self.saved = self.mn._load_saved_scales(
            self.modules, self.packet["model_dir"])
        self.native["scale_pins"] = self.pins
        self.native["scales_pre"] = self.mn._observe_runtime_scales(
            self.modules, self.saved, self.sb, "pre_first", "pre")
        self.native["package_fingerprint"] = dict(self.ce.w4_package_fingerprint())
        self.native["child_binding"] = self.child_evidence
        wrapped = self.ce.native_wrap(
            lambda item, phase: self._raw(item, phase), torch, self.native)
        self._wrapped = wrapped
        self.gc_before = dict(self.hf["gc"].to_dict())
        self.counter = forward_counter.ForwardCounter(self.hf["model"])
        self.runtime_before = self.jb.runtime_metadata()
        with self.counter.phase("cache_prefill"):
            self.cache = self.ce.observe_cache(
                self.hf, self.items[0]["input_ids"], torch)
        self.info = self._actual_info()
        self.observed_before = self._observe()
        self._prepared = True

    def _raw(self, item, phase):
        logits_processor = None
        if self.packet["arm"] in CONTROL_ARMS:
            logits_processor = processor.FirstTokenLogitBias(
                len(item["input_ids"]), BETAS[self.packet["arm"]])
            self.control_config = logits_processor.config()
        hf = dict(self.hf, jb=self.jb)
        rec = generate_one(hf, item["input_ids"], logits_processor)
        if not self._first_scale and phase == "primary":
            self._first_scale = True
            self.native["scales_after_first"] = \
                self.mn._observe_runtime_scales(
                    self.modules, self.saved, self.sb,
                    "after_first_primary", "bf16")
        return rec

    def _actual_info(self):
        info = dict(self.hf["info"])
        info["effective_generation_config"] = self.hf["gc"].to_dict()
        model = self.hf["model"]
        info["attn_implementation"] = getattr(
            getattr(model, "config", None), "_attn_implementation",
            info.get("attn_implementation"))
        dtypes = {str(p.dtype) for p in model.parameters()}
        info["model_dtype"] = ("torch.bfloat16"
                               if dtypes <= {"torch.bfloat16", "torch.int32"}
                               else "mixed")
        info["torch_deterministic_algorithms"] = bool(
            self.torch.are_deterministic_algorithms_enabled())
        info["tokenizer_chat_template_sha256"] = self.ce.sha_json(
            self.tokenizer.chat_template)
        return info

    def _observe(self):
        return self.ce.observed_profile(
            self.runtime_before, self.info, self.cache,
            self.tokenizer_files, dict(self.native["package_fingerprint"]))

    def check_profile(self, profile):
        return self.ce.profile_mismatches(self.observed_before, profile, True)

    def generate(self, item, phase):
        if not self._prepared:
            raise RuntimeError("backend not prepared")
        with self.counter.phase(phase):
            return self._wrapped(item, phase)

    def finish(self):
        self.gc_after = dict(self.hf["gc"].to_dict())
        self.runtime_after = self.jb.runtime_metadata()
        self.observed_after = self.ce.observed_profile(
            self.runtime_after, self._actual_info(), self.cache,
            self.tokenizer_files, dict(self.native["package_fingerprint"]))
        if self.gc_after != self.gc_before:
            raise ValueError("effective generation config changed")
        if self.observed_after != self.observed_before:
            raise ValueError("observed scientific profile changed")
        bias_after = self.be.observe_biases(
            self.hf["model"], self.expected, require_cuda=True)
        if bias_after != self.bias_before:
            raise ValueError("bias observations changed across run")
        self.native["bias_observations_after"] = bias_after
        self.native["scales_after_all"] = self.mn._observe_runtime_scales(
            self.modules, self.saved, self.sb, "after_all", "bf16")
        if not self.native.get("execution_proof", {}).get("passed"):
            raise ValueError("native execution proof did not pass")
        self.counter.close()
        return {"generation_config": self.gc_after,
                "observed_profile": self.observed_after,
                "physical_forward_trace": self.counter.trace,
                "tokenizer_files": self.tokenizer_files,
                "native": self.native,
                "external_logits_processor": self.control_config}


def _default_backend(packet, tokenizer, items, profile):
    b = Backend(packet, tokenizer, items, profile)
    b.prepare()
    return b


def run(packet_path, packet_sha256, out_dir, backend_factory=None,
        health=None, tokenizer_loader=None):
    if _sha(packet_path) != packet_sha256:
        raise ValueError("packet FILE SHA differs")
    packet = validate_packet(_load(packet_path))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    if health is None:
        import torch
        import allocation
        evidence = {}
        try:
            allocation_facts = allocation.guard(torch, evidence=evidence)
        except Exception as exc:
            failure = {"status": "failed", "error_type": type(exc).__name__,
                       "error": str(exc), "evidence": evidence}
            (out / "allocation-health-failure.json").write_text(
                json.dumps(failure, sort_keys=True))
            raise
        (out / "allocation-health.json").write_text(
            json.dumps({"status": "passed", **allocation_facts}, sort_keys=True))
    else:
        allocation_facts = health()
        (out / "allocation-health.json").write_text(
            json.dumps({"status": "passed", **allocation_facts}, sort_keys=True))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tokenizer = (tokenizer_loader or _load_tokenizer)(packet)
    items = _load(packet["requests"]["path"])
    profile = _load(packet["profile_spec"]["path"])
    _token_join(items, tokenizer)
    parent_doc = _load(packet["parent_packet"]["path"])
    source_before = {name: _sha(Path(packet["source_root"]) / name)
                     for name in packet["source_files_sha256"]}
    model_before = {name: _sha(Path(packet["model_dir"]) / name)
                    for name in packet["model_files"]}
    parent_before = {name: _sha(Path(parent_doc["model_dir"]) / name)
                     for name in parent_doc["model_files"]}
    backend = (backend_factory or _default_backend)(
        packet, tokenizer, items, profile)
    if backend.gc_before is None or backend.observed_before is None:
        raise ValueError("backend lacks actual before-generation observations")
    mismatches = backend.check_profile(profile)
    if mismatches:
        raise ValueError(f"profile mismatch: {mismatches[:3]}")
    native_out = out / "native"
    result = collector.collect(items, backend.generate, native_out,
                               _parse_label, _token_hash,
                               {"arm": packet["arm"], "cache": backend.cache,
                                "observed_profile": backend.observed_before})
    source_after = {name: _sha(Path(packet["source_root"]) / name)
                    for name in packet["source_files_sha256"]}
    model_after = {name: _sha(Path(packet["model_dir"]) / name)
                   for name in packet["model_files"]}
    parent_after = {name: _sha(Path(parent_doc["model_dir"]) / name)
                    for name in parent_doc["model_files"]}
    if source_after != source_before or model_after != model_before or \
            parent_after != parent_before:
        raise ValueError("source/model/parent files changed across run")
    finished = backend.finish()
    counts = result["counts"]
    counts["physical_forward_trace"] = finished["physical_forward_trace"]
    counts["aux_cache_prefills"] = 1
    (out / "process-counts.json").write_text(json.dumps(counts, sort_keys=True))
    receipt = {"arm": packet["arm"], "packet_sha256": packet_sha256,
               "allocation": allocation_facts,
               "source_files_sha256": source_before,
               "model_files": model_after, "parent_model_files": parent_after,
               "generation_config": finished["generation_config"],
               "external_logits_processor": finished["external_logits_processor"],
               "observed_profile": finished["observed_profile"],
               "tokenizer_files": finished["tokenizer_files"],
               "native": finished["native"], "counts": counts,
               "accepted_for_native": False, "quality_accepted": False}
    (out / "process-receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--packet", required=True)
    p.add_argument("--packet-sha", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    print(json.dumps(run(a.packet, a.packet_sha, a.out), sort_keys=True))


if __name__ == "__main__":
    main()
