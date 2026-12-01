"""Native evaluation runner for the two new GPTAQ artifacts only."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for sub in ("", "gptaq-comparison068001", "conventional-check055001", "refs",
            "j3-m3-qualification004", "scale-binding001"):
    p = str(CODE / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import collector

PACKET_KEYS = {
    "schema", "run_id", "arm", "requests", "source_root",
    "source_files_sha256", "model_dir", "model_files", "bf16_source_dir",
    "source_embedding_sha256", "profile_spec", "artifact_proof",
    "artifact_record", "seed", "max_context", "primary_count", "repeat_count",
}
ARMS = ("GPTAQ_WIKI_REPLAY", "GPTAQ_JUDGE_MIX")
DOMAIN_BY_NATIVE = {"GPTAQ_WIKI_REPLAY": "WIKI_REPLAY",
                    "GPTAQ_JUDGE_MIX": "JUDGE_MIX"}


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


def validate_packet(packet):
    if not isinstance(packet, dict) or set(packet) != PACKET_KEYS:
        raise ValueError("GPTAQ runner packet fields differ")
    if packet["schema"] != "gptaq-arm-packet-v1" or \
            packet["run_id"] != "gptaq-comparison068-001" or \
            packet["arm"] not in ARMS:
        raise ValueError("GPTAQ runner identity/arm differs")
    if packet["primary_count"] != 1800 or packet["repeat_count"] != 16 or \
            packet["seed"] != 295 or packet["max_context"] != 2048:
        raise ValueError("GPTAQ runner counts/seed/context differ")
    for key in ("requests", "profile_spec", "artifact_proof", "artifact_record"):
        _ref(packet[key])
    _ordinary(packet["source_root"], "source root")
    _ordinary(packet["bf16_source_dir"], "bf16 source dir")
    _source_map(packet["source_root"], packet["source_files_sha256"])
    _file_map(packet["model_dir"], packet["model_files"], "canonical model")
    if not _hex(packet["source_embedding_sha256"]):
        raise ValueError("source embedding hash invalid")
    record = _load(packet["artifact_record"]["path"])
    if record.get("run_id") != "gptaq-comparison068-001" or \
            record.get("kind") != "gptaq_artifact" or \
            record.get("arm") != DOMAIN_BY_NATIVE[packet["arm"]] or \
            record.get("completed") is not True or \
            record.get("accepted_for_native") is not False:
        raise ValueError("artifact record identity/state differs")
    if Path(record.get("canonical_model_dir", "")).resolve() != \
            Path(packet["model_dir"]).resolve():
        raise ValueError("artifact record canonical model dir differs")
    if record.get("canonical_files") != packet["model_files"]:
        raise ValueError("artifact record canonical files differ")
    if record.get("bias_proof") != packet["artifact_proof"]:
        raise ValueError("artifact record bias proof ref differs")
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


class _Backend:
    def __init__(self, packet, tokenizer, items, profile):
        self.packet, self.items, self.profile = packet, items, profile
        self.tokenizer = tokenizer
        self.gc_before = self.gc_after = None
        self.observed_before = self.observed_after = None
        self.cache = None
        self.counter = None
        self._first_scale = False
        self._prepared = False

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
        proof = _load(self.packet["artifact_proof"]["path"])
        expected = proof.get("replacements")
        if not isinstance(expected, list) or len(expected) != 108:
            raise ValueError("artifact proof does not expose exactly108 bias facts")
        self.hf, self.native = ce.load_w4(
            self.packet["model_dir"], self.tokenizer,
            {"source_embedding_sha256": self.packet["source_embedding_sha256"]},
            torch)
        self.expected = expected
        self.bias_before = self.be.observe_biases(
            self.hf["model"], expected, require_cuda=True)
        api = ce.q.import_gptq_api()
        self.modules = self.mn._quant_modules(self.hf["model"], api)
        self.pins = self.mn._verify_marlin_source(self.sb)
        self.saved = self.mn._load_saved_scales(
            self.modules, self.packet["model_dir"])
        self.native["scale_pins"] = self.pins
        self.native["scales_pre"] = self.mn._observe_runtime_scales(
            self.modules, self.saved, self.sb, "pre_first", "pre")
        self.native["package_fingerprint"] = dict(ce.w4_package_fingerprint())
        wrapped = ce.native_wrap(
            lambda item, phase: self.jb.hf_generate_one(
                self.hf, item["input_ids"]), torch, self.native)
        def raw(item, phase):
            rec = wrapped(item, phase)
            if not self._first_scale and phase == "primary":
                self._first_scale = True
                self.native["scales_after_first"] = \
                    self.mn._observe_runtime_scales(
                        self.modules, self.saved, self.sb,
                        "after_first_primary", "bf16")
            return rec
        self.gc_before = dict(self.hf["gc"].to_dict())
        self.counter = forward_counter.ForwardCounter(self.hf["model"])
        self.raw = raw
        self.runtime_before = self.jb.runtime_metadata()
        with self.counter.phase("cache_prefill"):
            self.cache = self.ce.observe_cache(
                self.hf, self.items[0]["input_ids"], torch)
        self.info = self._actual_info()
        self.observed_before = self._observe()
        self._prepared = True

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
            return self.raw(item, phase)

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
        if self.be.observe_biases(self.hf["model"], self.expected,
                                  require_cuda=True) != self.bias_before:
            raise ValueError("artifact biases changed across run")
        self.native["scales_after_all"] = self.mn._observe_runtime_scales(
            self.modules, self.saved, self.sb, "after_all", "bf16")
        if not self.native.get("execution_proof", {}).get("passed"):
            raise ValueError("native execution proof did not pass")
        self.counter.close()
        return {"generation_config": self.gc_after,
                "observed_profile": self.observed_after,
                "physical_forward_trace": self.counter.trace,
                "tokenizer_files": self.tokenizer_files,
                "native": self.native}


def _default_backend(packet, tokenizer, items, profile):
    b = _Backend(packet, tokenizer, items, profile)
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
        from run_j1 import _gpu_health
        import torch
        _gpu_health(torch)
    else:
        health()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tokenizer = (tokenizer_loader or _load_tokenizer)(packet)
    items = _load(packet["requests"]["path"])
    profile = _load(packet["profile_spec"]["path"])
    _token_join(items, tokenizer)
    source_before = {name: _sha(Path(packet["source_root"]) / name)
                     for name in packet["source_files_sha256"]}
    model_before = {name: _sha(Path(packet["model_dir"]) / name)
                    for name in packet["model_files"]}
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
    if source_after != source_before or model_after != model_before:
        raise ValueError("source/model files changed across run")
    finished = backend.finish()
    counts = result["counts"]
    counts["physical_forward_trace"] = finished["physical_forward_trace"]
    counts["aux_cache_prefills"] = 1
    (out / "process-counts.json").write_text(json.dumps(counts, sort_keys=True))
    receipt = {"arm": packet["arm"], "packet_sha256": packet_sha256,
               "source_files_sha256": source_before,
               "model_files": model_after,
               "generation_config": finished["generation_config"],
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
