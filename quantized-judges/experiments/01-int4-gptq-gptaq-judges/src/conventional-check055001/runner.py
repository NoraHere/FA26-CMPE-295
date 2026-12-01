"""Generation-only CHECK055 runner; lazy GPU/model imports after pure checks."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("J3_CODE_ROOT", HERE.parent)).resolve()
for sub in ("", "conventional-check055001", "refs", "j2-native001",
            "j3-m3-qualification004", "scale-binding001"):
    p = str(CODE / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import collector

PACKET_KEYS = {
    "schema", "run_id", "arm", "requests", "source_root",
    "source_files_sha256", "model_dir", "model_files", "bf16_source_dir",
    "source_embedding_sha256", "profile_spec", "source_provenance",
    "native_export_proof", "native_accepted_record", "native_packet",
    "seed", "max_context", "primary_count", "repeat_count",
}
ARMS = ("bf16", "WIKI_REPLAY", "JUDGE_MIX")
REF_KEYS = ("requests", "profile_spec", "source_provenance")
W4_REFS = ("native_export_proof", "native_accepted_record", "native_packet")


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
    if not p.is_file() or not _hex(v["sha256"]) or _sha(p) != v["sha256"]:
        raise ValueError("packet ref file/hash differs")


def _ordinary(path, kind):
    from bias_export_001 import validated_path
    try:
        lexical, resolved = validated_path(path)
    except Exception as exc:
        raise ValueError(f"{kind} path rejected: {exc}") from exc
    if not resolved.is_dir():
        raise ValueError(f"{kind} is not a directory")
    return lexical, resolved


def validate_packet(packet):
    if not isinstance(packet, dict) or set(packet) != PACKET_KEYS:
        raise ValueError("CHECK055 packet fields differ")
    if packet["schema"] != "conventional-check055-v1" or \
            packet["run_id"] != "conventional-check055-001" or \
            packet["arm"] not in ARMS:
        raise ValueError("CHECK055 packet identity/arm differs")
    if packet["primary_count"] != collector.PRIMARY_COUNT or \
            packet["repeat_count"] != collector.REPEAT_COUNT or \
            packet["seed"] != 295 or packet["max_context"] != 2048:
        raise ValueError("CHECK055 fixed counts/seed/context differ")
    for key in REF_KEYS:
        _ref(packet[key])
    if packet["arm"] == "bf16":
        if any(packet[k] is not None for k in W4_REFS):
            raise ValueError("bf16 packet carries native refs")
    else:
        if any(packet[k] is None for k in W4_REFS):
            raise ValueError("W4 packet lacks native refs")
        for key in W4_REFS:
            _ref(packet[key])
    lexical, root = _ordinary(packet["source_root"], "source root")
    if not isinstance(packet["source_files_sha256"], dict) or \
            not packet["source_files_sha256"]:
        raise ValueError("source file map is empty")
    for rel, want in packet["source_files_sha256"].items():
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("source map traversal")
        p = (lexical / rel)
        if not p.is_file() or p.is_symlink() or not _hex(want) or _sha(p) != want:
            raise ValueError(f"source file differs: {rel}")
    model_lex, model = _ordinary(packet["model_dir"], "model_dir")
    if not isinstance(packet["model_files"], dict) or not packet["model_files"]:
        raise ValueError("model file map is empty")
    for name, entry in packet["model_files"].items():
        p = model_lex / name
        if not p.is_file() or p.is_symlink() or not isinstance(entry, dict) or \
                set(entry) != {"sha256", "bytes"} or \
                p.stat().st_size != entry["bytes"] or _sha(p) != entry["sha256"]:
            raise ValueError(f"model file differs: {name}")
    _ordinary(packet["bf16_source_dir"], "bf16 source dir")
    if not _hex(packet["source_embedding_sha256"]):
        raise ValueError("source embedding hash invalid")
    requests = _load(packet["requests"]["path"])
    if not isinstance(requests, list):
        raise ValueError("requests document is not a list")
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
    """Actual decoded text and actual encoder output join every request."""
    for item in items:
        decoded = tokenizer.decode(item["input_ids"], skip_special_tokens=False)
        if decoded != item["text"]:
            raise ValueError(f"tokenizer decoded text differs: {item['item_id']}")
        enc = tokenizer(item["text"], add_special_tokens=False).input_ids
        if enc != item["input_ids"]:
            raise ValueError(f"tokenizer encode differs: {item['item_id']}")
    return True


class _Backend:
    def __init__(self, packet, tokenizer, items, profile):
        self.packet, self.items, self.profile = packet, items, profile
        self.tokenizer = tokenizer
        self.native = None
        self.gc_before = self.gc_after = None
        self.observed_before = self.observed_after = None
        self.cache = None
        self.counter = None
        self._prepared = False
        self._first_scale = False

    def prepare(self):
        import torch
        import judge_baseline_001 as jb
        import judge_compression_eval_001 as ce
        import forward_counter
        self.torch, self.jb, self.ce = torch, jb, ce
        pins = {"judge_baseline_001.py":
                ("0a825b863dcbd426f9ed7e2227ba2af7c1083a34fe96821a3f5682b52ecbf814", jb.__file__),
                "judge_compression_eval_001.py":
                ("e0481bd0578860b260564330b120a2f2269ac5f822a760190dcba6141988dc9f", ce.__file__),
                "forward_counter.py":
                ("dba1290aee1d99718e03a6bdbe9de0ec5da6b7dbfbe1e39337ef4f5c9611d76b", forward_counter.__file__)}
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
        if self.packet["arm"] == "bf16":
            self.hf = jb.hf_load(self.packet["model_dir"], self.tokenizer,
                                 {"max_model_len": 2048})
            self.native = {"execution_proof": {"passed": True,
                                               "not_applicable": True}}
            raw = lambda item, phase: jb.hf_generate_one(
                self.hf, item["input_ids"])
        else:
            import j2_native, m3_native as mn, scale_binding as sb
            import bias_export_001 as be
            for name, path, want in (
                    ("m3_native.py", mn.__file__,
                     "fd1af79acb5691db76d2ef1df862d856a316c4acd7fc9582413b222e3069d118"),
                    ("bias_export_001.py", be.__file__,
                     "6f4aa673372b3b4ecda8611f805a4c54d49f489a69c4ca4f5af6a71c5c63de39"),
                    ("j2_native.py", j2_native.__file__,
                     "6222a3bb392b13ad197856f4249a071eb8e8c99dcee1e3713418e1f85660bd4a")):
                if _sha(path) != want:
                    raise ValueError(f"loaded helper differs from pinned closure: {name}")
            packet_doc = j2_native.load_packet(
                self.packet["native_packet"]["path"],
                self.packet["native_packet"]["sha256"])
            record_path = Path(self.packet["native_accepted_record"]["path"])
            if _sha(record_path) != self.packet["native_accepted_record"]["sha256"]:
                raise ValueError("native accepted record FILE SHA differs")
            record = _load(record_path)
            verified = j2_native.verify_native(
                packet_doc, record, self.packet["native_packet"]["sha256"])
            proof_ref = self.packet["native_export_proof"]
            if Path(proof_ref["path"]).resolve() != Path(
                    packet_doc["tensor_proof"]["path"]).resolve() or \
                    proof_ref["sha256"] != packet_doc["tensor_proof"]["sha256"]:
                raise ValueError("native export proof is not the packet's tensor proof")
            if Path(packet_doc.get("model_dir", "")).resolve() != \
                    Path(self.packet["model_dir"]).resolve():
                raise ValueError("native packet model_dir differs from selected artifact")
            if Path(packet_doc.get("arm", "")) and \
                    packet_doc.get("arm") != self.packet["arm"]:
                raise ValueError("native packet arm differs from selected arm")
            if _sha(self.packet["native_export_proof"]["path"]) != \
                    self.packet["native_export_proof"]["sha256"]:
                raise ValueError("native export proof differs")
            self.hf, self.native = ce.load_w4(
                self.packet["model_dir"], self.tokenizer,
                {"source_embedding_sha256":
                 self.packet["source_embedding_sha256"]}, torch)
            self.replacements = verified["export"]["proof"]["replacements"]
            self.bias_before = be.observe_biases(
                self.hf["model"], self.replacements, require_cuda=True)
            api = ce.q.import_gptq_api()
            self.mn = mn
            self.modules = mn._quant_modules(self.hf["model"], api)
            self.sb = sb
            self.pins = mn._verify_marlin_source(sb)
            self.saved = mn._load_saved_scales(
                self.modules, self.packet["model_dir"])
            self.native["scale_pins"] = self.pins
            self.native["scales_pre"] = mn._observe_runtime_scales(
                self.modules, self.saved, sb, "pre_first", "pre")
            self.native["package_fingerprint"] = dict(ce.w4_package_fingerprint())
            wrapped = ce.native_wrap(
                lambda item, phase: jb.hf_generate_one(
                    self.hf, item["input_ids"]), torch, self.native)
            def raw(item, phase):
                rec = wrapped(item, phase)
                if not self._first_scale and phase == "primary":
                    self._first_scale = True
                    self.native["scales_after_first"] = mn._observe_runtime_scales(
                        self.modules, self.saved, sb, "after_first_primary", "bf16")
                return rec
        self.gc_before = dict(self.hf["gc"].to_dict())
        self.counter = forward_counter.ForwardCounter(self.hf["model"])
        self.raw = raw
        self.runtime_before = jb.runtime_metadata()
        with self.counter.phase("cache_prefill"):
            self.cache = ce.observe_cache(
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
        extras = (dict(self.native["package_fingerprint"])
                  if self.packet["arm"] != "bf16" else None)
        return self.ce.observed_profile(
            self.runtime_before, self.info, self.cache,
            self.tokenizer_files, extras)

    def check_profile(self, profile):
        return self.ce.profile_mismatches(
            self.observed_before, profile, self.packet["arm"] != "bf16")

    def generate(self, item, phase):
        if not self._prepared:
            raise RuntimeError("backend not prepared")
        with self.counter.phase(phase):
            return self.raw(item, phase)

    def finish(self):
        import bias_export_001 as be
        self.gc_after = dict(self.hf["gc"].to_dict())
        self.runtime_after = self.jb.runtime_metadata()
        self.observed_after = self.ce.observed_profile(
            self.runtime_after, self._actual_info(), self.cache,
            self.tokenizer_files,
            dict(self.native["package_fingerprint"])
            if self.packet["arm"] != "bf16" else None)
        if self.gc_after != self.gc_before:
            raise ValueError("effective generation config changed")
        if self.observed_after != self.observed_before:
            raise ValueError("observed scientific profile changed")
        if self.packet["arm"] != "bf16":
            if be.observe_biases(self.hf["model"], self.replacements,
                                 require_cuda=True) != self.bias_before:
                raise ValueError("native biases changed across run")
            self.native["scales_after_all"] = \
                self.mn._observe_runtime_scales(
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
                               {"arm": packet["arm"],
                                "cache": backend.cache,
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
    (out / "process-counts.json").write_text(
        json.dumps(counts, sort_keys=True))
    receipt = {"arm": packet["arm"], "packet_sha256": packet_sha256,
               "source_files_sha256": source_before,
               "model_files": model_after,
               "generation_config": finished["generation_config"],
               "observed_profile": finished["observed_profile"],
               "tokenizer_files": finished["tokenizer_files"],
               "native": finished["native"], "counts": counts,
               "ready_for_fit": False}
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
