#!/usr/bin/env python3
"""READ-ONLY CPU safetensors header inventory; tensor payload is never read."""
import argparse, datetime, hashlib, json, os, platform, sys
from importlib import metadata

WIDTH = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8,
         "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
SUFFIXES = (".qweight", ".qzeros", ".scales", ".g_idx")
MAX_HEADER = 16 << 20


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _header(path):
    rec = {"size": os.path.getsize(path), "header_sha256": None, "tensors": {},
           "dtype_counts": {}, "suffix_counts": {s: 0 for s in SUFFIXES}, "errors": []}
    errs = rec["errors"]
    try:
        with open(path, "rb") as f:
            prefix = f.read(8)
            if len(prefix) != 8:
                errs.append("truncated header length prefix"); return rec
            n = int.from_bytes(prefix, "little")
            if not 0 < n <= MAX_HEADER:
                errs.append(f"invalid header length {n} (must be 1..16MiB)"); return rec
            if rec["size"] < 8 + n:
                errs.append("header length exceeds file size"); return rec
            raw = f.read(n)
    except OSError as x:
        errs.append(f"read error: {x}"); return rec
    if len(raw) != n:
        errs.append("truncated header bytes"); return rec
    rec["header_sha256"] = hashlib.sha256(raw).hexdigest()
    payload = rec["size"] - 8 - n
    try:
        head = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        errs.append("header is not valid JSON"); return rec
    if not isinstance(head, dict):
        errs.append("header JSON is not an object"); return rec
    if "__metadata__" in head:
        md = head["__metadata__"]
        if not isinstance(md, dict):
            errs.append("__metadata__ is not an object")
        elif any(not isinstance(k, str) or not isinstance(v, str) for k, v in md.items()):
            errs.append("__metadata__ keys and values must be strings")
    spans = []
    for name, t in sorted(head.items()):
        if name == "__metadata__":
            continue
        if not isinstance(t, dict):
            errs.append(f"{name}: tensor entry is not an object"); continue
        dt, sh, off = t.get("dtype"), t.get("shape"), t.get("data_offsets")
        if not isinstance(dt, str) or dt not in WIDTH:
            errs.append(f"{name}: unsupported dtype {dt!r}"); continue
        if not isinstance(sh, list) or not all(_int(d) and d >= 0 for d in sh):
            errs.append(f"{name}: invalid shape {sh!r}"); continue
        if not (isinstance(off, list) and len(off) == 2 and all(_int(o) and o >= 0 for o in off)):
            errs.append(f"{name}: invalid data_offsets {off!r}"); continue
        lo, hi = off
        if hi < lo:
            errs.append(f"{name}: invalid data_offsets {off!r}"); continue
        if hi > payload:
            errs.append(f"{name}: data_offsets {off} outside payload"); continue
        numel = 1
        for d in sh:
            numel *= d
        if hi - lo != numel * WIDTH[dt]:
            errs.append(f"{name}: byte length {hi - lo} inconsistent with {dt} shape {sh}"); continue
        rec["tensors"][name] = {"dtype": dt, "shape": sh, "data_offsets": [lo, hi]}
        rec["dtype_counts"][dt] = rec["dtype_counts"].get(dt, 0) + 1
        for s in SUFFIXES:
            rec["suffix_counts"][s] += int(name.endswith(s))
        if lo < hi:
            spans.append((lo, hi, name))
    spans.sort()
    for (_, b, na), (c, _, nb) in zip(spans, spans[1:]):
        if c < b:
            errs.append(f"overlapping nonempty ranges: {na} and {nb}")
    return rec


def _model(root):
    rec = {"path": os.path.abspath(root), "files": {}, "configs": {}, "errors": []}
    if not os.path.isdir(root):
        rec["errors"].append("missing model directory"); return rec
    try:
        with os.scandir(root) as it:
            names = sorted(e.name for e in it if e.name.endswith(".safetensors")
                           and e.is_file(follow_symlinks=False))
    except OSError as x:
        rec["errors"].append(f"directory read error: {x}"); return rec
    if not names:
        rec["errors"].append("no .safetensors files in model directory"); return rec
    for n in names:
        try:
            fr = _header(os.path.join(root, n))
        except OSError as x:
            fr = {"size": None, "header_sha256": None, "tensors": {}, "dtype_counts": {},
                  "suffix_counts": {}, "errors": [f"read error: {x}"]}
        rec["files"][n] = fr
        rec["errors"] += [f"{n}: {e}" for e in fr["errors"]]
    for c in ("config.json", "quantize_config.json"):
        p = os.path.join(root, c)
        if not os.path.isfile(p):
            continue
        ent = {}
        try:
            ent["sha256"] = _sha(p)
            with open(p, "rb") as f:
                ent["json"] = json.loads(f.read())
        except OSError as x:
            rec["errors"].append(f"{c}: read error: {x}")
        except (ValueError, UnicodeDecodeError) as x:
            rec["errors"].append(f"{c}: invalid JSON: {x}")
        rec["configs"][c] = ent
    return rec


def _ver(p):
    try:
        return metadata.version(p)
    except metadata.PackageNotFoundError:
        return "missing"


def main(argv=None):
    ap = argparse.ArgumentParser(description="READ-ONLY CPU safetensors header inventory.")
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--w4-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.output):
        print(f"refusing to overwrite existing output: {a.output}", file=sys.stderr); return 2
    rep = {"status": "CPU_HEADER_INVENTORY_ONLY", "ready_for_inference": False,
           "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "python_version": sys.version.split()[0], "platform": platform.platform(),
           "package_versions": {p: _ver(p) for p in ("torch", "transformers", "gptqmodel", "safetensors")},
           "bf16": _model(a.bf16_dir), "w4": _model(a.w4_dir),
           "notes": ["Header-only CPU inventory; tensor payload was never read.",
                     "Unsupported dtypes are explicit errors.",
                     "Packed tensor shapes do not prove kernel availability or working CUDA.",
                     "No model identity or numerical quality claims are made from header data.",
                     "No numeric layer-count gate is applied."]}
    errs = rep["bf16"]["errors"] + rep["w4"]["errors"]
    rep["error_count"] = len(errs)
    try:
        with open(a.output, "x", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    except OSError as x:
        print(f"cannot create output: {x}", file=sys.stderr); return 2
    for e in errs:
        print(f"error: {e}", file=sys.stderr)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
