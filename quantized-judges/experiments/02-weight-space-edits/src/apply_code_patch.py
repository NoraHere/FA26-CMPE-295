"""Apply an explicit JSONL list of single-nibble INT4 code edits to a COPY of the canonical
GPTQ checkpoint, then verify the written file against the source (gate 4).

Never mutates the source directory, never overwrites (output dir must not exist), never
re-rounds or re-packs anything except the listed nibbles. This tool does NOT choose edits.

Plan JSONL, one object per line (all keys required unless marked optional):
  module               "model.layers.<L>.mlp.down_proj"   (single module for the whole plan)
  output, input        ints (o, j); qweight word is [j//8, o], nibble shift 4*(j%8)
  old_code, new_code   ints in [0,15], |new-old| == 1
  qweight_sha256       canonical_gptq.tensor_sha256 of the ORIGINAL qweight
  packed_word_index    optional; if present must equal (j//8)*out_features + o
  nibble_shift         optional; if present must equal 4*(j%8)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canonical_gptq as cg  # noqa: E402
from common import sha256_bytes, sha256_file, to_jsonable, write_new_json  # noqa: E402

MODULE_RE = re.compile(r"^model\.layers\.\d+\.mlp\.down_proj$")  # first intervention: down_proj only
MAX_K = 256  # hard scope bound for this candidate family: 1 <= K <= 256
REQUIRED = ("module", "output", "input", "old_code", "new_code", "qweight_sha256")


def parse_plan(path) -> tuple:
    raw = Path(path).read_bytes()
    rows = []
    for ln, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        missing = [k for k in REQUIRED if k not in obj]
        if missing:
            raise ValueError(f"plan line {ln} missing {missing}")
        for k in ("output", "input", "old_code", "new_code"):
            if not isinstance(obj[k], int) or isinstance(obj[k], bool):
                raise ValueError(f"plan line {ln}: {k} must be an int")
        rows.append(obj)
    return rows, sha256_bytes(raw)


def validate_plan(rows, in_features: int, out_features: int, source_qweight_sha: str,
                  expected_count: int, module: str | None = None) -> list:
    """Return the validated CodeEdit list. Raises on any violation."""
    if not (1 <= expected_count <= MAX_K):
        raise ValueError(f"frozen K={expected_count} outside the allowed 1..{MAX_K}")
    if not (1 <= len(rows) <= MAX_K):
        raise ValueError(f"plan has {len(rows)} edits; allowed 1..{MAX_K}")
    if len(rows) != expected_count:
        raise ValueError(f"plan has {len(rows)} edits but frozen K is {expected_count}")
    modules = {r["module"] for r in rows}
    if len(modules) != 1:
        raise ValueError(f"plan must target exactly one module, got {sorted(modules)}")
    plan_module = next(iter(modules))
    if not MODULE_RE.match(plan_module):
        raise ValueError(f"module {plan_module!r} is not a model.layers.N.mlp.down_proj")
    if module is not None and plan_module != module:
        raise ValueError(f"plan module {plan_module} != required {module}")
    edits, coords, out_rows = [], set(), set()
    for r in rows:
        o, j, old, new = r["output"], r["input"], r["old_code"], r["new_code"]
        if not (0 <= o < out_features and 0 <= j < in_features):
            raise ValueError(f"coordinate out of range: o={o}, j={j}")
        if not (0 <= old <= 15 and 0 <= new <= 15):
            raise ValueError(f"code out of [0,15]: {old}->{new}")
        if abs(new - old) != 1:
            raise ValueError(f"edit must be +/-1: {old}->{new} at o={o}, j={j}")
        if r["qweight_sha256"] != source_qweight_sha:
            raise ValueError("plan qweight_sha256 does not match the source qweight")
        if "packed_word_index" in r and r["packed_word_index"] != (j // 8) * out_features + o:
            raise ValueError(f"packed_word_index inconsistent at o={o}, j={j}")
        if "nibble_shift" in r and r["nibble_shift"] != 4 * (j % 8):
            raise ValueError(f"nibble_shift inconsistent at o={o}, j={j}")
        if (o, j) in coords:
            raise ValueError(f"duplicate coordinate (o={o}, j={j})")
        if o in out_rows:
            raise ValueError(f"more than one edit in output row {o}")
        coords.add((o, j))
        out_rows.add(o)
        edits.append(cg.CodeEdit(output=o, input=j, old_code=old, new_code=new))
    return edits


def validate_model_dims(config_path, in_features: int, out_features: int) -> dict:
    """down_proj must be [hidden_size x intermediate_size] per the model config when those keys exist; a mismatch
    refuses the patch. Absent keys are recorded as 'not_checked' (never inferred)."""
    cfg = json.loads(Path(config_path).read_text())
    out = {}
    for key, got in (("intermediate_size", in_features), ("hidden_size", out_features)):
        if key in cfg:
            if cfg[key] != got:
                raise ValueError(f"down_proj {key}: config says {cfg[key]} but tensor has {got}")
            out[key] = "ok"
        else:
            out[key] = "not_checked (absent from config.json)"
    return out


def required_free_bytes(manifest: dict, role: str) -> int:
    total = sum(f["bytes"] for f in manifest["models"][role]["files"].values())
    return int(total * 1.05) + (256 << 20)  # +5% and 256 MiB slack for the rewritten safetensors


def run_patch(*, model_dir, manifest_path, role, plan_path, out_dir, run_id, expected_count,
              check_only=False, module=None, loader_evidence=None) -> dict:
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    model_dir, out_dir = Path(model_dir), Path(out_dir)
    if not check_only and not module:
        raise ValueError("a real write requires the exact approved module (--module)")
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite {out_dir}")
    src_r, out_r = model_dir.resolve(), out_dir.resolve()
    if out_r == src_r or src_r in out_r.parents:   # equal to OR beneath the canonical source directory
        raise ValueError("output dir must not equal or lie beneath the canonical source dir")
    if not (1 <= expected_count <= MAX_K):
        raise ValueError(f"frozen K={expected_count} outside the allowed 1..{MAX_K}")
    manifest = json.loads(Path(manifest_path).read_text())
    manifest_sha = sha256_file(manifest_path)

    # Gate 2: whole original checkpoint hashes vs manifest.
    verified = cg.verify_manifest_dir(manifest_path, role, model_dir)
    # Format gate (D5): bits==4, quant_method=='gptq', known checkpoint_format; missing format needs recorded evidence.
    qcfg = cg.read_quant_config(model_dir / "config.json")
    format_gate = cg.assert_supported_format(qcfg, loader_evidence)

    src_st = model_dir / "model.safetensors"
    rows, plan_sha = parse_plan(plan_path)
    plan_module = rows[0]["module"] if rows else None
    if plan_module is None:
        raise ValueError("empty plan")
    if not MODULE_RE.match(plan_module):
        raise ValueError(f"module {plan_module!r} is not a model.layers.N.mlp.down_proj")
    if module and plan_module != module:
        raise ValueError(f"plan module {plan_module} != approved module {module}")
    if not (1 <= len(rows) <= MAX_K):
        raise ValueError(f"plan has {len(rows)} edits; allowed 1..{MAX_K}")

    with safe_open(str(src_st), framework="pt", device="cpu") as f:
        src_meta = f.metadata()
    tensors = load_file(str(src_st))
    qkey = f"{plan_module}.qweight"
    if qkey not in tensors:
        raise KeyError(f"{qkey} not in {src_st}")
    src_hashes = {k: cg.tensor_sha256(v) for k, v in tensors.items()}
    qw = tensors[qkey]
    k_in, n_out = qw.shape[0] * 8, qw.shape[1]
    # P2: validate the REAL canonical module before any mutation -- all four tensors present, shapes/dtypes/config facts,
    # symmetric zeros and trivial g_idx on the validated path, and bit-identical pack/unpack roundtrips.
    parts = {p: tensors.get(f"{plan_module}.{p}") for p in ("qweight", "qzeros", "scales", "g_idx")}
    absent = [p for p, t in parts.items() if t is None]
    if absent:
        raise KeyError(f"{plan_module}: missing canonical tensors {absent}")
    canon_mod = cg.GPTQModule(plan_module, parts["qweight"], parts["qzeros"], parts["scales"], parts["g_idx"])
    facts = cg.module_facts(canon_mod, qcfg)                      # also validates shapes/dtypes/group_size/g_idx range
    sym_check = cg.validate_marlin_sym_canonical(facts)
    dims_check = validate_model_dims(model_dir / "config.json", k_in, n_out)
    roundtrip = cg.roundtrip_checks(canon_mod)
    module_validation = {"facts": {k: facts[k] for k in ("module", "in_features", "out_features", "groups", "bits", "group_size",
                                                           "sym", "desc_act", "checkpoint_format", "quant_method",
                                                           "decoded_zero_histogram", "code_histogram", "tensors", "sha256")},
                         "sym_check": sym_check, "model_dims_check": dims_check}
    edits = validate_plan(rows, k_in, n_out, src_hashes[qkey], expected_count, module)

    new_qw, applied = cg.apply_code_edits(qw, edits)
    need = required_free_bytes(manifest, role)
    parent = out_dir.parent
    while not parent.exists():  # measure the nearest existing ancestor; create nothing here
        parent = parent.parent
    free = shutil.disk_usage(parent).free
    report = {"run_id": run_id, "module": plan_module, "edits": len(edits), "required_free_bytes": need,
              "free_bytes": free, "check_only": check_only, "plan_sha256": plan_sha,
              "manifest_sha256": manifest_sha, "source_files_verified": verified["files_verified"],
              "format_gate": format_gate, "max_k": MAX_K,
              "canonical_roundtrip": roundtrip, "module_validation": module_validation,
              "NOTE": "roundtrip/validation passed BEFORE any edit; native-kernel proof gates live in evaluate_candidate.py"}
    if free < need:
        raise OSError(f"insufficient free space in {parent}: need {need}, have {free}")
    if check_only:
        report["status"] = "check_only_ok"
        return report
    out_dir.mkdir(parents=True, exist_ok=False)

    # Copy (never hardlink) every non-weight manifest file; verify the copy hashes.
    copied = {}
    for name, expect in manifest["models"][role]["files"].items():
        if name == "model.safetensors":
            continue
        dst = out_dir / name
        shutil.copyfile(model_dir / name, dst)
        if sha256_file(dst) != expect["sha256"]:
            raise RuntimeError(f"copied file {name} hash mismatch")
        copied[name] = expect["sha256"]

    out_tensors = dict(tensors)
    out_tensors[qkey] = new_qw.contiguous()
    out_st = out_dir / "model.safetensors"
    if out_st.exists():
        raise FileExistsError(out_st)
    save_file(out_tensors, str(out_st), metadata=src_meta)

    # Gate 4 verification on the file as written.
    chk = verify_written(src_tensors=tensors, src_hashes=src_hashes, src_meta=src_meta, out_path=out_st,
                         qkey=qkey, edits=edits, orig_qw=qw)
    out_sha = sha256_file(out_st)
    shutil.copyfile(plan_path, out_dir / "patch_plan.jsonl")
    sha_actual = write_new_json(out_dir / "actual_edits.json", {"module": plan_module, "edits": applied})
    record = {**report, "status": "written_and_verified", "output_dir": str(out_dir),
              "output_model_safetensors": str(out_st), "output_model_safetensors_sha256": out_sha,
              "output_model_safetensors_bytes": out_st.stat().st_size,
              "source_model_safetensors_bytes": src_st.stat().st_size,
              "source_qweight_sha256": src_hashes[qkey], "output_qweight_sha256": chk["output_qweight_sha256"],
              "copied_non_weight_files": copied, "actual_edits_sha256": sha_actual,
              "actual_edits": applied, "verification": chk, "source_verification": verified,
              "tool_sha256": {"apply_code_patch.py": sha256_file(__file__),
                              "canonical_gptq.py": sha256_file(Path(cg.__file__))}}
    write_new_json(out_dir / "patch_record.json", record)
    return record


def verify_written(*, src_tensors, src_hashes, src_meta, out_path, qkey, edits, orig_qw) -> dict:
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(out_path), framework="pt", device="cpu") as f:
        out_meta = f.metadata()
    if (out_meta or {}) != (src_meta or {}):
        raise AssertionError(f"safetensors metadata differs: {src_meta} vs {out_meta}")
    out = load_file(str(out_path))
    if set(out) != set(src_tensors):
        raise AssertionError("tensor name sets differ")
    unchanged = 0
    for name, t in out.items():
        s = src_tensors[name]
        if t.dtype != s.dtype or tuple(t.shape) != tuple(s.shape):
            raise AssertionError(f"dtype/shape changed for {name}")
        if name == qkey:
            continue
        if cg.tensor_sha256(t) != src_hashes[name]:
            raise AssertionError(f"tensor {name} is not byte-identical")
        unchanged += 1
    mod = qkey[: -len(".qweight")]
    for part in ("scales", "qzeros", "g_idx"):  # explicit, although covered above
        if cg.tensor_sha256(out[f"{mod}.{part}"]) != src_hashes[f"{mod}.{part}"]:
            raise AssertionError(f"{mod}.{part} changed")
    diff = cg.diff_nibbles(orig_qw, out[qkey])
    expect = sorted((e.input, e.output, e.old_code, e.new_code) for e in edits)
    if diff != expect:
        raise AssertionError("qweight nibble diff != listed edits "
                             f"(diff has {len(diff)}, plan has {len(expect)})")
    h_before = cg.code_histogram(cg.unpack_qweight(orig_qw))
    h_after = cg.code_histogram(cg.unpack_qweight(out[qkey]))
    h_expect = list(h_before)
    for e in edits:
        h_expect[e.old_code] -= 1
        h_expect[e.new_code] += 1
    if h_after != h_expect:
        raise AssertionError("code histogram change differs from the edit list")
    l0 = len(diff)
    l1 = sum(abs(b - a) for _, _, a, b in diff)
    if l0 != len(edits) or l1 != len(edits):
        raise AssertionError(f"L0/L1 mismatch: {l0}/{l1} vs {len(edits)}")
    bytes_src = sum(t.numel() * t.element_size() for t in src_tensors.values())
    bytes_out = sum(t.numel() * t.element_size() for t in out.values())
    if bytes_src != bytes_out:
        raise AssertionError("total tensor bytes changed")
    return {"unchanged_tensors": unchanged, "tensor_count": len(out), "metadata_equal": True,
            "nibbles_changed_L0": l0, "L1_code_distance": l1,
            "code_histogram_before": h_before, "code_histogram_after": h_after,
            "total_tensor_bytes": bytes_out, "output_qweight_sha256": cg.tensor_sha256(out[qkey]),
            "qweight_diff_exactly_listed_nibbles": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", required=True, help="canonical INT4 dir (read-only source)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--role", default="int4", choices=["int4"])
    ap.add_argument("--plan", required=True, help="explicit JSONL edit list")
    ap.add_argument("--out-dir", required=True, help="must not exist")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--expected-count", type=int, required=True, help="frozen K")
    ap.add_argument("--module", help="exact approved module; REQUIRED for a real write (optional with --check-only)")
    ap.add_argument("--loader-evidence", help="text file of recorded loader/config evidence (required if config.json "
                                              "lacks checkpoint_format)")
    ap.add_argument("--check-only", action="store_true",
                    help="verify manifest+plan, apply in memory, report free-space needs; write nothing")
    a = ap.parse_args(argv)
    evidence = Path(a.loader_evidence).read_text() if a.loader_evidence else None
    rec = run_patch(model_dir=a.model_dir, loader_evidence=evidence, manifest_path=a.manifest, role=a.role, plan_path=a.plan,
                    out_dir=a.out_dir, run_id=a.run_id, expected_count=a.expected_count,
                    check_only=a.check_only, module=a.module)
    brief = {k: rec[k] for k in ("run_id", "status", "module", "edits", "required_free_bytes", "free_bytes")}
    print(json.dumps(to_jsonable(brief), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
