"""process-edit-eval-001: saved-artifact materialization + native DEV evaluation of the FIXED process-edit-001 proposals
(Astra materialize-native-dev-spec-001, SHA 28116df7b20319d90985df78d54965a83934a7b8b519d48135c0186d9ad6a388; frozen specification 79fbfb38...).

Phases: materialize (CPU), seal-artifacts (CPU), run-dev (GPU, ONE fresh process per unique artifact), validate (CPU), summarize (CPU).
The frozen capture/fit source (process_edit_001.py) and the frozen native scorer (process_verifier_001.py) are imported READ-ONLY by exact path + sha256.
No fitting, new amplitudes/targets/layers/thresholds, CONF reader or confirmation CLI exists here. Internal research only: SPARE weight license is unverified;
no original or edited weights are redistributed."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
RUN_ID = "process-edit-eval-001"
HANDOFF_SHA = "28116df7b20319d90985df78d54965a83934a7b8b519d48135c0186d9ad6a388"
PE_SHA = "e5bb80da398b27474fc81236c112624c22317054a25720f2aa49bee70b705fb4"
PV_SHA = "d7a55aa3b5527b0cfacbebeb6c2ca281d4480cdb2e664d1ed3df56da1aaca780"
PE_PATH = os.environ.get("PROCESS_EDIT_EVAL_PE_PATH") or str(HERE.parent / "review-src002" / "process_edit_001.py")                                 # path may be overridden,
PV_PATH = os.environ.get("PROCESS_EDIT_EVAL_PV_PATH") or str(HERE.parents[1] / "process-verifier-001" / "review-src001" / "process_verifier_001.py")   # the sha256 may not


def _sha_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_frozen(name: str, path: str, sha: str):
    """Import a frozen source file by EXACT path and sha256 (no other copy is searched, nothing is edited)."""
    p = Path(path).resolve()
    if not p.is_file() or _sha_file(p) != sha:
        raise AssertionError(f"{name}: {p} is not the frozen source (missing or sha256 differs)")
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(getattr(existing, "__file__", "")).resolve() != p:
            raise AssertionError(f"{name} is already imported from a different path")
        return existing
    spec = importlib.util.spec_from_file_location(name, str(p))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pv = load_frozen("process_verifier_001", PV_PATH, PV_SHA)
pe = load_frozen("process_edit_001", PE_PATH, PE_SHA)
pe._PV = pv                                         # the frozen fit module reuses THIS scorer instance (no second import)
torch = pe.torch
LICENSE_NOTE = pe.LICENSE_NOTE
PARAM, LAYER = pe.PARAM, pe.LAYER
PARAM_MODULE = PARAM[:-len(".weight")]
EXPECTED_IDS = tuple(f"{m}-{pe.AMP_NAME[a]}" for m in ("agent", "control") for a in pe.AMPLITUDES)
AMP_OF = {f"{m}-{pe.AMP_NAME[a]}": a for m in ("agent", "control") for a in pe.AMPLITUDES}
METHODS = ("agent", "control")
LOADER_KEYS = ("model_manifest", "model_files_sha256", "model_manifest_sha256")
INDEX_NAME = "model.safetensors.index.json"
DERIVED_LABEL = ("DERIVED edited checkpoint: exactly one tensor differs from the original. repo/revision are ANCESTRY of the unchanged files only; "
                 "these edited bytes were never published by that repository.")
ORIGINAL_NATIVE_REFERENCE = {"fp": pe.ELIG_MAX_FP, "fn": pe.ELIG_MAX_FN, "note": "native original DEV at margin>0 (frozen eligibility constants; recomputed from the baseline rows in summarize)"}


def emit(event: str, **values) -> None:
    print(json.dumps({"run_id": RUN_ID, "event": event, **values}, allow_nan=False, default=str), flush=True)


def is_hex64(x) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


class Layout:
    """All outputs live under one eval directory. Administrative receipts are OUTSIDE the model directories."""
    def __init__(self, root):
        self.root = Path(root)
        self.collection = self.root / "collection.json"
        self.summary = self.root / "summary.json"
        self.final = self.root / "final_program_manifest.json"

    def model(self, art): return self.root / "models" / art
    def receipt(self, art): return self.root / "receipts" / f"{art}.json"
    def derived(self, art): return self.root / "derived_manifests" / f"{art}.json"
    def run(self, art): return self.root / "runs" / art
    def validation(self, art): return self.root / "validation" / f"{art}.json"


# =========================================================================== 1. chain verification (capture -> fit -> proposals)
def manifest_errors(man: dict, cid: str, capture_rec: dict) -> list:
    errs, method = [], cid.split("-")[0]
    for k, v in (("run_id", pe.RUN_ID), ("kind", "edit_proposal"), ("method", method), ("candidate_id", cid), ("param", pe.PARAM), ("layer", pe.LAYER),
                 ("amplitude", AMP_OF[cid]), ("cap_ratio", pe.CAP_RATIO)):
        if man.get(k) != v:
            errs.append(f"{cid}: {k} {man.get(k)!r} != {v!r}")
    if man.get("status") not in ("ok", "failed"):
        errs.append(f"{cid}: status {man.get('status')!r}")
    if man.get("status") != "ok":
        return errs
    common, scale, cap = man.get("common") or {}, man.get("scale") or {}, man.get("cap") or {}
    if man.get("source_param_sha256") != capture_rec["model"]["w_sha256"]:
        errs.append(f"{cid}: source tensor hash differs from the captured original")
    if not is_hex64(man.get("expected_param_sha256")):
        errs.append(f"{cid}: expected final tensor hash malformed")
    s = scale.get("value")
    if type(s) is not float or not (math.isfinite(s) and 0.0 < s <= 1.0) or pe.f32(s) != s or scale.get("fp32_hex") != pe.f32_hex(s) or scale.get("value_hex") != s.hex():
        errs.append(f"{cid}: frozen scale value / FP32 hex / FP64 hex inconsistent")
    if (cap.get("within_cap") is not True or type(cap.get("changed_values")) is not int or cap["changed_values"] < 1 or type(cap.get("total_values")) is not int
            or not all(type(cap.get(k)) is float and math.isfinite(cap[k]) for k in ("actual_norm", "cap_C", "actual_ratio")) or cap["actual_norm"] > cap["cap_C"]):
        errs.append(f"{cid}: frozen cap facts are not a strict within-cap changed update")
    if not all(is_hex64(common.get(k)) for k in ("u32_sha256", "v32_sha256", "d32_sha256")) or common.get("cap_C") != cap.get("cap_C") \
            or type(common.get("w_fro_norm")) is not float or common.get("cap_C") != pe.CAP_RATIO * common["w_fro_norm"]:
        errs.append(f"{cid}: factor / D hashes or cap facts malformed")
    if man.get("factors_file") != f"{method}_factors.safetensors" or not is_hex64(man.get("factors_file_sha256")):
        errs.append(f"{cid}: factors file identity malformed")
    return errs


def verify_chain(fit_run_dir, expect_capture_sha: str, expect_fit_sha: str, expect: dict = None) -> dict:
    """Revalidate the FULL capture -> fit chain by hash. Only the six intended identities exist; failed manifests stay failed; a method without manifests is
    'missing' (inconclusive fit failure). Nothing is repaired and no replacement identity is created."""
    cap = pe.load_capture(fit_run_dir, expect_capture_sha, expect)          # also pins script/spec/baseline/gate/hook/source facts and every capture file hash
    rec, fit = cap["record"], Path(fit_run_dir) / "fit"
    pe.require_hash(fit / "fit_freeze.json", expect_fit_sha)
    fz, errs = pe.read_json(fit / "fit_freeze.json"), []
    if (fz.get("run_id"), fz.get("kind"), fz.get("completed")) != (pe.RUN_ID, "fit_freeze", True):
        errs.append("fit_freeze identity / completion")
    if (fz.get("spec_sha256"), fz.get("script_sha256"), fz.get("baseline_script_sha256")) != (pe.SPEC_SHA, PE_SHA, PV_SHA):
        errs.append("fit_freeze spec / script hashes differ from the frozen sources")
    if (fz.get("capture_run_sha256"), fz.get("capture_files"), fz.get("capture_runtime_sha256")) != (cap["record_sha256"], rec["files"], rec["placement"]["runtime_sha256"]):
        errs.append("fit_freeze is not bound to this capture")
    if fz.get("param") != pe.PARAM or fz.get("cap_ratio") != pe.CAP_RATIO:
        errs.append("fit_freeze param / cap ratio")
    files, proposals = fz.get("files"), fz.get("proposal_manifests")
    if not isinstance(files, dict) or not isinstance(proposals, dict):
        raise AssertionError("fit_freeze lacks files / proposal_manifests")
    for name, sha in files.items():
        if ".." in Path(name).parts or Path(name).is_absolute():
            errs.append(f"unsafe file name {name!r}")
        else:
            pe.require_hash(fit / name, sha)
    foreign = sorted(set(proposals) - set(EXPECTED_IDS))
    if foreign:
        errs.append(f"foreign proposal identities {foreign}")
    manifests, shas, status = {}, {}, {}
    for cid in EXPECTED_IDS:
        if cid not in proposals:
            status[cid] = "missing"
            continue
        if files.get(f"proposals/{cid}.json") != proposals[cid]:
            errs.append(f"{cid}: proposal hash differs from the listed file hash")
            continue
        man = pe.read_json(fit / "proposals" / f"{cid}.json")
        errs += manifest_errors(man, cid, rec)
        manifests[cid], shas[cid], status[cid] = man, proposals[cid], man.get("status")
    for m in METHODS:
        have = [cid for cid in manifests if cid.startswith(m + "-")]
        if have and len(have) != len(pe.AMPLITUDES):
            errs.append(f"{m}: partial manifest set {have}")
        if (fz.get("methods", {}).get(m, {}).get("candidates") or {}) != {cid: manifests[cid]["status"] for cid in have}:
            errs.append(f"{m}: fit_freeze method status differs from the manifests")
    unique = {}
    for cid in EXPECTED_IDS:
        if status[cid] == "ok":
            unique.setdefault(manifests[cid]["expected_param_sha256"], []).append(cid)
    if unique != fz.get("unique_artifacts"):
        errs.append("unique_artifacts differs from the recomputed duplicate grouping")
    for sha, cids in unique.items():
        for m in METHODS:                                       # the frozen fit records duplicate_of WITHIN one method only
            same = [c for c in cids if c.startswith(m + "-")]
            for cid in same:
                if manifests[cid].get("duplicate_of") != (None if cid == same[0] else same[0]):
                    errs.append(f"{cid}: duplicate_of inconsistent")
    if errs:
        raise AssertionError("capture->fit chain invalid: " + "; ".join(errs[:10]))
    return {"capture": cap, "freeze": fz, "freeze_sha": expect_fit_sha, "fit_dir": fit, "manifests": manifests, "manifest_sha": shas, "status": status, "unique": unique,
            "failures": {cid: manifests[cid].get("failure") for cid in manifests if status[cid] != "ok"}, "_factors": {}}


def load_method_factors(chain: dict, method: str) -> dict:
    """Factors exactly as frozen: file hash from fit_freeze, finite, u32 == FP32(u64), v32 == FP32(v64). No externally supplied factors."""
    if method in chain["_factors"]:
        return chain["_factors"][method]
    from safetensors.torch import load_file
    name = f"{method}_factors.safetensors"
    pe.require_hash(chain["fit_dir"] / name, chain["freeze"]["files"][name])
    f = load_file(str(chain["fit_dir"] / name))
    if set(f) != {"u64", "v64", "u32", "v32"} or f["u64"].dtype != torch.float64 or f["v64"].dtype != torch.float64 or f["u32"].dtype != torch.float32 or f["v32"].dtype != torch.float32:
        raise AssertionError(f"{name}: unexpected tensors / dtypes")
    if not all(bool(torch.isfinite(t).all()) for t in f.values()) or not torch.equal(f["u32"], f["u64"].float()) or not torch.equal(f["v32"], f["v64"].float()):
        raise AssertionError(f"{name}: nonfinite factors or FP32 views differ from the FP64 factors")
    chain["_factors"][method] = f
    return f


# =========================================================================== 2. exact tensor reproduction, one-tensor shard patch, preservation proof
def reproduce_tensor(W, man: dict, factors: dict) -> tuple:
    """Rebuild W_new from the frozen manifest ONLY: stored factor hashes, D = outer(u32, v32) FP32 and its hash, the frozen scale (value == FP32 hex == FP64 hex), the frozen
    pe.apply_scale (separate FP32 multiply, FP32 add, BF16). No bisection, rescaling or refit. Exact frozen hash and exact 4-thread cap facts or an AssertionError."""
    torch.set_num_threads(pe.MAX_THREADS)
    if torch.get_num_threads() != 4:
        raise AssertionError("CPU arithmetic must use exactly 4 torch threads")
    common, scale, cap = man["common"], man["scale"], man["cap"]
    u32, v32 = factors["u32"], factors["v32"]
    if pe.tensor_sha(u32) != common["u32_sha256"] or pe.tensor_sha(v32) != common["v32_sha256"]:
        raise AssertionError("factor raw hashes differ from the frozen manifest")
    D32 = torch.outer(u32, v32)
    if not bool(torch.isfinite(D32).all()) or pe.tensor_sha(D32) != common["d32_sha256"]:
        raise AssertionError("rebuilt D = outer(u32, v32) is nonfinite or differs from the frozen hash")
    s = scale["value"]
    if type(s) is not float or not (0.0 < s <= 1.0) or pe.f32(s) != s or pe.f32_hex(s) != scale["fp32_hex"] or s.hex() != scale["value_hex"]:
        raise AssertionError("frozen scale representations disagree")
    if W.dtype != torch.bfloat16 or pe.tensor_sha(W) != man["source_param_sha256"]:
        raise AssertionError("original target tensor is not the frozen BF16 source tensor")
    Wn = pe.apply_scale(W, D32, s)
    if Wn.dtype != torch.bfloat16 or not bool(torch.isfinite(Wn.float()).all()):
        raise AssertionError("reproduced tensor is not finite BF16")
    sha = pe.tensor_sha(Wn)
    if sha != man["expected_param_sha256"]:
        raise AssertionError("reproduced tensor hash differs from the frozen expected hash")
    chk = pe.independent_cap_check(W, Wn)
    if not chk["within_cap"] or not math.isfinite(chk["actual_norm"]) or chk["changed_values"] < 1:
        raise AssertionError("rounded update violates the strict 1% cap (no tolerance) or changed nothing")
    for k in ("actual_norm", "cap_C", "actual_ratio", "changed_values", "total_values"):
        if chk[k] != cap[k]:
            raise AssertionError(f"cap fact {k}: {chk[k]!r} != frozen {cap[k]!r}")
    return Wn, {"after_raw_sha256": sha, "before_raw_sha256": pe.tensor_sha(W), "cap": chk, "scale": dict(scale), "d32_sha256": common["d32_sha256"], "torch_threads": 4}


def read_st_header(path) -> tuple:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n < 100_000_000:
            raise AssertionError(f"{path}: implausible safetensors header length")
        raw = f.read(n)
    if len(raw) != n:
        raise AssertionError(f"{path}: truncated safetensors header")
    return n, raw, json.loads(raw)


def save_patched_shard(src, dst, name: str, w_new) -> dict:
    """Ordinary copy of the source shard, then ONLY the target tensor's byte range is overwritten (same header, offsets, metadata and every other byte)."""
    n, raw, header = read_st_header(src)
    info = header.get(name)
    if info is None or info.get("dtype") != "BF16" or list(info.get("shape", [])) != list(w_new.shape) or w_new.dtype != torch.bfloat16:
        raise AssertionError(f"{name}: target tensor entry is not BF16 of the replacement shape")
    begin, end = info["data_offsets"]
    payload = w_new.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    if len(payload) != end - begin:
        raise AssertionError("replacement byte length differs from the stored tensor")
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        f.seek(8 + n + begin)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return {"header_bytes": n, "tensor_data_offsets": [begin, end], "payload_bytes": len(payload)}


def _same_range(a, b, start: int, stop: int, chunk: int = 8 * 1024 * 1024) -> bool:
    a.seek(start)
    b.seek(start)
    left = stop - start
    while left > 0:
        step = min(chunk, left)
        if a.read(step) != b.read(step):
            return False
        left -= step
    return True


def compare_shards(src, dst, name: str) -> dict:
    """Proof of immutability: identical header bytes (names, dtypes, shapes, offsets, metadata), identical size, every byte outside the target tensor equal,
    target range different."""
    n1, raw1, h1 = read_st_header(src)
    n2, raw2, _ = read_st_header(dst)
    if n1 != n2 or raw1 != raw2:
        raise AssertionError("shard header differs")
    size = os.path.getsize(src)
    if os.path.getsize(dst) != size:
        raise AssertionError("shard size differs")
    begin, end = h1[name]["data_offsets"]
    lo, hi = 8 + n1 + begin, 8 + n1 + end
    with open(src, "rb") as a, open(dst, "rb") as b:
        if not (_same_range(a, b, 0, lo) and _same_range(a, b, hi, size)):
            raise AssertionError("bytes outside the target tensor differ")
        if _same_range(a, b, lo, hi):
            raise AssertionError("target tensor bytes are unchanged")
    tensors = {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in h1.items() if k != "__metadata__"}
    return {"header_identical": True, "bytes_equal_outside_target": True, "target_changed": True, "n_tensors": len(tensors), "inventory_sha256": pe.sha_json(tensors),
            "metadata_preserved": True, "metadata": h1.get("__metadata__"), "target_byte_range": [lo, hi]}


def verify_dir_files(directory, files: dict, exact: bool = True) -> dict:
    d = Path(directory)
    if d.is_symlink() or not d.is_dir():
        raise AssertionError(f"{d}: not a plain directory")
    if exact and sorted(p.name for p in d.iterdir()) != sorted(files):
        raise AssertionError(f"{d}: file set differs from the manifest")
    out = {}
    for name, rec in files.items():
        p = d / name
        if Path(name).name != name or p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 or p.stat().st_size != rec["bytes"] or pe.file_sha(p) != rec["sha256"]:
            raise AssertionError(f"{p}: missing / symlink / hardlinked (st_nlink != 1) / wrong size or sha256")
        out[name] = rec["sha256"]
    return out


EVAL_SUBDIRS = ("models", "receipts", "derived_manifests", "runs", "validation")


def reject_symlink_ancestry(path, what: str) -> Path:
    """Lexical absolute path; the path itself and EVERY ancestor must not be a symlink (nothing is resolved away)."""
    p = Path(os.path.abspath(path))
    for q in (p, *p.parents):
        if q.is_symlink():
            raise AssertionError(f"{what}: {q} is a symlink; symlinked ancestry is refused (give the real path)")
    return p


def check_destination(source_dir, eval_root, names) -> None:
    """Source-preservation contract for the WHOLE eval root, run BEFORE any mkdir / receipt / output write (a failure here never writes a receipt):
    no symlinked source or eval ancestry, containment refused in either direction, eval subdirectories (if present) are real directories,
    every manifest-pinned source file is a plain single-link regular file."""
    src, root = reject_symlink_ancestry(source_dir, "source"), reject_symlink_ancestry(eval_root, "eval root")
    if not src.is_dir():
        raise AssertionError(f"source {src} is not a directory")
    if root.exists() and not root.is_dir():
        raise AssertionError(f"eval root {root} is not a directory")
    if root == src or src in root.parents or root in src.parents:
        raise AssertionError("source and eval root must be disjoint (containment in either direction is refused)")
    for sub in EVAL_SUBDIRS:
        d = root / sub
        if d.is_symlink() or (d.exists() and not d.is_dir()):
            raise AssertionError(f"eval subdirectory {d} is a symlink or not a directory")
    for n in names:
        f = src / n
        if Path(n).name != n or f.is_symlink() or not f.is_file() or f.stat().st_nlink != 1:
            raise AssertionError(f"source file {n}: missing / symlink / hardlinked (st_nlink != 1)")


def check_output_dir(source_dir, out_dir, names) -> None:
    src, out = Path(source_dir).resolve(strict=True), Path(out_dir)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out}: output already exists")
    reject_symlink_ancestry(out, "output")
    target = out.parent.resolve() / out.name
    if target == src or src in target.parents or target in src.parents:
        raise AssertionError("source and output directories must be disjoint")
    for n in names:
        if (src / n).is_symlink():
            raise AssertionError(f"source file {n} is a symlink")


def check_chain_grouping(chain: dict) -> None:
    """The supplied unique-artifact grouping must equal the grouping recomputed from the frozen ok manifests. Never repaired or regrouped here."""
    recomputed = {}
    for cid in EXPECTED_IDS:
        if chain["status"][cid] == "ok":
            recomputed.setdefault(chain["manifests"][cid]["expected_param_sha256"], []).append(cid)
    if recomputed != chain["unique"]:
        raise AssertionError("unique-artifact grouping differs from the frozen manifests' expected tensor hashes (inconsistent chain; never regrouped or repaired)")


def read_target(source_dir, shard: str):
    from safetensors import safe_open
    with safe_open(str(Path(source_dir) / shard), framework="pt", device="cpu") as f:
        return f.get_tensor(PARAM)


def ancestry(chain: dict, plan: dict, aliases: list = None) -> dict:
    cap = chain["capture"]
    out = {"spec_sha256": pe.SPEC_SHA, "handoff_sha256": HANDOFF_SHA, "process_edit_sha256": PE_SHA, "process_verifier_sha256": PV_SHA, "companion_sha256": pe.file_sha(__file__),
           "capture_run_sha256": cap["record_sha256"], "fit_freeze_sha256": chain["freeze_sha"], "capture_runtime_sha256": cap["record"]["placement"]["runtime_sha256"],
           "baseline_plan_sha256": pe.BASELINE_PLAN_SHA, "baseline_run_sha256": pe.BASELINE_RUN_SHA, "original_manifest_sha256": pe.sha_json(plan["model_manifest"]),
           "original_files_sha256": plan["model_files_sha256"]}
    if aliases is not None:
        out["proposal_manifests"] = {cid: chain["manifest_sha"][cid] for cid in aliases}
        out["factors_files"] = {m: chain["freeze"]["files"][f"{m}_factors.safetensors"] for m in sorted({c.split('-')[0] for c in aliases})}
    return out


def build_derived_manifest(plan: dict, out_files: dict, art: str, shard: str) -> dict:
    orig = plan["model_manifest"]
    return {"repo": orig["repo"], "revision": orig["revision"], "files": out_files, "model_calls": 0, "derived": True, "label": DERIVED_LABEL,
            "ancestry_manifest_sha256": pe.sha_json(orig), "artifact_param_sha256": art, "param": PARAM, "modified_shard": shard, "license_status": orig.get("license_status")}


def materialize_artifact(chain: dict, plan: dict, source_dir, L: Layout, art: str, aliases: list, verifier=None) -> dict:
    """One unique artifact, CPU only, sequential. A reproduction / preservation failure writes a FAILED receipt and stops that identity (the manifest is never repaired)."""
    manifest = plan["model_manifest"]
    files = manifest["files"]
    check_destination(source_dir, L.root, files)                           # BEFORE any directory creation or receipt (an unsafe destination never gets a failed receipt)
    if chain["unique"].get(art) != list(aliases):
        raise AssertionError(f"{art}: aliases differ from the frozen unique-artifact grouping")
    for p in (L.model(art), L.receipt(art), L.derived(art)):
        if p.exists() or p.is_symlink():
            raise FileExistsError(f"{p} exists; materialization never overwrites")
    receipt = {"run_id": RUN_ID, "kind": "materialization_receipt", "status": "failed", "artifact_sha256": art, "aliases": list(aliases), "label": DERIVED_LABEL,
               "ancestry": ancestry(chain, plan, aliases), "license_note": LICENSE_NOTE, "created_unix": time.time()}
    try:
        torch.set_num_threads(pe.MAX_THREADS)
        before = verify_dir_files(source_dir, files, exact=False)
        if verifier is not None:
            verifier(source_dir, manifest)
        check_output_dir(source_dir, L.model(art), files)
        shard = pe.read_json(Path(source_dir) / INDEX_NAME)["weight_map"][PARAM]
        if not isinstance(shard, str) or Path(shard).name != shard or shard not in files or not shard.endswith(".safetensors"):
            raise AssertionError(f"index-selected shard {shard!r} is not a pinned plain .safetensors filename of the manifest")
        W = read_target(source_dir, shard)
        if pe.tensor_sha(W) != chain["capture"]["record"]["model"]["w_sha256"]:
            raise AssertionError("original target tensor differs from the captured tensor")
        nw = None
        facts = {}
        for cid in aliases:
            man = chain["manifests"][cid]
            Wn, facts[cid] = reproduce_tensor(W, man, load_method_factors(chain, man["method"]))
            if pe.tensor_sha(Wn) != art:
                raise AssertionError(f"{cid}: alias does not reproduce the shared artifact hash")
            nw = Wn if nw is None else nw
        L.model(art).parent.mkdir(parents=True, exist_ok=True)
        L.model(art).mkdir()
        for name in sorted(files):                                         # ordinary sequential copies, never hardlinks
            if name != shard:
                shutil.copyfile(Path(source_dir) / name, L.model(art) / name)
        patch = save_patched_shard(Path(source_dir) / shard, L.model(art) / shard, PARAM, nw)
        proof = compare_shards(Path(source_dir) / shard, L.model(art) / shard, PARAM)
        out_files = {}
        for name in sorted(files):
            p = L.model(art) / name
            st = p.stat()
            if p.is_symlink() or not p.is_file() or st.st_nlink != 1 or os.path.samefile(p, Path(source_dir) / name):
                raise AssertionError(f"{name}: output is a link / alias of the source")
            out_files[name] = {"bytes": st.st_size, "sha256": pe.file_sha(p)}
            if name != shard and out_files[name]["sha256"] != before[name]:
                raise AssertionError(f"{name}: copied file differs from the source")
        if out_files[shard]["sha256"] == before[shard]:
            raise AssertionError("modified shard is identical to the source shard")
        from safetensors import safe_open
        with safe_open(str(L.model(art) / shard), framework="pt", device="cpu") as f:           # independent re-read of the saved shard
            saved = f.get_tensor(PARAM)
            with safe_open(str(Path(source_dir) / shard), framework="pt", device="cpu") as g:
                if set(f.keys()) != set(g.keys()) or f.metadata() != g.metadata():
                    raise AssertionError("saved shard tensor names / metadata differ from the source shard")
        if pe.tensor_sha(saved) != art or saved.dtype != torch.bfloat16 or not bool(torch.isfinite(saved.float()).all()):
            raise AssertionError("re-read target tensor differs from the frozen artifact hash")
        verify_dir_files(L.model(art), out_files, exact=True)
        derived = build_derived_manifest(plan, out_files, art, shard)
        derived_sha = pe.write_json(L.derived(art), derived)
        if verify_dir_files(source_dir, files, exact=False) != before:
            raise AssertionError("original source files changed during materialization")
        if verifier is not None:
            verifier(source_dir, manifest)
        receipt.update(status="ok", model_dir=str(L.model(art)), derived_manifest_sha256=derived_sha, modified_shard=shard,
                       target={"param": PARAM, "before_raw_sha256": facts[aliases[0]]["before_raw_sha256"], "after_raw_sha256": art, "shape": list(saved.shape), "dtype": "bfloat16",
                               "cap": facts[aliases[0]]["cap"], "per_alias": facts},
                       output_files=out_files, source_files_sha256=before, shard_patch=patch, preservation_proof=proof, torch_threads=4, hardlinks=False, finished_unix=time.time())
    except Exception as exc:                                              # noqa: BLE001 -- preserved as a failed receipt, the identity stops here
        receipt.update(status="failed", error=repr(exc), finished_unix=time.time())
        receipt = pe.scrub_failed(receipt)
    pe.write_json(L.receipt(art), receipt)
    return receipt


# =========================================================================== 3. seal the collection
def validate_receipt_binding(receipt: dict, chain: dict, plan: dict, art: str, aliases: list) -> None:
    anc = ancestry(chain, plan, aliases)
    if (receipt.get("run_id"), receipt.get("kind"), receipt.get("artifact_sha256"), receipt.get("aliases")) != (RUN_ID, "materialization_receipt", art, list(aliases)):
        raise AssertionError(f"{art}: receipt identity differs")
    if receipt.get("ancestry") != anc:
        raise AssertionError(f"{art}: receipt ancestry differs from the verified chain / this companion")


def seal_collection(chain: dict, plan: dict, L: Layout, verify_model_files: bool = True) -> dict:
    """Bind all six intended identities, every proposal status and every materialization receipt before any native outcome exists. Refuses an incomplete,
    foreign or already-evaluated directory."""
    if L.collection.exists():
        raise FileExistsError("collection already sealed")
    for later in (L.root / "runs", L.root / "validation", L.summary, L.final):
        if later.exists():
            raise AssertionError(f"{later.name} already exists: native outcomes must not precede sealing")
    check_chain_grouping(chain)                                            # explicit assertion instead of an incidental KeyError; the grouping is never repaired
    unique = chain["unique"]
    for sub, suffix in (("models", ""), ("receipts", ".json"), ("derived_manifests", ".json")):
        d = L.root / sub
        if d.exists():
            for p in d.iterdir():
                stem = p.name[:-len(suffix)] if suffix else p.name
                if stem not in unique:
                    raise AssertionError(f"foreign entry {sub}/{p.name}: not one of the frozen unique artifacts")
    artifacts, identities = {}, {}
    for art, aliases in unique.items():
        rp = L.receipt(art)
        if not rp.is_file():
            raise AssertionError(f"{art}: no materialization receipt; every available artifact must be materialized before sealing")
        receipt = pe.read_json(rp)
        validate_receipt_binding(receipt, chain, plan, art, aliases)
        entry = {"aliases": list(aliases), "status": "materialized" if receipt["status"] == "ok" else "materialization_failed", "receipt_sha256": pe.file_sha(rp)}
        if receipt["status"] == "ok":
            dp = L.derived(art)
            derived = pe.read_json(dp)
            if pe.file_sha(dp) != receipt["derived_manifest_sha256"] or derived.get("artifact_param_sha256") != art or derived.get("files") != receipt["output_files"]:
                raise AssertionError(f"{art}: derived manifest differs from the receipt")
            if verify_model_files:
                verify_dir_files(L.model(art), derived["files"], exact=True)
            entry.update(derived_manifest_sha256=receipt["derived_manifest_sha256"], model_files={n: v["sha256"] for n, v in receipt["output_files"].items()},
                         actual_norm=receipt["target"]["cap"]["actual_norm"], changed_values=receipt["target"]["cap"]["changed_values"])
        else:
            entry["error"] = receipt.get("error")
        artifacts[art] = entry
    for cid in EXPECTED_IDS:
        st = chain["status"][cid]
        rec = {"method": cid.split("-")[0], "amplitude": AMP_OF[cid], "fit_status": st, "manifest_sha256": chain["manifest_sha"].get(cid)}
        if st == "ok":
            art = chain["manifests"][cid]["expected_param_sha256"]
            if art not in unique or cid not in unique[art]:
                raise AssertionError(f"{cid}: its frozen artifact hash is not a member of the unique-artifact grouping")
            rec.update(artifact_sha256=art, shares_artifact_with=[c for c in unique[art] if c != cid])
        else:
            rec["failure"] = chain["failures"].get(cid) or "no manifest (method fit failed): inconclusive, never a zero comparator"
        identities[cid] = rec
    coll = {"run_id": RUN_ID, "kind": "artifact_collection", "spec_sha256": pe.SPEC_SHA, "handoff_sha256": HANDOFF_SHA, "companion_sha256": pe.file_sha(__file__),
            "process_edit_sha256": PE_SHA, "process_verifier_sha256": PV_SHA, "fit_freeze_sha256": chain["freeze_sha"], "capture_run_sha256": chain["capture"]["record_sha256"],
            "capture_runtime_sha256": chain["capture"]["record"]["placement"]["runtime_sha256"], "request_plan_sha256": pe.BASELINE_PLAN_SHA,
            "baseline_run_sha256": pe.BASELINE_RUN_SHA, "identities": identities, "artifacts": artifacts, "sealed_unix": time.time(), "license_note": LICENSE_NOTE}
    return coll


def load_collection(L: Layout, expect_sha: str, chain: dict) -> dict:
    """run-dev / validate / summarize refuse anything but the exact sealed collection of THIS chain and THIS companion source."""
    if not L.collection.is_file():
        raise AssertionError("no sealed artifact collection: run seal-artifacts first")
    pe.require_hash(L.collection, expect_sha)
    coll = pe.read_json(L.collection)
    if (coll.get("run_id"), coll.get("kind"), coll.get("companion_sha256")) != (RUN_ID, "artifact_collection", pe.file_sha(__file__)):
        raise AssertionError("collection is not a sealed collection of this companion source")
    if (coll.get("fit_freeze_sha256"), coll.get("capture_run_sha256"), coll.get("capture_runtime_sha256"), coll.get("request_plan_sha256")) != \
            (chain["freeze_sha"], chain["capture"]["record_sha256"], chain["capture"]["record"]["placement"]["runtime_sha256"], pe.BASELINE_PLAN_SHA):
        raise AssertionError("collection is not bound to this capture / fit / request plan")
    if {a: e["aliases"] for a, e in coll["artifacts"].items()} != chain["unique"] or set(coll["identities"]) != set(EXPECTED_IDS):
        raise AssertionError("collection identities / artifacts differ from the frozen fit")
    return coll


# =========================================================================== 4. derived loader view, runtime, X, loaded-target proofs
def make_loader_view(plan: dict, derived_manifest: dict, derived_manifest_sha: str) -> tuple:
    """PRIVATE in-memory copy of the original plan whose ONLY changed keys are model_manifest / model_files_sha256 / model_manifest_sha256 (pointing at the DERIVED manifest).
    The original plan object and file are never modified; the token plan and request-plan hash are preserved."""
    view = copy.deepcopy(plan)
    derived_map = {n: v["sha256"] for n, v in derived_manifest["files"].items()}
    view["model_manifest"], view["model_files_sha256"], view["model_manifest_sha256"] = copy.deepcopy(derived_manifest), derived_map, derived_manifest_sha
    rest_a = pe.sha_json({k: v for k, v in plan.items() if k not in LOADER_KEYS})
    rest_b = pe.sha_json({k: v for k, v in view.items() if k not in LOADER_KEYS})
    if rest_a != rest_b or set(plan) != set(view):
        raise AssertionError("loader view changes a plan field other than the three manifest keys")
    rel = {"kind": "derived_loader_view", "request_plan_sha256": pe.BASELINE_PLAN_SHA, "changed_keys": list(LOADER_KEYS), "other_plan_fields_sha256": rest_a,
           "original_manifest_sha256": plan.get("model_manifest_sha256"), "original_files_map_sha256": pe.sha_json(plan.get("model_files_sha256")),
           "derived_manifest_sha256": derived_manifest_sha, "derived_files_map_sha256": pe.sha_json(derived_map),
           "note": "in-memory loader view only; the original plan on disk is untouched and the derived manifest is NOT an original manifest"}
    return view, rel


def check_runtime_equals_capture(rt: dict, capture_rt: dict, derived_map: dict) -> dict:
    """Every recorded runtime field must equal the successful capture runtime; ONLY model_files_sha256 may differ and it must equal the verified derived map."""
    diff = sorted(k for k in set(rt) | set(capture_rt) if rt.get(k) != capture_rt.get(k))
    extra = [k for k in diff if k != "model_files_sha256"]
    if extra:
        raise AssertionError(f"runtime differs from the capture runtime in {extra} (only model_files_sha256 may differ)")
    if rt.get("model_files_sha256") != derived_map:
        raise AssertionError("runtime model_files_sha256 differs from the independently verified derived map")
    if diff != ["model_files_sha256"]:
        raise AssertionError("edited model files cannot have the original file hash map")
    return {"capture_runtime_sha256": pe.sha_json(capture_rt), "runtime_sha256": pe.sha_json(rt), "differs_only_in": diff,
            "original_model_files_sha256": capture_rt.get("model_files_sha256"), "derived_model_files_sha256": derived_map}


def compare_x_rows(rows: list, x, cap_rows: list, cap_x) -> dict:
    """ALL tag rows: identity (trajectory, step, tag position, input hash) in order and raw BF16 X values (bit-exact via int16 views)."""
    ident = lambda r: (r["trajectory_id"], r["step_index"], r["tag_position"], r["input_sha256"])  # noqa: E731
    identity_equal = [ident(r) for r in rows] == [ident(r) for r in cap_rows]
    shape_ok = tuple(x.shape) == tuple(cap_x.shape) and x.dtype == cap_x.dtype == torch.bfloat16
    bad = []
    if identity_equal and shape_ok:
        diff = (x.contiguous().view(torch.int16) != cap_x.contiguous().view(torch.int16)).any(dim=1)
        bad = [int(i) for i in diff.nonzero().flatten()[:20]]
        n_bad = int(diff.sum())
    else:
        n_bad = None
    return {"equal": bool(identity_equal and shape_ok and n_bad == 0), "identity_equal": identity_equal, "shape_ok": shape_ok, "n_rows": len(rows), "n_mismatch_rows": n_bad,
            "first_mismatch_rows": bad, "x_sha256": pe.tensor_sha(x), "capture_x_sha256": pe.tensor_sha(cap_x)}


def verify_loaded_target(weight, art: str) -> str:
    sha = pe.tensor_sha(weight.detach().to("cpu", copy=True))
    if sha != art:
        raise AssertionError("loaded down_proj tensor raw hash differs from the approved artifact")
    return sha


def execute_dev_passes(plan: dict, score_fn, row_fn, observer, model, check_fn=None) -> dict:
    """283 primary forwards with the read-only X/h observer, hooks removed and proven absent, THEN the repeat trajectories (no hooks). Labels never enter score_fn."""
    rows, x, h = pe.capture_pass(pv.trajectories(plan), score_fn, row_fn, observer, "primary", check_fn)
    observer.remove()
    pe.assert_no_hooks(model)
    repeat = pe.plain_pass(pv.repeat_trajectories(plan), score_fn, row_fn, "repeat")
    return {"primary": rows, "x": x, "h": h, "repeat": repeat, "hooks_absent_after": True}


def strip_row_id(rows: list) -> list:
    return [{k: v for k, v in r.items() if k != "row_id"} for r in rows]


def validate_dev_outputs(view: dict, plan_sha: str, primary: list, repeat: list, cap_rows: list = None) -> dict:
    """Complete expected keys IN ORDER, own-primary exact repeats, score arithmetic / labels / identities (pv.validate_raw), no unknown or post-first-error rows."""
    errs = []
    expected = [(t["trajectory_id"], j) for t in pv.trajectories(view) for j in range(len(t["known_labels"]))]
    expected_rep = [(t["trajectory_id"], j) for t in pv.repeat_trajectories(view) for j in range(len(t["known_labels"]))]
    if [(r.get("trajectory_id"), r.get("step_index")) for r in primary] != expected:
        errs.append("primary keys / order differ from the frozen plan")
    if [(r.get("trajectory_id"), r.get("step_index")) for r in repeat] != expected_rep:
        errs.append("repeat keys / order differ from the frozen repeat plan")
    integrity = {"passed": False, "errors": ["not run"]}
    try:
        integrity = pv.validate_raw(view, plan_sha, primary, repeat)
    except Exception as exc:                                              # noqa: BLE001
        errs.append(f"raw validation raised {exc!r}")
    if not integrity.get("passed"):
        errs.append("pv.validate_raw failed: " + "; ".join(integrity.get("errors", [])[:5]))
    if cap_rows is not None and [(r.get("trajectory_id"), r.get("step_index"), r.get("tag_position"), r.get("input_sha256")) for r in primary] != \
            [(r["trajectory_id"], r["step_index"], r["tag_position"], r["input_sha256"]) for r in cap_rows]:
        errs.append("primary rows do not join the accepted capture rows")
    return {"passed": not errs, "errors": errs, "integrity": integrity, "counts": {"primary": len(primary), "repeat": len(repeat)}}


# =========================================================================== 5. metrics, diagnostics, selection
def artifact_metrics(primary: list) -> dict:
    m = pv.metrics(primary)
    ba = pe.exact_ba(m["false_positive"], m["false_negative"], m["known_positive"], m["known_negative"])
    return {**m, "fp": m["false_positive"], "fn": m["false_negative"], "exact_ba": str(ba), "eligibility": pe.dev_eligible(m["false_positive"], m["false_negative"], m["known_positive"], m["known_negative"])}


def prediction_diagnostics(native, predicted) -> dict:
    """Measured agreement of the actual native margins with a frozen surrogate prediction: NOT a criterion and not a selection proxy."""
    err = native - predicted
    return {**pe.error_stats(err), "sign_disagreements": int(((native > 0) != (predicted > 0)).sum()), "n": int(native.numel())}


def method_candidates(method: str, artifacts: list) -> list:
    """One candidate per unique artifact that carries this method (aliases within a method count ONCE; the smallest amplitude identity represents it)."""
    out = []
    for a in artifacts:
        amps = [AMP_OF[c] for c in a["aliases"] if c.startswith(method + "-")]
        if amps and a["valid"]:
            out.append({"id": a["artifact_sha256"], "fp": a["fp"], "fn": a["fn"], "actual_norm": a["actual_norm"], "amplitude": min(amps),
                        "identities": [c for c in a["aliases"] if c.startswith(method + "-")]})
    return out


def method_outcome(method: str, candidates: list, chain_status: dict, integrity_failed: list) -> dict:
    """Per-method family decision with the frozen eligibility and ordering. No eligible candidate CLOSES the fixed family; fit failures are inconclusive."""
    ids = [c for c in EXPECTED_IDS if c.startswith(method + "-")]
    if all(chain_status[c] == "missing" for c in ids):
        return {"status": "INCONCLUSIVE_FIT_FAILURE", "selected": None, "note": "no manifests: recorded fit failure, never a valid poor comparator"}
    failed_proposals = [c for c in ids if chain_status[c] == "failed"]
    failed_ids = sorted(set(failed_proposals) | {c for f in integrity_failed for c in f.get("aliases", []) if c.startswith(method + "-")})
    complete = not failed_proposals and not integrity_failed                  # every fixed identity produced a valid, validated native result
    out = {"integrity_failures_retained": integrity_failed, "n_candidates": len(candidates), "failed_proposals": failed_proposals, "failed_identities": failed_ids,
           "family_complete": complete}
    sel = pe.select_candidate(candidates)
    if sel is not None:
        out.update(status="ELIGIBLE_SELECTED", selected=sel)
        if not complete:
            out["note"] = ("eligibility of this valid artifact is reported, but the full-family ranking is INCOMPLETE: failed identities " + ", ".join(failed_ids) +
                           " were not evaluated; they are not evidence of a poor comparator and are never replaced")
    else:
        best = min(candidates, key=lambda c: (-pe.exact_ba(c["fp"], c["fn"]), c["fp"], c["fn"], c["actual_norm"], c["amplitude"]), default=None)
        if not candidates:
            status = "INCONCLUSIVE_NO_VALID_CANDIDATE"
        elif complete:
            status = "FAMILY_CLOSED_NO_ELIGIBLE"                              # fully evaluated negative family
        else:
            status = "NO_ELIGIBLE_AMONG_VALID_FAMILY_INCOMPLETE"             # technically incomplete / inconclusive, NOT a complete negative
        out.update(status=status, selected=None, descriptive_best_valid=best,
                   note="descriptive only: not eligible, no matched-method claim, no automatic confirmation" +
                        ("" if complete else "; family technically incomplete (failed identities " + ", ".join(failed_ids) + "): inconclusive, not a complete negative and not a poor comparator"))
    return out


def decide(agent: dict, control: dict) -> dict:
    """The confirmation boundary. This companion never opens CONF; a final-program manifest needs BOTH methods eligible on DISTINCT artifacts."""
    if agent["status"] != "ELIGIBLE_SELECTED":
        return {"decision": "STOP_BEFORE_CONFIRMATION", "reason": f"agent family: {agent['status']}", "final_program_manifest": False}
    if control["status"] != "ELIGIBLE_SELECTED":
        return {"decision": "AGENT_ELIGIBLE_CONTROL_NOT_ELIGIBLE", "reason": f"control family: {control['status']}; no matched-method claim, confirmation not opened automatically",
                "final_program_manifest": False}
    if agent["selected"]["id"] == control["selected"]["id"]:
        return {"decision": "SHARED_ARTIFACT_NOT_INDEPENDENT", "reason": "agent and control selections resolve to the same tensor artifact; not independent evidence", "final_program_manifest": False}
    incomplete = [m for m, o in (("agent", agent), ("control", control)) if o.get("family_complete") is False]
    reason = "both fixed families have an eligible selection; confirmation remains closed until explicit authorization"
    if incomplete:
        reason += f"; DISCLOSURE: full-family ranking is incomplete for {incomplete} (failed identities retained, never replaced)"
    return {"decision": "BOTH_ELIGIBLE_FOR_ASTRA_ROOT_REVIEW", "reason": reason, "final_program_manifest": True, "incomplete_families": incomplete}


# =========================================================================== 6. phase commands
def chain_from_args(a) -> dict:
    return verify_chain(a.fit_run_dir, a.expect_capture_run_sha256, a.expect_fit_freeze_sha256)


def do_materialize(a) -> int:
    torch.set_num_threads(pe.MAX_THREADS)
    chain = chain_from_args(a)
    base = pe.load_baseline(pv, a.baseline_dir)
    plan, L = base["plan"], Layout(a.eval_dir)
    if L.collection.exists():
        raise FileExistsError("collection already sealed")
    if pv.verify_model(a.model_dir, plan["model_manifest"]) != plan["model_files_sha256"]:
        raise AssertionError("original model differs from the frozen manifest")
    targets = sorted(chain["unique"]) if not a.artifact_sha256 else list(a.artifact_sha256)
    bad = [t for t in targets if t not in chain["unique"]]
    if bad:
        raise AssertionError(f"not frozen unique artifacts: {bad}")
    needed = sum(v["bytes"] for v in plan["model_manifest"]["files"].values())
    check_chain_grouping(chain)
    check_destination(a.model_dir, a.eval_dir, plan["model_manifest"]["files"])             # BEFORE the eval root (or anything in it) is created
    Path(a.eval_dir).mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(a.eval_dir).free < needed * len(targets) + (1 << 30):
        raise AssertionError("insufficient free disk for the requested materializations")
    rc = 0
    for art in targets:
        receipt = materialize_artifact(chain, plan, a.model_dir, L, art, chain["unique"][art], verifier=pv.verify_model)
        emit("materialized", artifact_sha256=art, aliases=chain["unique"][art], status=receipt["status"], error=receipt.get("error"))
        rc = rc or (0 if receipt["status"] == "ok" else 2)
    return rc


def do_seal(a) -> int:
    torch.set_num_threads(pe.MAX_THREADS)
    chain = chain_from_args(a)
    plan = pe.load_baseline(pv, a.baseline_dir)["plan"]
    L = Layout(a.eval_dir)
    coll = seal_collection(chain, plan, L)
    sha = pe.write_json(L.collection, coll)
    emit("sealed", collection_sha256=sha, identities={c: v["fit_status"] for c, v in coll["identities"].items()}, artifacts={k: v["status"] for k, v in coll["artifacts"].items()})
    return 0


def do_run_dev(a) -> int:
    chain = chain_from_args(a)
    base = pe.load_baseline(pv, a.baseline_dir)
    plan, L = base["plan"], Layout(a.eval_dir)
    check_destination(a.model_dir, a.eval_dir, plan["model_manifest"]["files"])
    coll = load_collection(L, a.expect_collection_sha256, chain)
    art = a.artifact_sha256
    entry = coll["artifacts"].get(art)
    if entry is None or entry["status"] != "materialized":
        raise AssertionError("artifact is not a materialized member of the sealed collection")
    run = L.run(art)
    if run.exists():
        raise FileExistsError(f"{run} exists; no overwrite or in-place retry")
    derived = pe.read_json(L.derived(art))
    derived_sha = pe.file_sha(L.derived(art))
    if derived_sha != entry["derived_manifest_sha256"]:
        raise AssertionError("derived manifest differs from the sealed collection")
    run.mkdir(parents=True)
    cap = chain["capture"]
    rec = {"run_id": RUN_ID, "kind": "native_dev_run", "completed": False, "artifact_sha256": art, "aliases": entry["aliases"], "collection_sha256": a.expect_collection_sha256,
           "request_plan_sha256": pe.BASELINE_PLAN_SHA, "derived_manifest_sha256": derived_sha, "companion_sha256": pe.file_sha(__file__), "process_edit_sha256": PE_SHA,
           "process_verifier_sha256": PV_SHA, "forwards": {"primary": 283, "repeat": 16}, "license_note": LICENSE_NOTE, "created_unix": time.time()}
    observer = None
    streams = []
    try:
        orig_before = pv.verify_model(a.model_dir, plan["model_manifest"])
        if orig_before != plan["model_files_sha256"]:
            raise AssertionError("original model differs from the frozen manifest")
        verify_dir_files(L.model(art), derived["files"], exact=True)
        view, rel = make_loader_view(plan, derived, derived_sha)
        rec["loader_view"] = rel
        model, tokenizer, tch, rt, load_seconds = pv.load_native(SimpleNamespace(model_dir=str(L.model(art))), view)
        rec.update(runtime=rt, load_seconds=load_seconds)
        rec["runtime_proof"] = check_runtime_equals_capture(rt, cap["record"]["runtime"], view["model_files_sha256"])
        rec["loaded_target_sha256"] = verify_loaded_target(model.get_submodule(PARAM_MODULE).weight, art)
        card = pv.read_card(Path(L.model(art)) / "README.md")
        labels = view["tokenizer"]["label_ids_minus_plus"]
        score = lambda t: pv.selected_logits(model, t["input_ids"], t["tag_positions"], labels, tch)  # noqa: E731
        sinks = {phase: (run / f"development_{phase}.jsonl").open("x", encoding="utf-8", newline="\n") for phase in ("primary", "repeat")}
        streams.extend(sinks.values())

        def row_fn(t, lg, phase):                                          # raw rows are streamed as produced (kept even if a later gate fails)
            rows = pv.step_records(t, lg, pe.BASELINE_PLAN_SHA, view["model_manifest_sha256"], phase)
            for r in rows:
                sinks[phase].write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            sinks[phase].flush()
            return rows

        def check(t):
            row = {"id": t["source_id"], "problem": t["problem"], "steps": t["known_steps"], "label": t["source_label"]}
            native = pv.format_row(tokenizer, card, row, view["tokenizer"]["tag_id"], view["max_context"])
            if any(native[k] != t[k] for k in ("input_ids", "input_sha256", "native_text_sha256", "tag_positions", "tag_boundary_proof", "known_labels", "step_text_sha256")):
                raise AssertionError("native re-tokenization differs from the frozen selected trajectory")

        tch.cuda.reset_peak_memory_stats()
        observer = pe.Observer(LAYER)
        observer.install(model)
        started = time.monotonic()
        out = execute_dev_passes(view, score, row_fn, observer, model, check)
        tch.cuda.synchronize()
        rec.update(hooks_absent_after=out["hooks_absent_after"], cost={"total_seconds": time.monotonic() - started, "peak_gpu_allocated_bytes": tch.cuda.max_memory_allocated(),
                                                                         "peak_gpu_reserved_bytes": tch.cuda.max_memory_reserved(), "peak_rss_bytes": pe.rss_bytes()})
        from safetensors.torch import save_file
        save_file({"x": out["x"].contiguous(), "h": out["h"].contiguous()}, str(run / "observed_x.safetensors"), metadata={"run_id": RUN_ID, "kind": "observed_x"})
        for s in streams:
            s.close()
        cap_rows = cap["rows"]
        primary, repeat = strip_row_id(out["primary"]), strip_row_id(out["repeat"])
        rec["all_x"] = compare_x_rows(out["primary"], out["x"], cap_rows, cap["tensors"]["x"])
        rec["integrity"] = validate_dev_outputs(view, pe.BASELINE_PLAN_SHA, primary, repeat, cap_rows)
        rec["source_unchanged"] = bool(pv.verify_model(a.model_dir, plan["model_manifest"]) == plan["model_files_sha256"] == orig_before
                                       and pv.verify_model(L.model(art), view["model_manifest"]) == view["model_files_sha256"])
        rec["files"] = {n: pe.file_sha(run / n) for n in ("development_primary.jsonl", "development_repeat.jsonl", "observed_x.safetensors")}
        rec["completed"] = bool(rec["all_x"]["equal"] and rec["integrity"]["passed"] and rec["source_unchanged"] and rec["hooks_absent_after"])
        if not rec["completed"]:
            rec["error"] = "a native DEV gate failed (all-X equality / raw integrity / source preservation); raw outputs retained"
    except BaseException as exc:
        rec["error"] = repr(exc)
        raise
    finally:
        if observer is not None:
            observer.remove()
        for s in streams:
            if not s.closed:
                s.close()
        rec["finished_unix"] = time.time()
        pe.write_json(run / "development_run.json", pe.scrub_failed(rec) if not rec.get("completed") else rec)
    emit("native_dev_done", artifact_sha256=art, completed=rec["completed"])
    return 0 if rec["completed"] else 2


def validate_run(chain: dict, plan: dict, coll: dict, L: Layout, art: str, expect_collection_sha: str) -> dict:
    errs, entry = [], coll["artifacts"].get(art)
    out = {"run_id": RUN_ID, "kind": "native_dev_validation", "artifact_sha256": art, "aliases": entry["aliases"] if entry else None, "collection_sha256": expect_collection_sha,
           "valid": False, "errors": errs}
    try:
        if entry is None or entry["status"] != "materialized":
            raise AssertionError("not a materialized member of the sealed collection")
        receipt = pe.read_json(L.receipt(art))
        validate_receipt_binding(receipt, chain, plan, art, entry["aliases"])
        if receipt["status"] != "ok" or pe.file_sha(L.receipt(art)) != entry["receipt_sha256"] or receipt["target"]["cap"]["within_cap"] is not True or receipt["target"]["cap"]["changed_values"] < 1:
            errs.append("receipt is not an ok, within-cap, changed-value one-tensor receipt of the sealed collection")
        derived = pe.read_json(L.derived(art))
        if pe.file_sha(L.derived(art)) != entry["derived_manifest_sha256"]:
            errs.append("derived manifest differs from the collection")
        verify_dir_files(L.model(art), derived["files"], exact=True)
        run = L.run(art)
        rr = pe.read_json(run / "development_run.json")
        out.update(development_run_sha256=pe.file_sha(run / "development_run.json"), receipt_sha256=entry["receipt_sha256"], derived_manifest_sha256=entry["derived_manifest_sha256"])
        want = {"run_id": RUN_ID, "kind": "native_dev_run", "completed": True, "artifact_sha256": art, "collection_sha256": expect_collection_sha, "request_plan_sha256": pe.BASELINE_PLAN_SHA,
                "derived_manifest_sha256": entry["derived_manifest_sha256"], "companion_sha256": pe.file_sha(__file__), "loaded_target_sha256": art, "hooks_absent_after": True,
                "source_unchanged": True}
        for k, v in want.items():
            if rr.get(k) != v:
                errs.append(f"run record {k}: {rr.get(k)!r} != {v!r}")
        if rr.get("error"):
            errs.append(f"run record error: {rr['error']}")
        for n, sha in (rr.get("files") or {}).items():
            pe.require_hash(run / n, sha)
        if set(rr.get("files") or {}) != {"development_primary.jsonl", "development_repeat.jsonl", "observed_x.safetensors"}:
            errs.append("run file set incomplete")
        view, rel = make_loader_view(plan, derived, entry["derived_manifest_sha256"])
        if rr.get("loader_view") != rel:
            errs.append("loader-view relationship differs")
        primary, repeat = pe.read_jsonl(run / "development_primary.jsonl"), pe.read_jsonl(run / "development_repeat.jsonl")
        v = validate_dev_outputs(view, pe.BASELINE_PLAN_SHA, primary, repeat, chain["capture"]["rows"])
        out["raw"] = {k: v[k] for k in ("passed", "counts")}
        errs += v["errors"]
        from safetensors.torch import load_file
        obs = load_file(str(run / "observed_x.safetensors"))
        xr = compare_x_rows(primary, obs["x"], chain["capture"]["rows"], chain["capture"]["tensors"]["x"])
        out["all_x"] = {k: xr[k] for k in ("equal", "n_rows", "n_mismatch_rows", "x_sha256", "capture_x_sha256")}
        if not xr["equal"]:
            errs.append("recomputed all-X equality failed")
        out["runtime_proof"] = check_runtime_equals_capture(rr["runtime"], chain["capture"]["record"]["runtime"], {n: x["sha256"] for n, x in derived["files"].items()})
        out["files"] = rr.get("files")
    except Exception as exc:                                              # noqa: BLE001
        errs.append(repr(exc))
    out["valid"] = not errs
    return out


def do_validate(a) -> int:
    torch.set_num_threads(pe.MAX_THREADS)
    chain = chain_from_args(a)
    plan = pe.load_baseline(pv, a.baseline_dir)["plan"]
    L = Layout(a.eval_dir)
    coll = load_collection(L, a.expect_collection_sha256, chain)
    targets = [t for t, e in coll["artifacts"].items() if e["status"] == "materialized"] if not a.artifact_sha256 else list(a.artifact_sha256)
    rc = 0
    for art in targets:
        if not (L.run(art) / "development_run.json").is_file():
            emit("validation_skipped", artifact_sha256=art, reason="no run record")
            continue
        rec = validate_run(chain, plan, coll, L, art, a.expect_collection_sha256)
        pe.write_json(L.validation(art), pe.scrub_failed(rec) if not rec["valid"] else rec)
        emit("validated", artifact_sha256=art, valid=rec["valid"], errors=rec["errors"][:5])
        rc = rc or (0 if rec["valid"] else 2)
    return rc


def revalidate_for_summary(chain: dict, plan: dict, coll: dict, L: Layout, art: str, coll_sha: str) -> tuple:
    """Summarize never trusts a stored boolean: the saved validation must be this artifact's / this collection's, must itself be valid, and must carry the SAME bindings
    (development_run.json hash, three data-file hashes, receipt, derived manifest) as a validation recomputed now from the current files."""
    errs = []
    fresh = validate_run(chain, plan, coll, L, art, coll_sha)
    try:
        saved = pe.read_json(L.validation(art))
    except Exception as exc:                                              # noqa: BLE001
        return fresh, [f"saved validation unreadable: {exc!r}"]
    for k, v in (("run_id", RUN_ID), ("kind", "native_dev_validation"), ("artifact_sha256", art), ("aliases", coll["artifacts"][art]["aliases"]), ("collection_sha256", coll_sha)):
        if saved.get(k) != v:
            errs.append(f"saved validation {k} {saved.get(k)!r} != {v!r}")
    if saved.get("valid") is not True:
        errs.append("saved validation is not valid: " + "; ".join(str(e) for e in (saved.get("errors") or [])[:3]))
    if not fresh["valid"]:
        errs.append("fresh revalidation failed: " + "; ".join(fresh["errors"][:3]))
    for k in ("development_run_sha256", "receipt_sha256", "derived_manifest_sha256", "files"):
        if fresh.get(k) is None or saved.get(k) != fresh.get(k):
            errs.append(f"saved validation binding {k} differs from the current records")
    return fresh, errs


def do_summarize(a) -> int:
    torch.set_num_threads(pe.MAX_THREADS)
    L = Layout(a.eval_dir)
    for existing in (L.summary, L.final):                                  # FIRST: a prior decision is never overwritten and a stale final manifest is never left behind
        if existing.exists() or existing.is_symlink():
            raise FileExistsError(f"{existing.name} exists; summarize never overwrites a prior decision")
    chain = chain_from_args(a)
    base = pe.load_baseline(pv, a.baseline_dir)
    plan = base["plan"]
    coll = load_collection(L, a.expect_collection_sha256, chain)
    materialized = [t for t, e in coll["artifacts"].items() if e["status"] == "materialized"]
    missing = [t for t in materialized if not L.validation(t).is_file()]
    if missing:
        raise AssertionError(f"incomplete: no validation record for {missing}; an incomplete run is never summarized as zero errors")
    from safetensors.torch import load_file
    preds = load_file(str(chain["fit_dir"] / "predictions.safetensors")) if "predictions.safetensors" in chain["freeze"]["files"] else {}
    arts, results, integrity_failed = [], {}, []
    for art, entry in coll["artifacts"].items():
        item = {"artifact_sha256": art, "aliases": entry["aliases"], "status": entry["status"], "valid": False, "actual_norm": entry.get("actual_norm")}
        if entry["status"] == "materialized":
            fresh, rerrs = revalidate_for_summary(chain, plan, coll, L, art, a.expect_collection_sha256)
            item["valid"] = not rerrs
            if not rerrs:                                                  # scores exist ONLY for freshly revalidated, bound artifacts
                item["validation"] = {"validation_sha256": pe.file_sha(L.validation(art)), "development_run_sha256": fresh["development_run_sha256"], "run_files": fresh["files"],
                                      "receipt_sha256": fresh["receipt_sha256"], "derived_manifest_sha256": fresh["derived_manifest_sha256"]}
                primary = pe.read_jsonl(L.run(art) / "development_primary.jsonl")
                m = artifact_metrics(primary)
                native = torch.tensor([r["margin"] for r in primary], dtype=torch.float64)
                item.update(fp=m["fp"], fn=m["fn"], metrics=m)
                item["prediction_diagnostics"] = {}
                for cid in entry["aliases"]:
                    key = f"{cid.split('-')[0]}_{pe.AMP_NAME[AMP_OF[cid]]}"
                    if f"{key}_nonlinear" in preds:
                        item["prediction_diagnostics"][cid] = {"nonlinear": prediction_diagnostics(native, preds[f"{key}_nonlinear"]),
                                                               "linearized": prediction_diagnostics(native, preds[f"{key}_linearized"])}
            else:
                integrity_failed.append({"artifact_sha256": art, "aliases": entry["aliases"], "kind": "validation_or_revalidation_failure", "errors": rerrs[:8]})
        else:
            integrity_failed.append({"artifact_sha256": art, "aliases": entry["aliases"], "kind": "materialization_failure", "errors": [entry.get("error")]})
        arts.append(item)
    outcomes = {m: method_outcome(m, method_candidates(m, arts), chain["status"], [f for f in integrity_failed if any(c.startswith(m + "-") for c in coll["artifacts"][f["artifact_sha256"]]["aliases"])]) for m in METHODS}
    decision = decide(outcomes["agent"], outcomes["control"])
    orig = pv.class_counts(base["primary"])
    summary = {"run_id": RUN_ID, "kind": "native_dev_summary", "collection_sha256": a.expect_collection_sha256, "request_plan_sha256": pe.BASELINE_PLAN_SHA, "spec_sha256": pe.SPEC_SHA,
               "companion_sha256": pe.file_sha(__file__), "artifacts": arts, "identities": coll["identities"], "outcomes": outcomes, "decision": decision,
               "references": {"native_original": {**ORIGINAL_NATIVE_REFERENCE, "recomputed_fp": orig["false_positive"], "recomputed_fn": orig["false_negative"],
                                                  "matches_constants": [orig["false_positive"], orig["false_negative"]] == [pe.ELIG_MAX_FP, pe.ELIG_MAX_FN]},
                              "frozen_threshold": pe.THRESHOLD_COMPARATOR, "eligibility": {"fp_max": pe.ELIG_MAX_FP, "fn_max": pe.ELIG_MAX_FN, "ba_strictly_above": "941/1463"}},
               "notes": ["no threshold search; no new bootstrap (CONF uncertainty is a separate stage)", "prediction_diagnostics are measured agreement only, never a criterion",
                         "aliases within a method count once; a shared artifact between methods is not independent evidence", "CONF is not opened by this companion"],
               "integrity_failures_retained": integrity_failed, "license_note": LICENSE_NOTE, "created_unix": time.time()}
    sha = pe.write_json(L.summary, summary)
    if decision["final_program_manifest"]:
        final = {"run_id": RUN_ID, "kind": "final_program_manifest", "status": "FOR_ASTRA_ROOT_REVIEW_ONLY", "confirmation_opened": False, "summary_sha256": sha,
                 "collection_sha256": a.expect_collection_sha256, "request_plan_sha256": pe.BASELINE_PLAN_SHA, "capture_runtime_sha256": coll["capture_runtime_sha256"],
                 "selected": {m: {**outcomes[m]["selected"], "derived_manifest_sha256": coll["artifacts"][outcomes[m]["selected"]["id"]]["derived_manifest_sha256"],
                                  "model_files": coll["artifacts"][outcomes[m]["selected"]["id"]]["model_files"],
                                  "validation": next(i for i in arts if i["artifact_sha256"] == outcomes[m]["selected"]["id"])["validation"],
                                  "family_complete": outcomes[m]["family_complete"]} for m in METHODS},
                 "incomplete_families": decision.get("incomplete_families", []),
                 "requires": "explicit Astra/root authorization before any confirmation stage", "license_note": LICENSE_NOTE}
        emit("final_program_manifest", sha256=pe.write_json(L.final, final))
    emit("summarized", summary_sha256=sha, decision=decision["decision"], agent=outcomes["agent"]["status"], control=outcomes["control"]["status"])
    return 0


# =========================================================================== CLI
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="process-edit-eval-001: materialize / seal / native DEV / validate / summarize (no confirmation access)")
    sub = parser.add_subparsers(dest="phase", required=True)

    def common(p, baseline=True):
        for name in ("fit-run-dir", "expect-capture-run-sha256", "expect-fit-freeze-sha256", "eval-dir"):
            p.add_argument("--" + name, required=True)
        p.add_argument("--baseline-dir", required=True, help="original frozen DEV run directory (plan, run record, baseline rows)")
        return p

    p = common(sub.add_parser("materialize"))
    p.add_argument("--model-dir", required=True, help="ORIGINAL staged SPARE directory (read-only)")
    p.add_argument("--artifact-sha256", action="append", help="optional subset of the FROZEN unique artifacts (incremental runs); default all")
    common(sub.add_parser("seal-artifacts"))
    p = common(sub.add_parser("run-dev"))
    p.add_argument("--model-dir", required=True, help="ORIGINAL staged SPARE directory (source preservation check)")
    p.add_argument("--expect-collection-sha256", required=True)
    p.add_argument("--artifact-sha256", required=True)
    for name in ("validate", "summarize"):
        p = common(sub.add_parser(name))
        p.add_argument("--expect-collection-sha256", required=True)
        if name == "validate":
            p.add_argument("--artifact-sha256", action="append")
    args = parser.parse_args(argv)
    return {"materialize": do_materialize, "seal-artifacts": do_seal, "run-dev": do_run_dev, "validate": do_validate, "summarize": do_summarize}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
