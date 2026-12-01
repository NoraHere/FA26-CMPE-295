"""Canonical GPTQ (v1 'gptq' checkpoint format) codec and nibble-edit primitives.

Scope: the CANONICAL on-disk tensors (qweight/qzeros/scales/g_idx), never post-load
Marlin buffers. Conventions assumed (to be CONFIRMED by `facts` output, see README):

  qweight  int32 [K/8, N]   q[j,o] = (uint32(qweight[j//8, o]) >> (4*(j%8))) & 15
  qzeros   int32 [G, N/8]   stored[g,o] = (uint32(qzeros[g, o//8]) >> (4*(o%8))) & 15
                            decoded zero = stored + 1 (v1, wider int type, NO &15 after +1)
  scales   fp16  [G, N]
  g_idx    int32 [K]        group of input coordinate j (NOT assumed == j // group_size)
  W[o,j] = scale[g_idx[j], o] * (q[j,o] - z[g_idx[j], o])      (float32 arithmetic)

K = in_features (11008 for down_proj), N = out_features (2048 for down_proj).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling imports also work under `python -I`

if sys.byteorder != "little":  # tensor hashes are defined on little-endian bytes
    raise RuntimeError("canonical_gptq requires a little-endian host")

BITS = 4
PACK = 8
MAXQ = 15
MASK32 = 0xFFFFFFFF
SCALE_RAW = "raw_fp16_scale"
SCALE_BF16 = "native_bf16_rounded_scale"
SCALE_VARIANTS = (SCALE_RAW, SCALE_BF16)


# --------------------------------------------------------------------------- hashing
def tensor_sha256(t: torch.Tensor) -> str:
    """sha256 over 'dtype|shape|' + raw little-endian bytes (CPU, contiguous)."""
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(t.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


# --------------------------------------------------------------------------- packing
def _shifts(device=None) -> torch.Tensor:
    return torch.arange(0, 32, 4, dtype=torch.int64, device=device)


def unpack_qweight(qweight: torch.Tensor) -> torch.Tensor:
    """int32 [K/8, N] -> uint8 codes [K, N] with codes[j,o] = nibble (j%8) of word [j//8, o]."""
    if qweight.dtype != torch.int32 or qweight.dim() != 2:
        raise ValueError(f"qweight must be 2-D int32, got {qweight.dtype} {tuple(qweight.shape)}")
    k8, n = qweight.shape
    w = qweight.to(torch.int64) & MASK32  # unsigned view of the signed int32 words
    codes = (w.unsqueeze(1) >> _shifts(w.device).view(1, PACK, 1)) & 0xF  # [K/8, 8, N]
    return codes.reshape(k8 * PACK, n).to(torch.uint8)


def pack_qweight(codes: torch.Tensor) -> torch.Tensor:
    """uint8 codes [K, N] -> int32 [K/8, N], bit-identical inverse of unpack_qweight."""
    if codes.dim() != 2 or codes.shape[0] % PACK != 0:
        raise ValueError(f"codes must be 2-D with K % 8 == 0, got {tuple(codes.shape)}")
    if int(codes.min()) < 0 or int(codes.max()) > MAXQ:
        raise ValueError("codes outside [0,15]")
    k, n = codes.shape
    c = codes.to(torch.int64).reshape(k // PACK, PACK, n)
    packed = (c << _shifts(c.device).view(1, PACK, 1)).sum(dim=1)  # disjoint nibbles == OR
    packed = torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed)  # signed int32 words
    return packed.to(torch.int32)


def unpack_qzeros_stored(qzeros: torch.Tensor) -> torch.Tensor:
    """int32 [G, N/8] -> uint8 STORED nibbles [G, N] (before the +1 of the v1 convention)."""
    if qzeros.dtype != torch.int32 or qzeros.dim() != 2:
        raise ValueError(f"qzeros must be 2-D int32, got {qzeros.dtype} {tuple(qzeros.shape)}")
    g, n8 = qzeros.shape
    w = qzeros.to(torch.int64) & MASK32
    z = (w.unsqueeze(2) >> _shifts(w.device).view(1, 1, PACK)) & 0xF  # [G, N/8, 8]
    return z.reshape(g, n8 * PACK).to(torch.uint8)


def pack_qzeros_stored(stored: torch.Tensor) -> torch.Tensor:
    if stored.dim() != 2 or stored.shape[1] % PACK != 0:
        raise ValueError("stored zeros must be 2-D with N % 8 == 0")
    if int(stored.min()) < 0 or int(stored.max()) > MAXQ:
        raise ValueError("stored zeros outside [0,15]")
    g, n = stored.shape
    c = stored.to(torch.int64).reshape(g, n // PACK, PACK)
    packed = (c << _shifts(c.device).view(1, 1, PACK)).sum(dim=2)
    packed = torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed)
    return packed.to(torch.int32)


def decode_zeros(stored: torch.Tensor, offset: int) -> torch.Tensor:
    """stored nibble (+ offset) in int16, so stored 15 with offset 1 decodes to 16 (no &15)."""
    return stored.to(torch.int16) + offset


def zero_offset_for_format(checkpoint_format: str) -> int:
    """v1 'gptq' stores zero-1 (offset 1). 'gptq_v2' stores the zero directly (offset 0).
    Anything else (e.g. 'marlin', 'bitblas') is NOT canonical GPTQ: refuse."""
    if checkpoint_format == "gptq":
        return 1
    if checkpoint_format == "gptq_v2":
        return 0
    raise ValueError(f"unsupported checkpoint_format {checkpoint_format!r}")


# --------------------------------------------------------------------------- scales / dequant
def scales_as_float32(scales: torch.Tensor, variant: str) -> torch.Tensor:
    """RAW: fp16 values exactly. NATIVE_BF16: fp16 -> bf16 (round-to-nearest-even) -> fp32.
    The native vLLM loader copies fp16 checkpoint scales into a bf16 parameter when
    dtype=bfloat16; whether that is the exact conversion used is UNVERIFIED (README)."""
    if scales.dtype != torch.float16:
        raise ValueError(f"expected fp16 canonical scales, got {scales.dtype}")
    if variant == SCALE_RAW:
        return scales.to(torch.float32)
    if variant == SCALE_BF16:
        return scales.to(torch.bfloat16).to(torch.float32)
    raise ValueError(variant)


def expand_group_params(scales_f32: torch.Tensor, zeros: torch.Tensor, g_idx: torch.Tensor):
    """-> (s_oj, z_oj) float32 [N, K] with s_oj[o,j] = scales[g_idx[j], o] etc."""
    gi = g_idx.to(torch.int64)
    s = scales_f32.t().index_select(1, gi)  # [N, K]
    z = zeros.to(torch.float32).t().index_select(1, gi)
    return s.contiguous(), z.contiguous()


def dequantize_oj(codes_kn: torch.Tensor, scales_f32: torch.Tensor, zeros: torch.Tensor,
                  g_idx: torch.Tensor) -> torch.Tensor:
    """W[o,j] = s*(q - z) in float32, shape [N, K]."""
    s, z = expand_group_params(scales_f32, zeros, g_idx)
    return s * (codes_kn.t().to(torch.float32) - z)


# --------------------------------------------------------------------------- module container
@dataclass
class GPTQModule:
    name: str
    qweight: torch.Tensor
    qzeros: torch.Tensor
    scales: torch.Tensor
    g_idx: torch.Tensor

    @property
    def in_features(self) -> int:
        return self.qweight.shape[0] * PACK

    @property
    def out_features(self) -> int:
        return self.qweight.shape[1]

    @property
    def groups(self) -> int:
        return self.scales.shape[0]

    def validate(self, group_size: int | None = None) -> None:
        k, n = self.in_features, self.out_features
        if self.qweight.dtype != torch.int32 or self.qzeros.dtype != torch.int32:
            raise ValueError(f"{self.name}: qweight/qzeros must be int32")
        if self.scales.dtype != torch.float16:
            raise ValueError(f"{self.name}: scales must be fp16, got {self.scales.dtype}")
        if self.scales.shape != (self.groups, n):
            raise ValueError(f"{self.name}: scales shape {tuple(self.scales.shape)} != ({self.groups},{n})")
        if self.qzeros.shape != (self.groups, n // PACK) or n % PACK:
            raise ValueError(f"{self.name}: qzeros shape {tuple(self.qzeros.shape)}")
        if self.g_idx.shape != (k,) or self.g_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{self.name}: g_idx {self.g_idx.dtype} {tuple(self.g_idx.shape)}")
        if int(self.g_idx.min()) < 0 or int(self.g_idx.max()) >= self.groups:
            raise ValueError(f"{self.name}: g_idx out of [0,{self.groups})")
        if group_size is not None and group_size > 0 and self.groups * group_size != k:
            raise ValueError(f"{self.name}: groups*group_size != in_features")

    def hashes(self) -> dict:
        return {"qweight": tensor_sha256(self.qweight), "qzeros": tensor_sha256(self.qzeros),
                "scales": tensor_sha256(self.scales), "g_idx": tensor_sha256(self.g_idx)}


def load_module(safetensors_path, module: str) -> GPTQModule:
    from safetensors import safe_open  # API assumed: safe_open(path, framework="pt", device="cpu")
    out = {}
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        for part in ("qweight", "qzeros", "scales", "g_idx"):
            out[part] = f.get_tensor(f"{module}.{part}")
    return GPTQModule(module, out["qweight"], out["qzeros"], out["scales"], out["g_idx"])


def read_tensor_headers(safetensors_path) -> dict:
    """name -> {dtype, shape} without loading data (get_slice API assumed available)."""
    from safetensors import safe_open
    headers = {}
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            sl = f.get_slice(key)
            headers[key] = {"dtype": sl.get_dtype(), "shape": list(sl.get_shape())}
        headers_meta = f.metadata()
    return {"tensors": headers, "metadata": headers_meta}


def read_quant_config(config_path) -> dict:
    cfg = json.loads(Path(config_path).read_text())
    q = cfg.get("quantization_config")
    if q is None:
        raise ValueError(f"{config_path} has no quantization_config")
    out = dict(q)
    out["checkpoint_format_present_in_config"] = "checkpoint_format" in q
    out.setdefault("checkpoint_format", "gptq")  # DESCRIPTIVE default only; assert_supported_format() gates its use
    return out


def assert_supported_format(qcfg: dict, loader_evidence: str | None = None) -> dict:
    """Explicit gate before any analysis/patch authority: bits==4, quant_method=='gptq', known checkpoint_format.
    A MISSING checkpoint_format is accepted only with non-empty recorded loader/config evidence (never inferred
    from tensor shapes). Returns a small record of what was accepted and on what basis."""
    if qcfg.get("bits") != BITS:
        raise ValueError(f"unsupported bits={qcfg.get('bits')!r} (only 4)")
    if qcfg.get("quant_method") != "gptq":
        raise ValueError(f"unsupported quant_method={qcfg.get('quant_method')!r} (only 'gptq')")
    present = bool(qcfg.get("checkpoint_format_present_in_config", "checkpoint_format" in qcfg))
    offset = zero_offset_for_format(qcfg["checkpoint_format"])  # raises for unknown formats
    if not present and not (loader_evidence and loader_evidence.strip()):
        raise ValueError("config.json has no checkpoint_format; supply recorded loader/config evidence "
                         "(--loader-evidence FILE) before treating the format as 'gptq'")
    return {"bits": BITS, "quant_method": "gptq", "checkpoint_format": qcfg["checkpoint_format"],
            "zero_offset": offset, "format_basis": "config.json" if present else "recorded loader evidence"}


def validate_marlin_sym_canonical(facts: dict) -> dict:
    """The installed GPTQ sym kernel path uses zero_points=False (fixed zero 8). Therefore the
    canonical qzeros must decode to the symmetric zero everywhere and g_idx must be the trivial group map unless
    desc_act is explicitly handled (reorder handling is NOT validated here -> unsupported)."""
    problems = []
    if not facts.get("sym"):
        problems.append("sym is not true")
    if not facts.get("all_decoded_zero_equal_8"):
        problems.append(f"decoded zeros are not all 8: {facts.get('decoded_zero_histogram')}")
    if facts.get("desc_act"):
        problems.append("desc_act=true: runtime reorder handling not validated")
    if not facts["g_idx"]["equals_floor_j_over_group_size"]:
        problems.append("g_idx != floor(j/group_size)")
    if problems:
        raise ValueError(f"{facts['module']}: canonical tensors outside the validated symmetric path: {problems}")
    return {"module": facts["module"], "symmetric_zeros_all_8": True, "g_idx_trivial": True, "desc_act": False}


# --------------------------------------------------------------------------- facts
def g_idx_facts(g_idx: torch.Tensor, group_size: int) -> dict:
    k = g_idx.shape[0]
    gi = g_idx.to(torch.int64)
    trivial = torch.arange(k, dtype=torch.int64) // group_size if group_size > 0 else None
    counts = torch.bincount(gi)
    return {
        "dtype": str(g_idx.dtype), "shape": list(g_idx.shape),
        "min": int(gi.min()), "max": int(gi.max()), "n_unique": int(torch.unique(gi).numel()),
        "equals_floor_j_over_group_size": bool(trivial is not None and torch.equal(gi.cpu(), trivial)),
        "non_decreasing": bool(torch.all(gi[1:] >= gi[:-1])),
        "per_group_count_min": int(counts.min()), "per_group_count_max": int(counts.max()),
        "sha256": tensor_sha256(g_idx),
    }


def code_histogram(codes: torch.Tensor) -> list:
    return torch.bincount(codes.reshape(-1).to(torch.int64), minlength=16).tolist()


def module_facts(mod: GPTQModule, qcfg: dict) -> dict:
    group_size = int(qcfg.get("group_size", -1))
    mod.validate(group_size)
    offset = zero_offset_for_format(qcfg["checkpoint_format"])
    stored = unpack_qzeros_stored(mod.qzeros)
    decoded = decode_zeros(stored, offset)
    codes = unpack_qweight(mod.qweight)
    sc = mod.scales.to(torch.float32)
    bf = mod.scales.to(torch.bfloat16).to(torch.float32)
    half = 1 << (BITS - 1)
    return {
        "module": mod.name, "in_features": mod.in_features, "out_features": mod.out_features,
        "groups": mod.groups,
        "bits": qcfg.get("bits"), "group_size": group_size, "sym": qcfg.get("sym"),
        "desc_act": qcfg.get("desc_act"), "checkpoint_format": qcfg["checkpoint_format"],
        "checkpoint_format_present_in_config": qcfg.get("checkpoint_format_present_in_config"),
        "quant_method": qcfg.get("quant_method"), "zero_offset_used": offset,
        "tensors": {p: {"dtype": str(getattr(mod, p).dtype), "shape": list(getattr(mod, p).shape)}
                    for p in ("qweight", "qzeros", "scales", "g_idx")},
        "sha256": mod.hashes(),
        "stored_zero_histogram": torch.bincount(stored.reshape(-1).to(torch.int64), minlength=16).tolist(),
        "decoded_zero_histogram": {str(int(v)): int((decoded == v).sum()) for v in torch.unique(decoded).tolist()},
        "all_decoded_zero_equal_8": bool(torch.all(decoded == half)),
        "code_histogram": code_histogram(codes),
        "g_idx": g_idx_facts(mod.g_idx, group_size),
        "scale_min": float(sc.min()), "scale_max": float(sc.max()),
        "scale_nonpositive_count": int((sc <= 0).sum()),
        "scales_changed_by_bf16_rounding_fraction": float((sc != bf).float().mean()),
    }


def roundtrip_checks(mod: GPTQModule) -> dict:
    """P2 gate on the REAL tensors: pack(unpack(qweight)) must equal qweight bit-for-bit (signed int32 words included)
    and pack(unpack(qzeros)) must equal qzeros. Raises ValueError on any difference; never edits anything."""
    codes = unpack_qweight(mod.qweight)
    re_qw = pack_qweight(codes)
    if re_qw.dtype != mod.qweight.dtype or re_qw.shape != mod.qweight.shape or not torch.equal(re_qw, mod.qweight):
        n_bad = int((re_qw != mod.qweight).sum()) if re_qw.shape == mod.qweight.shape else -1
        raise ValueError(f"{mod.name}: qweight pack(unpack()) roundtrip is not bit-identical ({n_bad} words differ)")
    stored = unpack_qzeros_stored(mod.qzeros)
    re_qz = pack_qzeros_stored(stored)
    if re_qz.dtype != mod.qzeros.dtype or re_qz.shape != mod.qzeros.shape or not torch.equal(re_qz, mod.qzeros):
        raise ValueError(f"{mod.name}: qzeros stored-nibble roundtrip is not bit-identical")
    return {"module": mod.name, "qweight_roundtrip_bit_identical": True, "qzeros_roundtrip_bit_identical": True,
            "qweight_shape": list(mod.qweight.shape), "qweight_sha256": tensor_sha256(mod.qweight),
            "qweight_roundtrip_sha256": tensor_sha256(re_qw), "qzeros_sha256": tensor_sha256(mod.qzeros),
            "qzeros_roundtrip_sha256": tensor_sha256(re_qz), "code_histogram": code_histogram(codes)}


# --------------------------------------------------------------------------- manifest check
def verify_manifest_dir(manifest_path, role: str, model_dir) -> dict:
    """Hash EVERY file listed for `role` and compare bytes+sha256. Raises on any mismatch."""
    from common import sha256_file
    manifest = json.loads(Path(manifest_path).read_text())
    manifest_sha = sha256_file(manifest_path)
    files = manifest["models"][role]["files"]
    checked = {}
    for name, expect in sorted(files.items()):
        p = Path(model_dir) / name
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing (manifest role {role})")
        size = p.stat().st_size
        digest = sha256_file(p)
        if size != expect["bytes"] or digest != expect["sha256"]:
            raise ValueError(f"manifest mismatch for {name}: bytes {size} vs {expect['bytes']}, "
                             f"sha {digest} vs {expect['sha256']}")
        checked[name] = {"bytes": size, "sha256": digest}
    return {"role": role, "model_dir": str(model_dir), "files_verified": len(checked), "files": checked,
            "manifest_revision": manifest["models"][role]["revision"], "manifest_sha256": manifest_sha}


def load_verification_report(report_path, manifest_path, role: str) -> dict:
    """Read a report written by `verify-manifest --out` and check it belongs to this manifest and role.
    Returns {sha256, model_dir, revision, files_verified}. (Proves a prior full verification was recorded; it does
    not re-hash the checkpoint.)"""
    from common import sha256_file
    rep = json.loads(Path(report_path).read_text())
    if rep.get("role") != role:
        raise ValueError(f"verification report role {rep.get('role')!r} != {role!r}")
    if rep.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("verification report was made against a different manifest")
    return {"report_sha256": sha256_file(report_path), "model_dir": rep["model_dir"],
            "manifest_revision": rep["manifest_revision"], "files_verified": rep["files_verified"], "role": role}


# --------------------------------------------------------------------------- edits
@dataclass(frozen=True)
class CodeEdit:
    output: int      # o  (column of qweight / row of W)
    input: int       # j  (row of unpacked codes)
    old_code: int
    new_code: int

    @property
    def word_row(self) -> int:
        return self.input // PACK

    @property
    def shift(self) -> int:
        return BITS * (self.input % PACK)


def apply_code_edits(qweight: torch.Tensor, edits) -> tuple:
    """Return (new_qweight, applied) editing ONLY the listed nibbles via XOR masks.

    Asserts the expected old code is present and the new code is in [0,15]. Does not
    re-round or re-pack anything else. `applied` lists word index/shift/old+new word.
    """
    if qweight.dtype != torch.int32:
        raise ValueError("qweight must be int32")
    out = qweight.clone()
    k8, n = out.shape
    applied = []
    for e in edits:
        if not (0 <= e.output < n and 0 <= e.input < k8 * PACK):
            raise ValueError(f"edit out of range: {e}")
        if not (0 <= e.old_code <= MAXQ and 0 <= e.new_code <= MAXQ):
            raise ValueError(f"code out of [0,15]: {e}")
        word = int(out[e.word_row, e.output]) & MASK32
        have = (word >> e.shift) & 0xF
        if have != e.old_code:
            raise ValueError(f"expected old code {e.old_code} at (o={e.output}, j={e.input}) but found {have}")
        new_word = word ^ ((e.old_code ^ e.new_code) << e.shift)
        signed = new_word - (1 << 32) if new_word >= (1 << 31) else new_word
        out[e.word_row, e.output] = signed
        applied.append({"output": e.output, "input": e.input, "qweight_row": e.word_row,
                        "packed_word_index": e.word_row * n + e.output, "nibble_shift": e.shift,
                        "old_code": e.old_code, "new_code": e.new_code,
                        "old_word_hex": f"0x{word:08x}", "new_word_hex": f"0x{new_word & MASK32:08x}"})
    return out, applied


def diff_nibbles(a: torch.Tensor, b: torch.Tensor) -> list:
    """Every differing nibble between two int32 qweights as (input, output, a_code, b_code)."""
    if a.shape != b.shape or a.dtype != torch.int32 or b.dtype != torch.int32:
        raise ValueError("qweight tensors must match in shape and be int32")
    x = (a ^ b)
    idx = x.nonzero(as_tuple=False)
    out = []
    for r, c in idx.tolist():
        xa = int(a[r, c]) & MASK32
        xb = int(b[r, c]) & MASK32
        for nib in range(PACK):
            ca, cb = (xa >> (BITS * nib)) & 0xF, (xb >> (BITS * nib)) & 0xF
            if ca != cb:
                out.append((r * PACK + nib, c, ca, cb))
    out.sort()
    return out


def predicted_output_delta(x: torch.Tensor, edits, scales_f32: torch.Tensor, g_idx: torch.Tensor,
                           out_features: int) -> torch.Tensor:
    """Dense, analysis-only: delta_Y[n,o] = sum_e d_e * x[n, j_e], d_e = (new-old)*scale[g_idx[j],o]."""
    xf = x.to(torch.float32)
    delta = torch.zeros(xf.shape[0], out_features, dtype=torch.float32, device=xf.device)
    if not edits:
        return delta
    outs = torch.tensor([e.output for e in edits], dtype=torch.long, device=xf.device)
    ins = torch.tensor([e.input for e in edits], dtype=torch.long, device=xf.device)
    dq = torch.tensor([e.new_code - e.old_code for e in edits], dtype=torch.float32, device=xf.device)
    gi = g_idx.to(torch.int64).to(xf.device)[ins]
    d = dq * scales_f32.to(xf.device)[gi, outs]
    delta.index_add_(1, outs, xf[:, ins] * d.unsqueeze(0))
    return delta


# --------------------------------------------------------------------------- CLI
def _cmd_facts(args) -> int:
    layers = [int(v) for v in args.layers.split(",")] if args.layers else list(range(24, 36))
    qcfg = read_quant_config(Path(args.int4_dir) / "config.json")
    report = {"quantization_config": qcfg, "modules": []}
    st = Path(args.int4_dir) / "model.safetensors"
    for layer in layers:
        name = f"model.layers.{layer}.mlp.down_proj"
        report["modules"].append(module_facts(load_module(st, name), qcfg))
    if args.bf16_dir:
        from safetensors import safe_open
        idx = json.loads((Path(args.bf16_dir) / "model.safetensors.index.json").read_text())["weight_map"]
        bf = []
        for layer in layers:
            key = f"model.layers.{layer}.mlp.down_proj.weight"
            with safe_open(str(Path(args.bf16_dir) / idx[key]), framework="pt", device="cpu") as f:
                w = f.get_tensor(key)
            bf.append({"tensor": key, "dtype": str(w.dtype), "shape": list(w.shape), "sha256": tensor_sha256(w)})
        report["bf16_weights"] = bf
    print(json.dumps(report, indent=1))
    return 0


def _cmd_verify_manifest(args) -> int:
    rep = verify_manifest_dir(args.manifest, args.role, args.model_dir)
    if args.out:
        from common import write_new_json
        write_new_json(args.out, rep)  # new file only; hash of this report is recorded by capture/analyze
    print(json.dumps(rep, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("facts", help="read-only summary of canonical INT4 (+BF16) down_proj tensors")
    f.add_argument("--int4-dir", required=True)
    f.add_argument("--bf16-dir")
    f.add_argument("--layers", help="comma list; default 24..35")
    f.set_defaults(fn=_cmd_facts)
    v = sub.add_parser("verify-manifest", help="hash every manifest file of a role")
    v.add_argument("--manifest", required=True)
    v.add_argument("--role", choices=["bf16", "int4"], required=True)
    v.add_argument("--model-dir", required=True)
    v.add_argument("--out", help="write the verification report to this NEW path (for capture/analyze)")
    v.set_defaults(fn=_cmd_verify_manifest)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
