"""Deterministic CPU fixtures for invented Marlin/SM120 readiness only."""
import hashlib
import json
from pathlib import Path

import numpy as np

SEED = 295
SHAPES = [(2048, 2048), (2048, 256), (2048, 11008), (11008, 2048)]
M_VALUES = (1, 4)
GROUP = 128
FAMILIES = tuple(f"K{K}N{N}" for K, N in SHAPES)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _f32_to_bf16_bits(a):
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) >> 16
    return (u & 0xFFFF).astype(np.uint16)


def bf16_bits_to_f32(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


_bf16_bits_to_f32 = bf16_bits_to_f32


def _f16_to_bf16_bits(a):
    return _f32_to_bf16_bits(np.asarray(a, dtype=np.float16).astype(np.float32))


def pack_codes(codes):
    """Canonical GPTQ 4-bit packing: K rows -> K/8 int32 rows, 8 nibbles."""
    codes = np.asarray(codes, dtype=np.uint8)
    k, n = codes.shape
    if k % 8:
        raise ValueError("K must be divisible by 8")
    out = np.zeros((k // 8, n), dtype=np.int32)
    for j in range(8):
        out |= codes[j::8].astype(np.int32) << (4 * j)
    return out


def unpack_codes(packed):
    packed = np.asarray(packed, dtype=np.int32)
    k8, n = packed.shape
    out = np.empty((k8 * 8, n), dtype=np.uint8)
    for j in range(8):
        out[j::8] = ((packed >> (4 * j)) & 0xF).astype(np.uint8)
    return out


def _scales(k, n):
    rows = k // GROUP
    cycle = np.arange(rows * n, dtype=np.int64).reshape(rows, n)
    # 1/97-style values are not generally BF16-exact, exposing FP16->BF16
    # double rounding rather than a trivially exact 1/8 ladder.
    return (((cycle * 37) % 97 + 1).astype(np.float16) / np.float16(97)).astype(np.float16)


def _qzeros(k, n):
    rows = k // GROUP
    packed_n = n // 8
    value = 0
    for j in range(8):
        value |= 8 << (4 * j)
    return np.full((rows, packed_n), value, dtype=np.int32)


def _bias(n):
    values = ((np.arange(n, dtype=np.float32) % 17) + 1).astype(np.float32) * np.float32(0.03125)
    values[0] = np.float32(1e-8)  # BF16 nonzero, FP16 underflow discriminator.
    return _f32_to_bf16_bits(values)


def produce(out_root, source_manifest_sha256, plan_sha256):
    out_root = Path(out_root)
    if out_root.exists() or out_root.is_symlink():
        raise FileExistsError("fixture root exists")
    out_root.mkdir(parents=True)
    rng = np.random.Generator(np.random.PCG64(SEED))
    manifest = {"schema": "j3-local-native-fixtures-v1", "seed": SEED,
                "shapes": [list(x) for x in SHAPES], "m_values": list(M_VALUES),
                "group_size": GROUP, "families": {}, "source_manifest_sha256": source_manifest_sha256,
                "plan_sha256": plan_sha256}
    for k, n in SHAPES:
        fam = f"K{k}N{n}"
        root = out_root / fam
        root.mkdir()
        codes = rng.integers(0, 16, size=(k, n), dtype=np.uint8)
        g_idx = (np.arange(k, dtype=np.int32) // GROUP).astype(np.int32)
        scales = _scales(k, n)
        scales_bf16 = _f16_to_bf16_bits(scales)
        packed = pack_codes(codes)
        if not np.array_equal(unpack_codes(packed), codes):
            raise AssertionError("canonical packing proof failed")
        np.save(root / "codes.npy", codes)
        np.save(root / "g_idx.npy", g_idx)
        np.save(root / "scales_f16.npy", scales)
        np.save(root / "scales_bf16_bits.npy", scales_bf16)
        np.save(root / "qweight_packed.npy", packed)
        np.save(root / "qzeros_packed.npy", _qzeros(k, n))
        np.save(root / "bias_bf16_bits.npy", _bias(n))
        inputs = {}
        for m in M_VALUES:
            x = rng.standard_normal((m, k), dtype=np.float32)
            bits = _f32_to_bf16_bits(x)
            path = root / f"input_m{m}_bf16_bits.npy"
            np.save(path, bits)
            inputs[str(m)] = {"path": path.name, "shape": [m, k],
                              "sha256": _sha_file(path)}
        manifest["families"][fam] = {
            "K": k, "N": n, "codes": "codes.npy", "g_idx": "g_idx.npy",
            "scales_f16": "scales_f16.npy", "scales_bf16_bits": "scales_bf16_bits.npy",
            "qweight_packed": "qweight_packed.npy", "qzeros_packed": "qzeros_packed.npy",
            "bias_bf16_bits": "bias_bf16_bits.npy",
            "inputs": inputs,
            "bias_discriminator_index": 0,
            "generation": {
                "rng": "PCG64(295)", "codes": "integers(0,16,size=(K,N),dtype=uint8)",
                "g_idx": "arange(K,dtype=int32)//128",
                "scales": "(((arange((K/128)*N).reshape(K/128,N)*37)%97)+1).astype(float16)/float16(97)",
                "inputs": "standard_normal((M,K),dtype=float32) rounded to BF16 bits",
                "bias": "((arange(N)%17)+1)*0.03125; bias[0]=1e-8; BF16 bits",
            },
        }
    manifest["files"] = {}
    for path in sorted(out_root.rglob("*")):
        if path.is_file():
            manifest["files"][str(path.relative_to(out_root))] = {
                "sha256": _sha_file(path), "size": path.stat().st_size}
    path = out_root / "manifest.json"
    path.write_bytes(_canonical(manifest))
    return manifest


def effective_weight_bits(fixture_root, family, fp16=False):
    root = Path(fixture_root) / family
    codes = np.load(root / "codes.npy")
    g_idx = np.load(root / "g_idx.npy")
    if fp16:
        scales = np.load(root / "scales_f16.npy").astype(np.float32)
        weight = (codes.astype(np.float32) - 8.0) * scales[g_idx]
        return weight.T.astype(np.float16).view(np.uint16)
    scales = _bf16_bits_to_f32(np.load(root / "scales_bf16_bits.npy"))
    # Symmetric GPTQ v2 zero point is 8, so the effective delta is code-8.
    weight = (codes.astype(np.float32) - 8.0) * scales[g_idx]
    return _f32_to_bf16_bits(weight).T


def reference(fixture_root, family, m):
    root = Path(fixture_root) / family
    bias_bits = np.load(root / "bias_bf16_bits.npy")
    x_bits = np.load(root / f"input_m{m}_bf16_bits.npy")
    x = _bf16_bits_to_f32(x_bits)
    w = _bf16_bits_to_f32(effective_weight_bits(fixture_root, family))
    bias = _bf16_bits_to_f32(bias_bits)
    return x @ w.T + bias, w
