"""Byte-preserving safetensors scale patch/export core (stdlib + NumPy only)."""
import hashlib
import json
import os
import shutil
import stat
import struct
import tempfile
from pathlib import Path

import numpy as np

DTYPE_SIZE = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1,
              "I16": 2, "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8,
              "BOOL": 1}
MAX_HEADER = 100 * 1024 * 1024
MAX_TENSOR_BYTES = 1 << 40


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def read_index(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError("safetensors source is not a regular file")
    file_bytes = path.stat().st_size
    if file_bytes < 8:
        raise ValueError("file too short for safetensors length")
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError("short safetensors header length")
        length = struct.unpack("<Q", raw_len)[0]
        if length <= 0 or length > MAX_HEADER or 8 + length > file_bytes:
            raise ValueError("invalid safetensors header length")
        header_bytes = f.read(length)
    if len(header_bytes) != length:
        raise ValueError("short safetensors header")
    try:
        header = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid safetensors JSON header") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in metadata.items()):
        raise ValueError("__metadata__ must be string-to-string")
    data_start = 8 + length
    data_len = file_bytes - data_start
    ranges, tensors = [], {}
    for name, entry in header.items():
        if (not isinstance(name, str) or not isinstance(entry, dict)
                or set(entry) != {"dtype", "shape", "data_offsets"}):
            raise ValueError("tensor entry schema differs")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if dtype not in DTYPE_SIZE:
            raise ValueError(f"unsupported dtype: {dtype}")
        if (not isinstance(shape, list)
                or any(type(v) is not int or v < 0 for v in shape)):
            raise ValueError("shape must be nonnegative ints")
        count = 1
        for v in shape:
            count *= v
            if count > MAX_TENSOR_BYTES:
                raise ValueError("tensor shape too large")
        size = count * DTYPE_SIZE[dtype]
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(v) is not int for v in offsets)):
            raise ValueError("data_offsets must be two ints")
        start, end = offsets
        if start < 0 or end < start or end - start != size or end > data_len:
            raise ValueError(f"tensor offset/size differs: {name}")
        ranges.append((start, end, name))
        tensors[name] = {"dtype": dtype, "shape": list(shape),
                         "data_offsets": [start, end]}
    ranges.sort(key=lambda x: (x[0], x[1]))
    cursor = 0
    for start, end, name in ranges:
        if start != cursor:
            raise ValueError(f"gap/overlap before {name}")
        cursor = end
    if cursor != data_len:
        raise ValueError("unaccounted trailing data")
    return {"header_bytes": header_bytes, "data_start": data_start,
            "file_bytes": file_bytes, "tensors": tensors,
            "metadata": metadata}


def _read_range(path, index, name):
    entry = index["tensors"][name]
    start = index["data_start"] + entry["data_offsets"][0]
    end = index["data_start"] + entry["data_offsets"][1]
    with Path(path).open("rb") as f:
        f.seek(start)
        data = f.read(end - start)
    if len(data) != end - start:
        raise ValueError(f"short tensor read: {name}")
    return data


def _complement_sha(path, index, selected_ranges):
    """Hash header plus all bytes outside selected absolute data ranges."""
    selected = sorted(selected_ranges)
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        h.update(f.read(8))
        h.update(index["header_bytes"])
        f.seek(index["data_start"])
        cursor = index["data_start"]
        for start, end in selected:
            if start < cursor:
                raise ValueError("selected ranges overlap")
            if start > cursor:
                remaining = start - cursor
                f.seek(cursor)
                while remaining:
                    block = f.read(min(1 << 20, remaining))
                    if not block:
                        raise ValueError("short complement read")
                    h.update(block)
                    remaining -= len(block)
            cursor = end
        remaining = index["file_bytes"] - cursor
        f.seek(cursor)
        while remaining:
            block = f.read(min(1 << 20, remaining))
            if not block:
                raise ValueError("short complement tail")
            h.update(block)
            remaining -= len(block)
    return h.hexdigest()


def _f16(path, index, name):
    entry = index["tensors"][name]
    if entry["dtype"] != "F16":
        raise ValueError(f"{name}: selected scale must be F16")
    raw = _read_range(path, index, name)
    arr = np.frombuffer(raw, dtype="<f2").astype(np.float64).reshape(entry["shape"])
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{name}: scale must be positive finite")
    return arr


def _bf16_bits_from_f16(values):
    f32 = values.astype(np.float32)
    bits = f32.view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return ((rounded >> 16) & 0xFFFF).astype(np.uint16)


def _output_guard(output_path, allowed_output_root, sources):
    out = Path(output_path)
    root = Path(allowed_output_root).resolve()
    if not root.is_dir():
        raise ValueError("allowed output root is not a directory")
    raw = out
    if raw.exists() or raw.is_symlink():
        raise FileExistsError("output destination already exists")
    if raw.is_symlink():
        raise ValueError("output path is a symlink")
    cursor = raw.parent
    while cursor != root:
        if cursor.is_symlink():
            raise ValueError("output ancestor is a user-created symlink")
        if not cursor.is_relative_to(root):
            raise ValueError("output escapes allowed root")
        cursor = cursor.parent
    parent = raw.parent.resolve()
    if not parent.is_relative_to(root):
        raise ValueError("output escapes allowed root")
    if not raw.parent.is_dir():
        raise ValueError("output parent missing")
    for src in sources:
        if Path(src).resolve() == raw.resolve():
            raise ValueError("output aliases a source path")
        if raw.exists() and os.path.samefile(raw, src):
            raise ValueError("output hardlinks a source")
    return raw, root


def patch_scales(parent_path, packet_path, output_path, expected_parent_sha,
                 expected_packet_sha, scale_names, allowed_output_root):
    names = list(scale_names)
    if (not names or len(set(names)) != len(names)
            or any(not isinstance(n, str) or not n for n in names)):
        raise ValueError("scale_names must be unique nonempty strings")
    parent = Path(parent_path)
    packet = Path(packet_path)
    for src in (parent, packet):
        if src.is_symlink() or not src.is_file():
            raise ValueError("parent/packet must be non-symlink regular files")
    if _sha(parent) != expected_parent_sha:
        raise ValueError("parent full SHA differs")
    if _sha(packet) != expected_packet_sha:
        raise ValueError("packet full SHA differs")
    pidx, kidx = read_index(parent), read_index(packet)
    if set(kidx["tensors"]) != set(names):
        raise ValueError("packet tensor set must equal selected scale names")
    for name in names:
        if name not in pidx["tensors"]:
            raise ValueError(f"parent missing scale: {name}")
        if pidx["tensors"][name]["shape"] != kidx["tensors"][name]["shape"]:
            raise ValueError(f"scale shape differs: {name}")
        s0 = _f16(parent, pidx, name)
        s = _f16(packet, kidx, name)
        if not np.all(20.0 * s >= 19.0 * s0) or not np.all(20.0 * s <= 21.0 * s0):
            raise ValueError(f"scale outside exact parent bounds: {name}")
    names = sorted(names)
    packet_bytes = {name: _read_range(packet, kidx, name) for name in names}
    out, root = _output_guard(output_path, allowed_output_root, [parent, packet])
    out_parent_stat = out.parent.stat()
    if _sha(parent) != expected_parent_sha:
        raise ValueError("parent changed before copy")
    parent_before = _sha(parent)
    if parent_before != expected_parent_sha:
        raise ValueError("parent SHA differs before copy")
    parent_stat = parent.stat()
    packet_stat = packet.stat()
    stage_fd, stage_name = tempfile.mkstemp(prefix=".j3-export-", suffix=".stage",
                                            dir=str(out.parent))
    stage = Path(stage_name)
    stage_stat = stage.stat()
    for src in (parent, packet):
        if stage_stat.st_dev == src.stat().st_dev and stage_stat.st_ino == src.stat().st_ino:
            raise ValueError("staging inode aliases a source")
    try:
        with os.fdopen(stage_fd, "wb") as dst, parent.open("rb") as src:
            shutil.copyfileobj(src, dst, 1 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        with stage.open("r+b") as f:
            for name in names:
                f.seek(pidx["data_start"] + pidx["tensors"][name]["data_offsets"][0])
                f.write(packet_bytes[name])
            f.flush()
            os.fsync(f.fileno())
        idx = read_index(stage)
        if idx["header_bytes"] != pidx["header_bytes"] or idx["file_bytes"] != pidx["file_bytes"]:
            raise ValueError("header/size changed")
        for name in names:
            if _read_range(stage, idx, name) != packet_bytes[name]:
                raise ValueError(f"scale readback differs: {name}")
        selected_ranges = [(pidx["data_start"] + pidx["tensors"][n]["data_offsets"][0],
                            pidx["data_start"] + pidx["tensors"][n]["data_offsets"][1])
                           for n in names]
        nonselected_hash = _complement_sha(parent, pidx, selected_ranges)
        if _complement_sha(stage, idx, selected_ranges) != nonselected_hash:
            raise ValueError("non-selected bytes changed")
        changed = 0
        changed_effective = 0
        changed_tensors = 0
        for name in names:
            a = np.frombuffer(_read_range(parent, pidx, name), dtype="<f2")
            b = np.frombuffer(packet_bytes[name], dtype="<f2")
            c = int(np.count_nonzero(a.view(np.uint16) != b.view(np.uint16)))
            changed += c
            changed_tensors += int(c > 0)
            changed_effective += int(np.count_nonzero(
                _bf16_bits_from_f16(a) != _bf16_bits_from_f16(b)))
        out_sha = _sha(stage)
        if _sha(parent) != expected_parent_sha or _sha(packet) != expected_packet_sha:
            raise ValueError("source changed during export")
        if parent.stat().st_ino != parent_stat.st_ino or parent.stat().st_dev != parent_stat.st_dev:
            raise ValueError("parent inode changed")
        if packet.stat().st_ino != packet_stat.st_ino or packet.stat().st_dev != packet_stat.st_dev:
            raise ValueError("packet inode changed")
        if out.exists():
            raise FileExistsError("output race appeared before publication")
        if (not out.parent.resolve().is_relative_to(root)
                or out.parent.stat().st_ino != out_parent_stat.st_ino
                or out.parent.stat().st_dev != out_parent_stat.st_dev):
            raise ValueError("output parent identity changed")
        os.link(stage, out, follow_symlinks=False)
        if not os.path.samefile(stage, out):
            raise ValueError("published output does not share stage inode")
        dfd = os.open(str(out.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        receipt = {
            "parent_sha256": expected_parent_sha,
            "packet_sha256": expected_packet_sha,
            "output_sha256": out_sha,
            "scale_names": names,
            "scale_ranges": {
                n: {"shape": pidx["tensors"][n]["shape"],
                    "dtype": pidx["tensors"][n]["dtype"],
                    "absolute_start": pidx["data_start"] + pidx["tensors"][n]["data_offsets"][0],
                    "absolute_end": pidx["data_start"] + pidx["tensors"][n]["data_offsets"][1],
                    "relative_start": pidx["tensors"][n]["data_offsets"][0],
                    "relative_end": pidx["tensors"][n]["data_offsets"][1],
                    "bytes": pidx["tensors"][n]["data_offsets"][1] - pidx["tensors"][n]["data_offsets"][0],
                    "sha256": hashlib.sha256(packet_bytes[n]).hexdigest()}
                for n in names},
            "header_sha256": hashlib.sha256(pidx["header_bytes"]).hexdigest(),
            "nonselected_sha256": nonselected_hash,
            "nonselected_boundary_rule": "8-byte length + raw header + all data outside selected absolute ranges",
            "changed_stored_entries": changed,
            "changed_effective_bf16_entries": changed_effective,
            "changed_tensors": changed_tensors,
            "parent_post_sha256": _sha(parent),
            "ready_for_native": False,
            "no_overwrite_primitive": "os.link(exclusive,follow_symlinks=False)",
        }
        os.unlink(stage)
        dfd = os.open(str(out.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
        return receipt
    except BaseException:
        # Preserve the owned stage as failure evidence; never overwrite output.
        raise


def read_tensor_bytes(path, name):
    idx = read_index(path)
    return _read_range(path, idx, name)
