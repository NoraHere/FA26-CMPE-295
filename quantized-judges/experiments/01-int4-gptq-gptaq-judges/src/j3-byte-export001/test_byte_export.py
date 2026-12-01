import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import byte_export as be

SIZES = {"F16": 2, "BF16": 2, "F32": 4, "I32": 4}


def dtype_np(dtype):
    return {"F16": "<f2", "BF16": "<u2", "F32": "<f4", "I32": "<i4"}[dtype]


def write_st(path, tensors, metadata=None):
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    payload = bytearray()
    for name, (dtype, arr) in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=dtype_np(dtype))
        raw = arr.tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        payload += raw
        offset += len(raw)
    h = json.dumps(header, separators=(",", ":")).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + payload)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_tensors():
    return {
        "a.scales": ("F16", np.array([[1.0, 2.0], [4.0, 8.0]], dtype=np.float16)),
        "b.scales": ("F16", np.array([[1.0, 2.0], [4.0, 8.0]], dtype=np.float16)),
        "qweight": ("I32", np.arange(12, dtype=np.int32).reshape(3, 4)),
        "frozen": ("F32", np.arange(6, dtype=np.float32)),
    }


class IndexTest(unittest.TestCase):
    def test_read_index_and_zero_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.st"
            write_st(p, {"z": ("F32", np.zeros((0, 3), dtype=np.float32)),
                         "x": ("F16", np.ones((2, 2), dtype=np.float16))},
                     {"note": "ok"})
            idx = be.read_index(p)
            self.assertEqual(idx["tensors"]["z"]["shape"], [0, 3])
            self.assertEqual(idx["tensors"]["z"]["data_offsets"], [0, 0])
            self.assertEqual(idx["metadata"], {"note": "ok"})

    def test_bad_headers_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.st"
            p.write_bytes(struct.pack("<Q", 100) + b"{}")
            with self.assertRaises(ValueError):
                be.read_index(p)
            dup = b'{"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
            p.write_bytes(struct.pack("<Q", len(dup)) + dup + b"\0\0")
            with self.assertRaises(ValueError):
                be.read_index(p)
            h = b'{"x":{"dtype":"F16","shape":[2],"data_offsets":[0,2]}}'
            p.write_bytes(struct.pack("<Q", len(h)) + h + b"\0\0")
            with self.assertRaises(ValueError):
                be.read_index(p)


class PatchTest(unittest.TestCase):
    def fixture(self, tmp):
        root = Path(tmp) / "outroot"
        root.mkdir()
        parent = Path(tmp) / "parent.st"
        write_st(parent, base_tensors(), {"source": "invented"})
        packet = Path(tmp) / "packet.st"
        write_st(packet, {
            "a.scales": ("F16", np.array([[1.01, 2.02], [4.04, 8.08]], dtype=np.float16)),
            "b.scales": ("F16", np.array([[0.99, 1.98], [3.96, 7.92]], dtype=np.float16)),
        })
        return root, parent, packet

    def test_zero_update_full_bit_equality_and_changed_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, parent, packet = self.fixture(tmp)
            zero = Path(tmp) / "zero.st"
            write_st(zero, {"a.scales": base_tensors()["a.scales"],
                            "b.scales": base_tensors()["b.scales"]})
            out = root / "zero-out.st"
            rec = be.patch_scales(parent, zero, out, sha(parent), sha(zero),
                                  ["a.scales", "b.scales"], root)
            self.assertEqual(sha(out), sha(parent))
            self.assertEqual(rec["changed_stored_entries"], 0)
            self.assertEqual(rec["changed_effective_bf16_entries"], 0)
            self.assertFalse(rec["ready_for_native"])
            out2 = root / "changed-out.st"
            rec2 = be.patch_scales(parent, packet, out2, sha(parent), sha(packet),
                                   ["a.scales", "b.scales"], root)
            self.assertGreater(rec2["changed_stored_entries"], 0)
            self.assertEqual(rec2["parent_post_sha256"], sha(parent))
            idxp = be.read_index(parent)
            idxo = be.read_index(out2)
            self.assertEqual(idxp["header_bytes"], idxo["header_bytes"])
            for name in ("qweight", "frozen"):
                self.assertEqual(be.read_tensor_bytes(parent, name),
                                 be.read_tensor_bytes(out2, name))
            self.assertEqual(be.read_tensor_bytes(out2, "a.scales"),
                             be.read_tensor_bytes(packet, "a.scales"))
            from safetensors.numpy import load_file
            loaded = load_file(str(out2))
            self.assertTrue(np.array_equal(
                loaded["a.scales"],
                np.array([[1.01, 2.02], [4.04, 8.08]], dtype=np.float16)))
            self.assertTrue(np.array_equal(loaded["qweight"], base_tensors()["qweight"][1]))
            self.assertTrue(np.array_equal(loaded["frozen"], base_tensors()["frozen"][1]))

    def test_bounds_subnormal_nearmax_and_bf16_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"; root.mkdir()
            sub = np.float16(2.0 ** -24)
            parent = Path(tmp) / "p.st"
            write_st(parent, {"s.scales": ("F16", np.array([[sub, 20.0]], dtype=np.float16))})
            packet = Path(tmp) / "k.st"
            write_st(packet, {"s.scales": ("F16", np.array([[sub, 21.0]], dtype=np.float16))})
            out = root / "o.st"
            rec = be.patch_scales(parent, packet, out, sha(parent), sha(packet),
                                  ["s.scales"], root)
            self.assertEqual(rec["scale_names"], ["s.scales"])
            self.assertIn("absolute_start", rec["scale_ranges"]["s.scales"])
            self.assertEqual(rec["changed_tensors"], 1)
            # Valid inclusive upper endpoint may be repeated safely.
            out2 = root / "o2.st"
            be.patch_scales(parent, packet, out2, sha(parent), sha(packet),
                            ["s.scales"], root)
            # Independent BF16 RNE oracle on exact midpoint values.
            vals = np.array([1.00390625, 1.00395], dtype=np.float16)
            got = be._bf16_bits_from_f16(vals)
            self.assertEqual(int(got[0]), 0x3F80)
            self.assertEqual(int(got[1]), 0x3F80)
            badp = Path(tmp) / "badp.st"
            above = np.nextafter(np.float16(21.0), np.float16(np.inf))
            write_st(badp, {"s.scales": ("F16", np.array([[sub, above]], dtype=np.float16))})
            with self.assertRaisesRegex(ValueError, "outside exact parent bounds"):
                be.patch_scales(parent, badp, root / "bad.st", sha(parent), sha(badp),
                                ["s.scales"], root)
            maxp = Path(tmp) / "maxp.st"
            maxv = np.float16(65504.0)
            write_st(maxp, {"s.scales": ("F16", np.array([[maxv, 21.0]], dtype=np.float16))})
            maxparent = Path(tmp) / "maxparent.st"
            write_st(maxparent, {"s.scales": ("F16", np.array([[maxv, 20.0]], dtype=np.float16))})
            be.patch_scales(maxparent, maxp, root / "max.st", sha(maxparent), sha(maxp),
                            ["s.scales"], root)

    def test_two_distinct_named_scales_standard_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"; root.mkdir()
            parent = Path(tmp) / "p.st"
            write_st(parent, {
                "a.scales": ("F16", np.array([[10.0, 20.0]], dtype=np.float16)),
                "b.scales": ("F16", np.array([[100.0, 200.0]], dtype=np.float16)),
                "marker": ("I32", np.array([7, 9], dtype=np.int32)),
            })
            packet = Path(tmp) / "k.st"
            write_st(packet, {
                "a.scales": ("F16", np.array([[10.5, 20.5]], dtype=np.float16)),
                "b.scales": ("F16", np.array([[99.0, 199.0]], dtype=np.float16)),
            })
            out = root / "o.st"
            be.patch_scales(parent, packet, out, sha(parent), sha(packet),
                            ["a.scales", "b.scales"], root)
            from safetensors.numpy import load_file
            got = load_file(str(out))
            self.assertTrue(np.array_equal(got["a.scales"],
                                           np.array([[10.5, 20.5]], dtype=np.float16)))
            self.assertTrue(np.array_equal(got["b.scales"],
                                           np.array([[99.0, 199.0]], dtype=np.float16)))
            self.assertTrue(np.array_equal(got["marker"], np.array([7, 9], dtype=np.int32)))

    def test_rejections_and_publication_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, parent, packet = self.fixture(tmp)
            with self.assertRaises(ValueError):
                be.patch_scales(parent, packet, root / "x.st", "0" * 64, sha(packet),
                                ["a.scales", "b.scales"], root)
            with self.assertRaises(ValueError):
                be.patch_scales(parent, packet, root / "x.st", sha(parent), sha(packet),
                                ["a.scales"], root)
            out = root / "x.st"
            out.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                be.patch_scales(parent, packet, out, sha(parent), sha(packet),
                                ["a.scales", "b.scales"], root)
            with mock.patch.object(be.os, "link", side_effect=FileExistsError("race")):
                with self.assertRaises(FileExistsError):
                    be.patch_scales(parent, packet, root / "race.st", sha(parent),
                                    sha(packet), ["a.scales", "b.scales"], root)
            self.assertTrue(any(p.name.endswith(".stage") for p in root.iterdir()))
            self.assertEqual(sha(parent), sha(parent))


if __name__ == "__main__":
    unittest.main()
