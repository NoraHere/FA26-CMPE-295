import json, os, shutil, struct, sys, tempfile, unittest
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpu_inventory as ci


def st(h, p=b""):
    b = json.dumps(h).encode()
    return struct.pack("<Q", len(b)) + b + p


def e(d, s, lo, hi):
    return {"dtype": d, "shape": s, "data_offsets": [lo, hi]}


def w(p, b):
    with open(p, "wb") as f:
        f.write(b)


H = {"__metadata__": {"format": "pt"}, "a.qweight": e("I32", [2, 2], 0, 16),
     "b.g_idx": e("I64", [0], 16, 16)}
GOOD = st(H, b"P" * 16)


class Reader:
    def __init__(self, f, track):
        self.f, self.track = f, track

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def read(self, n=-1):
        data = self.f.read(n)
        if self.track is not None:
            self.track.append(len(data))
        return data

    def __getattr__(self, n):
        return getattr(self.f, n)


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.g = os.path.join(self.d, "g")
        self.b = os.path.join(self.d, "b")
        os.mkdir(self.g); os.mkdir(self.b)
        w(os.path.join(self.g, "m.safetensors"), GOOD)
        w(os.path.join(self.b, "m.safetensors"), GOOD)
        self.n = 0

    def tearDown(self):
        shutil.rmtree(self.d)

    def out(self):
        self.n += 1
        return os.path.join(self.d, f"r{self.n}.json")

    def run_it(self, bf=None, w4=None, out=None):
        return ci.main(["--bf16-dir", bf or self.g, "--w4-dir", w4 or self.b,
                        "--output", out or self.out()])

    def load(self, p):
        with open(p) as f:
            return json.load(f)

    def bad(self, blob, needle):
        w(os.path.join(self.b, "x.safetensors"), blob)
        o = self.out()
        self.assertEqual(self.run_it(out=o), 1)
        self.assertIn(needle, json.dumps(self.load(o)))

    def test_valid_and_no_payload_read(self):
        reads = []
        real = open

        def tracked(p, m="r", *a, **k):
            f = real(p, m, *a, **k)
            return Reader(f, reads if str(p).endswith(".safetensors") and "b" in m else None)

        with mock.patch("builtins.open", side_effect=tracked):
            o = self.out()
            self.assertEqual(self.run_it(out=o), 0)
        r = self.load(o); f = r["bf16"]["files"]["m.safetensors"]
        self.assertEqual((r["status"], r["ready_for_inference"]), ("CPU_HEADER_INVENTORY_ONLY", False))
        self.assertEqual(f["dtype_counts"], {"I32": 1, "I64": 1})
        self.assertEqual((f["suffix_counts"][".qweight"], f["tensors"]["b.g_idx"]["shape"]), (1, [0]))
        hl = len(json.dumps(H).encode())
        self.assertEqual(sum(reads), 2 * (8 + hl))
        self.assertTrue(all(x in (8, hl) for x in reads))

    def test_header_errors(self):
        cases = [(b"abc", "truncated header length prefix"),
                 (struct.pack("<Q", 0) + b"{}", "invalid header length"),
                 (struct.pack("<Q", 17 << 20) + b"{}", "invalid header length"),
                 (struct.pack("<Q", 99) + b"{}", "exceeds file size"),
                 (struct.pack("<Q", 4) + b"nope", "not valid JSON"),
                 (st({"a": e("F8_E4M3", [1], 0, 1)}, b"\0"), "unsupported dtype"),
                 (st({"a": e("F32", [2], 0, 2)}, b"\0\0"), "inconsistent"),
                 (st({"a": e("U8", [4], 0, 4), "b": e("U8", [4], 2, 6)}, b"\0" * 6), "overlapping"),
                 (st({"a": e("U8", [8], 0, 8)}, b"\0"), "outside payload"),
                 (st({"__metadata__": {"k": 1}, "a": e("U8", [1], 0, 1)}, b"\0"), "metadata")]
        for blob, needle in cases:
            with self.subTest(needle=needle):
                self.bad(blob, needle)

    def test_bad_shapes_and_offsets(self):
        for sh in ("x", [-1], [1.5], 3, [True]):
            w(os.path.join(self.b, "x.safetensors"), st({"a": e("U8", sh, 0, 4)}, b"\0" * 4))
            o = self.out()
            self.assertEqual(self.run_it(out=o), 1)
            self.assertIn("invalid shape", json.dumps(self.load(o)))
        for off in ([0, -1], [1, 0], [-1, 0], [0], "x", [0, 1.5]):
            w(os.path.join(self.b, "x.safetensors"),
              st({"a": {"dtype": "U8", "shape": [1], "data_offsets": off}}, b"\0"))
            o = self.out()
            self.assertEqual(self.run_it(out=o), 1)
            self.assertIn("data_offsets", json.dumps(self.load(o)))

    def test_dirs_and_existing_output(self):
        o = self.out()
        self.assertEqual(self.run_it(bf=os.path.join(self.d, "no"), out=o), 1)
        self.assertIn("missing model directory", json.dumps(self.load(o)))
        empty = os.path.join(self.d, "empty"); os.mkdir(empty)
        o = self.out()
        self.assertEqual(self.run_it(w4=empty, out=o), 1)
        self.assertIn("no .safetensors", json.dumps(self.load(o)))
        keep = os.path.join(self.d, "keep.json"); w(keep, b"KEEP")
        self.assertNotEqual(self.run_it(out=keep), 0)
        with open(keep, "rb") as f:
            self.assertEqual(f.read(), b"KEEP")

    def test_configs_and_oserror(self):
        w(os.path.join(self.b, "config.json"), b'{"bits": 4}')
        w(os.path.join(self.b, "quantize_config.json"), b'{bad')
        o = self.out()
        self.assertEqual(self.run_it(out=o), 1)
        r = self.load(o)
        self.assertEqual(r["w4"]["configs"]["config.json"]["json"], {"bits": 4})
        self.assertIn("quantize_config.json", json.dumps(r))
        w(os.path.join(self.b, "quantize_config.json"), b'{"group_size": 128}')
        with mock.patch.object(ci, "_sha", side_effect=OSError("boom")):
            o = self.out()
            self.assertEqual(self.run_it(out=o), 1)
        self.assertIn("read error", json.dumps(self.load(o)))


if __name__ == "__main__":
    unittest.main()
