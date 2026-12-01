import copy, hashlib, json, random, unittest
import token_plans as tp
def rank(pid):
    return hashlib.sha256(("direct-int4-judge-001|split|" + pid).encode("utf-8")).hexdigest()
def canon(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
def wiki():
    return [[i * 2048 + j for j in range(2048)] for i in range(128)]
def prompts(lengths=None):
    return [[i * 10000 + j for j in range(lengths[i] if lengths else 2)] for i in range(1200)]
class T(unittest.TestCase):
    def test_split_reference_hash_order(self):
        ids = [f"invented-{i:03d}" for i in range(300)]
        expected = sorted(ids, key=lambda p: (rank(p), p))
        fit, select = tp.split_groups(ids)
        self.assertEqual(fit, expected[:200])
        self.assertEqual(select, expected[200:])
        self.assertEqual(len(set(fit + select)), 300)
        self.assertFalse(set(fit) & set(select))
    def test_split_permutation_stability(self):
        ids = [f"invented-{i:03d}" for i in range(300)]
        shuffled = ids[:]
        random.Random(0).shuffle(shuffled)
        self.assertEqual(tp.split_groups(ids), tp.split_groups(shuffled))
    def test_split_rejects_invalid_ids(self):
        ids = [f"invented-{i:03d}" for i in range(300)]
        for bad in (ids[:-1], ids + ["extra"], ids[:-1] + [ids[0]],
                    ids[:-1] + [""], ids[:-1] + [1], "x" * 300):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(ValueError):
                    tp.split_groups(bad)
    def test_calibration_layout_and_provenance(self):
        w = wiki(); p = prompts(); plans = tp.calibration_plans(w, p, 7)
        wr = plans["WIKI_REPLAY"]; jm = plans["JUDGE_MIX"]; prov = plans["provenance"]
        self.assertEqual(wr, w)
        self.assertEqual(len(jm), 128)
        self.assertEqual(jm[:64], w[:64])
        self.assertEqual([len(r) for r in jm], [2048] * 128)
        self.assertEqual(sum(len(r) for r in jm), 262144)
        self.assertEqual(prov["original_stream_length"], sum(len(r) + 1 for r in p))
        self.assertEqual(prov["requested_token_budget"], 131072)
        self.assertTrue(prov["repetition"])
        self.assertEqual(prov["canonical_sha256"]["WIKI_REPLAY"], canon(w))
        self.assertEqual(prov["canonical_sha256"]["JUDGE_MIX"], canon(jm))
        self.assertFalse(prov["equal_unique_information_claimed"])
    def test_eos_boundary_and_repeated_stream(self):
        p = prompts([2047] + [2] * 1199); eos = 999
        plans = tp.calibration_plans(wiki(), p, eos); w = plans["JUDGE_MIX"][64:]
        self.assertEqual(w[0][:2047], p[0])
        self.assertEqual(w[0][-1], eos)
        self.assertEqual(w[1][0], p[1][0])
        stream = []
        for row in p:
            stream.extend(row); stream.append(eos)
        reps = (131072 + len(stream) - 1) // len(stream)
        expected = (stream * reps)[:131072]
        self.assertEqual([t for row in w for t in row], expected)
    def test_long_stream_not_repeated(self):
        p = prompts([120] * 1200); plans = tp.calibration_plans(wiki(), p, 3)
        prov = plans["provenance"]
        self.assertFalse(prov["repetition"])
        self.assertEqual(prov["original_stream_length"], 1200 * 121)
        stream = []
        for row in p:
            stream.extend(row); stream.append(3)
        got = [t for row in plans["JUDGE_MIX"][64:] for t in row]
        self.assertEqual(got, stream[:131072])
    def test_nonmutation_and_independent_rows(self):
        w = wiki(); p = prompts(); w0 = copy.deepcopy(w); p0 = copy.deepcopy(p)
        plans = tp.calibration_plans(w, p, 1)
        self.assertEqual(w, w0); self.assertEqual(p, p0)
        self.assertIsNot(plans["WIKI_REPLAY"][0], w[0])
        self.assertIsNot(plans["JUDGE_MIX"][0], w[0])
        plans["WIKI_REPLAY"][0][0] = -1
        plans["JUDGE_MIX"][0][0] = -1
        self.assertEqual(w, w0); self.assertEqual(p, p0)
    def test_calibration_rejects_invalid_inputs(self):
        w = wiki(); p = prompts()
        bad_wiki = (w[:127], w[:-1] + [w[0][:-1]], w[:-1] + [[-1] * 2048],
                    w[:-1] + [[True] * 2048], w[:-1] + [[1.0] * 2048])
        for bad in bad_wiki:
            with self.subTest(kind="wiki"):
                with self.assertRaises(ValueError):
                    tp.calibration_plans(bad, p, 0)
        bad_prompts = (p[:1199], p[:-1] + [[]], p[:-1] + [[-1]], p[:-1] + [[True]], p[:-1] + ["x"])
        for bad in bad_prompts:
            with self.subTest(kind="prompt"):
                with self.assertRaises(ValueError):
                    tp.calibration_plans(w, bad, 0)
        for eos in (-1, True, "0", 1.0):
            with self.subTest(kind="eos"):
                with self.assertRaises(ValueError):
                    tp.calibration_plans(w, p, eos)
