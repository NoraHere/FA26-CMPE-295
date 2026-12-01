import hashlib, random, unittest
from decimal import Decimal
from fractions import Fraction
import fresh_selector as fs
def rank(i):
    return hashlib.sha256(("direct-int4-judge-001|fresh|" + str(i)).encode("utf-8")).hexdigest()
def question(i):
    return f"q{i} " + " ".join(f"w{i}-{j}" for j in range(13))
NEAR_BASE = "qnear " + " ".join(f"wnear-{j}" for j in range(12))
NEAR_A, NEAR_B = NEAR_BASE + " tailA", NEAR_BASE + " tailB"
EXCL_BASE = "qexcl " + " ".join(f"wexcl-{j}" for j in range(12))
EXCL_Q, EXCL_NEAR = EXCL_BASE + " tailX", EXCL_BASE + " tailY"
class H:
    def __init__(self):
        self.wrong_calls = self.render_calls = 0
    def question_hash(self, q):
        return hashlib.sha256(" ".join(q.lower().split()).encode("utf-8")).hexdigest()
    def shingle_set(self, q):
        words = q.lower().split()
        if len(words) <= 5:
            return {hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()}
        return {hashlib.sha256(" ".join(words[i:i + 5]).encode("utf-8")).hexdigest()
                for i in range(len(words) - 4)}
    def near_duplicate(self, sh, index, sizes):
        sh = set(sh); hits = {}
        for shingle in sh:
            for i in index.get(shingle, ()): hits[i] = hits.get(i, 0) + 1
        return any(5 * n >= 4 * (len(sh) + sizes[i] - n) for i, n in hits.items())
    def parse_reference(self, answer):
        try:
            reasoning, raw = answer.rsplit("####", 1)
            return reasoning.strip(), Fraction(raw.strip()), "ok"
        except (ValueError, ZeroDivisionError):
            return answer.split("####", 1)[0].strip(), None, "bad"
    def terminates(self, value):
        denominator = value.denominator
        while denominator % 2 == 0: denominator //= 2
        while denominator % 5 == 0: denominator //= 5
        return denominator == 1
    def render_decimal(self, value):
        self.render_calls += 1
        return format(Decimal(value.numerator) / Decimal(value.denominator), "f")
    def wrong_final(self, value, rid):
        self.wrong_calls += 1
        delta = Fraction(1) if value >= 0 else Fraction(-1)
        return value + delta, "plus_one" if delta > 0 else "minus_one"
def rows(n, special=None):
    order = sorted(range(n), key=lambda i: (rank(i), i))
    out = [{"source_index": i, "id": f"gsm8k-main-train-{i}",
            "question": question(i), "answer": f"reason {i} #### {i + 1}/2"} for i in range(n)]
    for pos, (q, answer) in (special or {}).items():
        i = order[pos]; out[i]["question"] = q
        if answer is not None: out[i]["answer"] = answer
    return out, order
class T(unittest.TestCase):
    def test_exact_split_and_hash_rank(self):
        rs, order = rows(500); out = fs.select_fresh(rs, (), (), (), H())
        selected, receipt = out["selected"], out["receipt"]
        self.assertEqual([r["role"] for r in selected], ["CONF_JUDGE"] * 300 + ["CONF_MATH"] * 200)
        self.assertEqual([r["source_index"] for r in selected], order)
        self.assertTrue(all(r["rank_sha256"] == rank(r["source_index"]) for r in selected))
        self.assertEqual((len(selected), receipt["conf_judge"], receipt["conf_math"],
                          receipt["reasons"]["accepted"]), (500, 300, 200, 500))
    def test_exclusions_and_dedup(self):
        h = H(); dup = question(9001)
        rs, order = rows(520, {0: (dup, None), 1: (dup, None), 3: (question(9002), None),
                               4: (NEAR_A, None), 5: (NEAR_B, None), 6: (EXCL_NEAR, None)})
        excluded = {order[2]}; hashes = {h.question_hash(rs[order[3]]["question"])}
        out = fs.select_fresh(rs, excluded, hashes, [h.shingle_set(EXCL_Q)], h)
        selected = out["selected"]; chosen = {r["source_index"] for r in selected}
        self.assertEqual(len(selected), 500)
        self.assertFalse({order[2], order[6]} & chosen)
        self.assertEqual(len(chosen & {order[0], order[1]}), 1)
        self.assertEqual(len(chosen & {order[4], order[5]}), 1)
        self.assertEqual(len(seen := [h.question_hash(r["question"]) for r in selected]), len(set(seen)))
        self.assertEqual(out["receipt"]["reasons"]["excluded_index"], 1)
        self.assertGreaterEqual(out["receipt"]["reasons"]["excluded_hash"], 2)
        self.assertGreaterEqual(out["receipt"]["reasons"]["near_duplicate"], 2)
        self.assertLess(out["receipt"]["examined_ranked"], out["receipt"]["eligible"])
        short = h.shingle_set("one two three four")
        self.assertEqual(len(short), 1); self.assertTrue(h.near_duplicate(short, {next(iter(short)): [0]}, [1]))
    def test_permutation_stability(self):
        rs, _ = rows(500); shuffled = rs[:]
        random.Random(11).shuffle(shuffled)
        first, second = (fs.select_fresh(x, (), (), (), H())["selected"] for x in (rs, shuffled))
        self.assertEqual([r["id"] for r in first], [r["id"] for r in second])
    def test_parser_and_nonterminating(self):
        h = H(); rs, order = rows(510, {0: (question(9003), "reason #### 1/3"),
                                        1: (question(9004), "reason #### nope"),
                                        2: (question(9005), "no delimiter")})
        out = fs.select_fresh(rs, (), (), (), h); chosen = {r["source_index"] for r in out["selected"]}
        self.assertEqual((len(chosen), {order[0], order[1], order[2]} & chosen), (500, set()))
        self.assertGreaterEqual(out["receipt"]["reasons"]["nonterminating"], 1)
        self.assertGreaterEqual(out["receipt"]["reasons"]["parse_not_ok"], 2)
    def test_source_validation(self):
        base = {"source_index": 0, "id": "gsm8k-main-train-0",
                "question": "SECRET_Q", "answer": "SECRET_A"}
        cases = [{**base, "source_index": True}, {**base, "source_index": -1},
                 {**base, "source_index": "0"}, {**base, "id": "bad"},
                 {**base, "id": "gsm8k-main-train-00"}, {**base, "question": 1},
                 {**base, "answer": None}]
        for bad in cases:
            with self.subTest(kind=type(bad).__name__):
                with self.assertRaises(ValueError) as caught:
                    fs.select_fresh([bad], (), (), (), H())
                self.assertNotIn("SECRET", str(caught.exception))
        for bad in ([base, {**base}], ["x"]):
            with self.subTest(kind="duplicate"):
                with self.assertRaises(ValueError):
                    fs.select_fresh(bad, (), (), (), H())
    def test_insufficient_supply(self):
        rs, _ = rows(499)
        with self.assertRaises(ValueError) as caught:
            fs.select_fresh(rs, (), (), (), H())
        self.assertIn("insufficient", str(caught.exception))
    def test_judge_decimal_and_wrong_delegation(self):
        h = H(); rs, order = rows(500, {0: (question(9006), "reason #### -1/2"),
                                        1: (question(9007), "reason #### 3/2")})
        selected = fs.select_fresh(rs, (), (), (), h)["selected"]
        by_index = {r["source_index"]: r for r in selected}
        self.assertEqual(by_index[order[0]]["role"], "CONF_JUDGE")
        expected = {order[0]: ("-0.5", "-1.5", "minus_one"), order[1]: ("1.5", "2.5", "plus_one")}
        for i, want in expected.items():
            self.assertEqual((by_index[i]["gold"], by_index[i]["wrong"], by_index[i]["wrong_rule"]), want)
        self.assertEqual((h.wrong_calls, h.render_calls), (300, 600))
        for record in selected[300:]:
            self.assertNotIn("gold", record); self.assertNotIn("wrong", record)
            self.assertNotIn("wrong_rule", record)
