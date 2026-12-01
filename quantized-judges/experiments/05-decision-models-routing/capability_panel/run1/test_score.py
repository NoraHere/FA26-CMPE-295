import unittest
from score import score_text,parse_json,strict_equal


class ScorerFixtures(unittest.TestCase):
    def direct(self,text,gold,family='rates'): return score_text(text,'direct',dict(oracle=gold,family=family))
    def judge(self,text,fmt,gold='CORRECT'): return score_text(text,'judge',dict(format=fmt,judge_output_gold=gold))
    def test_json_exact_and_fences(self):
        self.assertTrue(self.direct(' 15 ',15)['strict_correct'])
        result=self.direct('```json\n15\n```',15)
        self.assertTrue(result['semantic_correct']); self.assertFalse(result['strict_correct'])
        self.assertTrue(self.direct('```\n[1, 2]\n```',[1,2])['semantic_correct'])
        for value in ['15\n16','Answer: 15','15 extra','```python\n15\n```','```json\n15\n```\nextra']:
            with self.subTest(value=value): self.assertTrue(self.direct(value,15)['invalid'])
    def test_types_not_coerced(self):
        for text in ['true','15.0','"15"']:
            result=self.direct(text,15); self.assertFalse(result['semantic_correct']); self.assertFalse(result['strict_format_valid'])
        self.assertFalse(self.direct('[1,true]',[1,1])['semantic_correct'])
        self.assertTrue(self.direct('"3/4"','3/4','fractions')['strict_correct'])
        self.assertFalse(self.direct('"6/8"','3/4','fractions')['semantic_correct'])
        self.assertTrue(self.direct('[[1,2]]',[[1,2]],'constraints')['strict_correct'])
        self.assertFalse(self.direct('[1,2]',[[1,2]],'constraints')['strict_format_valid'])
    def test_nonfinite_duplicates(self):
        for value in ['NaN','Infinity','-Infinity','1e999','{"a":1,"a":1}','[NaN]']:
            with self.subTest(value=value),self.assertRaises(ValueError): parse_json(value)
    def test_exact_judge_formats(self):
        self.assertTrue(self.judge(' CORRECT\n','binary_only')['strict_correct'])
        self.assertTrue(self.judge('B','pairwise','B')['strict_correct'])
        self.assertTrue(self.judge('{"verdict":"CORRECT"}','json_verdict')['strict_correct'])
        for text in ['Correct','CORRECT.','Reason CORRECT','A or B']:
            self.assertTrue(self.judge(text,'binary_only')['invalid'])
        for text in ['{"verdict":"CORRECT","why":"yes"}','{"verdict":"CORRECT","verdict":"CORRECT"}','```json\n{"verdict":"CORRECT"}\n```']:
            self.assertTrue(self.judge(text,'json_verdict')['invalid'])
    def test_final_marker_contract(self):
        for fmt in ['explanation_final','evidence_final']:
            self.assertTrue(self.judge('7+8=15.\nFINAL: CORRECT',fmt)['strict_correct'])
            result=self.judge('FINAL: CORRECT',fmt)
            self.assertTrue(result['semantic_correct']); self.assertFalse(result['strict_correct'])
            inline=self.judge('because FINAL: CORRECT',fmt)
            self.assertTrue(inline['semantic_correct']); self.assertFalse(inline['strict_correct'])
            for text in ['FINAL: CORRECT\nextra','FINAL: INCORRECT\nFINAL: CORRECT','FINAL: UNKNOWN\nFINAL: CORRECT','Final: CORRECT']:
                self.assertTrue(self.judge(text,fmt)['invalid'])


if __name__=='__main__': unittest.main()
