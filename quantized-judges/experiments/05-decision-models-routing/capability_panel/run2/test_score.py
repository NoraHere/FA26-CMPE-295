import unittest
from decimal import Decimal
from score import score_text,extraction,parse_json,semantic_equal


def direct(text,gold,family='rates'):
    return score_text(text,'direct',dict(oracle=gold,family=family))


class ScorerFixtures(unittest.TestCase):
    def test_final_with_reasoning_and_thinking(self):
        for prefix in ['', 'We compute it.\n','<think>reasoning</think>\n','<think>unfinished reasoning\n']:
            row=direct(prefix+'FINAL: 20',20)
            self.assertTrue(row['semantic_correct']); self.assertTrue(row['strict_correct'])
        self.assertFalse(direct('Reason FINAL: 20',20)['strict_correct'])
        self.assertTrue(direct('Reason FINAL: 20',20)['semantic_correct'])
    def test_deterministic_fallbacks_and_final_literal(self):
        for text in ['20','```json\n20\n```','{"answer":20}','{"result":"20"}','```json\n{"result":20}\n```']:
            row=direct(text,20); self.assertTrue(row['semantic_correct']); self.assertFalse(row['strict_correct'])
        self.assertFalse(direct('FINAL: {"result":20}',20)['semantic_correct'])
        self.assertTrue(direct('FINAL: {"result":20}',{'result':20},'invented')['semantic_correct'])
        for text in ['20\n21','{"answer":20,"result":21}','{"answer":{"result":20}}','Reason: 20','FINAL: 20\nextra','FINAL: 20\nFINAL: 20']:
            with self.subTest(text=text): self.assertTrue(direct(text,20)['invalid'])
    def test_exact_numeric_equality_and_original_strings(self):
        for text in ['FINAL: 20.0','FINAL: 2e1','FINAL: "20"','FINAL: "2e1"']:
            row=direct(text,20); self.assertTrue(row['semantic_correct']); self.assertFalse(row['strict_correct'])
        self.assertFalse(direct('FINAL: true',1)['semantic_correct'])
        self.assertFalse(direct('FINAL: 9007199254740993.0',9007199254740992)['semantic_correct'])
        self.assertTrue(direct('FINAL: 9007199254740993.0',9007199254740993)['semantic_correct'])
        self.assertFalse(direct('FINAL: 20','20','string_ops')['semantic_correct'])
        self.assertTrue(direct('FINAL: ["1",2.0]',[1,2],'sort_unique')['semantic_correct'])
        self.assertFalse(direct('FINAL: [2,1]',[1,2],'sort_unique')['semantic_correct'])
    def test_reduced_fractions_not_relaxed(self):
        self.assertTrue(direct('FINAL: "3/4"','3/4','fractions')['strict_correct'])
        for text in ['FINAL: "6/8"','FINAL: 0.75','FINAL: "03/4"','FINAL: "3/04"']:
            self.assertFalse(direct(text,'3/4','fractions')['semantic_correct'])
    def test_nonfinite_and_duplicate_json_rejected(self):
        for value in ['NaN','Infinity','{"a":1,"a":1}','[NaN]']:
            with self.assertRaises(ValueError): parse_json(value)
    def test_judge_labels_and_conflicts(self):
        key=dict(judge_output_gold='CORRECT')
        for text in ['FINAL: CORRECT','Reasoning.\nFINAL: CORRECT','CORRECT','{"verdict":"CORRECT"}']:
            self.assertTrue(score_text(text,'judge',key)['semantic_correct'])
        for text in ['FINAL: CORRECT\nFINAL: INCORRECT','CORRECT\nINCORRECT','{"verdict":"CORRECT","answer":"INCORRECT"}','FINAL: A','FINAL: "CORRECT"']:
            self.assertTrue(score_text(text,'judge',key)['invalid'])
        self.assertFalse(score_text('FINAL: INCORRECT','judge',key)['semantic_correct'])
        self.assertTrue(score_text('FINAL: B','judge',dict(judge_output_gold='B'))['strict_correct'])


if __name__=='__main__': unittest.main()
