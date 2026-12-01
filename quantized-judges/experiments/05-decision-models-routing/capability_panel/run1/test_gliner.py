import copy
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from gliner_runner import validate_schema,softmax,normalize_native,record_evidence,read_inputs

SCHEMA=Path(__file__).with_name('gliner-schema001.json')


def invented():
    schema=validate_schema(json.loads(SCHEMA.read_text(encoding='utf-8-sig')))
    logits=[[0.,1.],[0.,1.,2.,3.]]
    heads=[]; public={}
    for name,lg in zip(schema['tasks'],logits):
        labels=list(schema['tasks'][name]['labels']); probs=softmax(lg)
        heads.append(dict(task=name,labels=labels,probabilities=probs,temperature=1.))
        public[name]=dict(label=labels[-1],confidence=probs[-1])
    return schema,logits,heads,public


class GLiNERPureFixtures(unittest.TestCase):
    def test_native_softmax_score_and_expected_index(self):
        schema,logits,heads,public=invented()
        raw,response=normalize_native(public,heads,logits,schema)
        self.assertAlmostEqual(response['answers']['escalation']['noul'],0.7310585786300049)
        self.assertAlmostEqual(response['answers']['difficulty']['score'],sum(i*p for i,p in enumerate(softmax(logits[1]))))
        self.assertEqual(raw['escalation']['logits'],[0.,1.])
    def test_binary_quantized_label_complement(self):
        schema,logits,heads,public=invented(); logits[0]=[1.,0.]; heads[0]['probabilities']=softmax(logits[0])
        public['escalation']=dict(label='quantized',confidence=heads[0]['probabilities'][0])
        _,response=normalize_native(public,heads,logits,schema)
        self.assertAlmostEqual(response['answers']['escalation']['noul'],0.2689414213699951)
    def test_wrong_source_and_scores_rejected(self):
        schema,logits,heads,public=invented()
        wrong=copy.deepcopy(schema); wrong['revision']='main'
        with self.assertRaises(ValueError): validate_schema(wrong)
        for mutation in ['confidence','probabilities','labels','nonfinite']:
            s,l,h,p=copy.deepcopy((schema,logits,heads,public))
            if mutation=='confidence': p['escalation']['confidence']=.1
            if mutation=='probabilities': h[0]['probabilities']=[.5,.5]
            if mutation=='labels': h[0]['labels'].reverse()
            if mutation=='nonfinite': l[0][0]=float('nan')
            with self.subTest(mutation=mutation),self.assertRaises(ValueError): normalize_native(p,h,l,s)
    def test_actual_token_join_and_cut_detection(self):
        splitter=lambda text,lower=True: ((m.group().lower(),m.start(),m.end()) for m in re.finditer(r'\w+|[^\w\s]',text))
        record=SimpleNamespace(text='A b.',input_ids=[1,2,3],text_tokens=['a','b','.'],start_token_idx=[0,2,3],end_token_idx=[1,3,4],schema_tokens_list=[['invented']])
        evidence=record_evidence(record,splitter,[1,2,3]); self.assertFalse(evidence['truncation_detected'])
        record.start_token_idx=[0]; record.end_token_idx=[1]
        evidence=record_evidence(record,splitter,[1,2,3]); self.assertTrue(evidence['truncation_detected'])
        self.assertEqual(evidence['rendering'][0]['trunc']['protected_cut'],2)
        with self.assertRaises(ValueError): record_evidence(record,splitter,[3,2,1])
    def test_no_label_fields_accepted_as_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'invented.jsonl'; row=dict(id='invented',group_id='g',state='Compute 7+8.',split='DEV')
            path.write_text(json.dumps(row)); self.assertEqual(read_inputs(path),[row])
            row['gold']=15; path.write_text(json.dumps(row))
            with self.assertRaises(ValueError): read_inputs(path)


if __name__=='__main__': unittest.main()
