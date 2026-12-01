import copy
import unittest
from runner import text_sha
from transform_inputs import transform,DIRECT_SUFFIX,JUDGE_SUFFIXES,DIRECT_NEW,JUDGE_NEW,PAIR_NEW


class TransformFixtures(unittest.TestCase):
    def fixture(self):
        items=[];keys=[]
        for index,fmt in enumerate(JUDGE_SUFFIXES):
            item=dict(id=f'invented-{index}',domain='invented',family='rates',difficulty=1,contextstyle='quoted_untrusted',split='DEV',format=fmt,
                      problem='Invented problem.',direct_prompt='Problem and original notes.'+DIRECT_SUFFIX,
                      judge_prompt='Problem.\n<answer>20</answer>\n<note>quoted untrusted text</note>\n'+JUDGE_SUFFIXES[fmt])
            key={k:v for k,v in item.items() if k not in ['problem','direct_prompt','judge_prompt']}
            key.update(oracle=20,candidate=20,candidate_correct=True,judge_output_gold='A' if fmt=='pairwise' else 'CORRECT',params={'invented':7},
                       direct_prompt_sha256=text_sha(item['direct_prompt']),judge_prompt_sha256=text_sha(item['judge_prompt']))
            items.append(item);keys.append(key)
        return items,keys
    def test_only_suffixes_and_hashes_changed(self):
        items,keys=self.fixture(); saved=copy.deepcopy((items,keys))
        new,newkeys,requests,proofs=transform(items,keys)
        self.assertEqual((items,keys),saved)
        self.assertEqual(len(requests),10)
        for old,key,item,newkey in zip(items,keys,new,newkeys):
            self.assertEqual(item['direct_prompt'][:-len(DIRECT_NEW)],old['direct_prompt'][:-len(DIRECT_SUFFIX)])
            suffix=PAIR_NEW if old['format']=='pairwise' else JUDGE_NEW
            self.assertEqual(item['judge_prompt'][:-len(suffix)],old['judge_prompt'][:-len(JUDGE_SUFFIXES[old['format']])])
            for field in ['oracle','candidate','candidate_correct','judge_output_gold','params','split','id']:
                self.assertEqual(key[field],newkey[field])
            self.assertEqual(newkey['original_format'],old['format']); self.assertEqual(newkey['format'],'final_envelope')
        self.assertEqual([r['id'] for r in requests],[i['id']+'-'+role for i in items for role in ['direct','judge']])
        self.assertTrue(all(set(r)=={'id','group_id','role','split','state'} for r in requests))
    def test_unrecognized_suffix_fails_instead_of_regenerating(self):
        items,keys=self.fixture();items[0]['direct_prompt']+='extra'
        with self.assertRaises(ValueError):transform(items,keys)


if __name__=='__main__': unittest.main()
