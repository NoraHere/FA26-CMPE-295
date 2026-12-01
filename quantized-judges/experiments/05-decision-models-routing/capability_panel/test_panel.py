"""Invented CPU fixtures and corruption checks; no model loading or CUDA."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from validate import independent, RestrictedTrace, validate
from generate import build

ROOT=Path(__file__).resolve().parent


class OracleFixtures(unittest.TestCase):
    def test_arithmetic_by_hand(self):
        self.assertEqual(independent('percent',dict(initial_cents=100,discounts=[20,50])),'40/1')
        self.assertEqual(independent('fractions',dict(terms=[[1,3],[1,6]])),'1/2')
        self.assertEqual(independent('rates',dict(segments=[[3,2],[4,3]])),18)
        self.assertEqual(independent('modular',dict(modulus=15,congruences=[[3,2],[5,4]])),14)
        self.assertEqual(independent('budget',dict(start=100,fee=1,credits=[3],lines=[[2,7]])),88)

    def test_logic_by_hand(self):
        self.assertEqual(independent('truth_table',dict(variables=['A','B'],formula=['or','A','B'])),3)
        self.assertEqual(independent('ordering',dict(before=[['b','a'],['a','c']])),['b','a','c'])
        self.assertEqual(independent('sets',dict(universe=[1,2,3],sets=dict(A=[1],B=[2],C=[2],D=[3]),operation=0)),[1])
        self.assertEqual(independent('conditionals',dict(facts=['A'],symbols=['A','B','C','D'],rules=[[['A'],'B'],[['B','C'],'D']])),['A','B'])
        self.assertEqual(independent('constraints',dict(limit=4,target=5,odd_difference=True,exclude=1)),[[2,3]])

    def test_python_trace_and_rejection(self):
        examples=[('total = 0\nfor k in range(3):\n    total = total + k * 2\nresult = total',6),
                  ('a = [1,2,3,4]\nresult = a[1:4:2][::-1]',[4,2]),
                  ("d = {'a':2}\nfor k in ['a','a']:\n    d[k] = d[k] + 3\nresult = d['a']",8),
                  ('x = -3\nif x % 2 == 0:\n    result = x\nelse:\n    result = 7',7),
                  ('def f(n):\n    if n == 0:\n        return 2\n    return f(n-1)+n\nresult = f(3)',8)]
        for code,expected in examples: self.assertEqual(RestrictedTrace().run(code),expected)
        for code in ['import os','result = __import__("os")','result = (1).__class__','while True:\n    result=1','result = 2 ** 10000','for k in range(10000):\n    result=k']:
            with self.subTest(code=code),self.assertRaises(ValueError): RestrictedTrace().run(code)

    def test_records_by_hand(self):
        self.assertEqual(independent('latest_revision',dict(records=[dict(key='a',rev=2,value=8),dict(key='a',rev=1,value=99),dict(key='b',rev=1,value=3)])),11)
        self.assertEqual(independent('filter_aggregate',dict(records=[dict(units=3,price=4,approved=True,dept='a'),dict(units=7,price=8,approved=False,dept='a')],min_units=2,cap=5,dept='any')),12)
        self.assertEqual(independent('multi_hop',dict(start='a',tables=[{'a':'y','b':'x'},{'y':'z','x':'q'}],terminal={'z':9,'q':8})),9)
        self.assertEqual(independent('ranking',dict(records=[dict(id='z',score=5,faults=1),dict(id='a',score=5,faults=0)],take=2)),['a','z'])
        self.assertEqual(independent('exceptions',dict(records=[dict(id='a',category='x',waived=True),dict(id='b',category='x',waived=False)],rates={'x':10},overrides={'a':99,'b':4})),4)

    def test_instructions_by_hand(self):
        self.assertEqual(independent('sort_unique',dict(values=[3,1,3,2],descending=True)),[3,2,1])
        self.assertEqual(independent('filter_transform',dict(values=[-2,0,1,2,4],minimum=0,divisor=2,multiplier=3,offset=1,reverse=True,take=2)),[13,7])
        self.assertEqual(independent('priority',dict(records=[['r','b'],[]],rules=[['r','R'],['b','B']],default='N')),['R','N'])
        self.assertEqual(independent('string_ops',dict(words=['ab','c','de'],drop=1,reverse=True,upper=True,separator=':')),'DE:C')
        self.assertEqual(independent('json_paths',dict(object={'x':[8,9]},paths=[['x',1],['x',0]])),[9,8])


class BankIntegrity(unittest.TestCase):
    def test_deterministic_and_complete(self):
        self.assertEqual(build(),build())
        self.assertEqual(validate(ROOT/'draft004')['status'],'PASS')

    def test_corruption_detected_even_with_updated_file_hash(self):
        for kind in ['oracle','label','wrong','pairwise','split']:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'bank'; shutil.copytree(ROOT/'draft004',path)
                rows=[json.loads(x) for x in (path/'answer-key.jsonl').read_text().splitlines()]
                if kind=='oracle': rows[0]['oracle']='0/1'
                if kind=='label': rows[0]['candidate_correct']=not rows[0]['candidate_correct']
                if kind=='wrong': rows[0]['known_wrong']=rows[0]['oracle']
                if kind=='pairwise': rows[4]['pairwise_gold']='B' if rows[4]['pairwise_gold']=='A' else 'A'
                if kind=='split': rows[0]['split']='TEST' if rows[0]['split']=='DEV' else 'DEV'
                content=''.join(json.dumps(r)+'\n' for r in rows).encode()
                (path/'answer-key.jsonl').write_bytes(content)
                manifest=json.loads((path/'manifest.json').read_text())
                manifest['files']['answer-key.jsonl']=dict(bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
                (path/'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaises(ValueError): validate(path)


if __name__=='__main__': unittest.main()
