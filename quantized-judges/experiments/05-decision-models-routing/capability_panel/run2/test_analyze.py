import copy
import unittest
import numpy as np
from analyze import fixed_policies,paired,route_metrics,paired_ci,route_ci,analyze


def fixture():
    bf={}; q={}; router={role:{} for role in ['direct','judge']}
    for group in range(10):
        for role in ['direct','judge']:
            iid=f'invented-{group}-{role}'
            row=dict(id=iid,group_id=f'g{group}',role=role,split='DEV' if group<2 else 'TEST',
                     domain='invented',family='family'+str(group%2),difficulty=1,format='final_envelope',original_format='binary_only',contextstyle='concise',
                     semantic_correct=group%3!=0,strict_correct=group%3!=0,exact_typed_correct=group%3!=0,invalid=False,strict_format_invalid=False,
                     truncated=False,seconds=.1,input_tokens=20,output_tokens=3,input_characters=50+group,
                     cuda_peak_allocated_bytes=100)
            bf[iid]=row
            q[iid]=dict(row,semantic_correct=group%4!=0,strict_correct=group%4!=0,exact_typed_correct=group%4!=0,seconds=.05)
            router[role][iid]=dict(seconds=.01,response={'answers':{'escalation':{'noul':group/10},'difficulty':{'score':group/4}}})
    return bf,q,router


class AnalysisFixtures(unittest.TestCase):
    def test_renderer_truncation_fails_closed(self):
        b,q,router=fixture()
        iid='invented-2-direct'
        router['direct'][iid]['response']['answers']['escalation']['noul']=0.
        base=analyze(b,{'invented':q},router,reps=100)
        for field in ['protected_cut','shrink_cut']:
            altered=copy.deepcopy(router)
            altered['direct'][iid]['rendering']=[dict(n_tokens=534,seg_lens={'user':82},trunc={field:1})]
            report=analyze(b,{'invented':q},altered,reps=100)
            result=report['routing']['invented']['direct']
            self.assertEqual(result['renderer_truncation_count'],1)
            self.assertEqual(result['invalid_router_count'],1)
            self.assertEqual(result['metrics']['semantic_correct']['risk25']['large_calls'],
                             base['routing']['invented']['direct']['metrics']['semantic_correct']['risk25']['large_calls']+1)

    def test_DEV_quantiles_ties_invalid_and_no_TEST_fit(self):
        risk=np.asarray([0.,1.,2.,3.,2.25,9.]); dev=np.asarray([1,1,1,1,0,0],bool); bad=np.zeros(6,bool)
        cuts,policies=fixed_policies(risk,risk,np.arange(6),bad,dev)
        self.assertEqual(cuts['risk25'],2.25)
        self.assertFalse(policies['risk25'][4]); self.assertTrue(policies['risk25'][5])
        changed=risk.copy(); changed[~dev]=-100
        other,_=fixed_policies(changed,changed,np.arange(6),bad,dev)
        self.assertEqual(cuts,other)
        bad[4]=True
        _,policies=fixed_policies(risk,risk,np.arange(6),bad,dev)
        self.assertTrue(policies['risk25'][4])
    def test_counts_and_random(self):
        b=np.asarray([1,0,1,0],bool); q=np.asarray([0,1,1,0],bool); selected=np.asarray([1,0,0,0],bool)
        result=route_metrics(b,q,selected)
        self.assertEqual(result['correct'],3); self.assertEqual(result['same_rate_random_expected_correct'],2.)
        self.assertEqual(result['recoverable_captured'],1); self.assertEqual(result['breaks'],0)
        self.assertEqual(result['oracle_correct'],3)
        p=paired(b,q); self.assertEqual(p['both_wrong'],1); self.assertEqual(p['small_only_correct'],1)
    def test_paired_bootstrap_reproducible(self):
        b=np.asarray([1,1,0,0],bool); q=np.zeros(4,bool); clusters=['a','a','b','b']
        first=paired_ci(b,q,clusters,reps=200)
        self.assertEqual(first,paired_ci(b,q,clusters,reps=200))
        self.assertEqual(first['delta_small_minus_large'],[-1.,0.])
        route=route_ci(b,q,np.ones(4,bool),clusters,reps=200)
        self.assertEqual(route['delta_vs_random'],[0.,0.])
    def test_role_split_and_router_policies(self):
        b,q,router=fixture(); report=analyze(b,{'invented':q},router,reps=100)
        for role in ['direct','judge']:
            self.assertEqual(report['arms']['invented'][role]['semantic_correct']['ALL']['paired']['n'],10)
            self.assertEqual(report['arms']['invented'][role]['semantic_correct']['TEST']['paired']['n'],8)
            self.assertEqual(len(report['routing']['invented'][role]['metrics']['semantic_correct']),5)
        altered=copy.deepcopy(router)
        for role in altered:
            for iid,row in altered[role].items():
                if b[iid]['split']=='TEST': row['response']['answers']['escalation']['noul']=0.
        other=analyze(b,{'invented':q},altered,reps=100)
        for role in ['direct','judge']:
            self.assertEqual(report['routing']['invented'][role]['thresholds_DEV_only'],other['routing']['invented'][role]['thresholds_DEV_only'])


if __name__=='__main__': unittest.main()
