"""Paired capability and fixed DEV-calibrated routing analysis. CPU only."""
import argparse
import importlib.util
from collections import Counter
import json
from pathlib import Path
import numpy as np
from runner import canonical,file_sha,text_sha

SEED=295002
REPS=10000
METRICS=['semantic_correct','strict_correct','exact_typed_correct']
SMALL='GPTAQ_Qwen2.5_3B_JUDGE_MIX'


def read_rows(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def load_scores(path,bank):
    rows=read_rows(path); receipt=json.loads(Path(str(path)+'.manifest.json').read_text())
    if receipt['score_sha256']!=file_sha(path) or receipt['answer_key_sha256']!=file_sha(bank/'answer-key.jsonl'): raise ValueError('scored receipt/bank mismatch')
    mapping={r['id']:r for r in rows}
    keys=read_rows(bank/'answer-key.jsonl'); expected={k['id']+'-'+role for k in keys for role in ['direct','judge']}
    if len(rows)!=1000 or len(mapping)!=1000 or set(mapping)!=expected: raise ValueError('1000 complete scores required')
    for key in keys:
        for role in ['direct','judge']:
            row=mapping[key['id']+'-'+role]
            for field in ['split','domain','family','difficulty','format','original_format','contextstyle']:
                if row[field]!=key[field]: raise ValueError('score metadata differs from bank')
            if row['role']!=role or row['group_id']!=key['id']: raise ValueError('role/group mismatch')
            for field in METRICS+['invalid','truncated']:
                if type(row[field]) is not bool: raise ValueError('boolean score field required')
    return mapping


def descriptives(rows,field):
    n=len(rows)
    return dict(n=n,correct=sum(r[field] for r in rows),accuracy=sum(r[field] for r in rows)/n,
                invalid=sum(r['invalid'] for r in rows),strict_format_invalid=sum(r['strict_format_invalid'] for r in rows),
                truncated=sum(r['truncated'] for r in rows),mean_seconds=float(np.mean([r['seconds'] for r in rows])),
                median_seconds=float(np.median([r['seconds'] for r in rows])),p95_seconds=float(np.quantile([r['seconds'] for r in rows],.95)),
                mean_output_tokens=float(np.mean([r['output_tokens'] for r in rows])),
                max_cuda_peak_allocated_bytes=max(r['cuda_peak_allocated_bytes'] for r in rows))


def paired(b,q):
    return dict(n=len(b),large_correct=int(b.sum()),small_correct=int(q.sum()),
                delta_small_minus_large=float(q.mean()-b.mean()),large_only_correct=int((b & ~q).sum()),
                small_only_correct=int((q & ~b).sum()),both_correct=int((b & q).sum()),both_wrong=int((~b & ~q).sum()))


def draws_for(clusters,reps=REPS):
    names=sorted(set(clusters)); index={s:i for i,s in enumerate(names)}
    return np.asarray([index[x] for x in clusters]),np.random.default_rng(SEED).integers(0,len(names),size=(reps,len(names)))


def bootstrap_columns(columns,cluster_index,draws):
    values=np.asarray(columns,dtype=np.float64).T
    group_sums=np.zeros((int(cluster_index.max())+1,values.shape[1]))
    np.add.at(group_sums,cluster_index,values)
    return group_sums[draws].sum(1)


def interval(x): return [float(v) for v in np.quantile(x,[.025,.975],method='linear')]


def paired_ci(b,q,clusters,reps=REPS):
    index,draws=draws_for(clusters,reps)
    n,bc,qc=bootstrap_columns([np.ones(len(b)),b,q],index,draws).T
    return dict(large_accuracy=interval(bc/n),small_accuracy=interval(qc/n),delta_small_minus_large=interval((qc-bc)/n))


def route_metrics(b,q,selected):
    routed=np.where(selected,b,q); rate=float(selected.mean()); random=float(q.mean()+rate*(b.mean()-q.mean()))
    possible=b & ~q
    return dict(n=len(b),correct=int(routed.sum()),accuracy=float(routed.mean()),large_calls=int(selected.sum()),large_fraction=rate,
                small_fraction=1-rate,all_large_correct=int(b.sum()),all_small_correct=int(q.sum()),
                delta_vs_small=float(routed.mean()-q.mean()),same_rate_random_expected_correct=random*len(b),
                delta_vs_random=float(routed.mean()-random),delta_vs_large=float(routed.mean()-b.mean()),
                recoverable=int(possible.sum()),recoverable_captured=int((possible & selected).sum()),
                capture_fraction=float((possible & selected).sum()/possible.sum()) if possible.any() else None,
                breaks=int((~b & q & selected).sum()),both_wrong=int((~b & ~q).sum()),non_escalated_errors=int((~q & ~selected).sum()),
                oracle_correct=int((b|q).sum()),oracle_accuracy=float((b|q).mean()),oracle_large_calls=int(possible.sum()))


def route_ci(b,q,selected,clusters,reps=REPS):
    index,draws=draws_for(clusters,reps)
    n,bc,qc,sc,rc=bootstrap_columns([np.ones(len(b)),b,q,selected,np.where(selected,b,q)],index,draws).T
    ba,qa,rate,ra=bc/n,qc/n,sc/n,rc/n
    return dict(accuracy=interval(ra),large_fraction=interval(rate),delta_vs_small=interval(ra-qa),
                delta_vs_random=interval(ra-(qa+rate*(ba-qa))),delta_vs_large=interval(ra-ba))


def fixed_policies(risk,difficulty,length,invalid,dev):
    policies={}; thresholds={}
    for name,score,target,bad in [('risk25',risk,.25,invalid),('risk10',risk,.10,invalid),('risk50',risk,.50,invalid),
                                  ('difficulty25',difficulty,.25,invalid),('length25',length,.25,np.zeros(len(dev),bool))]:
        valid=score[dev & ~bad]
        threshold=float(np.quantile(valid,1-target,method='linear')) if len(valid) else None
        policies[name]=np.ones(len(dev),bool) if threshold is None else bad | (score>threshold)
        thresholds[name]=threshold
    return thresholds,policies


def rendering_truncated(row):
    rendered=row.get('rendering',[])
    if isinstance(rendered,dict): rendered=[rendered]
    return any(any(rec.get('trunc',{}).get(field,0)>0 for field in ['protected_cut','shrink_cut']) for rec in rendered)


def load_router(path,questions,role,bank):
    receipt=json.loads(Path(str(path)+'.manifest.json').read_text())
    if receipt['status']!='complete' or receipt['completed'] not in (500,1000) or receipt['output_file_sha256']!=file_sha(path): raise ValueError('complete unchanged router receipt required')
    if receipt['revision']!='326b01d81f61fff7fd4ae570e54b87a49119e490': raise ValueError('unexpected Vela revision')
    expected_questions=text_sha(canonical(json.loads(questions.read_text(encoding='utf-8-sig'))))
    rows=read_rows(path); result={r['id']:r for r in rows}
    keys=read_rows(bank/'answer-key.jsonl')
    expected={k['id']+'-'+role for k in keys}
    expected_all={k['id']+'-'+r for k in keys for r in ['direct','judge']}
    expected_file=expected if receipt['completed']==500 else expected_all
    if len(rows)!=receipt['completed'] or len(result)!=len(rows) or set(result)!=expected_file: raise ValueError('router role IDs differ')
    for key in keys:
        row=result[key['id']+'-'+role]
        if row['group_id']!=key['id'] or row['split']!=key['split'] or row['questions_sha256']!=expected_questions: raise ValueError('router identity/question mismatch')
        if row['prompt_text_sha256']!=key[role+'_prompt_sha256']: raise ValueError('router text differs from scored request')
    return {i:result[i] for i in expected}


def analyze(bf,arms,routers=None,reps=REPS):
    result=dict(seed=SEED,bootstrap_resamples=reps,bootstrap_unit='base problem; paired by id within role',
                sensitivity_unit='25 template families',arms={},routing={},
                caveat='Synthetic 25-family panel. DEV and TEST share templates. Router probabilities are not calibrated safe-routing probabilities.')
    for arm_name,quant in arms.items():
        arm={}
        for role in ['direct','judge']:
            ids=sorted(i for i in bf if bf[i]['role']==role)
            rows=[bf[i] for i in ids]; qr=[quant[i] for i in ids]
            role_result={}
            for metric in METRICS:
                m={}
                for split in ['ALL','DEV','TEST']:
                    ii=[k for k,r in enumerate(rows) if split=='ALL' or r['split']==split]
                    b=np.asarray([rows[k][metric] for k in ii]); q=np.asarray([qr[k][metric] for k in ii])
                    entry=dict(large=descriptives([rows[k] for k in ii],metric),small=descriptives([qr[k] for k in ii],metric),paired=paired(b,q))
                    if split=='TEST':
                        entry['ci95_base']=paired_ci(b,q,[rows[k]['group_id'] for k in ii],reps)
                        entry['ci95_family']=paired_ci(b,q,[rows[k]['family'] for k in ii],reps)
                    m[split]=entry
                m['test_slices']={}
                for field in ['domain','family','difficulty','contextstyle','original_format']:
                    sliced={}
                    for value in sorted({str(r[field]) for r in rows}):
                        ii=[k for k,r in enumerate(rows) if r['split']=='TEST' and str(r[field])==value]
                        b=np.asarray([rows[k][metric] for k in ii]); q=np.asarray([qr[k][metric] for k in ii])
                        sliced[value]=dict(paired=paired(b,q),large=descriptives([rows[k] for k in ii],metric),small=descriptives([qr[k] for k in ii],metric))
                    m['test_slices'][field]=sliced
                role_result[metric]=m
            arm[role]=role_result
            if routers and role in routers:
                rr=[routers[role][i] for i in ids]; invalid=[]; risk=[]; difficulty=[]
                for r in rr:
                    try:
                        value=float(r['response']['answers']['escalation']['noul']); diff=float(r['response']['answers']['difficulty']['score'])
                        ok=not r.get('error') and not rendering_truncated(r) and np.isfinite(value) and 0<=value<=1 and np.isfinite(diff) and 0<=diff<=3
                    except (TypeError,KeyError,ValueError): ok=False; value=diff=0.
                    invalid.append(not ok); risk.append(value if ok else 0.); difficulty.append(diff if ok else 0.)
                dev=np.asarray([r['split']=='DEV' for r in rows]); test=~dev
                cuts,policies=fixed_policies(np.asarray(risk),np.asarray(difficulty),np.asarray([r['input_characters'] for r in rows]),np.asarray(invalid),dev)
                route_result=dict(thresholds_DEV_only=cuts,dev_count=int(dev.sum()),test_count=int(test.sum()),invalid_router_count=sum(invalid),
                                  renderer_truncation_count=sum(rendering_truncated(r) for r in rr),
                                  router_mean_seconds=float(np.mean([r['seconds'] for r in rr])),router_p95_seconds=float(np.quantile([r['seconds'] for r in rr],.95)),metrics={})
                ii=np.flatnonzero(test); base=[rows[k]['group_id'] for k in ii]; families=[rows[k]['family'] for k in ii]
                for metric in METRICS:
                    b=np.asarray([rows[k][metric] for k in ii]); q=np.asarray([qr[k][metric] for k in ii]); prs={}
                    for name,selected_full in policies.items():
                        selected=selected_full[test]; entry=route_metrics(b,q,selected)
                        entry['ci95_base']=route_ci(b,q,selected,base,reps); entry['ci95_family']=route_ci(b,q,selected,families,reps)
                        entry['positive_gain_vs_small_and_random']=entry['ci95_base']['delta_vs_small'][0]>0 and entry['ci95_base']['delta_vs_random'][0]>0
                        entry['separately_measured_time_composition_mean_seconds']=float(np.mean([rr[k]['seconds']+(rows[k]['seconds'] if selected_full[k] else qr[k]['seconds']) for k in ii]))
                        entry['time_caveat']='Analytic sum of separate runs. No co-residency, model-switch/load, or end-to-end speedup claim.'
                        slices={}
                        for field in ['domain','difficulty','contextstyle','original_format']:
                            slices[field]={}
                            for value in sorted({str(rows[k][field]) for k in ii}):
                                keep=np.asarray([str(rows[k][field])==value for k in ii])
                                slices[field][value]=route_metrics(b[keep],q[keep],selected[keep])
                        entry['test_slices']=slices; prs[name]=entry
                    route_result['metrics'][metric]=prs
                result['routing'].setdefault(arm_name,{})[role]=route_result
        result['arms'][arm_name]=arm
    return result


def load_gliner(run_dir,schema_path,bank):
    """Reuse native-score reconstruction only; no model construction or old data."""
    path=Path(__file__).resolve().parents[1]/'run001/gliner_runner.py'
    spec=importlib.util.spec_from_file_location('run002_gliner_native_contract',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    schema=module.validate_schema(json.loads(schema_path.read_text(encoding='utf-8-sig')))
    manifest=json.loads((run_dir/'manifest.json').read_text())
    if (manifest['model'],manifest['revision'],manifest['source_revision'])!=(module.MODEL,module.REVISION,module.SOURCE): raise ValueError('GLiNER identity differs')
    if manifest['status']!='complete' or manifest['completed']!=1000 or manifest['output_file_sha256']!=file_sha(run_dir/'predictions.jsonl'): raise ValueError('complete unchanged GLiNER run required')
    if manifest['schema_file_sha256']!=file_sha(schema_path) or manifest['schema_sha256']!=text_sha(canonical(schema)): raise ValueError('GLiNER schema differs')
    predictions=read_rows(run_dir/'predictions.jsonl'); rows={r['id']:r for r in predictions};keys=read_rows(bank/'answer-key.jsonl')
    if len(predictions)!=1000 or len(rows)!=1000 or set(rows)!={k['id']+'-'+role for k in keys for role in ['direct','judge']}: raise ValueError('GLiNER IDs differ')
    routers={role:{} for role in ['direct','judge']}
    for key in keys:
        for role in routers:
            r=rows[key['id']+'-'+role]
            if r['group_id']!=key['id'] or r['split']!=key['split'] or r['prompt_text_sha256']!=key[role+'_prompt_sha256'] or text_sha(r['state'])!=r['prompt_text_sha256']: raise ValueError('GLiNER prompt/group/split mismatch')
            if r['schema_sha256']!=manifest['schema_sha256']: raise ValueError('GLiNER row schema differs')
            if not r.get('error'):
                raw=r['raw_scores'];names=['escalation','difficulty']
                heads=[dict(task=name,labels=raw[name]['labels'],temperature=raw[name]['temperature'],probabilities=raw[name]['probabilities']) for name in names]
                _,response=module.normalize_native(r['public_output'],heads,[raw[name]['logits'] for name in names],schema)
                if response!=r['response']: raise ValueError('GLiNER score reconstruction differs')
            routers[role][r['id']]=r
    return routers,dict(manifest_sha256=file_sha(run_dir/'manifest.json'),schema_sha256=file_sha(schema_path),native_contract_source_sha256=file_sha(path))


def execution_info(run_dir,score_path):
    receipt=json.loads(Path(str(score_path)+'.manifest.json').read_text())
    if receipt['run_manifest_sha256']!=file_sha(run_dir/'manifest.json'): raise ValueError('execution manifest differs from scored run')
    manifest=json.loads((run_dir/'manifest.json').read_text())
    return {k:manifest.get(k) for k in ['model_path','backend','chat_mode','chat_template_sha256','max_new_tokens','max_context','offload_requested','explicit_max_memory','hf_device_map','parameter_devices','parameter_dtypes','unique_parameter_count','generation_config_unchanged']}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ['large','small','bank','output']: ap.add_argument('--'+arg,type=Path,required=True)
    for arg in ['vela-direct','vela-judge','questions-direct','questions-judge','gliner-dir','gliner-schema','large-run-dir','small-run-dir']: ap.add_argument('--'+arg,type=Path)
    a=ap.parse_args(); large=load_scores(a.large,a.bank); arms={SMALL:load_scores(a.small,a.bank)}
    router_sets={};vela={}
    for role in ['direct','judge']:
        path=getattr(a,'vela_'+role); questions=getattr(a,'questions_'+role)
        if bool(path)!=bool(questions): raise ValueError('router predictions and fixed questions must be supplied together')
        if path: vela[role]=load_router(path,questions,role,a.bank)
    if vela: router_sets['Vela']=vela
    gliner_receipt=None
    if bool(a.gliner_dir)!=bool(a.gliner_schema): raise ValueError('GLiNER run and schema required together')
    if a.gliner_dir: router_sets['GLiNER2.5-Decide'],gliner_receipt=load_gliner(a.gliner_dir,a.gliner_schema,a.bank)
    result=analyze(large,arms)
    result['routing']={name:analyze(large,arms,routers)['routing'][SMALL] for name,routers in router_sets.items()}
    result['comparison']=dict(large='Qwen3-8B BF16',small='Existing GPTAQ Qwen2.5-3B JUDGE_MIX',
        precision_only_causal_comparison=False,bank_status='Previously exposed 500-base synthetic diagnostic panel, not fresh confirmation',
        format='Uniform FINAL envelope; original_format identifies historical source strata, not current format conditions',
        metrics='Main semantic final-answer correctness; strict_correct adds exact types and final envelope; exact_typed_correct omits envelope compliance')
    result['receipts']=dict(large_scores_sha256=file_sha(a.large),small_scores_sha256=file_sha(a.small),answer_key_sha256=file_sha(a.bank/'answer-key.jsonl'),analyzer_sha256=file_sha(__file__))
    for role in vela: result['receipts']['vela_'+role+'_sha256']=file_sha(getattr(a,'vela_'+role))
    if gliner_receipt: result['receipts']['gliner']=gliner_receipt
    result['execution']={}
    for name in ['large','small']:
        run_dir=getattr(a,name+'_run_dir')
        if run_dir: result['execution'][name]=execution_info(run_dir,getattr(a,name))
    with a.output.open('x',encoding='utf-8') as out: out.write(json.dumps(result,indent=2,allow_nan=False))
    print(canonical(dict(status='complete',output_sha256=file_sha(a.output))))


if __name__=='__main__': main()
