"""Separate GLiNER extension over unchanged, hash-pinned paired-analysis functions."""
import argparse
import importlib.util
import json
from pathlib import Path
from gliner_runner import MODEL,REVISION,SOURCE,canonical,sha_file,sha_text,validate_schema,normalize_native

ANALYZER_SHA='0cb3ec374c33993ef5beb416f8903f178624fa5959370de01038dc6bce418965'


def load_shared(path):
    if sha_file(path)!=ANALYZER_SHA: raise ValueError('frozen shared analyzer source differs')
    spec=importlib.util.spec_from_file_location('capability_frozen_analyzer',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def load_predictions(run_dir,schema_path,bank):
    schema=validate_schema(json.loads(schema_path.read_text(encoding='utf-8-sig')))
    manifest=json.loads((run_dir/'manifest.json').read_text())
    if (manifest['model'],manifest['revision'],manifest['source_revision'])!=(MODEL,REVISION,SOURCE): raise ValueError('GLiNER model/source identity differs')
    if manifest['status']!='complete' or manifest['completed']!=1000: raise ValueError('complete1000 GLiNER predictions required')
    if sha_file(run_dir/'predictions.jsonl')!=manifest['output_file_sha256']: raise ValueError('GLiNER output receipt mismatch')
    if sha_file(schema_path)!=manifest['schema_file_sha256'] or sha_text(canonical(schema))!=manifest['schema_sha256']: raise ValueError('GLiNER schema changed')
    rows=[json.loads(x) for x in (run_dir/'predictions.jsonl').read_text().splitlines()]
    mapping={r['id']:r for r in rows}; keys=[json.loads(x) for x in (bank/'answer-key.jsonl').read_text().splitlines()]
    expected={k['id']+'-'+role for k in keys for role in ['direct','judge']}
    if len(rows)!=1000 or len(mapping)!=1000 or set(mapping)!=expected: raise ValueError('GLiNER IDs differ from bank')
    routers={role:{} for role in ['direct','judge']}
    for key in keys:
        for role in routers:
            row=mapping[key['id']+'-'+role]
            if row['group_id']!=key['id'] or row['split']!=key['split'] or row['prompt_text_sha256']!=key[role+'_prompt_sha256']: raise ValueError('GLiNER group/split/prompt join differs')
            if sha_text(row['state'])!=row['prompt_text_sha256'] or row['schema_sha256']!=manifest['schema_sha256']: raise ValueError('GLiNER row integrity mismatch')
            if not row.get('error'):
                raw=row['raw_scores']; names=['escalation','difficulty']
                heads=[dict(task=name,labels=raw[name]['labels'],temperature=raw[name]['temperature'],probabilities=raw[name]['probabilities']) for name in names]
                logits=[raw[name]['logits'] for name in names]
                checked,response=normalize_native(row['public_output'],heads,logits,schema)
                if checked!=raw or response!=row['response']: raise ValueError('GLiNER native score reconstruction differs')
                evidence=row['evidence']
                if sha_text(canonical(evidence['input_token_ids']))!=evidence['input_token_sha256']: raise ValueError('GLiNER token receipt mismatch')
            routers[role][row['id']]=row
    return routers,manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ['run-dir','schema','bank','bf16','gptaq','output']: ap.add_argument('--'+arg,type=Path,required=True)
    ap.add_argument('--gptaq-wiki',type=Path)
    ap.add_argument('--analysis-source',type=Path,default=Path(__file__).with_name('analyze.py'))
    a=ap.parse_args(); shared=load_shared(a.analysis_source)
    bf=shared.load_scores(a.bf16,a.bank); arms={'GPTAQ_JUDGE_MIX':shared.load_scores(a.gptaq,a.bank)}
    if a.gptaq_wiki: arms['GPTAQ_WIKI_REPLAY_secondary']=shared.load_scores(a.gptaq_wiki,a.bank)
    routers,manifest=load_predictions(a.run_dir,a.schema,a.bank)
    result=shared.analyze(bf,arms,routers)
    result['router_identity']=dict(model=MODEL,revision=REVISION,source_revision=SOURCE,
        score='Uncalibrated binary native softmax probability of bf16_escalation, reconstructed from official selected label confidence',
        difficulty='Expected index from native categorical softmax over four described labels; not an ordinal-trained score',
        comparison='Separate model experiment; no claim of calibrated safe routing or general reasoning capability',
        requires_grad_parameter_count=manifest.get('requires_grad_parameter_count'),unique_parameter_count=manifest.get('unique_parameter_count'),
        parameter_bytes=manifest.get('parameter_bytes'),observed_peak_gpu_allocated_bytes=manifest.get('observed_peak_gpu_allocated_bytes'))
    result['receipts']=dict(gliner_manifest_sha256=sha_file(a.run_dir/'manifest.json'),gliner_predictions_sha256=sha_file(a.run_dir/'predictions.jsonl'),
        schema_sha256=sha_file(a.schema),bf16_scores_sha256=sha_file(a.bf16),gptaq_scores_sha256=sha_file(a.gptaq),
        frozen_analysis_source_sha256=ANALYZER_SHA,extension_source_sha256=sha_file(__file__))
    with a.output.open('x',encoding='utf-8') as out: out.write(json.dumps(result,indent=2,allow_nan=False))
    print(canonical(dict(status='complete',output_sha256=sha_file(a.output))))


if __name__=='__main__': main()
