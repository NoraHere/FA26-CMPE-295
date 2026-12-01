"""Pinned GLiNER2.5-Decide classification only; never receives answer keys."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

MODEL='fastino/GLiNER2.5-Decide'
REVISION='9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90'
SOURCE='c379245ce9fe0fee03a530a320ddb1885847c4d6'
SEED=295002
HERE=Path(__file__).resolve().parent


def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha_text(x): return hashlib.sha256(x.encode('utf-8')).hexdigest()
def sha_file(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def read_inputs(path):
    rows=[json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    for r in rows:
        if set(r)!={'id','group_id','state','split'} or not all(isinstance(x,str) and x for x in r.values()): raise ValueError('exact id/group_id/state/split string fields required')
        if r['split'] not in ('DEV','TEST'): raise ValueError('invalid split')
    if not rows or len({r['id'] for r in rows})!=len(rows): raise ValueError('empty or duplicate input IDs')
    return rows


def validate_schema(schema):
    if schema['model']!=MODEL or schema['revision']!=REVISION or schema['source_revision']!=SOURCE: raise ValueError('schema pins differ')
    if schema['precision']!='float32' or schema['attention_backend']!='standard' or schema['max_len'] is not None or schema['compile'] or schema['quantize']: raise ValueError('execution policy differs')
    if list(schema['tasks'])!=['escalation','difficulty']: raise ValueError('head order differs')
    for name,labels in [('escalation',['quantized','bf16_escalation']),('difficulty',['0','1','2','3'])]:
        task=schema['tasks'][name]
        if list(task['labels'])!=labels or task['multi_label'] is not False or task['class_act']!='softmax' or not task['prompt']: raise ValueError('native classification schema differs')
    return schema


def softmax(logits):
    if not logits or any(type(x) not in (int,float) or not math.isfinite(x) for x in logits): raise ValueError('invalid raw logits')
    values=[math.exp(x-max(logits)) for x in logits]; total=sum(values)
    return [x/total for x in values]


def normalize_native(public,heads,logits,schema):
    """Cross-check official public output against captured native softmax/logits."""
    if len(heads)!=2 or len(logits)!=2: raise ValueError('expected two classification head calls')
    raw={}
    for head,lg in zip(heads,logits):
        name=head['task']; labels=list(schema['tasks'][name]['labels'])
        if head['labels']!=labels or head['temperature']!=1.0: raise ValueError('native head label/temperature mismatch')
        probabilities=head['probabilities']
        if len(lg)!=len(labels) or len(probabilities)!=len(labels): raise ValueError('native head width differs')
        if any(not math.isfinite(p) or not 0<=p<=1 for p in probabilities) or abs(sum(probabilities)-1)>1e-5: raise ValueError('nonfinite/invalid native probabilities')
        if any(abs(a-b)>2e-5 for a,b in zip(softmax(lg),probabilities)): raise ValueError('native logits/softmax mismatch')
        selected=public[name]['label']; confidence=public[name]['confidence']
        if selected not in labels or not math.isfinite(confidence) or abs(confidence-probabilities[labels.index(selected)])>2e-6: raise ValueError('public confidence differs from native probability')
        if probabilities[labels.index(selected)]<max(probabilities)-2e-6: raise ValueError('public label is not a top option')
        raw[name]=dict(labels=labels,logits=lg,probabilities=probabilities,selected_label=selected,native_confidence=confidence,temperature=1.0)
    if set(raw)!=set(schema['tasks']): raise ValueError('native head identity differs')
    public_risk=public['escalation']['confidence'] if public['escalation']['label']=='bf16_escalation' else 1-public['escalation']['confidence']
    if abs(public_risk-raw['escalation']['probabilities'][1])>2e-6: raise ValueError('binary complement reconstruction differs')
    difficulty=sum(i*p for i,p in enumerate(raw['difficulty']['probabilities']))
    response=dict(model=MODEL,answers=dict(escalation=dict(type='noul',noul=public_risk),difficulty=dict(type='score',score=difficulty,
                  probabilities={str(i):p for i,p in enumerate(raw['difficulty']['probabilities'])})))
    return raw,response


def record_evidence(record,word_splitter,encoded_ids):
    words=list(word_splitter(record.text,lower=True)); kept=len(record.start_token_idx)
    if encoded_ids!=list(record.input_ids): raise ValueError('actual encoder input differs from processor record')
    cut=max(0,len(words)-kept)
    return dict(input_token_ids=encoded_ids,input_token_sha256=sha_text(canonical(encoded_ids)),input_tokens=len(encoded_ids),
                normalized_text=record.text,normalized_text_sha256=sha_text(record.text),text_word_tokens=list(record.text_tokens),
                original_word_count=len(words),retained_word_count=kept,start_character_offsets=list(record.start_token_idx),
                end_character_offsets=list(record.end_token_idx),schema_tokens=record.schema_tokens_list,
                truncation_detected=bool(cut),rendering=[dict(n_tokens=len(encoded_ids),trunc=dict(protected_cut=cut,shrink_cut=0))])


def verify_model(path,metadata):
    if metadata['sha']!=REVISION: raise ValueError('model metadata revision differs')
    required={'config.json','encoder_config/config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json'}
    refs={x['rfilename']:x for x in metadata['siblings']}; observed={}
    for name in sorted(required):
        file=path/name; ref=refs[name]
        if file.stat().st_size!=ref['size']: raise ValueError('model file size differs: '+name)
        actual=sha_file(file)
        if 'lfs' in ref:
            if actual!=ref['lfs']['sha256']: raise ValueError('model LFS SHA differs: '+name)
        else:
            content=file.read_bytes(); git_hash=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
            if git_hash!=ref['blobId']: raise ValueError('model git blob differs: '+name)
        observed[name]=dict(bytes=file.stat().st_size,sha256=actual)
    return observed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ['model','inputs','schema','output']: ap.add_argument('--'+arg,type=Path,required=True)
    ap.add_argument('--source-pins',type=Path,default=HERE/'gliner-source-inspection/source-pins.json')
    ap.add_argument('--model-metadata',type=Path,default=HERE/'gliner-source-inspection/model-api-pinned.json')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda'); ap.add_argument('--health-only',action='store_true')
    a=ap.parse_args(); schema=validate_schema(json.loads(a.schema.read_text(encoding='utf-8-sig')))
    rows=[] if a.health_only else read_inputs(a.inputs)
    a.output.mkdir(parents=True,exist_ok=False)
    manifest=dict(model=MODEL,revision=REVISION,source_revision=SOURCE,runner_sha256=sha_file(__file__),schema_sha256=sha_text(canonical(schema)),
                  schema_file_sha256=sha_file(a.schema),inputs_file_sha256=None if a.health_only else sha_file(a.inputs),status='starting',
                  batch_size=1,seed=SEED,device=a.device,precision='float32',compile=False,quantize=False,attention_backend='standard',max_len=None,
                  intended_rows=len(rows),started_unix=time.time(),health_only=a.health_only)
    def save(): (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    save()
    try:
        manifest['model_files']=verify_model(a.model.resolve(strict=True),json.loads(a.model_metadata.read_text(encoding='utf-8-sig')))
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TOKENIZERS_PARALLELISM='false',USE_FLASHDEBERTA='0')
        import torch
        import gliner2
        from gliner2 import AutoExtractor
        package_root=Path(gliner2.__file__).resolve().parent; pins=json.loads(a.source_pins.read_text(encoding='utf-8-sig'))
        observed={}
        for name,ref in pins['source_files'].items():
            if not name.startswith('gliner2/'): continue
            path=package_root/name[len('gliner2/'):]; actual=sha_file(path)
            if actual!=ref['sha256']: raise ValueError('installed source differs: '+name)
            observed[name]=actual
        manifest['verified_source_files']=observed
        manifest['runtime']={p:importlib.metadata.version(p) for p in ['gliner2','torch','transformers','numpy','safetensors','pydantic','peft']}
        manifest['distribution_direct_url']=json.loads(importlib.metadata.distribution('gliner2').read_text('direct_url.json') or '{}')
        if manifest['distribution_direct_url'].get('vcs_info',{}).get('commit_id')!=SOURCE: raise ValueError('GLiNER installation commit differs')
        torch.manual_seed(SEED); torch.set_num_threads(4)
        if a.device=='cuda':
            if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
            h=torch.arange(16,device='cuda',dtype=torch.float32).reshape(4,4)
            if float((h@h).sum())!=3920.: raise RuntimeError('CUDA arithmetic health failed')
            del h; torch.cuda.synchronize()
            manifest['gpu']=dict(name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        start=time.perf_counter()
        model=AutoExtractor.from_pretrained(str(a.model.resolve()),map_location=a.device,attention_backend='standard',quantize=False,compile=False,word_splitter='whitespace',local_files_only=True)
        model.eval()
        if a.device=='cuda': torch.cuda.synchronize()
        manifest['load_seconds']=time.perf_counter()-start
        manifest['parameter_count']=sum(p.numel() for p in model.parameters())
        manifest['unique_parameter_count']=manifest['parameter_count']
        manifest['requires_grad_parameter_count']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        manifest['parameter_bytes']=sum(p.numel()*p.element_size() for p in model.parameters())
        manifest['parameter_tensor_count']=sum(1 for p in model.parameters())
        manifest['buffer_dtypes']=sorted({str(b.dtype) for b in model.buffers()})
        manifest['buffer_elements']=sum(b.numel() for b in model.buffers())
        if a.device=='cuda':
            manifest['gpu_memory_after_load']=dict(allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
            manifest['observed_peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated()
        manifest['parameter_dtypes']=sorted({str(p.dtype) for p in model.parameters()})
        if manifest['parameter_dtypes']!=['torch.float32']: raise ValueError('FP32 load policy differs')
        manifest['tokenizer_class']=type(model.processor.tokenizer).__name__
        records=[]; heads=[]; raw_logits=[]; encoder_inputs=[]
        original_transform=model.processor._transform_record
        def capture_transform(*args,**kwargs):
            result=original_transform(*args,**kwargs); records.append(result); return result
        model.processor._transform_record=capture_transform
        original_probabilities=model._compute_classification_probabilities
        def capture_probabilities(*args,**kwargs):
            result=original_probabilities(*args,**kwargs)
            if result is not None:
                name,cfg,probs=result
                heads.append(dict(task=name,labels=list(cfg['labels']),temperature=kwargs.get('temperature',args[3] if len(args)>3 else 1.0),tensor=probs.detach()))
            return result
        model._compute_classification_probabilities=capture_probabilities
        handles=[model.classifier.register_forward_hook(lambda module,args,out:raw_logits.append(out.detach())),
                 model.encoder.register_forward_pre_hook(lambda module,args,kwargs:encoder_inputs.append((kwargs['input_ids'] if 'input_ids' in kwargs else args[0]).detach()),with_kwargs=True)]
        def one(row):
            records.clear(); heads.clear(); raw_logits.clear(); encoder_inputs.clear()
            if a.device=='cuda': torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            start=time.perf_counter(); error=None; raw=response=evidence=public=None
            try:
                public=model.classify_text(row['state'],schema['tasks'],include_confidence=True,max_len=None)
                if a.device=='cuda': torch.cuda.synchronize()
                seconds=time.perf_counter()-start
                observed_heads=[dict(task=h['task'],labels=h['labels'],temperature=h['temperature'],probabilities=h['tensor'].float().cpu().tolist()) for h in heads]
                observed_logits=[x.float().cpu().reshape(-1).tolist() for x in raw_logits]
                raw,response=normalize_native(public,observed_heads,observed_logits,schema)
                if len(records)!=1 or len(encoder_inputs)!=1: raise ValueError('expected exactly one transformed/encoded record')
                evidence=record_evidence(records[0],model.processor.word_splitter,encoder_inputs[0].cpu().tolist()[0])
                if evidence['truncation_detected']: error=dict(type='TruncatedInput',fail_closed='BF16')
            except Exception as exc:
                if a.device=='cuda': torch.cuda.synchronize()
                seconds=time.perf_counter()-start; error=dict(type=type(exc).__name__,message=str(exc),fail_closed='BF16')
            result=dict(**row,prompt_text_sha256=sha_text(row['state']),schema_sha256=manifest['schema_sha256'],public_output=public,
                        raw_scores=raw,response=response,seconds=seconds,evidence=evidence)
            result['rendering']=evidence['rendering'] if evidence else []
            if a.device=='cuda':
                result['cuda_memory']=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                manifest['observed_peak_gpu_allocated_bytes']=max(manifest['observed_peak_gpu_allocated_bytes'],result['cuda_memory']['peak_allocated_bytes'])
            if error: result['error']=error
            return result
        health=one(dict(id='invented-health',group_id='invented',state='Compute 7 + 8. Return the integer only.',split='DEV'))
        (a.output/'invented-health.json').write_text(canonical(health),encoding='utf-8')
        if health.get('error'): raise RuntimeError('invented model health failed: '+canonical(health['error']))
        manifest['status']='running'; save(); first={}
        with (a.output/'predictions.jsonl').open('x',encoding='utf-8') as out:
            for count,row in enumerate(rows,1):
                result=one(row); out.write(canonical(result)+'\n'); out.flush()
                if count<=16: first[row['id']]=result
                if count%25==0 or count==len(rows): manifest['completed']=count; save(); print(canonical(dict(completed=count,total=len(rows))),flush=True)
        with (a.output/'repeats.jsonl').open('x',encoding='utf-8') as out:
            for row in rows[:16]:
                result=one(row); result['matches_primary_scores']=result['raw_scores']==first[row['id']]['raw_scores']; out.write(canonical(result)+'\n'); out.flush()
        for handle in handles: handle.remove()
        manifest.update(status='complete',completed=len(rows),repeat_count=min(16,len(rows)),finished_unix=time.time(),
                        output_file_sha256=sha_file(a.output/'predictions.jsonl'),repeat_file_sha256=sha_file(a.output/'repeats.jsonl'))
        save()
    except BaseException as exc:
        manifest.update(status='failed',error_type=type(exc).__name__,error=str(exc),finished_unix=time.time()); save(); raise


if __name__=='__main__': main()
