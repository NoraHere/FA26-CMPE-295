"""Prospectively fixed FINAL extraction; no gold-directed parsing or repairs."""
import argparse
from decimal import Decimal,InvalidOperation
import json
import math
from pathlib import Path
import re
from runner import canonical,file_sha,text_sha

NUMBER=re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z')
FRACTION=re.compile(r'(-?(?:0|[1-9][0-9]*))/([1-9][0-9]*)\Z')
LABELS=('CORRECT','INCORRECT','A','B')


def unique_pairs(pairs):
    value={}
    for key,item in pairs:
        if key in value: raise ValueError('duplicate JSON key')
        value[key]=item
    return value


def parse_json(text):
    def bad(value): raise ValueError('nonfinite JSON constant')
    value=json.loads(text,object_pairs_hook=unique_pairs,parse_float=Decimal,parse_constant=bad)
    def check(x):
        if isinstance(x,Decimal) and not x.is_finite(): raise ValueError('nonfinite number')
        if isinstance(x,list):
            for item in x: check(item)
        if isinstance(x,dict):
            for item in x.values(): check(item)
    check(value); return value


def unfence(text):
    match=re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```',text,re.S)
    return (match.group(1),True) if match else (text,False)


def extraction(text,role):
    """Extraction depends only on output syntax and role, never the gold value."""
    text=text.strip()
    count=text.count('FINAL:')
    if count>1: raise ValueError('multiple FINAL answers are ambiguous')
    if count:
        before,payload=text.split('FINAL:',1); payload=payload.strip()
        own_line=not before or before.endswith('\n')
        strict=own_line and '\n' not in payload and '\r' not in payload and bool(payload)
        if role=='judge':
            if payload not in LABELS: raise ValueError('FINAL judge payload must be one literal label')
            return payload,strict,'final_literal'
        # FINAL dictionaries are literal values, never inferred wrappers.
        return parse_json(payload),strict,'final_literal'
    payload,fenced=unfence(text)
    if role=='judge':
        if payload in LABELS and not fenced: return payload,False,'bare_label'
        value=parse_json(payload)
        if type(value) is not dict or set(value)!={'verdict'} or type(value['verdict']) is not str or value['verdict'] not in LABELS:
            raise ValueError('judge fallback requires sole label or one verdict field')
        return value['verdict'],False,'verdict_object'
    value=parse_json(payload)
    if type(value) is dict:
        if 'answer' in value and 'result' in value: raise ValueError('conflicting answer/result keys')
        if len(value)==1 and next(iter(value)) in ('answer','result'):
            value=next(iter(value.values()))
            if type(value) is dict and (set(value)&{'answer','result'}): raise ValueError('nested answer wrapper is ambiguous')
            return value,False,'single_wrapper_fallback'
    return value,False,'fenced_json_fallback' if fenced else 'bare_json_fallback'


def numeric(value):
    if type(value) is bool: return None
    if type(value) is int: return Decimal(value)
    if isinstance(value,Decimal): return value if value.is_finite() else None
    if type(value) is float: return Decimal(str(value)) if math.isfinite(value) else None
    if type(value) is str and NUMBER.fullmatch(value):
        try: return Decimal(value)
        except InvalidOperation: return None
    return None


def semantic_equal(value,gold,family):
    if type(gold) in (int,float) or isinstance(gold,Decimal):
        a,b=numeric(value),numeric(gold); return a is not None and b is not None and a==b
    if type(value) is not type(gold): return False
    if isinstance(gold,list): return len(value)==len(gold) and all(semantic_equal(a,b,family) for a,b in zip(value,gold))
    if isinstance(gold,dict): return set(value)==set(gold) and all(semantic_equal(value[k],gold[k],family) for k in gold)
    if family in ('percent','fractions') and isinstance(gold,str):
        match=FRACTION.fullmatch(value)
        if not match or math.gcd(int(match[1]),int(match[2]))!=1: return False
    return value==gold


def typed_equal(value,gold):
    if type(value) is not type(gold): return False
    if isinstance(gold,list): return len(value)==len(gold) and all(typed_equal(a,b) for a,b in zip(value,gold))
    if isinstance(gold,dict): return set(value)==set(gold) and all(typed_equal(value[k],gold[k]) for k in gold)
    return value==gold


def requested_type(value,key):
    if type(value) is not type(key['oracle']): return False
    if not isinstance(value,list): return True
    if key['family']=='constraints': return all(type(x) is list and len(x)==2 and all(type(y) is int for y in x) for x in value)
    target=str if key['family'] in ('ordering','conditionals','ranking','priority') else int
    return all(type(x) is target for x in value)


def printable(value):
    if isinstance(value,Decimal): return {'exact_decimal':str(value)}
    if isinstance(value,list): return [printable(x) for x in value]
    if isinstance(value,dict): return {k:printable(x) for k,x in value.items()}
    return value


def score_text(text,role,key):
    value=None; reason=None; valid=False; strict=False; method=None; correct=False; exact=False
    try:
        value,envelope,method=extraction(text,role); valid=True
        if role=='direct':
            correct=semantic_equal(value,key['oracle'],key['family'])
            exact=typed_equal(value,key['oracle'])
            strict=envelope and requested_type(value,key)
        elif role=='judge':
            expected=key['judge_output_gold']; allowed=('A','B') if expected in ('A','B') else ('CORRECT','INCORRECT')
            if value not in allowed: raise ValueError('judge label is outside this task label set')
            correct=exact=value==expected; strict=envelope
        else: raise ValueError('unknown role')
    except (ValueError,TypeError,json.JSONDecodeError,InvalidOperation) as exc:
        valid=False; strict=False; reason=str(exc)
    return dict(semantic_correct=bool(valid and correct),strict_correct=bool(valid and strict and exact),exact_typed_correct=bool(valid and exact),
                semantic_valid=valid,invalid=not valid,strict_format_valid=bool(strict),strict_format_invalid=not strict,
                extraction_method=method,parsed_value=printable(value),parse_error=reason)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ['run-dir','bank','output']: ap.add_argument('--'+arg,type=Path,required=True)
    a=ap.parse_args(); manifest=json.loads((a.run_dir/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['completed']!=1000: raise ValueError('complete 1000-request run required')
    if manifest['max_new_tokens']!=2048 or manifest['max_context']!=8192: raise ValueError('run002 budget differs')
    if manifest['output_file_sha256']!=file_sha(a.run_dir/'outputs.jsonl') or manifest['inputs_file_sha256']!=file_sha(a.bank/'requests.jsonl'): raise ValueError('run input/output receipt differs')
    keys={r['id']:r for r in (json.loads(s) for s in (a.bank/'answer-key.jsonl').read_text().splitlines())}
    rows=[json.loads(s) for s in (a.run_dir/'outputs.jsonl').read_text().splitlines()]
    if len(rows)!=1000 or len({r['id'] for r in rows})!=1000 or {r['id'] for r in rows}!={k+'-'+role for k in keys for role in ('direct','judge')}: raise ValueError('IDs differ from transformed bank')
    scored=[]
    for r in rows:
        key=keys[r['group_id']]; role=r['role']
        if r['id']!=key['id']+'-'+role or r['split']!=key['split'] or r['input_text_sha256']!=key[role+'_prompt_sha256']: raise ValueError('prompt/identity join differs')
        if text_sha(r['state'])!=r['input_text_sha256'] or text_sha(r['output_text'])!=r['output_text_sha256']: raise ValueError('text receipt differs')
        for prefix in ['input','output']:
            if text_sha(canonical(r[prefix+'_token_ids']))!=r[prefix+'_token_sha256']: raise ValueError('token receipt differs')
        scored.append(dict(id=r['id'],group_id=r['group_id'],role=role,split=r['split'],domain=key['domain'],family=key['family'],difficulty=key['difficulty'],
                           format=key['format'],original_format=key['original_format'],contextstyle=key['contextstyle'],truncated=r['truncated'],
                           seconds=r['seconds'],input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],input_characters=len(r['input_text']),
                           cuda_peak_allocated_bytes=r['cuda_peak_allocated_bytes'],output_token_sha256=r['output_token_sha256'],**score_text(r['output_text'],role,key)))
    with a.output.open('x',encoding='utf-8') as out:
        for row in scored: out.write(canonical(row)+'\n')
    receipt=dict(rows=1000,score_sha256=file_sha(a.output),scorer_sha256=file_sha(__file__),run_manifest_sha256=file_sha(a.run_dir/'manifest.json'),answer_key_sha256=file_sha(a.bank/'answer-key.jsonl'),
                 contract='FINAL literal; no-FINAL single bare/fenced JSON or one-layer answer/result wrapper fallback; exact Decimal numeric equality, never booleans; reduced fraction strings strict',
                 truncation_rule='reported separately; does not rewrite final-answer correctness')
    with Path(str(a.output)+'.manifest.json').open('x',encoding='utf-8') as out: out.write(json.dumps(receipt,indent=2))
    print(canonical(dict(status='complete',rows=len(scored))))


if __name__=='__main__': main()
