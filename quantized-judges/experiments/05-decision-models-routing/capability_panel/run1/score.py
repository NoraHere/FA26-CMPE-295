"""Frozen exact scoring rules for capability panel 002; no parsing repairs."""
import argparse
import json
import math
from pathlib import Path
import re
from runner import canonical,file_sha,text_sha


def no_duplicates(pairs):
    result={}
    for key,value in pairs:
        if key in result: raise ValueError('duplicate JSON key')
        result[key]=value
    return result


def parse_json(text):
    def bad_constant(value): raise ValueError('nonfinite JSON constant')
    value=json.loads(text,object_pairs_hook=no_duplicates,parse_constant=bad_constant)
    def finite(x):
        if isinstance(x,float) and not math.isfinite(x): raise ValueError('nonfinite JSON number')
        if isinstance(x,list):
            for y in x: finite(y)
        if isinstance(x,dict):
            for y in x.values(): finite(y)
    finite(value); return value


def strict_equal(value,gold):
    if type(value) is not type(gold): return False
    if isinstance(gold,list): return len(value)==len(gold) and all(strict_equal(a,b) for a,b in zip(value,gold))
    if isinstance(gold,dict): return set(value)==set(gold) and all(strict_equal(value[k],gold[k]) for k in gold)
    return value==gold


def requested_type(value,key):
    if type(value) is not type(key['oracle']): return False
    if not isinstance(value,list): return True
    if key['family']=='constraints': return all(type(pair) is list and len(pair)==2 and all(type(x) is int for x in pair) for pair in value)
    element_type=str if key['family'] in ('ordering','conditionals','ranking','priority') else int
    return all(type(x) is element_type for x in value)


def score_text(text,role,key):
    if not isinstance(text,str): raise TypeError('output text must be a string')
    stripped=text.strip(); semantic_valid=False; strict_valid=False; parsed=None; reason=None
    try:
        if role=='direct':
            try: parsed=parse_json(stripped); strict_valid=requested_type(parsed,key)
            except (ValueError,json.JSONDecodeError):
                match=re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```',stripped,re.S)
                if not match: raise ValueError('direct output is not one JSON value or a whole JSON fence')
                parsed=parse_json(match.group(1))
            semantic_valid=True
            correct=strict_equal(parsed,key['oracle'])
        elif role=='judge':
            fmt=key['format']
            if fmt in ('binary_only','pairwise'):
                allowed=('A','B') if fmt=='pairwise' else ('CORRECT','INCORRECT')
                if stripped not in allowed: raise ValueError('judge label is not exact')
                parsed=stripped; semantic_valid=strict_valid=True
            elif fmt=='json_verdict':
                parsed_object=parse_json(stripped)
                if type(parsed_object) is not dict or set(parsed_object)!={'verdict'} or parsed_object['verdict'] not in ('CORRECT','INCORRECT') or type(parsed_object['verdict']) is not str:
                    raise ValueError('expected exactly one valid verdict field')
                parsed=parsed_object['verdict']; semantic_valid=strict_valid=True
            elif fmt in ('explanation_final','evidence_final'):
                if stripped.count('FINAL:')!=1: raise ValueError('expected exactly one FINAL marker')
                match=re.search(r'FINAL: (CORRECT|INCORRECT)$',stripped)
                if not match: raise ValueError('FINAL verdict missing at end')
                parsed=match.group(1); semantic_valid=True
                prefix=stripped[:match.start()]
                strict_valid=bool(prefix.strip()) and prefix.endswith('\n')
            else: raise ValueError('unknown judge format')
            correct=parsed==key['judge_output_gold']
        else: raise ValueError('unknown role')
    except (ValueError,json.JSONDecodeError) as exc:
        correct=False; reason=str(exc)
    return dict(semantic_correct=bool(correct and semantic_valid),strict_correct=bool(correct and strict_valid),
                semantic_valid=semantic_valid,strict_format_valid=strict_valid,invalid=not semantic_valid,
                strict_format_invalid=not strict_valid,parsed_value=parsed,parse_error=reason)


def score_run(run_dir,bank_dir):
    manifest=json.loads((run_dir/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['completed']!=1000: raise ValueError('complete 1000-request run required')
    if file_sha(run_dir/'outputs.jsonl')!=manifest['output_file_sha256']: raise ValueError('output receipt mismatch')
    if manifest['inputs_file_sha256']!=file_sha(bank_dir/'requests.jsonl'): raise ValueError('run inputs differ from frozen bank requests')
    keys={r['id']:r for r in (json.loads(s) for s in (bank_dir/'answer-key.jsonl').read_text().splitlines())}
    rows=[json.loads(s) for s in (run_dir/'outputs.jsonl').read_text().splitlines()]
    expected={base+'-'+role for base in keys for role in ('direct','judge')}
    if len(rows)!=1000 or len({r['id'] for r in rows})!=1000 or {r['id'] for r in rows}!=expected: raise ValueError('output IDs differ from bank')
    scored=[]
    for row in rows:
        key=keys[row['group_id']]; role=row['role']
        if row['id']!=key['id']+'-'+role or row['split']!=key['split']: raise ValueError('identity mismatch')
        if row['input_text_sha256']!=key[role+'_prompt_sha256'] or text_sha(row['state'])!=row['input_text_sha256']: raise ValueError('prompt hash mismatch')
        if text_sha(canonical(row['input_token_ids']))!=row['input_token_sha256'] or text_sha(canonical(row['output_token_ids']))!=row['output_token_sha256']: raise ValueError('token hash mismatch')
        if text_sha(row['output_text'])!=row['output_text_sha256']: raise ValueError('output text hash mismatch')
        score=score_text(row['output_text'],role,key)
        scored.append(dict(id=row['id'],group_id=row['group_id'],role=role,split=key['split'],domain=key['domain'],family=key['family'],
                           difficulty=key['difficulty'],format=key['format'],contextstyle=key['contextstyle'],
                           truncated=row['truncated'],seconds=row['seconds'],input_tokens=row['input_tokens'],output_tokens=row['output_tokens'],
                           input_characters=len(row['input_text']),cuda_peak_allocated_bytes=row['cuda_peak_allocated_bytes'],
                           output_token_sha256=row['output_token_sha256'],**score))
    return scored


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--run-dir',type=Path,required=True); ap.add_argument('--bank',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    rows=score_run(a.run_dir,a.bank)
    with a.output.open('x',encoding='utf-8') as out:
        for row in rows: out.write(canonical(row)+'\n')
    receipt=dict(score_sha256=file_sha(a.output),scorer_sha256=file_sha(__file__),run_manifest_sha256=file_sha(a.run_dir/'manifest.json'),
                 answer_key_sha256=file_sha(a.bank/'answer-key.jsonl'),rows=len(rows),integer_rule='strict int; booleans and integer-valued JSON floats are not equal to integer gold',
                 truncation_rule='reported separately; parsing and exact-value correctness are still evaluated')
    with a.output.with_suffix(a.output.suffix+'.manifest.json').open('x',encoding='utf-8') as out: out.write(json.dumps(receipt,indent=2))
    print(canonical(dict(status='complete',rows=len(rows))))


if __name__=='__main__': main()
