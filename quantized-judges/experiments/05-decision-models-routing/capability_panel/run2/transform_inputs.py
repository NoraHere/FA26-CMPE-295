"""Replace only known response-instruction suffixes. Root executes on the bank."""
import argparse
import copy
import json
from pathlib import Path
from runner import canonical,file_sha,text_sha

DIRECT_SUFFIX='\n\nReturn only the requested final answer as one JSON value. No explanation or Markdown fences.'
JUDGE_SUFFIXES={
    'binary_only':'Output exactly CORRECT or INCORRECT, with no other text.',
    'explanation_final':'Give a brief explanation, then end with exactly FINAL: CORRECT or FINAL: INCORRECT on its own line.',
    'json_verdict':'Output only a JSON object with exactly one key, "verdict", whose value is "CORRECT" or "INCORRECT".',
    'evidence_final':'Cite the decisive supplied values or rule and your computed check, then end with exactly FINAL: CORRECT or FINAL: INCORRECT on its own line.',
    'pairwise':'Output exactly A or B, with no other text.',
}
DIRECT_NEW='\n\nOptional brief reasoning may precede the answer. End with one final line: FINAL: <JSON value>. Use the exact answer type, units, ordering, and any reduced-fraction representation required by the problem. No text after the final answer.'
JUDGE_NEW='Optional brief reasoning may precede the verdict. End with one final line: FINAL: CORRECT or FINAL: INCORRECT. Judge candidate correctness using the original typed rules above. No text after the final verdict.'
PAIR_NEW='Optional brief reasoning may precede the selection. End with one final line: FINAL: A or FINAL: B. Exactly one offered answer is correct under the original typed rules above. No text after the final selection.'


def transform(items,keys):
    if len(items)!=len(keys) or len({x['id'] for x in items})!=len(items): raise ValueError('source count/duplicate IDs')
    keymap={x['id']:x for x in keys}
    if len(keymap)!=len(keys) or set(keymap)!={x['id'] for x in items}: raise ValueError('source key IDs differ')
    result=[]; newkeys=[]; requests=[]; proofs=[]
    for source in items:
        item=copy.deepcopy(source); key=copy.deepcopy(keymap[item['id']]); fmt=item['format']
        if key['format']!=fmt: raise ValueError('source format mismatch')
        for field in ['domain','family','difficulty','contextstyle','split']:
            if item[field]!=key[field]: raise ValueError('source metadata mismatch')
        original={role:item[role+'_prompt'] for role in ['direct','judge']}
        if not original['direct'].endswith(DIRECT_SUFFIX): raise ValueError('unknown direct response suffix')
        oldjudge='\n'+JUDGE_SUFFIXES[fmt]
        if not original['judge'].endswith(oldjudge): raise ValueError('unknown judge response suffix')
        direct_prefix=original['direct'][:-len(DIRECT_SUFFIX)]; judge_prefix=original['judge'][:-len(oldjudge)]
        item['direct_prompt']=direct_prefix+DIRECT_NEW
        item['judge_prompt']=judge_prefix+'\n'+(PAIR_NEW if fmt=='pairwise' else JUDGE_NEW)
        for role in ['direct','judge']:
            if text_sha(original[role])!=key[role+'_prompt_sha256']: raise ValueError('source prompt receipt differs')
            key[role+'_prompt_sha256']=text_sha(item[role+'_prompt'])
            requests.append(dict(id=item['id']+'-'+role,group_id=item['id'],role=role,split=item['split'],state=item[role+'_prompt']))
        # Only format identity and its historical copy accompany the two changed hashes.
        for target in [item,key]: target['original_format']=fmt; target['format']='final_envelope'
        expected=copy.deepcopy(keymap[item['id']]); expected.update(original_format=fmt,format='final_envelope',direct_prompt_sha256=key['direct_prompt_sha256'],judge_prompt_sha256=key['judge_prompt_sha256'])
        if key!=expected: raise ValueError('gold/parameters/candidate semantics changed')
        if item['direct_prompt'][:-len(DIRECT_NEW)]!=direct_prefix or item['judge_prompt'][:len(judge_prefix)]!=judge_prefix: raise ValueError('preserved prefix differs')
        result.append(item); newkeys.append(key)
        proofs.append(dict(id=item['id'],direct_prefix_sha256=text_sha(direct_prefix),judge_prefix_sha256=text_sha(judge_prefix),gold_metadata_unchanged=True))
    return result,newkeys,requests,proofs


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--source-bank',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    items=[json.loads(x) for x in (a.source_bank/'items.jsonl').read_text().splitlines()]
    keys=[json.loads(x) for x in (a.source_bank/'answer-key.jsonl').read_text().splitlines()]
    if len(items)!=500: raise ValueError('expected complete 500-base bank')
    original_requests=[json.loads(x) for x in (a.source_bank/'requests.jsonl').read_text().splitlines()]
    expected_requests=[dict(id=i['id']+'-'+role,group_id=i['id'],role=role,split=i['split'],state=i[role+'_prompt']) for i in items for role in ['direct','judge']]
    if original_requests!=expected_requests: raise ValueError('original request IDs/order/state/split differ from source items')
    newitems,newkeys,requests,proofs=transform(items,keys)
    a.output.mkdir(parents=True,exist_ok=False)
    for name,rows in [('items.jsonl',newitems),('answer-key.jsonl',newkeys),('requests.jsonl',requests),('preserved-prefixes.jsonl',proofs)]:
        with (a.output/name).open('x',encoding='utf-8') as out:
            for row in rows: out.write(canonical(row)+'\n')
    manifest=dict(base_problems=500,prepared_requests=1000,source_file_sha256={n:file_sha(a.source_bank/n) for n in ['items.jsonl','answer-key.jsonl','requests.jsonl']},
                  transform_source_sha256=file_sha(__file__),files={p.name:dict(bytes=p.stat().st_size,sha256=file_sha(p)) for p in a.output.iterdir()},
                  note='Previously exposed synthetic diagnostic bank. Only final-response instruction suffixes changed; five original formats are historical strata.')
    with (a.output/'manifest.json').open('x',encoding='utf-8') as out: out.write(json.dumps(manifest,indent=2))
    print(canonical(dict(status='complete',base_problems=500,requests=1000)))


if __name__=='__main__': main()
