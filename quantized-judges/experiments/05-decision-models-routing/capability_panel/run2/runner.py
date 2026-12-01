"""Standalone offline generation; no answer key, scoring, calibration or historical imports."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

SEED=295002
MAX_NEW_TOKENS=2048
MAX_CONTEXT=8192
HEALTH_PROMPTS=[
    'Compute 7 + 8. Optional brief reasoning is allowed. End with FINAL: followed by the integer as JSON.',
    'Sort [2, -1, 0] in increasing order. End with FINAL: followed by the JSON list.',
    'Judge whether 7 + 8 = 15 is correct. End with FINAL: CORRECT or FINAL: INCORRECT.',
]


def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def text_sha(x): return hashlib.sha256(x.encode('utf-8')).hexdigest()
def file_sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def file_inventory(path):
    return {str(p.relative_to(path)):dict(bytes=p.stat().st_size,sha256=file_sha(p)) for p in sorted(path.rglob('*')) if p.is_file() and p.suffix in ('.json','.safetensors','.model','.txt','.jinja')}


def tokenizer_inventory(path):
    names=['tokenizer.json','tokenizer_config.json','chat_template.jinja','special_tokens_map.json','added_tokens.json','vocab.json','merges.txt']
    return {name:dict(bytes=(path/name).stat().st_size,sha256=file_sha(path/name)) for name in names if (path/name).is_file()}


def read_inputs(path):
    rows=[json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    seen=set()
    for r in rows:
        if set(r)!={'id','group_id','role','split','state'}: raise ValueError('input must contain only id/group_id/role/split/state')
        if not all(isinstance(r[k],str) and r[k] for k in r): raise ValueError('input strings must be nonempty')
        if r['role'] not in ('direct','judge') or r['split'] not in ('DEV','TEST'): raise ValueError('invalid role/split')
        if r['id'] in seen: raise ValueError('duplicate input id')
        seen.add(r['id'])
    if not rows: raise ValueError('empty inputs')
    return rows


def generation_kwargs(token_ids):
    eos=token_ids['eos_token_id']; eos=[eos] if type(eos) is int else eos
    if not eos or not all(type(x) is int for x in eos): raise ValueError('valid checkpoint EOS required')
    return dict(max_new_tokens=MAX_NEW_TOKENS,do_sample=False,num_beams=1,num_return_sequences=1,use_cache=True,
                repetition_penalty=1.0,length_penalty=1.0,no_repeat_ngram_size=0,encoder_no_repeat_ngram_size=0,
                temperature=1.0,top_p=1.0,top_k=0,typical_p=1.0,min_new_tokens=0,min_length=0,
                bad_words_ids=None,force_words_ids=None,forced_bos_token_id=None,forced_eos_token_id=None,
                suppress_tokens=None,begin_suppress_tokens=None,penalty_alpha=None,renormalize_logits=False,
                disable_compile=True,
                eos_token_id=eos,pad_token_id=token_ids.get('pad_token_id') if token_ids.get('pad_token_id') is not None else eos[0],
                bos_token_id=token_ids.get('bos_token_id'))


def chat_kwargs(mode):
    if mode not in ('native','qwen3-no-thinking'): raise ValueError('invalid chat mode')
    return dict(tokenize=True,add_generation_prompt=True,return_dict=False,**({'enable_thinking':False} if mode=='qwen3-no-thinking' else {}))


def parse_max_memory(text):
    import re
    value=json.loads(text)
    if type(value) is not dict or set(value)!={'0','cpu'}: raise ValueError('max memory requires exactly GPU0 and cpu')
    if any(not isinstance(v,str) or not re.fullmatch(r'[1-9][0-9]*(?:MiB|GiB)',v) for v in value.values()): raise ValueError('memory limits require positive integer MiB/GiB strings')
    return {0:value['0'],'cpu':value['cpu']}


def token_record(tokenizer,prompt,mode):
    ids=tokenizer.apply_chat_template([{'role':'user','content':prompt}],**chat_kwargs(mode))
    if not isinstance(ids,list) or not all(type(x) is int for x in ids): raise ValueError('native chat template did not return token list')
    rendered=tokenizer.decode(ids,skip_special_tokens=False)
    return dict(input_token_ids=ids,input_token_sha256=text_sha(canonical(ids)),input_text=prompt,
                input_text_sha256=text_sha(prompt),rendered_text=rendered,rendered_text_sha256=text_sha(rendered),input_tokens=len(ids))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True); ap.add_argument('--tokenizer',type=Path,required=True)
    ap.add_argument('--backend',choices=['bf16','gptaq'],required=True); ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--chat-mode',choices=['native','qwen3-no-thinking'],required=True)
    ap.add_argument('--max-memory-json',help='Explicit optional BF16 GPU+CPU placement, e.g. {"0":"9GiB","cpu":"20GiB"}; no disk placement allowed')
    ap.add_argument('--output',type=Path,required=True); ap.add_argument('--profile-kernels',action='store_true')
    ap.add_argument('--health-only',action='store_true',help='Invented health generation only; never reads the input file')
    a=ap.parse_args()
    model_dir=a.model.resolve(strict=True); tokenizer_dir=a.tokenizer.resolve(strict=True)
    max_memory=parse_max_memory(a.max_memory_json) if a.max_memory_json else None
    if max_memory and a.backend!='bf16': raise ValueError('native Marlin offload is not supported')
    model_config=json.loads((model_dir/'config.json').read_text())
    is_qwen3=str(model_config.get('model_type','')).startswith('qwen3')
    if is_qwen3!=(a.chat_mode=='qwen3-no-thinking'): raise ValueError('Qwen3 requires explicit no-thinking chat mode; other models use native mode')
    rows=[] if a.health_only else read_inputs(a.inputs)
    a.output.mkdir(parents=True,exist_ok=False)
    manifest=dict(status='starting',backend=a.backend,model_path=str(model_dir),tokenizer_path=str(tokenizer_dir),
                  seed=SEED,batch_size=1,max_new_tokens=MAX_NEW_TOKENS,max_context=MAX_CONTEXT,roles='one user message; model-native chat; add_generation_prompt=True',
                  chat_mode=a.chat_mode,chat_template_kwargs=chat_kwargs(a.chat_mode),explicit_max_memory=max_memory,offload_requested=bool(max_memory),
                  runner_sha256=file_sha(__file__),inputs_file_sha256=None if a.health_only else file_sha(a.inputs),
                  requested_count=len(rows),health_only=a.health_only,started_unix=time.time(),python=sys.version,platform=platform.platform())
    def save(): (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    save()
    try:
        manifest['model_files']=file_inventory(model_dir); manifest['tokenizer_files']=tokenizer_inventory(tokenizer_dir)
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TOKENIZERS_PARALLELISM='false')
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        torch.manual_seed(SEED); torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        health_tensor=torch.arange(16,device='cuda',dtype=torch.float32).reshape(4,4)
        if float((health_tensor@health_tensor).sum())!=3920.: raise RuntimeError('CUDA arithmetic health failed')
        del health_tensor; torch.cuda.synchronize()
        manifest['runtime']={}
        for package in ['torch','transformers','tokenizers','safetensors','gptqmodel']:
            try: manifest['runtime'][package]=importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError: manifest['runtime'][package]=None
        manifest['device']=dict(name=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
                                total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                                torch_cuda=torch.version.cuda,tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
        tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_dir),local_files_only=True,trust_remote_code=False)
        manifest['chat_template_sha256']=text_sha(tokenizer.chat_template or '')
        prepared=[]
        for r in rows:
            p=token_record(tokenizer,r['state'],a.chat_mode)
            if p['input_tokens']+MAX_NEW_TOKENS>MAX_CONTEXT: raise ValueError('input plus output exceeds 8192: '+r['id'])
            prepared.append((r,p))
        checkpoint_gc=GenerationConfig.from_pretrained(str(model_dir),local_files_only=True)
        kw=generation_kwargs(checkpoint_gc.to_dict()); gc=GenerationConfig(**kw)
        start=time.perf_counter()
        if a.backend=='bf16':
            load_kwargs=dict(torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,trust_remote_code=False)
            if max_memory: load_kwargs.update(device_map='auto',max_memory=max_memory,offload_folder=str(a.output/'offload'))
            model=AutoModelForCausalLM.from_pretrained(str(model_dir),**load_kwargs)
            if not max_memory: model=model.to('cuda')
        else:
            from gptqmodel import GPTQModel
            from gptqmodel.utils.backend import BACKEND
            wrapper=GPTQModel.load(str(model_dir),backend=BACKEND.GPTQ_MARLIN,device='cuda:0',dtype=torch.bfloat16,
                                   attn_implementation='sdpa',trust_remote_code=False,local_files_only=True)
            model=wrapper.model
        model.eval(); model.generation_config=gc; torch.cuda.synchronize()
        manifest.update(load_seconds=time.perf_counter()-start,checkpoint_generation_config_NOT_USED_except_token_ids=checkpoint_gc.to_dict(),
                        effective_generation_config=gc.to_dict(),model_class=type(model).__module__+'.'+type(model).__name__,
                        attention_implementation=getattr(model.config,'_attn_implementation',None),
                        parameter_dtypes=dict(Counter(str(p.dtype) for p in model.parameters())),
                        parameter_devices=dict(Counter(str(p.device) for p in model.parameters())),
                        buffer_dtypes=dict(Counter(str(p.dtype) for p in model.buffers())))
        manifest['effective_generation_config_before']=model.generation_config.to_dict()
        manifest['hf_device_map']=getattr(model,'hf_device_map',None)
        manifest['execution_hook_devices']=dict((name,str(mod._hf_hook.execution_device)) for name,mod in model.named_modules() if hasattr(mod,'_hf_hook') and hasattr(mod._hf_hook,'execution_device'))
        manifest['unique_parameter_count']=sum(p.numel() for p in model.parameters())
        if manifest['attention_implementation']!='sdpa': raise RuntimeError('actual attention differs from SDPA')
        if not max_memory and any(p.device.type!='cuda' for p in model.parameters()): raise RuntimeError('unrequested parameter offload detected')
        if max_memory and any(str(v)=='disk' for v in (getattr(model,'hf_device_map',None) or {}).values()): raise RuntimeError('disk placement is outside explicit GPU+CPU policy')
        if a.backend=='bf16' and any(p.dtype!=torch.bfloat16 for p in model.parameters()): raise RuntimeError('BF16 parameter dtype mismatch')
        if a.backend=='gptaq':
            from gptqmodel.nn_modules.qlinear import BaseQuantLinear
            inventory=[]
            for name,module in model.named_modules():
                if isinstance(module,BaseQuantLinear) or type(module).__name__=='MarlinLinear':
                    inventory.append(dict(name=name,cls=type(module).__module__+'.'+type(module).__name__,bits=getattr(module,'bits',None),
                                          group_size=getattr(module,'group_size',None),qweight_dtype=str(module.qweight.dtype),scales_dtype=str(module.scales.dtype)))
            manifest['quantized_modules']=inventory; manifest['quantized_module_count']=len(inventory)
            if not inventory or any('marlin' not in item['cls'].lower() for item in inventory): raise RuntimeError('native Marlin quantized modules not observed')
        def generate(ids):
            x=torch.tensor([ids],device='cuda',dtype=torch.long)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
            with torch.inference_mode(): result=model.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=gc)
            torch.cuda.synchronize(); seconds=time.perf_counter()-start
            seq=result[0].tolist()
            if seq[:len(ids)]!=ids: raise RuntimeError('generated prefix differs')
            new=seq[len(ids):]; stopped=bool(new and new[-1] in kw['eos_token_id'])
            return dict(output_token_ids=new,output_token_sha256=text_sha(canonical(new)),
                        output_text=tokenizer.decode(new,skip_special_tokens=True),output_text_with_special_tokens=tokenizer.decode(new,skip_special_tokens=False),
                        output_tokens=len(new),finish_reason='eos' if stopped else 'length',truncated=not stopped,
                        terminated_by_eos=stopped,at_token_cap=len(new)>=MAX_NEW_TOKENS,
                        seconds=seconds,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        healths=[]
        for text in HEALTH_PROMPTS:
            prompt=token_record(tokenizer,text,a.chat_mode)
            health=dict(**prompt,**generate(prompt['input_token_ids']),excluded_from_scoring=True,correctness_gated=False)
            healths.append(health)
        invented=token_record(tokenizer,HEALTH_PROMPTS[0],a.chat_mode)
        (a.output/'invented-health.json').write_text(json.dumps(healths,indent=2),encoding='utf-8')
        x=torch.tensor([invented['input_token_ids']],device='cuda',dtype=torch.long)
        with torch.inference_mode(): forward=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=True,return_dict=True)
        manifest['invented_forward_logits_finite']=bool(torch.isfinite(forward.logits).all())
        if not manifest['invented_forward_logits_finite']: raise RuntimeError('invented forward produced nonfinite logits')
        cached=forward.past_key_values
        tensors=[]
        if hasattr(cached,'to_legacy_cache'): cached=cached.to_legacy_cache()
        if isinstance(cached,(list,tuple)):
            tensors=[v for layer in cached for v in layer if isinstance(v,torch.Tensor)]
        elif hasattr(cached,'layers'):
            for layer in cached.layers:
                for field in ['keys','values']:
                    value=getattr(layer,field,None)
                    if isinstance(value,torch.Tensor): tensors.append(value)
        manifest['observed_kv_dtypes']=sorted({str(v.dtype) for v in tensors})
        manifest['observed_kv_devices']=sorted({str(v.device) for v in tensors})
        if not tensors or any(v.dtype!=torch.bfloat16 for v in tensors): raise RuntimeError('BF16 KV cache not verified')
        del cached,tensors,x,forward
        if a.profile_kernels:
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    generate(invented['input_token_ids'])
                prof.export_chrome_trace(str(a.output/'invented-kernel-trace.json'))
                manifest['profile_kernel_events']=[dict(key=e.key,count=e.count,device_time_total=getattr(e,'device_time_total',None)) for e in prof.key_averages()]
            except Exception as exc: manifest['profile_error']=type(exc).__name__+': '+str(exc)
        manifest['status']='running'; save()
        first={}
        with (a.output/'outputs.jsonl').open('x',encoding='utf-8') as out:
            for number,(row,prompt) in enumerate(prepared,1):
                result=dict(**row,**prompt,**generate(prompt['input_token_ids']))
                result['output_text_sha256']=text_sha(result['output_text']); out.write(canonical(result)+'\n'); out.flush()
                if number<=16: first[row['id']]=result['output_token_ids']
                manifest['completed']=number
                if number%25==0 or number==len(rows): save(); print(canonical(dict(completed=number,total=len(rows))),flush=True)
        with (a.output/'repeats.jsonl').open('x',encoding='utf-8') as out:
            for row,prompt in prepared[:16]:
                result=dict(**row,**prompt,**generate(prompt['input_token_ids']))
                result['matches_primary_tokens']=result['output_token_ids']==first[row['id']]
                out.write(canonical(result)+'\n'); out.flush()
        manifest.update(status='complete',completed=len(rows),repeat_count=min(16,len(rows)),finished_unix=time.time(),
                        output_file_sha256=file_sha(a.output/'outputs.jsonl'),repeat_file_sha256=file_sha(a.output/'repeats.jsonl'))
        manifest['effective_generation_config_after']=model.generation_config.to_dict()
        manifest['generation_config_unchanged']=manifest['effective_generation_config_after']==manifest['effective_generation_config_before']
        save()
    except BaseException as exc:
        manifest.update(status='failed',error_type=type(exc).__name__,error=str(exc),finished_unix=time.time()); save(); raise


if __name__=='__main__': main()
