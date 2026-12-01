"""Execute the frozen four-arm program; reuse existing native code unchanged."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import sys
import time
import traceback

BASE=Path(__file__).resolve().parent.parent
CODE=BASE/'code'
ARTIFACT_ROOT=Path('/home/SJSU_ID/direct-int4-judge-001/native-evidence049-stage001/models')
PARENT=Path('/home/SJSU_ID/direct-int4-judge-001/j2-export-stage001/derived/WIKI_REPLAY/model')
ARMS=('P','Dplus','Dminus','R')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def write(p,d):
    with Path(p).open('x') as f: json.dump(d,f,indent=2,allow_nan=False)
def same(a,b):
    if isinstance(a,float) or isinstance(b,float):
        return type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b) and struct.pack('<d',float(a))==struct.pack('<d',float(b))
    if type(a)!=type(b): return False
    if isinstance(a,dict): return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def child(arm):
    started=time.perf_counter()
    import m3_native
    paths=load(BASE/'run002'/arm/'paths.json')
    plan=load(BASE/'run002/native-plan.json')
    if arm=='P':
        result=m3_native.native_phase(plan,paths)
    else:
        import native_arm_final
        expected=load(BASE/'inputs/expected-artifacts.json')
        a=expected['arms'][arm]
        result=native_arm_final.run_arm(
            arm,str(BASE/'run002/native-plan.json'),str(BASE/'run002'/arm/'paths.json'),
            str(PARENT/'model.safetensors'),expected['parent_map']['model.safetensors']['sha256'],
            str(ARTIFACT_ROOT/arm),a['filemap']['model.safetensors']['sha256'],
            str(BASE/'inputs'/arm/'scales.safetensors'),a['packet_sha256'],
            str(ARTIFACT_ROOT/(arm+'-byte-patch.json')),
            str(BASE/'inputs'/arm/'materialization.json'))
    write(BASE/'run002'/arm/'phase-result.json',result)
    import torch
    write(BASE/'run002'/arm/'process.json',{
        'arm':arm,'elapsed_seconds':time.perf_counter()-started,
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),
        'host_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'scored_paths':result['scored_paths'],'ready_for_fit':False})
    print('NATIVE_ARM_COMPLETED '+arm,flush=True)

def driver():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURMD_NODENAME')=='cs003'
    assert not (BASE/'run002').exists(), 'No duplicate/restart'
    (BASE/'run002').mkdir()
    stage=load(BASE/'stage-plan.json')
    for rel,want in stage['staged_files'].items(): assert sha(BASE/rel)==want,rel
    for path,want in stage['external_files'].items(): assert sha(path)==want,path
    expected=load(BASE/'inputs/expected-artifacts.json')
    parent_map=expected['parent_map']
    assert shutil.disk_usage(BASE).free>10*1024**3
    for name,want in parent_map.items():
        assert sha(PARENT/name)==want['sha256'] and (PARENT/name).stat().st_size==want['bytes'],name
    prior=Path('/home/SJSU_ID/direct-int4-judge-001/native-evidence049-stage001')
    assert (BASE/'cpu-source-check.json').is_file(), '051 compute source proof required'
    proof=load(BASE/'cpu-source-check.json')
    assert proof['all_input_artifact_hashes_pass'] and proof['model_calls']==0
    frozen=load(prior/'run001/all-candidates-frozen.json')
    materialized={}
    for arm in ARMS[1:]:
        model=ARTIFACT_ROOT/arm
        fmap={n:{'bytes':(model/n).stat().st_size,'sha256':sha(model/n)} for n in parent_map}
        assert fmap==expected['arms'][arm]['filemap'],arm+' frozen artifact changed'
        receipt=ARTIFACT_ROOT/(arm+'-byte-patch.json')
        assert sha(receipt)==frozen[arm]['patch_receipt_sha256']
        materialized[arm]={'filemap':fmap,'patch_receipt_sha256':sha(receipt),'reused_without_modification':True}
    write(BASE/'run002/all-candidates-frozen.json',materialized)
    old=load(BASE/'inputs/native-paths-original.json')
    plan=load(BASE/'inputs/worker-plan-original.json')
    plan.update(native_packet_sha256=old['native_packet_sha256'],accepted_native_record_sha256=old['accepted_native_record_sha256'],stage_plan_sha256=sha(BASE/'stage-plan.json'),source_hashes=load(BASE/'source-manifest.json')['files'])
    write(BASE/'run002/native-plan.json',plan)
    for arm in ARMS:
        folder=BASE/'run002'/arm
        folder.mkdir()
        paths={k:old[k] for k in ('native_packet','accepted_native_record','profile_spec','fit_targets','fit_plan','repeat_ids')}
        paths.update(out_dir=str(folder/'native'),allocation={
            'raw_inventory':str(folder/'allocation-inventory.json'),'binding_out':str(folder/'allocation.json'),
            'stage_plan':str(BASE/'stage-plan.json'),'source_manifest':str(BASE/'source-manifest.json'),'native_binding':None})
        write(folder/'paths.json',paths)
        gpu=os.environ['SLURM_JOB_GPUS']
        assert len(gpu)==1 and gpu in '0123'
        (folder/'nvml.csv').write_text(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=index,uuid,name,driver_version,memory.total,memory.free,mig.mode.current','--format=csv,noheader,nounits'],text=True))
        (folder/'scontrol.txt').write_text(subprocess.check_output(['scontrol','show','job',os.environ['SLURM_JOB_ID'],'-o'],text=True))
        subprocess.run([sys.executable,'-B',str(BASE/'ops/capture-allocation.py'),'--csv',str(folder/'nvml.csv'),'--scheduler',str(folder/'scontrol.txt'),'--out',str(folder/'allocation-inventory.json')],check=True)
        env=os.environ.copy()
        env['J3_ALLOCATION_RAW_SHA256']=sha(folder/'allocation-inventory.json')
        with (folder/'stdout').open('x') as out,(folder/'stderr').open('x') as err:
            run=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--arm',arm],stdout=out,stderr=err,env=env)
        if run.returncode: raise RuntimeError(f'{arm} native process failed rc{run.returncode}; stop without retry')
        current=load(folder/'native/native_repeat.json')['native']
        assert len(current)==2 and all(len(p)==24 for p in current)
        assert same(current[0],current[1]),arm+' within-arm exact repeat failed'
        if arm=='P':
            assert same(current,load(BASE/'inputs/native-reference.json')['native']),'Parent exact replay failed; no candidate execution'
            write(folder/'parent-replay-pass.json',{'exact':True,'rows':48,'scored_paths':96})
        print('ARM_INTEGRITY_PASS '+arm,flush=True)
    write(BASE/'run002/completed.json',{'completed_utc':datetime.now(timezone.utc).isoformat(),'arms':list(ARMS),'native_scored_paths':384,'auxiliary_forwards':'Separate actual per-arm counter traces in native receipts','training_backwards':0,'generated_verdict_efficacy_calls':0,'analysis':'Root descriptive analysis pending; no candidate quality selection performed'})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS);a=p.parse_args()
    try:
        if a.arm: child(a.arm)
        else: driver()
    except BaseException:
        folder=BASE/'run002'
        if folder.exists():
            name=('failure-'+a.arm if a.arm else 'failure-driver')+'.json'
            if not (folder/name).exists(): write(folder/name,{'error':traceback.format_exc(),'no_automatic_retry':True})
        raise
