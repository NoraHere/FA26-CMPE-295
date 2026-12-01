import hashlib,json,subprocess,sys,time
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_text())
assert sha(base/'stage-plan.json')==sys.argv[1]
plan=load(base/'stage-plan.json')
for n,h in plan['files_sha256'].items():assert sha(base/n)==h,n
out=base/'run001';out.mkdir(exist_ok=False)
results=[];common=None;allocation=None
try:
 for a in plan['fixed_order']:
  p=base/'packets'/(a+'.json');start=time.monotonic()
  cmd=[sys.executable,'-B','-u',str(base/'code/gptaq-judge-repair070001/runner.py'),'--packet',str(p),'--packet-sha',sha(p),'--out',str(out/a)]
  with (base/'logs'/('native-'+a+'.stdout')).open('x') as so,(base/'logs'/('native-'+a+'.stderr')).open('x') as se:r=subprocess.run(cmd,stdout=so,stderr=se)
  results.append({'arm':a,'returncode':r.returncode,'elapsed_seconds':time.monotonic()-start,'packet_sha256':sha(p)})
  assert r.returncode==0,'Native arm failed: '+a
  rec=load(out/a/'process-receipt.json')
  assert rec['counts']['primary']==1200 and rec['counts']['repeat']==16
  ident={k:rec[k] for k in ['generation_config','tokenizer_files','observed_profile']}
  alloc={k:rec['allocation'][k] for k in ['job_id','hostname','allocated_uuid','torch_uuid','slurm_job_gpus_raw','cuda_visible_devices_raw']}
  if common is None:common=ident;allocation=alloc
  else:assert ident==common and alloc==allocation,'Arm runtime/allocation migration'
 result={'complete':True,'results':results,'common':common,'allocation':allocation,'primary':8400,'repeat':112,'stage_plan_sha256':sys.argv[1]}
except BaseException as e:
 result={'complete':False,'results':results,'error':repr(e),'stage_plan_sha256':sys.argv[1]}
 (base/'execution-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
 raise
(base/'execution-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'complete':True,'arms':7,'primary':8400,'repeat':112}))
