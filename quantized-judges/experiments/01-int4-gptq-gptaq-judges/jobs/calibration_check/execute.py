import hashlib,importlib.util,json,os,subprocess,sys,sysconfig
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_text())
plan=load(base/'stage-plan.json')
assert sha(base/'stage-plan.json')==sys.argv[1]
assert str(base)==plan['canonical_remote_root']
def bytecheck():
 for name,want in plan['files_sha256'].items():assert sha(base/name)==want,name
 profile=load(base/'inputs/profile-spec.json')
 spec=importlib.util.find_spec('gptqmodel');assert spec is not None
 pkg=Path(next(iter(spec.submodule_search_locations)))
 external={}
 for name,want in profile['w4_expect']['w4_package_sources_sha256'].items():
  p=pkg/name;assert sha(p)==want,str(p);external[str(p)]=want
 for name,want in load(base/'inputs/expected-native-binaries.json').items():
  p=Path(name);assert sha(p)==want,str(p);external[str(p)]=want
 return external
external_before=bytecheck()
out=base/'run001';assert not out.exists()
cmd=[sys.executable,'-B',str(base/'code/conventional-check055001/batch_operator.py')]
for p in plan['packets']:cmd+=['--packet',str(base/p['path'])]
cmd+=['--runner',str(base/'code/conventional-check055001/runner.py'),'--out',str(out)]
proc=subprocess.run(cmd,text=True,capture_output=True)
(base/'logs/operator.stdout').write_text(proc.stdout)
(base/'logs/operator.stderr').write_text(proc.stderr)
external_after=bytecheck();assert external_after==external_before
with (base/'execution-receipt.json').open('x') as f:json.dump({'returncode':proc.returncode,'external_files_before':external_before,'external_files_after':external_after,'stage_sha256':sys.argv[1],'logical_primary_expected':5400,'repeats_expected':48,'cache_prefills_expected':3,'parent_model_calls':0},f,indent=2)
raise SystemExit(proc.returncode)
