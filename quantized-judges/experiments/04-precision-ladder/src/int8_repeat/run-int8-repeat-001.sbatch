#!/bin/bash
#SBATCH --job-name=int8-repeat-diag
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=cs001
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/home/SJSU_ID/precision-ladder-001/int8-repeat-001/logs/diagnostic-%j.log
set -euo pipefail
# Explicit staged paths survive Slurm spool copying. Root stages/reviews first.
[[ -n "${SLURM_JOB_ID:-}" && "${SLURM_JOB_GPUS:-}" == "0" ]] || { printf 'TECHNICAL_STOP: allocated known-working GPU0 required; no visibility override\n'; exit 2; }
base="$HOME/precision-ladder-001/int8-repeat-001"
prep="$HOME/precision-ladder-001/preparation-002"
py="$HOME/quant-repair-pilot/venv/bin/python"
cd "$base"
test ! -e "$base/results"
test ! -L "$base/results"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
"$py" -B -u - "$base" "$prep" <<'PY'
import hashlib,json,pathlib,sys,torch
base,prep=map(pathlib.Path,sys.argv[1:])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
assert sha(base/'int8_repeat_001.py')=='b6f57ed4ce17fcf031955e3cc4ae6042b5bbf49e3ebb429c94238cc5e3eb221e'
assert sha(prep/'code/precision_ladder_001.py')=='46209eedb51eb5b4f83c1e4d32d442b0db42581bd0c502564b9fbdc18839c548'
assert sha(prep/'proofs-002/int8.json')=='4176ca86f416b97c36ff673a2446b81f0724aef6d135b70352ccf17c523b70ea'
assert sha(prep/'root-preparation-verification.json')=='2bd3f6a06b2e970f9aa7efd90185683e6316f13b55e8843734a36331c2fd48cf'
receipt=json.loads((prep/'root-preparation-verification.json').read_text());assert receipt['passed']
assert sha(prep/'cpu-001/artifact-audit.json')==receipt['files']['artifact-audit.json']
assert torch.cuda.is_available() and torch.cuda.device_count()==1
assert torch.__version__.startswith('2.6') and str(torch.version.cuda).startswith('12.4')
assert 'A100' in torch.cuda.get_device_name(0) and torch.cuda.get_device_capability(0)==(8,0)
free,total=torch.cuda.mem_get_info();assert free>=30*1024**3
mem={line.split(':')[0]:int(line.split()[1])*1024 for line in pathlib.Path('/proc/meminfo').read_text().splitlines() if ':' in line}
assert mem['MemAvailable']>=16*1024**3
x=torch.ones((32,32),dtype=torch.float16,device='cuda');y=x@x;torch.cuda.synchronize();assert y[0,0].item()==32
print('ALLOCATED_CUDA_HEALTH_PASS',torch.cuda.get_device_name(0),free,total,'host_available',mem['MemAvailable'],flush=True)
PY
# New process, ONE existing INT8 constructor, no generate/quality and no retry.
exec "$py" -B -u "$base/int8_repeat_001.py" \
 --helper "$prep/code/precision_ladder_001.py" \
 --failed-proof "$prep/proofs-002/int8.json" \
 --expect-failed-proof-sha256 4176ca86f416b97c36ff673a2446b81f0724aef6d135b70352ccf17c523b70ea \
 --preparation-root "$prep" \
 --original-dir "$HOME/precision-ladder-001/models-001/original" \
 --original-manifest "$prep/input-contracts/original-artifact-manifest.json" \
 --model-dir "$HOME/precision-ladder-001/models-001/int8" \
 --manifest "$prep/input-contracts/official-int8-reference-manifest.json" \
 --output-dir "$base/results"
