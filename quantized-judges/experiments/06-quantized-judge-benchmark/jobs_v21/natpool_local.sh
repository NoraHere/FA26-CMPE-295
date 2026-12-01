#!/bin/bash
# Natural answers for the 531 problems that have none, generated on THIS machine's GPU (RTX 5070) instead of the cluster.
# Same code, prompt and sampler as the cluster job (natpool.py); only the hardware differs.
#   bash jobs_v21/natpool_local.sh infamily|nonqwen
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export QJUDGE_ROOT="${QJUDGE_ROOT:-$HOME/qjudge-local}"
export HF_HOME="$QJUDGE_ROOT/hf_cache" HF_HUB_CACHE="$QJUDGE_ROOT/hf_cache/hub" PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
mkdir -p "$QJUDGE_ROOT/banks" logs
source ../.venv_gpu/bin/activate
gen=$1; shift
case "$gen" in infamily) repo=Qwen/Qwen3-1.7B;; nonqwen) repo=HuggingFaceTB/SmolLM2-1.7B-Instruct;; *) echo "bad generator"; exit 2;; esac
python - <<PY
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id="$repo", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.jinja"]))
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cp -n ../../datasets/v2/generation/platinum/platinum_need_natural.jsonl "$QJUDGE_ROOT/banks/" 2>/dev/null || true
python -m qjudge.exp3_best_of_n.natpool --generator "$gen" --problems-file "$QJUDGE_ROOT/banks/platinum_need_natural.jsonl" \
    --out "$QJUDGE_ROOT/banks/pools32_${gen}_v21need.jsonl" "$@"
