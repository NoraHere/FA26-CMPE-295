#!/bin/bash
# Shared environment for the Q-Judge project (CMPE 295A/B).
# Source this from every sbatch script and interactive session:
#   source env/env.sh && qjudge_activate
#
# Storage: /home is the only writable filesystem shared between
# the login node and the GPU compute nodes, so weights, caches and results live in
# $HOME/qjudge.  Override QJUDGE_ROOT / QJUDGE_VENV before sourcing to move them.

export QJUDGE_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # this repository
export QJUDGE_ROOT="${QJUDGE_ROOT:-$HOME/qjudge}"                     # heavy artifacts (not in git)
export QJUDGE_VENV="${QJUDGE_VENV:-$HOME/venvs/qjudge}"

# --- HuggingFace caches: keep them off the default ~/.cache so other projects' data
# --- there is not entangled with this one.
export HF_HOME="$QJUDGE_ROOT/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_ENABLE_HF_TRANSFER=0

# --- GPU compute nodes have NO outbound network.  Any HF call that tries to reach the
# --- hub there burns ~30 s of retry backoff and then fails.  Everything must already be
# --- in the cache, so run fully offline.  Only the model download step (login node) is
# --- allowed online; it unsets these.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# --- Determinism / reproducibility
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

qjudge_activate() {
  module purge 2>/dev/null || true
  module load nvhpc-hpcx-cuda12/24.11 2>/dev/null || true
  # NOTE: do NOT `module load python3/3.11.7`.  That module exports
  #   PYTHONPATH=/app/rl9.x/python3/3.11.7/lib/python3.11/site-packages
  # which sys.path places AHEAD of the venv, silently shadowing our
  # transformers 4.57.1 with the system 4.49.0 (no Qwen3 support).
  # The venv carries its own 3.11 interpreter, so the module is unnecessary.
  unset PYTHONPATH
  export PYTHONNOUSERSITE=1
  # shellcheck disable=SC1091
  source "$QJUDGE_VENV/bin/activate"
  export CUDA_HOME=/opt/ohpc/pub/apps/nvidia/nvhpc/24.11/Linux_x86_64/24.11/cuda/12.6
  export PATH="$CUDA_HOME/bin:$PATH"
  export PYTHONPATH="$QJUDGE_CODE"
  # The nvhpc module sets CC=nvc.  Loading tao_w4 imports bitsandbytes/triton,
  # whose runtime JIT build passes -Wno-psabi, which nvc rejects
  # ("nvc-Error-Unknown switch").  Must come after `module load`.
  export CC=gcc CXX=g++
}
