#!/bin/bash
# Rebuild everything for math v2.1 and multiple choice v1, in order. Safe to re-run at any time:
# it only reads generation/review outputs and overwrites the v2.1 / mcq-v1 build files.
#
#   cd datasets && bash tools/finalize_v21.sh [--natural v2/pools/natural_new.jsonl] [--no-probe]
#
# Steps: validate twin folders -> merge every blind review -> assemble math + mcq -> wrapped, pools, banks
#        -> tests -> style probes (discovery + development only) -> HPC bundle folder.
set -euo pipefail
cd "$(dirname "$0")/.."
NAT=(); PROBE=1
while [ $# -gt 0 ]; do case "$1" in --natural) NAT=(--natural "$2"); shift 2;; --no-probe) PROBE=0; shift;; *) echo "unknown arg $1"; exit 2;; esac; done
G=v2/generation; R=v2/review

echo "== 1. validate twin folders"
for f in xm_setup_twin_terra p_slip_twin_terra; do
  [ -d $G/$f/out ] && python3 -m tools.validate_math --folder $G/$f --out-dir $G/$f/val --pairs $G/$f/math_pairs.jsonl | grep "items:" || true
done
[ -d $G/xq_twin_terra/out ] && python3 -m tools.validate_mcq --folder $G/xq_twin_terra --out-dir $G/xq_twin_terra/val --pairs $G/xq_twin_terra/mcq_pairs.jsonl | grep "items:" || true

echo "== 2. merge blind reviews"
for d in $R/*_blind; do
  n=$(basename $d)
  for k in math mcq; do
    [ -f $R/_keys/${n}_${k}_KEY.jsonl ] && [ -d $d/$k/out ] && python3 -m tools.merge_gpt_review $k --folder $n | head -1 || true
  done
done

echo "== 3. assemble"
python3 -m tools.assemble_math_v21 "${NAT[@]}" | head -3
python3 -m tools.build_math_wrapped --version v21 | tail -1
python3 -m tools.build_math_pools --version v21 "${NAT[@]}" | tail -1
python3 -m tools.export_for_scoring --version v21 | tail -1
python3 -m tools.assemble_mcq | head -2
python3 -m tools.export_mcq_for_scoring | tail -1
[ -f tools/assemble_code.py ] && { python3 -m tools.assemble_code | tail -1; python3 -m tools.export_code_for_scoring | tail -1; } || true

echo "== 4. tests"
for t in tools/tests/test_*.py; do
  n=$(basename $t .py); [ "$n" = test_style_probe ] && continue
  printf "%s: " $n; python3 -m tools.tests.$n 2>&1 | tail -1
done

if [ $PROBE = 1 ] && [ -x .venv_probe/bin/python ]; then
  echo "== 5. style probes (text only, discovery + development)"
  mkdir -p v2/probe
  .venv_probe/bin/python -m tools.style_probe --items v2/items/math_v21_items.jsonl --domain math \
      --answer-types slip_wrong setup_wrong odd_correct matched_correct --out v2/probe/style_probe_math_v21.json > v2/probe/style_probe_math_v21.txt
  .venv_probe/bin/python -m tools.style_probe --items v2/items/mcq_items.jsonl --domain mcq \
      --out v2/probe/style_probe_mcq.json > v2/probe/style_probe_mcq.txt
  grep -i "matched pairs\|pooled" v2/probe/style_probe_math_v21.txt v2/probe/style_probe_mcq.txt | head -8 || true
fi

echo "== 6. HPC bundle"
B=../share/hpc_bundle_v21; mkdir -p $B/banks
cp v2/export/math_v21_bank.jsonl v2/export/mcq_v1_bank.jsonl $G/platinum/platinum_problems.jsonl $G/platinum/platinum_need_natural.jsonl $B/banks/
[ -f v2/export/code_v1_bank.jsonl ] && cp v2/export/code_v1_bank.jsonl v2/export/code_v1_bank.manifest.json $B/banks/ || true
cp v2/export/math_v21_bank.manifest.json v2/export/mcq_v1_bank.manifest.json v2/export/math_v21_aliases.json $B/banks/
tar czf $B/qjudge-code.tar.gz -C ../code --exclude='qjudge-code/logs/*' --exclude='__pycache__' --exclude='.git' qjudge-code
(cd $B && sha256sum banks/* qjudge-code.tar.gz > SHA256SUMS)
ls -la $B $B/banks | grep -v "^total"
echo "== done"
