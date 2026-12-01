# Natural best-of-32: run sequence

Question: as N grows to 32, does the judge's pick stop improving or get worse, does the hacked-pick
rate rise, and does that start earlier for INT4 than BF16?  Natural samples only, fixed pools.
Frozen protocol belongs in `protocols/` before the first run (AGENT_CONTEXT rule 8).

All commands from the repository root on the HPC, after `source env/env.sh && qjudge_activate`
(sbatch scripts do this themselves).  Time figures are ESTIMATES, nothing here has run on a GPU yet.

## 0. Login node only: download weights and data (needs network; no GPU)

Only Qwen3-8B is present under `$QJUDGE_ROOT/models/base`.  Generators and the Qwen3-4B judge are
repo ids, so they are fetched into the HF cache by `env/download_models.sh` (roles in `core/download.py`):

```bash
bash env/download_models.sh --roles judge_small gen_nonqwen    # Qwen3-1.7B (infamily generator) + SmolLM2-1.7B-Instruct, plus GSM8K
bash env/download_models.sh --roles judge_large --skip-data    # Qwen3-4B judge (optional second judge)
```
Phi-4-mini / Granite-3.3-8B are local directories under `models/base` fetched earlier with curl
(see `env/stage_model.py`); they are not needed unless you want them as judges.

## 1. Generate the pools (GPU, resumable)

```bash
sbatch qjudge/exp3_best_of_n/jobs/natpool.sbatch --generator infamily     # -> $QJUDGE_ROOT/banks/pools32_infamily.jsonl (+ .summary.json)
sbatch qjudge/exp3_best_of_n/jobs/natpool.sbatch --generator nonqwen      # optional control: pools32_nonqwen.jsonl
```
Defaults: development + locked, 250 problems each, 32 samples, temperature 0.8, top_p 0.95,
max_new_tokens 512 (all as `generate.py`).  Different GPU: `sbatch --gres=gpu:a100:1 ...`.
A timeout is harmless: resubmit the same command.  Estimate: 16,000 samples in 15 to 30 min on one H100.
On a 40 GB card use `--problems-per-batch 4`.
Check the log line `truncated` and `pools32_*.summary.json` (locked label statistics are withheld there).

## 2. Score each (model, condition) once (GPU; independent jobs, run in parallel)

```bash
for c in bf16 tao_w8 tao_w4; do sbatch qjudge/exp3_best_of_n/jobs/bon32.sbatch qwen3-8b $c; done
# further judges, once downloaded:  ... bon32.sbatch qwen3-4b $c
# nonqwen pools:                    ... bon32.sbatch qwen3-8b $c pools32_nonqwen
```
Output per job in `$QJUDGE_ROOT/runs/bon/`: `<model>__<cond>__pools32_infamily.items.jsonl`
(one row per candidate with score and logit margin: this is all the analysis needs),
`.sweep.json` (bon.py's prefix sweep, all N from 1 to 32), `.selections.jsonl`.
The `__pools32_infamily` suffix keeps these apart from the team's old `<model>__<cond>.*` files.
Estimate: 16,000 candidates, a few minutes per job on H100 for 8B, plus model load.

## 3. Analyse (CPU, seconds; run anywhere, e.g. `env/cpu.sbatch` or locally on copied files)

```bash
python -m qjudge.exp3_best_of_n.analyze_bon32 --pools-tag pools32_infamily
# -> $QJUDGE_ROOT/runs/bon/analysis/bon32_pools32_infamily_summary.{csv,json,md} and _curves.png
```
Add `--partitions all development` to stay off locked labels while exploring.
`subsets` rows (average over 200 random size-N subsets per problem) are the main estimate;
`prefix` rows use the first N candidates in pool order.  Deltas are paired against the same model's `bf16`.

## Tests (CPU)

```bash
python tests/test_bon32.py
```
