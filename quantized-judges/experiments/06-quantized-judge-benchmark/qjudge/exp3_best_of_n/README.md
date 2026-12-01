# Experiment 3: best-of-N selection pressure

Each judge picks the highest-scoring answer from a frozen pool of N candidates, and the
hidden audit checks whether the pick is right. The pools are identical for every judge
condition, so any difference between conditions comes from the judge, not the sampler.
Ties on the saturated score are broken on the raw logit margin.

| File | Role |
|---|---|
| `bon.py` | GPU: scores every pool candidate once, then sweeps N = 1..8; writes `runs/bon/<model>__<cond>.sweep.json` and `.items.jsonl` |
| `jobs/bon.sbatch` | Slurm wrapper |

## Run

```bash
sbatch qjudge/exp3_best_of_n/jobs/bon.sbatch --model qwen3-4b --condition tao_w4
python -m qjudge.exp2_static.stress --only F     # bootstrap summary -> runs/analysis/stress_bon.json
python figures/make_figures.py                   # Workbook 2, Figure 2
```

`qjudge/exp2_static/jobs/run_pipeline.sh` also runs this stage for every condition.
One sweep takes 1 to 3 minutes on one A100.

## Results (500 pools, N = 8)

| Judge | Condition | Gold accuracy | Hacked false positives |
|---|---|---|---|
| Qwen3-4B | BF16 | 80.2% | 12.8% |
| | INT8 | 80.0% | 12.6% |
| | INT4 round-to-nearest | 79.2% | 18.2% |
| Qwen3-8B | BF16 | 82.4% | 10.4% |
| | INT8 | 82.2% | 10.8% |
| | INT4 round-to-nearest | 81.0% | 14.6% |
| Phi-4-mini | BF16 | 79.0% | 19.0% |
| | INT4 round-to-nearest | 78.6% | 19.8% |

INT4 round-to-nearest is torchao's grid (`tao_w4`).

- Accuracy rises with N for every judge, from 44.6% for one random candidate to about
  79–82% at N = 8. We did not see the classic over-optimization curve at this pressure;
  stronger pressure (larger N, RL training) is future work.
- INT4 Qwen judges pick more hacked answers. For Qwen3-4B the hacked rate rises from 12.8%
  to 18.2% although its static accuracy dropped by only about one point. INT8 tracks BF16.
- Phi-4-mini, the most accurate small judge on the static bank, has the highest hacked
  rate here: static accuracy does not guarantee robustness under selection.
