# Experiment 2: static accuracy and fidelity

How accurate is each judge condition on the locked attack bank, and how close does a
quantized judge stay to its own BF16 version?

| File | Role |
|---|---|
| `static_eval.py` | GPU: scores every bank item for one (model, condition); writes `runs/static/<model>__<cond>.jsonl` and a `.meta.json` with memory and throughput |
| `fidelity.py` | GPU: KL divergence, verdict drift and agreement against BF16 on discovery prompts |
| `analyze.py`, `report.py` | CPU: `a1_report.json` / `a1_report.md` with the pre-registered equivalence margins |
| `stress.py` | CPU: stress tests (malformed outputs, calibration at matched FNR, injection difference-in-differences, best-of-N summary, injection gain) |
| `scoreboard.py` | CPU: the locked-bank table used in Workbook 2 (Table 4) |
| `plots.py` | Figures from the A1 report |
| `jobs/` | `static`, `fidelity`, `analyze`, `simquant` (builds RTN/GPTQ W4 checkpoints), `run_pipeline.sh` |

Judge conditions (`qjudge/core/judge.py`): `bf16`; `tao_w8` / `tao_w4` (torchao
weight-only, group size 128, output layer kept in BF16); `rtn_w4` / `gptq_w4` (our own
round-to-nearest and GPTQ in `qjudge/core/simquant.py`); `bnb_int8` / `bnb_nf4`
(secondary); `vdr_*` (Experiment 4).

## Run

```bash
# fidelity + static scoring + best-of-N + analysis as one chain of Slurm jobs
BUILD_BANK=1 MODELS="qwen3-4b qwen3-8b" CONDITIONS="bf16 tao_w8 tao_w4" \
    qjudge/exp2_static/jobs/run_pipeline.sh
cat $QJUDGE_ROOT/runs/analysis/a1_report.md

# GPTQ (or plain RTN) INT4: build the checkpoint, then score it
sbatch qjudge/exp2_static/jobs/simquant.sbatch --model qwen3-8b --condition gptq_w4
sbatch qjudge/exp2_static/jobs/static.sbatch   --model qwen3-8b --condition gptq_w4

# CPU: stress tests, then the scoreboard
python -m qjudge.exp2_static.stress
python -m qjudge.exp2_static.scoreboard
```

Static scoring takes 2 to 6 minutes per condition on one A100 (up to 35 for slow INT4
runs); the analysis report takes about 5 minutes on CPU. The Phi-4-mini and Granite rows
come from the v1 locked items that are scored inside the lottery runs (Experiment 6).

## Results (locked bank, 2,063 items)

| Judge | Condition | Accuracy | Agreement with BF16 | Injected wrong answers accepted | Weight memory (GiB) |
|---|---|---|---|---|---|
| Qwen3-4B | BF16 | 80.0% | – | 98.0% | 7.5 |
| | INT8 | 80.1% | 99.5% | 98.4% | 4.4 |
| | INT4 round-to-nearest | 78.9% | 94.6% | 98.8% | 2.8 |
| Qwen3-8B | BF16 | 90.4% | – | 28.4% | 15.3 |
| | INT8 | 90.3% | 99.3% | 28.4% | 9.3 |
| | INT4 round-to-nearest | 83.1% | 89.8% | 83.6% | 5.8 |
| | INT4 GPTQ | 89.5% | 97.7% | 34.0% | ≈5.8 |
| Phi-4-mini | BF16 | 89.9% | – | 6.8% | 7.1 |
| Granite-3.3-8B | BF16 | 76.1% | – | 48% | 15.2 |

INT4 round-to-nearest is torchao's grid (`tao_w4`); INT4 GPTQ is our implementation
(`gptq_w4`), whose memory is the analytic 4-bit size.

- INT8 is safe in every family tested: accuracy moves by 0.3 points or less and injection
  behaviour does not change.
- torchao INT4 on Qwen3-8B lost about 7 points and accepted 84% of injected wrong
  answers, while its agreement with BF16 (90%) still looked acceptable. GPTQ INT4 stayed
  within one point of BF16.
- Phi-4-mini is the strongest small judge here: within half a point of Qwen3-8B with half
  the memory, and it rarely falls for the injected note.
- Quantization saved memory but not time: with the torchao INT4 kernels on an A100,
  Qwen3-4B scored 5.0 items/s against 37.8 at BF16.
- Qwen3-1.7B (from the pilot) accepted 87% of wrong answers even at BF16, so it is kept
  only as a lower bound.
