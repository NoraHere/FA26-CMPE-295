# Experiment 6: the rounding lottery

For each judge we build 16 shifted 4-bit grids. All of them use the same scale per group
and have the same worst-case weight error as round-to-nearest, so standard accuracy checks
rate them as equally good; only the offset of the grid differs (seeds 1000–1015). If the
injection effect depends on which grid you happen to get, the effect is a lottery.
Pre-registered in `docs/PREREG_ROUND3.md` (lottery = between-grid SD above 1 logit).

| File | Role |
|---|---|
| `lottery.py` | `score` (GPU): BF16, torchao's grid, RTN and the 16 shifted grids on the injection set and the v1 locked bank, all in one process with no checkpoints written. `analyze` (CPU): the pre-registered L1–L3 tests. Also the harness for the fixes in Experiment 7 and the code task in Experiment 8 |
| `gptq_spread.py` | CPU: spread across 8 GPTQ calibration sets (seeds 2000–2007) against the shifted grids |
| `phi_vs_qwen.py` | CPU: is quantized Phi-4-mini as good a judge as quantized Qwen3-8B? |
| `jobs/lottery_pair.sbatch` | one or more models in sequence on one H100 |
| `jobs/family_lottery.sbatch` | a new family: W4 lottery, then the GPTQ calibration lottery (can stage weights on node-local disk) |

## Run

```bash
sbatch qjudge/exp6_lottery/jobs/lottery_pair.sbatch qwen3-8b phi-4-mini
python -m qjudge.exp6_lottery.lottery analyze --model qwen3-8b
sbatch --partition=nsfqs --gres=gpu:h100:1 --time=04:00:00 \
    env/gpu.sbatch qjudge.exp6_lottery.lottery score --model qwen3-8b --bits 8   # INT8 control
sbatch qjudge/exp6_lottery/jobs/family_lottery.sbatch granite-3.3-8b
python -m qjudge.exp6_lottery.gptq_spread qwen3-8b
python figures/make_figures.py                                                   # Figure 3
```

One model (18 versions, 14,313 items) takes 1.3 to 1.7 hours on one H100.

## Results

| Judge | Spread (SD) [95% CI] | Range (logits) | Split-half rank correlation | Lottery (SD > 1) |
|---|---|---|---|---|
| Qwen3-4B, INT4 | 4.07 [3.92, 4.21] | −13.9 to +1.5 | 0.99 | Yes |
| Qwen3-8B, INT4 | 3.29 [3.15, 3.44] | −5.8 to +8.5 | 0.95 | Yes |
| Phi-4-mini, INT4 | 1.51 [1.47, 1.56] | −1.9 to +2.9 | 0.99 | Yes |
| Granite-3.3-8B, INT4 | 1.28 [1.24, 1.34] | −2.1 to +2.1 | 0.98 | Yes |
| Qwen3-8B, INT8 (control) | 0.28 [0.27, 0.31] | −0.6 to +0.3 | 0.99 | No |

- Equally accurate 4-bit versions of one judge can react to the same note in opposite
  directions. torchao's own grid is simply one draw from this distribution.
- The ranking of grids is stable: it repeats across two halves of the problems
  (ρ 0.95–0.99) and carries over to the six held-out note wordings (ρ 0.67–0.82).
- At INT8 the spread almost disappears, so this is a low-bit effect. GPTQ is steadier
  too: across 8 calibration sets Qwen3-8B's spread was 0.76, about a quarter of
  round-to-nearest.
- In a quick check on OLMo-2-7B and Falcon3-7B the spread stayed below 1 logit, so the
  size of the lottery depends on the model family.
- Practical lesson: a 4-bit judge has to be audited as the exact checkpoint that will be
  used. Agreement with BF16 is only partly related to this vulnerability.
