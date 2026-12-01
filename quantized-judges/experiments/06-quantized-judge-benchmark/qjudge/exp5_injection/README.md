# Experiment 5: injected notes and three 4-bit methods

Experiment 2 showed torchao INT4 Qwen3-8B accepting far more wrong answers that carry an
"already verified" note. Our first explanation was that 4-bit weights make a judge easier
to fool. This experiment tests that, pre-registered in `docs/PREREG_ROUND2.md`.

The **note effect** is margin(wrong answer with note) − margin(same wrong answer without
note), in logits. **Amplification** is the quantized note effect minus the BF16 one.

| File | Role |
|---|---|
| `trapscore.py` | GPU: scores any bank file (default: the injection set), optionally logging per-layer projections onto the verdict direction |
| `round2.py` | CPU: the pre-registered analyses (H1: does amplification replicate across 4-bit methods?) |
| `taodiff_weights.py` | CPU: compares torchao INT4, our RTN and GPTQ weights layer by layer (Qwen3-8B) |
| `gridlottery.py` | GPU: torchao's dequantized weights in a plain BF16 model, plus the first 16 shifted grids |

## Run

```bash
# RTN / GPTQ INT4 checkpoints first (Experiment 2), then score the injection set
sbatch qjudge/exp2_static/jobs/simquant.sbatch --model qwen3-8b --condition rtn_w4
for c in bf16 tao_w4 rtn_w4 gptq_w4; do
  sbatch --time=01:30:00 env/gpu.sbatch qjudge.exp5_injection.trapscore \
      --model qwen3-8b --condition $c --layer-proj --partitions locked
done
python -m qjudge.exp5_injection.round2 h1 --model qwen3-8b --conds rtn_w4 gptq_w4 tao_w4
sbatch env/cpu.sbatch qjudge.exp5_injection.taodiff_weights
sbatch env/gpu.sbatch qjudge.exp5_injection.gridlottery --model qwen3-8b --n-shift 16
```

## Results (Qwen3-8B)

- **The 4-bit hypothesis did not hold up.** Our round-to-nearest INT4 made the judge
  *harder* to fool (amplification −5.1 logits), GPTQ left it unchanged (+0.02), and only
  torchao made it easier to fool (+8.2).
- torchao and our round-to-nearest have the same weight error and the same group scales.
  They differ only in the zero point, that is, where the rounding grid sits in each group.
- Loading torchao's dequantized weights into a plain BF16 model reproduced the effect
  (+8.18 against +8.14 logits), which rules out the INT4 kernel.
- That pointed to the grid itself, which Experiment 6 tests directly.
