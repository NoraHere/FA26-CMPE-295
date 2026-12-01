# 04 — Precision ladder

Checks for comparing one judge at FP16, 8-bit, 4-bit and 3-bit weights under one runtime. The 8-bit and 4-bit
parity checks passed; the exact-repeat check for the 8-bit model failed (`src/int8_repeat/` is the diagnostic
for that); the 3-bit arm was not completed. No accuracy result is reported from this experiment.

- `src/precision_ladder_001.py` and tests; `src/int8_repeat/` with its Slurm script.
