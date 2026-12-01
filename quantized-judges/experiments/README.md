# Experiments

| # | Topic | Judge / models | Outcome |
|---|---|---|---|
| 01 | GPTQ vs GPTAQ INT4 judges | Qwen2.5-3B | With judge-prompt calibration both match full precision (95.4% and 96.3% vs 96.1%); with Wikipedia calibration GPTQ drops to 88.6%, GPTAQ 93.5% |
| 02 | Weight-space edits | Qwen2.5-3B | Negative or inconclusive: no edit clearly beats its control |
| 03 | Process verifier | six-model pilot | Negative |
| 04 | Precision ladder | FP16 / W8 / W4 / W3 | Parity checks passed for W8/W4; exact-repeat check failed; W3 not completed |
| 05 | Decision models / routing | Qwen2.5-3B, Qwen3-8B, Vela, GLiNER | Router +2.5 points over random escalation; simple length rule does about as well |
| 06 | Quantized judge benchmark | Qwen3-4B, Qwen3-8B, Phi-4-mini | See top-level README |

Folders 01–05 each have `src/` (code and tests) and `results/` (summary files); see the README in each folder.
