# 06 — Quantized judge benchmark: static, Best-of-32, GRPO

The code is the team's `qjudge` evaluation harness (experiments 1–9 are shared team work, kept unchanged so the
package runs) plus the parts added for this study.

| Part | Code | Results |
|---|---|---|
| Simulated 4-bit quantizer: round-to-nearest, GPTQ, GPTAQ on one grid | `qjudge/core/simquant.py`, `tests/test_simquant_gptaq.py` | `results/quant_manifests/` |
| Dataset v2.1 build (math, multiple choice, code pilot) | `dataset/tools/`, writer prompts in `dataset/prompts/`, rules in `dataset/QJUDGE_V2_RULES.md` | style probe: `dataset/probe/` |
| Static sweep: 3 judges x 6 precisions | `qjudge/exp11_v2/score_v2.py`, `analyze_v21.py`, `primary_note_v21.py`, `declared_pairs_v21.py` | `results/v21-final-tables/math*`, `mcq*`, `code*`, `declared_pairs_*`, `primary_note_*` |
| Best-of-32 selection | `qjudge/exp3_best_of_n/`, `qjudge/exp11_v2/analyze_pools_v21.py` | `results/v21-final-tables/bon*`, `results/best-of-32-v1/` |
| GRPO with the judge as reward | `qjudge/exp10_grpo/` (`train.py`, `analyze_grpo.py`, `exploit_stats.py`, `build_cross_bank.py`) | `results/v21-final-tables/grpo/`, `results/grpo-pilot-2seeds/` |
| Cluster job files | `jobs_v21/`, `qjudge/*/jobs/` | |
| Protocols (written before scoring) | `protocols/` | |

Precisions: `bf16`, `tao_w8` (torchao INT8), `tao_w4` (torchao INT4), `rtn_w4`, `gptq_w4`, `gptaq_w4` (simulated 4-bit, run in BF16).
Judges: Qwen3-4B, Qwen3-8B, Phi-4-mini. Requirements: `env/requirements.txt`.
