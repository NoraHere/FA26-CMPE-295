# Quantized LLM judges — Nikil Thalapaneni

My work for the SJSU CMPE 295A project **"Reducing LLM Post-Training Cost Using Quantized Judges"**
(team: Jiayang Wang, Nhi Nguyen, Naga Vijay Pavan Singampalli, Nikil Thalapaneni; advisor: Bertin Cordova-Diba).

A small LLM can act as a judge: it reads a problem and one candidate answer and outputs CORRECT or INCORRECT.
Judges are used to filter data, to pick the best of N sampled answers, and to give the reward in reinforcement
learning. Quantizing the judge makes it cheaper. This work asks whether a quantized judge still makes the same
mistakes as the full-precision one, under static grading, Best-of-32 selection and GRPO training.

## Layout

| Path | What it holds |
|---|---|
| `experiments/01-int4-gptq-gptaq-judges/` | GPTQ versus GPTAQ INT4 judges on Qwen2.5-3B, with Wikipedia or judge-prompt calibration |
| `experiments/02-weight-space-edits/` | Small weight edits to repair a judge's errors, and whether they survive 4-bit compression |
| `experiments/03-process-verifier/` | Process-verifier side study (negative result) |
| `experiments/04-precision-ladder/` | FP16 / W8 / W4 / W3 precision ladder checks |
| `experiments/05-decision-models-routing/` | Small decision models that route between a 3B and an 8B model |
| `experiments/06-quantized-judge-benchmark/` | The main study: dataset tools, static sweep, Best-of-32, GRPO, protocols and result tables |
| `paper/` | Draft of the report |
| `REFERENCES.md` | Where the models, datasets and libraries come from |

Each experiment folder has its code, a short README and the small result files.

## Main results (experiment 06, open partitions)

- **INT8 behaves like full precision.** False acceptance changes by less than 1 point for three judges on math and multiple choice; about 99% of verdicts agree.
- **At INT4 the rounding method matters more than the bit width.** Calibrated rounding (GPTQ, GPTAQ) stays within about 6 points of full precision; uncalibrated INT4 moves false acceptance by up to 24 points, in opposite directions for different judges.
- **On style-controlled matched pairs, data-free INT4 accepts more wrong answers** (Qwen3-4B +14.9 points, Qwen3-8B +8.1 points on math) and separates fewer wrong/correct pairs.
- **The pre-declared hypothesis that INT4 makes a judge more open to evaluator notes is not supported.**
- **Static scores do not predict training.** With the judge as GRPO reward, the GPTQ INT4 judge (closest to full precision statically) gave the worst policies: 66.8% true accuracy against 83.1% with gold rewards. Trained policies learn to write answers that never finish; the judges accept them.

Tables: `experiments/06-quantized-judge-benchmark/results/`. Protocols written before scoring: `experiments/06-quantized-judge-benchmark/protocols/`.

## Not in this repository

- Dataset items, labels and judge score files (kept private until the team decides on a release; the sealed partitions must stay unseen).
- Model weights and quantized checkpoints.
- Run logs and cluster-specific operation scripts.
