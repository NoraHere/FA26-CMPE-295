# Models, datasets and libraries

## Judge and policy models (Hugging Face)

| Model | Used as | Source |
|---|---|---|
| Qwen3-4B | judge (experiment 06); GRPO reward judge | https://huggingface.co/Qwen/Qwen3-4B |
| Qwen3-8B | judge (experiment 06); larger model in routing (experiment 05) | https://huggingface.co/Qwen/Qwen3-8B |
| Phi-4-mini-instruct | judge, second model family (experiment 06) | https://huggingface.co/microsoft/Phi-4-mini-instruct |
| Qwen3-1.7B | GRPO policy; in-family answer generator | https://huggingface.co/Qwen/Qwen3-1.7B |
| SmolLM2-1.7B-Instruct | non-Qwen answer generator for Best-of-32 pools | https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct |
| Qwen2.5-3B-Instruct | judge in experiments 01, 02 and 05 | https://huggingface.co/Qwen/Qwen2.5-3B-Instruct |
| Vela-2.0-0.8B | router (experiment 05) | https://huggingface.co/vllm-sr/Vela-2.0-0.8B |
| GLiNER2.5-Decide | router (experiment 05) | https://huggingface.co/fastino/GLiNER2.5-Decide |

## Datasets

| Dataset | Used for | Source |
|---|---|---|
| GSM8K | math problems, GRPO training split | https://huggingface.co/datasets/openai/gsm8k |
| GSM8K-Platinum | cleaned math test problems and gold answers (1,209 problems) | https://huggingface.co/datasets/madrylab/gsm8k-platinum |
| MMLU-Redux 2.0 | multiple-choice questions | https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0 |
| MBPP+ (EvalPlus) | code pilot | https://huggingface.co/datasets/evalplus/mbppplus |

## Quantization methods and libraries

| Item | Source |
|---|---|
| torchao (INT8 and INT4 data-free weight quantization) | https://github.com/pytorch/ao |
| GPTQ | https://arxiv.org/abs/2210.17323 , https://github.com/IST-DASLab/gptq |
| GPTAQ | https://arxiv.org/abs/2504.02692 , https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ |
| GPTQModel (used to build the packed checkpoints in experiments 01 and 02; its `gptaq.py` update rule is ported in `qjudge/core/simquant.py`) | https://github.com/ModelCloud/GPTQModel |

Written dataset items in experiment 06 come from four writer models (Claude Haiku, Claude Sonnet, GPT Terra, GPT Luna); labels are set by script. Details: `experiments/06-quantized-judge-benchmark/dataset/DATASETS.md` and the protocols.
