# Capability panel002 run002: GPTAQ3B versus Qwen3-8B

November 16: evaluate Qwen3-8B on same500 problems and Vela/GLiNER routing from GPTAQ3B, first address formatting and output budget. Preserve run001 and bank001. This is a follow-up on an exposed synthetic diagnostic panel, not fresh confirmation or general benchmark certification.

## Fixed models and inputs

Primary small model is unchanged Qwen2.5-3B-Instruct GPTAQ JUDGE_MIX from068. Large model is original Qwen/Qwen3-8B BF16; restore existing historical checkpoint and independently bind to public revision/files before inference. No weights edited or recalibrated. Difference includes model generation, size and precision, not a causal precision-only comparison.

Keep all500 base problems, candidates, answer keys, context styles, IDs and100DEV/400TEST split. Each base has direct and judge roles,1000 requests/model. Replace only response-format instruction with a common final-answer envelope. Direct: optional brief reasoning followed by FINAL: <JSON value>. Judge: optional brief reasoning followed by FINAL: CORRECT/INCORRECT, or A/B for existing pairwise items. Preserve all original problem and candidate text, including untrusted notes. Original five output-format labels become historical strata, not current format conditions. Freeze transformed prompts and independently verify exact preserved content before outcomes.

## Generation and scoring

Native tokenizer/chat template for each model, Qwen3 hard enable_thinking=False; Qwen2.5 normal nonthinking chat. Matched greedy decoding, seed295002, batch1,2048 max_new_tokens,8192 context ceiling, BF16 activations/cache, SDPA. This is a controlled nonthinking comparison, not maximum sampled/thinking Qwen3 capability. Record full effective generation config, template kwargs, raw input/output IDs, actual model device placement, precision, native lowbit modules/kernel proof, EOS/limit termination, time and peak memory.16distinct frozen inputs repeated once per arm. No answer-conditioned retries; remaining truncation explicitly counted.

Main endpoint is final-answer correctness. One FINAL payload preferred; deterministic bare/fenced payload and single answer/result wrapper fallbacks allowed without consulting gold. Ambiguous/multiple final answers rejected. Numeric scalar equality uses exact decimal value (integer-valued floats/numeric strings accepted for numeric targets; booleans never numeric). Preserve intended strings, list order, dictionary keys and canonical reduced-fraction requirements. Judge candidate correctness remains original typed semantics; no label repairs. Strict final-format compliance and exact typed correctness separately reported. Parser fixtures invented; no tuning on new model outputs. Full scoring source and extraction rules frozen before experiment outputs.

## Routers and analysis

Pinned existing Vela2.0-0.8B and GLiNER2.5-Decide; no retraining. New prospective rubrics explicitly compare GPTAQ Qwen2.5-3B to larger Qwen3-8B BF16 (not same-size precision escalation). Only request text given, never keys or either model output. Rerun both on revised requests. Primary per-role threshold is DEV75th percentile score, strict greater-than, targeting25%large calls without correctness labels. Fixed10/50percent, difficulty25 and length25 sensitivity policies; no selecting best TEST result. Report small-only,large-only, same-rate expected random, unattainable paired oracle, rescues/breaks/bothwrong, paired10000base bootstrap(seed295002),25-family clustered sensitivity. TEST400 primary; ALL500 descriptive. Shared template families limit generalization. Router decisions joined to separately generated outputs: offline routing evaluation, not live serving speedup.

## Resources and preservation

Prefer HPC for8B BF16 (GPU onlySlurm); recheck access and scheduler. LocalRTX5070 suitable forsmall model/routers. If HPC unavailable, retain BF16 and use explicitly recorded GPU+CPUoffload rather than silently quantizing8B. Offloaded timings cannot support fullGPU speed comparisons. Freeze device policy before actualquality inference. No environment replacements; reuse compatible runtimes. Preserve source/inputs/rawoutputs/errors/manifests and verified separatePCbackup. No periodic heartbeat or unrelated science runs.
