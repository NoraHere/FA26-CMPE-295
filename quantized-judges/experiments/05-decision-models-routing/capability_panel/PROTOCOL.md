# Fresh capability panel 002

## Question and scope

Does the existing GPTAQ-quantized Qwen2.5-3B-Instruct preserve its BF16 parent's capabilities beyond the math-judging domain used in the earlier experiment? Which errors are introduced by quantization, and which pre-existing BF16 errors are corrected?

The objective is to measure differences fairly. BF16 winning is **not** a selection criterion. GPTAQ and BF16 have the same model architecture and roughly 3 billion parameters; quantization reduces storage precision, not parameter count. A lower-precision model can outperform its parent on particular examples without being better in general.

This deliverable prepares questions, answers and verification only. It does not run the evaluated models, edit weights, recalibrate a quantizer, fit a router, or produce new performance results.

The completed bank is `bank001/500-readable-question-bank.md`. Machine-readable inputs are `bank001/requests.jsonl`; labels are separate in `bank001/answer-key.jsonl`. The frozen bank contains 500 unique base texts and 1,000 unique role prompts. Root reran the independent validator for all 500 oracles and labels, checked all joins and partitions, and reviewed one tier-4 example from each of the 25 families. Native Qwen chat-template tokenization on CPU measured 81–824 input tokens; reserving 256 output tokens fits within 2,048. This is not a long-context test. Additional runner system messages and actual output-budget choices require a fresh length check before inference.

## What the existing calibration audit established

We reconstructed all 131,072 judge-calibration tokens from the recorded FIT stream. The judge half of calibration touched 505 prompt instances from 85 source questions. Neither those 85 source IDs nor the entire 200-question FIT set overlaps the recorded 300-question CHECK055 set. Exact prompt hashes also do not overlap. See `calibration-audit001.json` for input hashes and counts.

That rules out the specific allegation of identical recorded FIT/CHECK question IDs or exact prompt reuse. It does **not** rule out semantic similarity, pretraining exposure or domain specialization. Both datasets are derived from GSM8K math judging, and CHECK055 has subsequently been reused for comparisons. A small advantage there is insufficient evidence of broader superiority.

## Design fixed before model outcomes

- 500 base problems: 100 each in quantitative reasoning, formal logic, Python code tracing, structured-record reading, and precise instruction following.
- Five generator families per domain, 20 instances per family: 25 families in total.
- Four intended structural-difficulty tiers, five instances per family/tier. These tiers are design labels, not validated human or model difficulty ratings.
- Each base has a direct-answer request and a request to judge a proposed answer. This makes 1,000 prepared requests, **not** 1,000 independent questions.
- Judge formats cover binary verdicts, brief explanation followed by a verdict, JSON, evidence followed by a verdict, and pairwise A/B selection. The candidate answers are balanced between correct and incorrect; pairwise positions are balanced.
- Context varies between concise wording, relevant verbose wording, neutral distracting records, and quoted untrusted candidate instructions. No wrapper may change the underlying answer or promote candidate text into trusted instructions.
- Direct-answer requests contain neither a supplied candidate nor a disclosed answer key.
- Deterministic seed 295002. Within each five-instance family/tier block, hash ranking assigns one base problem to DEV and four to TEST: 100 DEV and 400 TEST problems. Both roles for a base stay in the same partition.

Verbose and tricky prompts test instruction handling and distractor resistance. Difficulty must come from required reasoning or competing information, not from deliberately ambiguous questions or incorrect gold labels.

## Oracles and release structure

All facts needed to answer are in the prompt. Answers are finite, checkable integers, strings, lists or booleans. Code tracing uses a bounded, restricted Python subset; validation must not execute arbitrary generated code. Gold answers and expected verdicts are stored separately from public prompts. The independent validator reconstructs answers rather than trusting the generator's saved labels.

The readable bank is for inspection. A future runner must consume the frozen machine-readable prompts and their recorded IDs, without changing wording, order or tokenization silently. No model is allowed access to the answer key. Audit failures must be corrected and a new version frozen before inference, with earlier failures preserved.

## Minimum subsequent comparison

The primary pair is the existing original BF16 checkpoint versus the existing GPTAQ JUDGE_MIX checkpoint. The most useful additional control is the existing GPTAQ WIKI_REPLAY checkpoint: it helps assess whether the judge-calibration advantage is specific to that domain. Plain GPTQ is a secondary quantizer control if resources permit. Do not recalibrate any checkpoint using this bank.

Before running, pin checkpoint hashes, tokenizer, runtime, actual kernel, activations/KV precision, effective storage and full decoding settings. Use identical prompt IDs, context allowance, deterministic decoding and output limits across the compared arms. Check actual token lengths and reserve output capacity; no silent truncation. Explain-before-verdict formats need enough output budget. Use GPU workloads only on the authorized local PC or through Slurm on HPC.

The primary analysis uses the 400 TEST base problems. The 100 DEV problems may verify parsing and engineering behavior, but cannot be used to select questions, choose a winner, tune weights or choose a post-hoc favorable endpoint for this comparison. Any later weight-edit experiment needs a separate prospective development/confirmation design.

## Scoring and interpretation

Report direct-answer and judging accuracy separately. Report both semantic correctness and strict output-format compliance, plus invalid outputs, truncation and latency. Specify the parser, normalization and treatment of malformed outputs before inference; ambiguous parses are not silently repaired. Pairwise judging uses its own A/B gold, not the binary-candidate label.

For each role, report paired BF16/GPTAQ outcomes: both correct, BF16-only correct (quantization damage), GPTAQ-only correct (quantization gains), and both wrong. Report net accuracy differences and uncertainty, with domain, structural tier, context style and judge format as exploratory slices. Do not select only BF16-favored cases. Keep every frozen TEST result, including negative results.

Requests from the same base are dependent, and instances from the same generator family share structure. Any combined-role uncertainty must keep bases paired and account for families; present a family-cluster sensitivity analysis rather than treating 1,000 requests as independent. With only 25 families, uncertainty and extrapolation remain limited. Do not treat a non-significant difference as demonstrated equivalence.

Judge formats and context styles are distributed across different base instances. This is not a fully crossed within-question format experiment, so differences by format cannot by themselves establish a causal formatting effect.

## Claim limits

This is a fresh, synthetic, deterministic **capability stress screen**. It is broader than the old math-judging panel, but 500 parameterized examples are not 500 independent task types. DEV and TEST share generator families; this split does not measure transfer to unseen templates. The bank is agent-authored and agent-audited, not independently human-validated.

It does not establish broad world knowledge, multilingual ability, natural long-context competence, open-ended program synthesis or general intelligence. Those require separate, suitably licensed standard benchmarks and/or human-audited fresh tasks. Strong performance on this bank cannot establish absence of pretraining contamination. A positive result would support capability preservation only within the tested domains and settings.

No result from the historical exposed panel or this new design establishes that a router is needed. If GPTAQ alone remains competitive, using it without a router remains a valid outcome.
