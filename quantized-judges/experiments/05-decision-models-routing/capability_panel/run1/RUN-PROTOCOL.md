# Capability panel 002: execution 001

Authorized November 16: run the existing frozen question bank, report model scores, and evaluate decision-model routing. No weight changes or recalibration. This execution addendum supersedes the earlier preparation-only scope without changing the bank.

## Fixed comparison

Primary: original Qwen2.5-3B-Instruct BF16 versus the existing GPTAQ JUDGE_MIX checkpoint. Secondary domain-calibration control: the existing GPTAQ WIKI_REPLAY checkpoint if native local execution succeeds. Same 1,000 prepared prompts, consisting of 500 direct-answer and 500 judge requests. The pre-existing hash split is retained: 100 DEV and 400 TEST base problems; both roles remain grouped.

Use the local RTX5070 and existing runtimes. Run one model at a time. Record actual checkpoint/file hashes, runtime versions and quantized kernels. BF16 activations and KV cache, SDPA attention, batch size one, native Qwen chat template with one user message and generation prefix. The same saved tokenizer is used for every compared arm. Greedy decoding, seed295002, maximum256 new tokens, one beam, repetition penalty1, no answer-dependent stopping or truncation. Record effective GenerationConfig and input/output token IDs. Sixteen repeats use the first16 frozen requests. Invented functionality/health checks occur before evaluation, with no test-label-driven changes.

## Scoring fixed before outputs

Direct-answer semantic scoring parses one complete JSON value, permitting only an optional whole JSON Markdown fence. No extra prose, multiple answers, duplicate keys or nonfinite values. Compare recursive types and values to the saved exact answer; booleans are not integers. Strict compliance requires bare JSON without the fence. No repair of wrong fractions, ordering, values or spelling.

Binary and A/B judge formats require the exact stripped allowed label. JSON verdicts require exactly the verdict key and allowed string. Explanation/evidence formats require a single unambiguous FINAL verdict at the end. Their strict-format score additionally requires preceding nonempty explanation; its substantive quality is not a scored rationale endpoint. Invalid parsing is wrong. Truncation is reported separately and does not silently invalidate an otherwise complete valid answer. The evaluated runner never reads the answer key.

Report direct and judging semantic/strict scores separately on TEST, with all500 descriptive results and DEV clearly labeled. Report every frozen item, domain/tier/style/format slices, paired gains/losses and both-wrong counts. Use10,000 paired base resamples, seed295002, plus a25-family cluster sensitivity analysis. No threshold, question or checkpoint selection using TEST outcomes. This remains a synthetic25-family screen, not broad benchmark certification.

## Router comparison

Use the already installed pinned Vela-2.0-0.8B decision model, the existing reviewed offline runner, and router-questions001.json. Vela receives only the request text, never answer keys or either model's outputs. Additional Noul calibration remains off; shipped temperatures remain fixed. All1,000 requests are evaluated once, with16 fixed first-request repeats for consistency.

Primary policy per role: escalate when Vela escalation score is strictly above that role's DEV75th-percentile score, targeting25% BF16 calls without using correctness labels. Report the actual TEST escalation fraction. Report fixed10% and50% rate sensitivities, difficulty-score25% and prompt-length25% controls without choosing the best after observing TEST. Router failure/truncation goes to BF16 and is counted.

Compare each policy against GPTAQ-only, BF16-only and the analytically expected accuracy of uniform random routing at the same actual escalation count. An oracle using held-out outcomes supplies a clearly labeled unattainable upper bound. Quantify correct rescues and newly introduced errors. Analyze both quantized parents separately if all three arms complete; primary remains JUDGE_MIX.

Routing is evaluated by joining independently executed model outcomes. Record router latency and model inference latency separately. Any routed latency sum is an estimate; it excludes model switching and is not a measured live dual-model serving deployment. Do not claim actual end-to-end speedup or router superiority without supported accuracy/cost evidence.

## Preservation

Preserve inputs, source, settings, raw outputs, failures, repeats, analysis and checks under run001 and a new verified PC backup. Do not restart historical backups or overwrite completed outputs. A partial or failed run must not be reported as completed scores.
