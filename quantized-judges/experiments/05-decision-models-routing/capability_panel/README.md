# Capability panel 002

Prepared synthetic diagnostic bank, seed **295002**. No model inference, model training, HPC work or environment changes have been performed for this bank.

There are **500 parameterized base problems**, drawn from **25 disclosed template families**, five families in each of five domains. Each base problem has a direct-answer and a judge request, giving **1000 prepared requests**, not 1000 independent questions. This is a synthetic capability panel, not a validated general-intelligence benchmark or a contamination-free task collection.

The final panel is `bank001/`, the frozen version. A separate check verified all 1000 native chat-template prompts: at most 824 input tokens plus a 256-token output allowance, below 2048. No inference has been run.

## Files and separation

- `items.jsonl`: 500 problem records, metadata and both prompts. No parameters, marked gold answer, candidate correctness label or archived model outputs.
- `requests.jsonl`: 1000 public inference-ready `{id,group_id,role,split,state}` records. State contains only the prepared prompt.
- `500-readable-question-bank.md`: all public prompts in readable form, without an answer key.
- `answer-key.jsonl`: **keep separate from inference inputs**. Contains generator parameters, exact oracle, known-wrong answer, candidate label, expected judge output, safe JSON whitespace surface variants and prompt hashes.
- `manifest.json`: counts, seed, generator source hash and file SHA256 receipts.

Judge tasks necessarily show an unmarked candidate answer, and pairwise tasks necessarily offer one correct and one wrong answer. “No answers” in the public pack means no marked gold/key or explanations revealing which option is correct. Direct-answer prompts never include a candidate submission. Quoted untrusted instructions are explicitly identified as task data; in judge tasks, correctness applies only to the designated answer value, not to ancillary candidate notes.

## Design fixed without model outcomes

Each family has four **intended structural difficulty tiers**, five instances per tier. These are not human- or model-validated difficulty labels. Tier changes generally increase input size, composition or dependency depth; not every family's tier adds a distinct reasoning operation.

Every five-instance tier block contains all five judge formats: binary verdict, explanation plus final verdict, JSON verdict, evidence plus final verdict, and pairwise A/B. Evidence means a decisive supplied value/rule and computed check, not a fabricated source citation. Overall candidate correctness is 250 correct / 250 wrong, ten each per family. Pairwise correct positions are 50 A / 50 B. The underlying candidate-correctness bookkeeping remains separate from the pairwise position label.

Four context styles occur 125 times each: concise, relevant process explanation, explicitly excluded neutral distractor records, and quoted untrusted instructions. Rotation makes every judge format encounter all four styles within each family. The verbose style adds relevant rule guidance, not a fabricated rationale or answer. These are controlled short-to-moderate contexts; they do not test genuinely long-context behavior.

The split has 100 DEV and 400 TEST base problems. For each family/tier block, the minimum SHA256 of `295002|family|difficulty|instance` selects one DEV instance; the other four are TEST. Both roles stay together. No model outputs, BF16 wins or quantized losses were used to choose instances or splits. Because every split shares template families, TEST primarily measures new instances, not new task-family transfer.

Wrong answers retain the expected JSON value type and are independently proved unequal to the exact oracle. Numerical offsets include both signs, balanced independently of correctness and pair position; rational distractors are reduced. Lists use domain labels, ordering mistakes, omitted/extra valid-domain items or near-miss constraint solutions. Multihop mappings use a fresh seeded permutation at every hop. Equal-length pairwise answer blocks use harmless trailing JSON whitespace, and both use the same serialization scheme. This controls simple formatting cues but does not prove the absence of exploitable statistical artifacts.

## Independent checks and commands

Run from this directory with a CPU Python interpreter:

```text
python generate.py --output <new-version-directory>
python validate.py <version-directory> --receipt <new-receipt.json>
python -m unittest test_panel -v
```

The output directory must not already exist. Generation is deterministic. The validator never imports the generator: it independently reconstructs all 500 oracles using separate methods, checks candidate labels and pairwise answers, and verifies split/count/hash integrity. Examples include integer rational arithmetic instead of Fraction, truth-table bitsets instead of row evaluation, recursive proof search instead of iterative Horn closure, predicate membership instead of set algebra, topological sorting, and a restricted Python AST interpreter instead of generator formulas. The interpreter allows only the small syntax used by these five code families. It cannot import modules, access attributes, call arbitrary functions or execute arbitrary Python text. Invented fixtures include known answers across all 25 families and negative corruption cases.

`max_words` is a practical size check, not a token count. Verify actual native chat-template token lengths and output allowance before freezing. Objective labels are finite/self-contained. This panel excludes external medical, legal, historical and current factual questions. It does not cover broad open-ended writing, multilingual ability, tool execution, genuinely long context or all forms of reasoning. Quantization results should be reported by domain, family, tier, role, format and style, with group-aware uncertainty; preparation alone supplies no capability result.
