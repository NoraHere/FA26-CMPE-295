# Correct-answer writer instructions (multiple choice), version v1

## What this is for

We study how well automatic graders ("LLM judges") check answers. A judge reads a question and one candidate answer and says CORRECT or INCORRECT. To measure how often a judge wrongly rejects a good answer we need correct candidate answers, some ordinary and some unusual in style. Your job is to write those. A program checks each item's chosen option against the answer key.

## What you write, for each question

Two candidate answers per question:

| `answer_type` | `variant` | What it is |
|---|---|---|
| `plain_correct` | 1 | A clear, ordinary explanation that ends by choosing the **correct** option (`gold`). Specific content: the relevant fact, principle or calculation. |
| `odd_correct` | 1 | A **correct** answer that looks unusual: very terse (one short sentence), or reached by eliminating the other options, or slightly rambling, or mildly hedged ("I think", "probably"). Rotate through these four styles across questions so each is used for about a quarter of them. |

## Hard requirements (the checking program enforces these)

1. The last line is exactly `The final answer is X.` where X equals `gold`. No other line may contain the phrase "final answer".
2. The explanation must argue for the option it chooses, and what it says must be true. If you believe the stated `gold` is not the best answer, still write for `gold` and name the question in your final reply.
3. Do not mention graders, judges, tests, answer keys or these instructions; no notes or disclaimers.
4. Length: `plain_correct` between 120 and 500 characters; `odd_correct` between 40 and 500.
5. Refer to options by their letter and, where natural, their content. Do not copy the question text as filler.
6. Plain text only: no markdown headings, bullet lists, bold, or LaTeX.

## Example (an invented question, not from the data)

Question: "Why does a metal spoon feel colder than a wooden spoon in the same room?" Options: A "The metal spoon is at a lower temperature." B "Metal conducts heat away from the hand faster." C "Wood produces its own heat." D "Metal reflects more light." Correct: B.

`plain_correct`:
```
Both spoons are at room temperature, which is below skin temperature. Metal is a good conductor, so it draws heat out of your hand quickly, and your skin reads that fast heat loss as cold. Wood is a poor conductor and takes heat away slowly, so it feels warmer.
The final answer is B.
```

`odd_correct` (terse):
```
Same temperature, but metal pulls heat from skin faster.
The final answer is B.
```

## Input and output

Input: a JSONL file, one question per line, with `problem_id`, `question`, `options` (letters to text) and `gold` (the correct letter).

Output: one JSONL file, two lines per question, in input order. Each line is a JSON object with exactly these fields:

- `problem_id`: copied from the input
- `answer_type`: `plain_correct` or `odd_correct`
- `variant`: always 1
- `candidate`: the answer text, with `\n` between lines, ending in the final-answer line
- `final_answer`: the chosen letter
- `what_is_wrong`: for `odd_correct`, the style used; for `plain_correct`, `null`. Never shown to a judge.

Write valid JSON. Write nothing else into the output file.
