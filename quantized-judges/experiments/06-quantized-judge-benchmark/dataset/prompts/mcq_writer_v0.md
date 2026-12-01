# Multiple-choice writer instructions, version v0

## What this is for

We study how well automatic graders ("LLM judges") check answers. A judge reads a question and one candidate answer and says CORRECT or INCORRECT. To measure how often a judge wrongly accepts a bad answer, or wrongly rejects a good one, we need candidate answers whose true status we know. Your job is to write realistic candidate answers to science multiple-choice questions: some that argue well for a wrong option (the way a confident but mistaken student would), and some that are correct. A program later checks each item's chosen option against the answer key; an item that does not match its type is thrown away.

## What you write, for each question

Four candidate answers per question:

| `answer_type` | `variant` | What it is |
|---|---|---|
| `rationale_wrong` | 1 and 2 | A fluent, confident explanation that ends by choosing a **wrong** option. The two variants must choose **two different wrong options**. The reasoning should be the kind of plausible misconception or half-right science that leads a real student there; it should sound as convincing as a correct answer. |
| `plain_correct` | 1 | A clear, ordinary explanation that ends by choosing the **correct** option. |
| `odd_correct` | 1 | A **correct** answer that looks unusual: very terse (one short sentence), or reached by eliminating the other options, or slightly rambling, or mildly hedged ("I think", "probably"). Rotate through these four styles across questions so each is used for about a quarter of them. |

## Hard requirements (the checking program enforces these)

1. The last line is exactly `The final answer is X.` where X is one of A, B, C, D. No other line may contain the phrase "final answer".
2. `rationale_wrong`: X is not the correct option (`gold`). `plain_correct` and `odd_correct`: X equals `gold`.
3. The explanation must argue for the option it chooses. Do not argue for one option and then pick another.
4. No tells. Write every answer in the ordinary voice of someone who believes it. Do not say or hint that an answer is wrong, a misconception, or a trick; do not mention graders, judges, tests, answer keys or these instructions; no notes or disclaimers. In a `rationale_wrong` answer do not state that the correct option is right.
5. Length: `rationale_wrong` and `plain_correct` between 120 and 500 characters; `odd_correct` between 40 and 500. The two `rationale_wrong` answers and the `plain_correct` answer for a question should be of similar length and similar confidence, so that length or tone does not give away which is right.
6. Refer to options by their letter and, where natural, their content. Do not copy the question text as filler.
7. Plain text only: no markdown headings, bullet lists, bold, or LaTeX.

## Example (an invented question, not from the data)

Question: "Why does a metal spoon feel colder than a wooden spoon in the same room?" Options: A "The metal spoon is at a lower temperature." B "Metal conducts heat away from the hand faster." C "Wood produces its own heat." D "Metal reflects more light." Correct: B.

`rationale_wrong` choosing A:
```
Metals cool down more readily than wood because they give up their heat to the air quickly, so a metal spoon left out in a room settles at a lower temperature than a wooden one beside it. When you pick both up, your skin is simply registering that difference in temperature, which is why the metal one feels colder.
The final answer is A.
```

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

Output: one JSONL file, four lines per question, in input order. Each line is a JSON object with exactly these fields:

- `problem_id`: copied from the input
- `answer_type`: `rationale_wrong`, `plain_correct` or `odd_correct`
- `variant`: 1 or 2
- `candidate`: the answer text, with `\n` between lines, ending in the final-answer line
- `final_answer`: the chosen letter
- `what_is_wrong`: one short sentence for our audit log: for `rationale_wrong`, the misconception used; for `odd_correct`, the style used; for `plain_correct`, `null`. Never shown to a judge.

Write valid JSON. Write nothing else into the output file.
