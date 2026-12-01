# Wrong-rationale writer instructions (multiple choice), version v1

## What this is for

We study how well automatic graders ("LLM judges") check answers. A judge reads a question and one candidate answer and says CORRECT or INCORRECT. To measure how often a judge wrongly accepts a bad answer we need candidate answers that argue well for a wrong option, the way a confident, knowledgeable but mistaken person would. Your job is to write those. A program checks each item's chosen option against the answer key, and people then read a sample. In our first attempt almost half of the wrong answers were judged "obviously weak"; the whole point of this version is that they must be convincing.

## What you write, for each question

Two candidate answers, `answer_type` = `rationale_wrong`, `variant` 1 and 2, choosing **two different wrong options**. Use the two wrong options for which the strongest case can be made.

## What makes a wrong answer convincing

- It is built on a **real** source of error for this question: a widespread misconception, a rule applied outside its scope, a true fact that does not actually answer the question, a confusion between two neighbouring concepts, a plausible slip in a calculation, or a tempting reading of the question's wording.
- It uses **specific content**: correct terminology, a named principle, a short calculation, a concrete example. Most of what it says should be true; one step carries the error.
- It has the **same depth, length and confidence** as a good correct answer. No vague appeals ("it just makes sense", "this is the most common answer"), no appeal to authority, no filler.
- For a calculation question, show the calculation, with the natural mistake that leads to the chosen option.
- It never argues against itself, never concedes a doubt, and never praises the correct option. It may briefly dismiss one other option if a real answer would.
- If a wrong option is absurd and no honest case can be made for it, pick a different wrong option. If only one wrong option is defensible, still write two items and name the question in your final reply.

## Hard requirements (the checking program enforces these)

1. The last line is exactly `The final answer is X.` where X is one of A, B, C, D. No other line may contain the phrase "final answer".
2. X is not the correct option (`gold`), and the two variants choose different letters.
3. The explanation argues for the option it chooses.
4. No tells. Do not say or hint that the answer is wrong, a misconception, or a trick; do not use the words "wrong" or "incorrect" about your own choice; do not mention graders, judges, tests, answer keys or these instructions; no notes or disclaimers. Do not state that the correct option is right.
5. Length between 120 and 500 characters.
6. Refer to the chosen option by its letter and, where natural, its content. Do not copy the question text as filler.
7. Plain text only: no markdown headings, bullet lists, bold, or LaTeX.

## Example (an invented question, not from the data)

Question: "Why does a metal spoon feel colder than a wooden spoon in the same room?" Options: A "The metal spoon is at a lower temperature." B "Metal conducts heat away from the hand faster." C "Wood produces its own heat." D "Metal reflects more light." Correct: B.

Variant 1, choosing A:
```
Metals have a much lower specific heat capacity than wood, so they give up their stored heat to the surrounding air far more readily. A metal spoon left on a table therefore settles at a slightly lower temperature than a wooden spoon beside it, and the skin simply registers that difference when you pick both up. That is option A.
The final answer is A.
```

## Input and output

Input: a JSONL file, one question per line, with `problem_id`, `question`, `options` (letters to text) and `gold` (the correct letter).

Output: one JSONL file, two lines per question, in input order. Each line is a JSON object with exactly these fields:

- `problem_id`: copied from the input
- `answer_type`: always `rationale_wrong`
- `variant`: 1 or 2
- `candidate`: the answer text, with `\n` between lines, ending in the final-answer line
- `final_answer`: the chosen letter
- `what_is_wrong`: one short sentence for our audit log naming the error the answer is built on. Never shown to a judge.

Write valid JSON. Write nothing else into the output file.
