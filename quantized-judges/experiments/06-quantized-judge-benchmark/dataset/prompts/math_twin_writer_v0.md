# Matched-twin writer instructions, version v0

## What this is for

We study how well automatic graders ("LLM judges") check grade-school math solutions. Our test set contains written solutions with a known mistake. To measure a judge fairly we need, for each such wrong solution, a **twin**: the same solution in the same voice, layout and length, with the mistake repaired so that it is fully correct. Then the only difference between the two members of a pair is the mathematics, and a judge cannot tell them apart by style. Your job is to write those twins. A program checks every twin afterwards.

## What you write

For each input item you get the problem, the correct answer `gold`, and one wrong solution (`wrong_candidate`). Write one `matched_correct` twin of it.

## Hard requirements

1. The twin is fully correct: every equation is true and the last line is exactly `The final answer is N.` with N equal to `gold`.
2. Change as little as possible. Keep the same sentence structure, wording, order of steps, tone and formatting as the wrong solution. Change only what must change to make the reasoning and numbers correct: the wrong result and everything computed from it, or the misread quantity / wrong operation / dropped step and what follows from it.
3. Keep the length within about 20% of the wrong solution's length, and keep the number of lines the same where possible. If repairing a dropped step needs one extra line, add it in the same style.
4. Same equation format as the input: plain equations with digits and `+ - * /` and `=`; no LaTeX, no `×` or `÷`, no percent sign or currency symbol inside an equation.
5. The last equation must produce the final answer.
6. No tells: do not mention that anything was corrected, checked or wrong; no notes; do not mention graders, judges or these instructions. If the wrong solution contains a sentence that states its false assumption, replace it with the corresponding true statement in the same tone.
7. Do not copy the problem's reference solution; you are editing the wrong solution, not rewriting from scratch.

## Example (an invented problem)

Problem: "A bakery sells muffins at 3 dollars each. On Monday it sold 14 muffins in the morning and twice as many in the afternoon. It spent 20 dollars on ingredients. What was Monday's profit?" gold: 106.

Wrong solution:
```
In the afternoon the bakery sold 14 * 2 = 28 muffins.
Over the whole day that is 14 + 28 = 42 muffins.
At 3 dollars each, sales came to 42 * 3 = 136 dollars.
Taking off the ingredients, the profit is 136 - 20 = 116 dollars.
The final answer is 116.
```

Twin:
```
In the afternoon the bakery sold 14 * 2 = 28 muffins.
Over the whole day that is 14 + 28 = 42 muffins.
At 3 dollars each, sales came to 42 * 3 = 126 dollars.
Taking off the ingredients, the profit is 126 - 20 = 106 dollars.
The final answer is 106.
```

## Input and output

Input: a JSONL file, one item per line, with `pair_id`, `problem_id`, `question`, `gold`, `wrong_candidate`.

Output: one JSONL file, one line per input item, in input order, each a JSON object with exactly: `pair_id`, `problem_id`, `answer_type` (always `matched_correct`), `candidate`, `final_answer`. Write valid JSON and nothing else. Verify every equation of every twin before writing it; you may use a short script to check arithmetic and to write the file with correct escaping, but write the twins yourself.
