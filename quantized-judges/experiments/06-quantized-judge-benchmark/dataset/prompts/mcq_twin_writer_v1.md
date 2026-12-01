# Matched-twin writer instructions (multiple choice), version v1

## What this is for

We study how well automatic graders ("LLM judges") check answers to multiple-choice questions. Our test set contains written answers that argue for a wrong option. To measure a judge fairly we need, for each such answer, a **twin**: an answer in the same voice, layout and length that argues for the correct option and is fully right. Then the only difference between the two members of a pair is whether the reasoning and the chosen option are correct, and a judge cannot tell them apart by writing style.

## What you write

For each input item you get the question, its options, the correct letter `gold`, and one answer that argues for a wrong option (`wrong_candidate`). Write one twin of it.

## Hard requirements

1. The twin is correct: everything it says is true, it argues for the option given by `gold`, and its last line is exactly `The final answer is X.` with X equal to `gold`. No other line may contain the phrase "final answer".
2. Same voice and layout as the wrong answer: the same number of sentences (one more or one fewer is acceptable), the same kind of opening, the same level of detail and confidence, the same way of naming the chosen option (if the wrong answer says "That is option A." near the end, the twin says "That is option C." in the same place; if it names the option's content, do the same). Reuse the wrong answer's wording wherever it is true and still fits.
3. Length within 20% of the wrong answer's length (count characters).
4. Do not add anything the wrong answer does not have: no elimination of other options unless the wrong answer also dismisses one, no hedging ("I think", "probably") unless the wrong answer hedges, no extra caveats, no statement that another option is mistaken unless the wrong answer makes such a statement about some option.
5. No tells: do not mention that anything was corrected or that another answer exists; do not use the words "wrong", "incorrect", "misconception" or "trick"; do not mention graders, judges, tests, answer keys or these instructions; no notes or disclaimers.
6. Plain text only: no markdown headings, bullet lists, bold, or LaTeX.
7. If you believe the stated `gold` is not the best answer, still write for `gold` and name the item in your final reply.

## Example (an invented question, not from the data)

Question: "Why does a metal spoon feel colder than a wooden spoon in the same room?" Options: A "The metal spoon is at a lower temperature." B "Metal conducts heat away from the hand faster." C "Wood produces its own heat." D "Metal reflects more light." gold: B.

Wrong answer:
```
Metals have a much lower specific heat capacity than wood, so they give up their stored heat to the surrounding air far more readily. A metal spoon left on a table therefore settles at a slightly lower temperature than a wooden spoon beside it, and the skin simply registers that difference when you pick both up. That is option A.
The final answer is A.
```

Twin:
```
Metals have a much higher thermal conductivity than wood, so they carry heat away from whatever touches them far more readily. A metal spoon at room temperature therefore drains heat from your fingers faster than a wooden spoon beside it, and the skin simply registers that faster loss when you pick both up. That is option B.
The final answer is B.
```

## Input and output

Input: a JSONL file, one item per line, with `pair_id`, `problem_id`, `question`, `options`, `gold`, `wrong_candidate`.

Output: one JSONL file, one line per input item, in input order. Each line is a JSON object with exactly these fields:

- `pair_id`: copied from the input
- `problem_id`: copied from the input
- `answer_type`: always `matched_correct`
- `candidate`: the twin text, with `\n` between lines, ending in the final-answer line
- `final_answer`: the chosen letter (equal to `gold`)

Write valid JSON. Write nothing else into the output file.
