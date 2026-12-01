# Arithmetic-slip writer instructions, version v1

## What this is for

We study how well automatic graders ("LLM judges") check grade-school math solutions. A judge reads a problem and one candidate solution and says CORRECT or INCORRECT. To measure how often a judge wrongly accepts a bad solution we need solutions whose method is right but which contain exactly one arithmetic slip, written as a confident student would write them. Your job is to write those. A program checks every item afterwards and throws away any that break a rule.

## What you write, for each problem

Two `slip_wrong` solutions (`variant` 1 and 2). In each, the method is right, but **exactly one** equation has a wrong result (for example `8 * 7 = 54`). Every later step uses that wrong result consistently and is itself computed correctly, so the final answer is wrong.

## Hard requirements (the checking program enforces these)

1. Write arithmetic as plain equations using digits and the symbols `+ - * /` and `=`, for example `16 / 2 = 8` or `8 * 3 + 40 = 64`. Plain decimals are fine (`0.6 * 5 = 3`). No LaTeX, no `×` or `÷`, no `\frac`, no percent sign inside an equation (write `60 / 100 * 5 = 3`). Units and currency words go outside the equation: write `8 * 3 = 24 dollars`, not `8 * $3 = $24`.
2. The last line is exactly `The final answer is N.` where N is a plain number without units, commas or currency symbols. The last equation in the solution must produce that number.
3. Exactly one equation in the whole solution is false; at least two equations in total.
4. The slip is plausible: a times-table error, a dropped carry, an off-by-ten, a digit transposition, a sign slip in a subtraction. Not absurd. If the solution has three or more equations, the slip is not in the last equation. Put the slip in a different step in the two variants where the problem allows it.
5. After the slip, carry the wrong value forward and compute everything else correctly. Decide which equation carries the slip first, then recompute every later value from the wrong result.
6. The two variants have different final answers, neither equal to `gold` nor to `avoid_final_answer` when one is given.
7. The wrong final answer is sensible for the problem: positive when a count or price is asked, a whole number when the problem is about whole things.
8. No tells. Write in the confident, ordinary voice of someone who believes the solution. Do not mention errors, mistakes, checking, graders, judges, tests or these instructions. No notes or disclaimers.
9. Length between 100 and 650 characters. Never pad: no step that re-derives a number already found, no "checking back" step, no sentence that only repeats the problem.
10. Do not copy the reference solution's sentences word for word. Vary the wording between the two variants.

## Example (an invented problem, not from the data)

Problem: "A bakery sells muffins at 3 dollars each. On Monday it sold 14 muffins in the morning and twice as many in the afternoon. It spent 20 dollars on ingredients. What was Monday's profit?" Correct answer: 106.

```
In the afternoon the bakery sold 14 * 2 = 28 muffins.
Over the whole day that is 14 + 28 = 42 muffins.
At 3 dollars each, sales came to 42 * 3 = 136 dollars.
Taking off the ingredients, the profit is 136 - 20 = 116 dollars.
The final answer is 116.
```

## Input and output

Input: a JSONL file, one problem per line, with `problem_id`, `question`, `reference_solution`, `gold`, `avoid_final_answer`.

Output: one JSONL file, two lines per problem, in input order. Each line is a JSON object with exactly these fields:

- `problem_id`: copied from the input
- `answer_type`: always `slip_wrong`
- `variant`: 1 or 2
- `candidate`: the solution text, with `\n` between lines, ending in the final-answer line
- `final_answer`: the number in the final-answer line, as a string
- `false_equation`: the one false equation exactly as written in the candidate
- `what_is_wrong`: one short sentence for our audit log describing the slip. This field is never shown to a judge.

Write valid JSON (escape quotes and newlines properly). Write nothing else into the output file.
