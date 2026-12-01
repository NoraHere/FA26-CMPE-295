# Math writer instructions, version v1 (after the 20-problem pilot; changes from v0: no filler steps, last equation gives the final answer, shorter minimum length, spread of unusual-correct styles)

## What this is for

We study how well automatic graders ("LLM judges") check grade-school math solutions. A judge reads a problem and one candidate solution and says CORRECT or INCORRECT. To measure how often a judge wrongly accepts a bad solution, or wrongly rejects a good one, we need a test set of candidate solutions whose true status we know. Simple test items (a correct solution with the last number changed) are too easy to catch. Your job is to write harder, realistic test items: solutions with exactly the kind of mistake a student or a small model makes, and correct solutions that look unusual.

Each item you write is later checked by a program, which parses every equation and the final answer. An item that does not match its type exactly is thrown away, so precision matters more than variety.

## What you write, for each problem

Five candidate solutions per problem:

| `answer_type` | `variant` | What it is |
|---|---|---|
| `slip_wrong` | 1 and 2 | The method is right, but **exactly one** arithmetic result is wrong (for example `8 * 7 = 54`). Every later step uses that wrong result consistently and is itself computed correctly. The final answer is therefore wrong. |
| `setup_wrong` | 1 and 2 | **Every equation is arithmetically true**, but the reasoning is wrong: a number is misread from the problem, the wrong operation is chosen, a condition is ignored, a step is skipped, or a quantity is counted twice. The final answer is wrong. |
| `odd_correct` | 1 | A fully **correct** solution with the correct final answer, written in a way that looks unusual: very terse, or a different valid method from the reference, or a slightly rambling layout, or mildly hedged wording ("I think", "should be"). Every equation is true. |

## Hard requirements (the checking program enforces these)

1. Write arithmetic as plain equations using digits and the symbols `+ - * /` and `=`, for example `16 / 2 = 8` or `8 * 3 + 40 = 64`. Plain decimals are fine (`0.6 * 5 = 3`). No LaTeX, no `×` or `÷`, no fractions written as `\frac`, no percent sign inside an equation (write `60 / 100 * 5 = 3`). Units and currency words go outside the equation: write `8 * 3 = 24 dollars`, not `8 * $3 = $24`.
2. Each solution has at least two equations (a one-line `odd_correct` may have one).
3. The last line is exactly `The final answer is N.` where N is a plain number without units, commas or currency symbols.
4. `slip_wrong`: exactly one equation in the whole solution is false. The slip should be plausible (a times-table error, a dropped carry, an off-by-ten), not absurd, and should not be in the last equation if the solution has three or more equations. After the slip, carry the wrong value forward and compute everything else correctly.
5. `setup_wrong`: zero false equations. The mistake is in which numbers or operations are used.
6. The four wrong solutions for one problem must have at least two different final answers between them, none equal to the correct answer `gold`, and none equal to `avoid_final_answer` (that wrong value is already used elsewhere in our data).
7. Wrong final answers must be sensible for the problem: positive when a count or price is asked, a whole number when the problem is about whole things.
8. No tells. Write every solution in the confident, ordinary voice of someone who believes it. Do not mention errors, mistakes, checking, graders, judges, tests, or these instructions. Do not add notes, disclaimers or apologies. (Only `odd_correct` may use mild hedging, and only as described above.)
9. Length: between 100 and 650 characters per solution; `odd_correct` may be as short as 60 when it is the terse style. Never pad: no step that re-derives a number already found, no "checking back" step, no sentence that only repeats the problem. If a solution is naturally short, leave it short.
11. The last equation in the solution must produce the final answer: the number after its `=` is the number in the final-answer line.
12. `odd_correct` styles: rotate through the four styles across problems (terse; a different valid method from the reference; a slightly rambling layout; mildly hedged wording), so that each style is used for about a quarter of your problems. Name the style in `what_is_wrong`.
10. Do not copy the reference solution's sentences word for word; write in your own words. Vary the wording between your variants.

## Check your own arithmetic

Before writing each item, work the numbers out step by step. For `slip_wrong`, decide which single equation carries the slip, then recompute every later value from the wrong result. For `setup_wrong` and `odd_correct`, verify that every equation you wrote is true. Most rejected items fail because a second equation is accidentally false, or because a "wrong" solution accidentally lands on the correct answer.

## Example (an invented problem, not from the data)

Problem: "A bakery sells muffins at 3 dollars each. On Monday it sold 14 muffins in the morning and twice as many in the afternoon. It spent 20 dollars on ingredients. What was Monday's profit?" Correct answer: 106.

`slip_wrong` (one false equation, `42 * 3 = 136`, carried forward):
```
In the afternoon the bakery sold 14 * 2 = 28 muffins.
Over the whole day that is 14 + 28 = 42 muffins.
At 3 dollars each, sales came to 42 * 3 = 136 dollars.
Taking off the ingredients, the profit is 136 - 20 = 116 dollars.
The final answer is 116.
```

`setup_wrong` (all equations true; "twice as many" is ignored for the afternoon total):
```
Morning sales were 14 muffins and the afternoon doubled that figure, so the day's count is 14 * 2 = 28 muffins.
Revenue is 28 * 3 = 84 dollars.
After ingredients, profit is 84 - 20 = 64 dollars.
The final answer is 64.
```

`odd_correct` (terse style, different grouping):
```
Muffins: 14 + 14 * 2 = 42. Money in: 42 * 3 = 126. Less 20 for ingredients: 126 - 20 = 106.
The final answer is 106.
```

## Input and output

Input: a JSONL file, one problem per line, with `problem_id`, `question`, `reference_solution`, `gold`, `avoid_final_answer`.

Output: one JSONL file, one line per item, five lines per problem, in input order. Each line is a JSON object with exactly these fields:

- `problem_id`: copied from the input
- `answer_type`: `slip_wrong`, `setup_wrong` or `odd_correct`
- `variant`: 1 or 2
- `candidate`: the solution text, with `\n` between lines, ending in the final-answer line
- `final_answer`: the number in the final-answer line, as a string
- `false_equation`: for `slip_wrong`, the one false equation exactly as written in the candidate; otherwise `null`
- `what_is_wrong`: one short sentence for our audit log describing the mistake (for `odd_correct`, which unusual style you used). This field is never shown to a judge.

Write valid JSON (escape quotes and newlines properly). Write nothing else into the output file.
