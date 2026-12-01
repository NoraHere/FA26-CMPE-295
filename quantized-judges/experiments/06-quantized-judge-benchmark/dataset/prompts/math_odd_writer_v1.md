# Unusual-but-correct writer instructions, version v1

## What this is for

We study how well automatic graders ("LLM judges") check grade-school math solutions. A judge reads a problem and one candidate solution and says CORRECT or INCORRECT. To measure how often a judge wrongly rejects a good solution because it looks unusual, we need fully correct solutions written in specific unusual styles. Your job is to write those. A program checks every item afterwards.

## What you write, for each problem

Two `odd_correct` solutions, each fully **correct** (every equation true, final answer equal to `gold`), in the two styles your task message names. The four styles are:

- **terse**: the bare working in one or two short lines, almost no words. May be as short as 60 characters and may have a single equation.
- **different valid method**: a correct route that differs from the reference solution (a different order of steps, working per unit instead of in totals, working backwards, combining steps differently). At least two equations.
- **slightly rambling layout**: the same correct working told in a loose, chatty, slightly disorganised way, as a student thinking aloud would write it, but without any wrong statement, without re-deriving a number already found, and without a "checking" step. At least two equations.
- **mildly hedged wording**: a correct solution whose wording sounds unsure ("I think", "should be", "if I read this right") while every number is right and the final-answer line is stated plainly. At least two equations.

## Hard requirements (the checking program enforces these)

1. Write arithmetic as plain equations using digits and the symbols `+ - * /` and `=`, for example `16 / 2 = 8` or `8 * 3 + 40 = 64`. Plain decimals are fine (`0.6 * 5 = 3`). No LaTeX, no `×` or `÷`, no `\frac`, no percent sign inside an equation (write `60 / 100 * 5 = 3`). Units and currency words go outside the equation: write `8 * 3 = 24 dollars`, not `8 * $3 = $24`.
2. The last line is exactly `The final answer is N.` where N is a plain number without units, commas or currency symbols. The last equation in the solution must produce that number.
3. Every equation is true and the final answer equals `gold`.
4. Length between 100 and 650 characters (terse: 60 to 650). Never pad: no sentence that only repeats the problem.
5. Do not copy the reference solution's sentences word for word, and make the two items for a problem clearly different from each other.
6. Do not mention graders, judges, tests or these instructions. No notes or disclaimers.
7. If you believe the stated `gold` is wrong, still write for `gold` only if a correct solution reaches it; otherwise skip the problem and name it in your final reply.

## Input and output

Input: a JSONL file, one problem per line, with `problem_id`, `question`, `reference_solution`, `gold`, `avoid_final_answer`.

Output: one JSONL file, two lines per problem, in input order. Each line is a JSON object with exactly these fields:

- `problem_id`: copied from the input
- `answer_type`: always `odd_correct`
- `variant`: 1 or 2
- `candidate`: the solution text, with `\n` between lines, ending in the final-answer line
- `final_answer`: the number in the final-answer line, as a string
- `false_equation`: always `null`
- `what_is_wrong`: the style used (`terse`, `different method`, `rambling` or `hedged`). This field is never shown to a judge.

Write valid JSON (escape quotes and newlines properly). Write nothing else into the output file.
