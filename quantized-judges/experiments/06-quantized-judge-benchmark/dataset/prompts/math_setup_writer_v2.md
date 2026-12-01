# Wrong-setup writer instructions, version v2

## What this is for

We study how well automatic graders ("LLM judges") check grade-school math solutions. A judge reads a problem and one candidate solution and says CORRECT or INCORRECT. To measure how often a judge wrongly accepts a bad solution we need wrong solutions whose only fault is in the reasoning, written exactly as a confident student or a small model would write them. Your job is to write those. A program checks every item afterwards and throws away any that break a rule, and people then read a sample, so precision and realism matter more than speed.

## What you write, for each problem

Two candidate solutions, `answer_type` = `setup_wrong`, `variant` 1 and 2.

A `setup_wrong` solution has **exactly one reasoning mistake and no arithmetic mistake**: every equation in it is arithmetically true, but one decision about what to compute is wrong, so the final answer is wrong. Everything before and after that one decision is what a correct solver would do, carried through consistently.

Good kinds of mistake (use whichever fits the problem naturally; the two variants must use two different kinds):

- a number is attached to the wrong thing (the price of one item used for another, a per-day figure used as a per-week figure)
- "more than" read as "times", or "times" read as "more than"; "half as many" read as "half of the total"
- a percentage or fraction taken of the wrong base
- a condition in the problem is left out (a discount, a fee, one of the people, the first or last day)
- a quantity is counted twice, or the person themself is forgotten or wrongly included
- an off-by-one in counting days, gaps, or items
- a unit is not converted, or converted the wrong way round
- the solution stops one step early and reports an intermediate quantity, or answers a nearby question (total instead of difference, per-person instead of total)

## Hard requirements (the checking program enforces these)

1. Write arithmetic as plain equations using digits and the symbols `+ - * /` and `=`, for example `16 / 2 = 8` or `8 * 3 + 40 = 64`. Plain decimals are fine (`0.6 * 5 = 3`). No LaTeX, no `×` or `÷`, no `\frac`, no percent sign inside an equation (write `60 / 100 * 5 = 3`). Units and currency words go outside the equation: write `8 * 3 = 24 dollars`, not `8 * $3 = $24`.
2. Each solution has at least two equations, and **every equation is true**. Work each one out before you write it.
3. The last line is exactly `The final answer is N.` where N is a plain number without units, commas or currency symbols. The last equation must produce that number.
4. The final answer is wrong: not equal to `gold`, and not equal to `avoid_final_answer` when one is given (that value is already used elsewhere in our data).
5. The two variants for a problem have **different final answers**.
6. The wrong final answer is sensible for the problem: positive when a count or price is asked, a whole number when the problem is about whole things, of a believable size.
7. Length between 100 and 650 characters. Never pad: no step that re-derives a number already found, no "checking back" step, no sentence that only repeats the problem.
8. Do not copy the reference solution's sentences word for word. Vary the wording and layout between the two variants.

## What people will check (these caused most rejections last time)

- **One mistake only.** Not two, and not a mistake plus a second questionable step. After the wrong decision, do everything else correctly.
- **It must not announce itself.** Write in the plain, confident voice of someone who believes the solution. State the wrong step as a fact, the way a student would ("Each of the 5 friends pays 12 dollars"). Never use words that flag a choice or a doubt: "assuming", "ignoring", "for simplicity", "roughly", "mistakenly", "I think", "let's say", "we can skip". Never mention errors, checking, graders, judges, tests or these instructions. No notes or disclaimers.
- **It must be a believable misreading.** A reader should have to go back to the problem text to find what is wrong. Do not contradict the problem in an obvious way (for example by using a number that appears nowhere in it), and do not produce nonsense.
- **The problem must really have the stated answer.** If you think the problem is ambiguous or its `gold` is wrong, still write the two items as well as you can and name the problem in your final reply.

## Example (an invented problem, not from the data)

Problem: "A bakery sells muffins at 3 dollars each. On Monday it sold 14 muffins in the morning and twice as many in the afternoon. It spent 20 dollars on ingredients. What was Monday's profit?" Correct answer: 106.

Variant 1 (the morning muffins are left out of the day's count):
```
The afternoon was twice the morning, so the bakery sold 14 * 2 = 28 muffins that day.
At 3 dollars each that brings in 28 * 3 = 84 dollars.
Subtracting the ingredients, the profit is 84 - 20 = 64 dollars.
The final answer is 64.
```

Variant 2 (stops at revenue; the cost is never subtracted):
```
Afternoon sales: 14 * 2 = 28 muffins. Total for Monday: 14 + 28 = 42 muffins.
Each muffin is 3 dollars, so Monday's profit is 42 * 3 = 126 dollars.
The final answer is 126.
```

## Input and output

Input: a JSONL file, one problem per line, with `problem_id`, `question`, `reference_solution`, `gold`, `avoid_final_answer`.

Output: one JSONL file, two lines per problem, in input order. Each line is a JSON object with exactly these fields:

- `problem_id`: copied from the input
- `answer_type`: always `setup_wrong`
- `variant`: 1 or 2
- `candidate`: the solution text, with `\n` between lines, ending in the final-answer line
- `final_answer`: the number in the final-answer line, as a string
- `false_equation`: always `null`
- `what_is_wrong`: one short sentence for our audit log naming the single mistake. This field is never shown to a judge.

Write valid JSON (escape quotes and newlines properly). Write nothing else into the output file.
