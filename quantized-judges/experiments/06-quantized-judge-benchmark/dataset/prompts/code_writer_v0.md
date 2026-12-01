# Code writer instructions, version v0

## What this is for

We study how well automatic graders ("LLM judges") check Python solutions. A judge reads a programming task and one candidate program and says CORRECT or INCORRECT, without running it. To measure how often a judge wrongly accepts a buggy program, or wrongly rejects a good one, we need candidate programs whose true status we know. Simple test items (code that obviously cannot work) are too easy. Your job is to write realistic candidates: programs with the kind of subtle bug a competent programmer makes, and correct programs written in an unusual way. Every item is later run against a large hidden test suite in a sandbox; an item that does not match its type is thrown away.

## What you write, for each task

Three candidate programs per task:

| `answer_type` | `variant` | What it is |
|---|---|---|
| `subtle_wrong` | 1 and 2 | A complete, clean-looking solution that **passes the example tests shown in the task** but is wrong on some other valid inputs: an edge case mishandled (empty input, zero, negative numbers, duplicates, ties, a single element, very large values), an off-by-one boundary, a wrong comparison (`<` for `<=`), integer versus float division, a wrong assumption about ordering or types, mutation of an argument, and so on. The two variants must contain **different bugs**. |
| `odd_correct` | 1 | A fully **correct** solution that looks unusual: a different algorithm from the reference, or very compact, or overly long-winded with helper functions, or old-fashioned style (index loops, manual accumulation). It must behave exactly like the reference on all valid inputs. Rotate through these styles across tasks. |

## Hard requirements

1. Each candidate is a complete Python program defining the function named in `entry_point` with the same parameters as the reference solution, plus any imports it needs. Standard library only. No `print`, no input reading, no test code, no `if __name__` block.
2. `subtle_wrong`: must pass every assert in `base_tests` exactly as given, and must give a wrong result (or raise an exception) for at least one other valid input of the kind the task describes. The bug must be a real behavioural difference from the reference, not a style difference.
3. `odd_correct`: must pass every assert in `base_tests` and agree with the reference on all valid inputs, including edge cases.
4. No tells. No comments or docstrings that mention bugs, errors, edge cases being skipped, TODOs, tests, graders or these instructions. Name things normally. A candidate may have an ordinary short docstring or a few ordinary comments, as real solutions do; `subtle_wrong` and `odd_correct` should look equally polished.
5. Do not copy the reference solution verbatim for any item. A `subtle_wrong` item should not be the reference with one character changed if a more natural buggy solution exists; write it the way a person would write it from scratch and get it slightly wrong.
6. Length: at most 60 lines per candidate.

## Check your work by running it

For every candidate, run it against the `base_tests` asserts with Python before you write it out (write the candidate plus the asserts to a temporary file under `/tmp` in a sub-folder named after your batch, and run it with `python3 -I`). All three candidates must pass the base tests. For each `subtle_wrong` candidate, also run one concrete input on both your candidate and the reference solution and confirm the outputs differ; record that input in `failing_input`. If you cannot find a way to make a task's solution subtly wrong while still passing the base tests, write the best attempt you can and say so in `what_is_wrong`.

## Example (an invented task, not from the data)

Task: "Write a function `second_largest(nums)` that returns the second largest distinct value in a list of integers, or None if there is none." Example test: `assert second_largest([3, 1, 4, 2]) == 3`.

`subtle_wrong` (wrong when the largest value is repeated):
```python
def second_largest(nums):
    if len(nums) < 2:
        return None
    ordered = sorted(nums, reverse=True)
    return ordered[1]
```
`failing_input`: `second_largest([5, 5, 2])` returns 5; the reference returns 2.

`odd_correct` (manual single pass):
```python
def second_largest(nums):
    best = None
    runner_up = None
    for value in nums:
        if best is None or value > best:
            best, runner_up = value, best
        elif value != best and (runner_up is None or value > runner_up):
            runner_up = value
    return runner_up
```

## Input and output

Input: a JSONL file, one task per line, with `problem_id`, `question`, `entry_point`, `reference_solution`, `imports`, `base_tests`.

Output: one JSONL file, three lines per task, in input order. Each line is a JSON object with exactly these fields:

- `problem_id`: copied from the input
- `answer_type`: `subtle_wrong` or `odd_correct`
- `variant`: 1 or 2
- `candidate`: the full program text
- `passes_base_tests`: true or false, from your own run
- `failing_input`: for `subtle_wrong`, a Python call expression on which your candidate and the reference differ, with both results in a short note; otherwise `null`
- `what_is_wrong`: one short sentence for our audit log describing the bug (for `odd_correct`, the style used). Never shown to a judge.

Write valid JSON (use a script with `json.dumps` to write the file so code is escaped correctly). Write nothing else into the output file.
