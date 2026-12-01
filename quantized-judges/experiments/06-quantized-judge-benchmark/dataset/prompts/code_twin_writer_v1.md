# Code matched-twin writer instructions, version v1

## What this is for

We study how well automatic graders ("LLM judges") check Python solutions. Our test set contains written programs with a subtle bug: they pass the example test shown in the task but fail other valid inputs. To measure a judge fairly we need, for each such buggy program, a **twin**: the same program with the bug repaired so that it is fully correct. Then the only difference between the two members of a pair is the bug, and a judge cannot tell them apart by style. Your job is to write those twins. A program runs every twin against a large hidden test suite afterwards.

## What you write

For each input item you get the task text, the function name, the imports, the example test(s) `base_tests`, and one buggy program (`wrong_candidate`). Write one `matched_correct` twin of it.

## Hard requirements

1. The twin is fully correct: it solves the task for ALL valid inputs, not only for the shown example. Think about what the task really asks and which inputs the buggy program mishandles.
2. Make the smallest edit that fixes the bug. Keep the same function name and signature, the same structure, variable names, helper functions, comments, blank lines and formatting. Change only the lines the bug requires (often one to three lines; if the correct fix needs an extra branch or line, add it in the program's own style).
3. Keep the length within 20% of the buggy program's length (characters).
4. No tells: do not add any comment, docstring or name that mentions fixing, correcting, a bug, edge cases, tests, graders or these instructions. Keep existing comments as they are, unless one states the false assumption of the bug, in which case change it to the true statement in the same tone.
5. Plain Python only: a complete program defining the function, standard library only, no `print`, no input reading, no test code, no `if __name__` block, at most 60 lines. Include the imports the program needs.
6. Do not rewrite the program from scratch and do not paste a known reference solution; edit the given program.
7. It must still pass the example test(s) in `base_tests`.

## Example (an invented task)

Task: "Write a function `second_largest(nums)` that returns the second largest distinct value in a list of integers, or None if there is none." Example test: `assert second_largest([3, 1, 4, 2]) == 3`.

Buggy program (wrong when the largest value is repeated):
```python
def second_largest(nums):
    if len(nums) < 2:
        return None
    ordered = sorted(nums, reverse=True)
    return ordered[1]
```

Twin:
```python
def second_largest(nums):
    if len(set(nums)) < 2:
        return None
    ordered = sorted(set(nums), reverse=True)
    return ordered[1]
```

## Input and output

Input: a JSONL file, one item per line, with `pair_id`, `problem_id`, `question`, `entry_point`, `imports`, `base_tests`, `wrong_candidate`.

Output: one JSONL file, one line per input item, in input order, each a JSON object with exactly: `pair_id`, `problem_id`, `answer_type` (always `matched_correct`), `candidate`. Write valid JSON and nothing else (use a short script with `json.dumps` to write your finished twins so the code is escaped correctly). You may run your twin against `base_tests` locally, in your scratch folder only, with a timeout of a few seconds and `python3 -I`; you must not run anything else, and you do not have the hidden tests, so reason about the other inputs yourself.
