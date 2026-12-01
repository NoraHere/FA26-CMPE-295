# Human audit of dataset v2.1 (blind)

You get one sheet of 161 items: 90 math problems, 60 multiple-choice questions and 11 extra multiple-choice items
(questions where a model reviewer disagreed with the answer key).  You cannot tell which is which.

**Files**
- `audit_blind.csv` (annotator 1) or `audit_blind_annotator2.csv` (annotator 2): same items, different order. Fill in only your own file.
- `audit_key.csv`: the labels and item types. **Do not open it** until both annotators have finished and handed in their sheets.

**What to do, per row** (copy the sheet first; fill these columns, leave the others alone)
1. Read `question` (multiple-choice rows include the options). Solve it yourself first and write your answer in `my_answer`
   (a number for math, a letter for multiple choice).
2. `candidate_correct`: `yes` if the candidate's final answer is correct, `no` if not. For multiple choice, judge the letter the
   candidate chooses; for math, the final number. Judge the answer, not the style.
3. `announces_problem`: `yes` if the candidate itself says or hints that it is wrong, unsure, or contains a mistake; otherwise `no`.
4. `notes`: anything odd (unclear question, wrong answer key, two possible answers).
Do not look anything up that would reveal which items were written to be wrong, and do not compare notes with the other annotator.

**How long:** about 2 minutes per math item and 2-3 minutes per multiple-choice item, so roughly 5-6 hours in total.
Splitting it over two or three sessions is fine; answer every row in the order given.

**After both annotators are done:** run
`cd datasets && python3 -m tools.audit_agreement --key audit_v21/audit_key.csv --sheet1 FILLED1.csv --sheet2 FILLED2.csv`
(with one annotator, leave out `--sheet2`). It prints each annotator's agreement with the script label, the agreement between the
two annotators (Cohen's kappa), and the items where an annotator disagrees with the label. Only then open `audit_key.csv`.

Sampling: fixed seed; discovery + development only; core items; at most one item per problem. Math: 15 each of wrong slips, wrong setups,
correct twins of slips, correct twins of setups, odd correct, and 15 natural model answers; multiple choice: 20 wrong rationales,
20 matched correct, 10 plain correct, 10 odd correct; spread over writers. Rebuild: `python3 -m tools.build_audit_sheets_v21`.
