# Model size and test feedback on three Prompting Time fixes

**All four configurations finished 0 of 3 tasks.** Supplying a development example moved each model from zero to one cleanly passing example. Each model passed a different example, and both corresponding patches still failed hidden acceptance.

| Qwen2.5-Coder configuration | Final development examples passing | Tasks passing hidden acceptance | Calls | Cumulative editing time |
| --- | ---: | ---: | ---: | ---: |
| 1.5B, feedback off | 0/3 | 0/3 | 14 | 3m 48s |
| 1.5B, feedback on | 1/3 | 0/3 | 18 | 5m 42s |
| 7B, feedback off | 0/3 | 0/3 | 15 | 21m 26s |
| 7B, feedback on | 1/3 | 0/3 | 18 | 37m 25s |

All arms were evaluated on the same final development example for each task. Feedback-on arms saw the initial result, received updated feedback after changed edits, and could request another run. Feedback-off arms never saw these results. Editing time sums the three sessions in each cell and includes development checks during editing. Setup, calibration, hidden grading and the later verification work are outside those timings. The six original task/model jobs ran concurrently on standard public GitHub CPUs. [Corrected scores and token counts](https://github.com/mattliu-mygit/Experiment-Ditto/blob/14a4e8df03aa3c375a1c39438006119851b8cbe0/results/prompting_time_factorial/run-46525905480-1/corrected-46532048146-1/summary.json) · [Original job](https://github.com/mattliu-mygit/Experiment-Ditto/actions/runs/46525905480)

## Where an example passed and the task failed

- **Plugin tooltip, 7B with feedback.** The example checked whether the rendered frame had a nonempty hover title. The agent set its title to an empty string. The hidden test could no longer find the frame by its accessible name. As an editor control, one exact-text replacement reproduced the entire historical fixed file byte for byte.
- **Bulk dialog, 1.5B with feedback.** The example checked that a disposed dialog would not call its close callback after one outstanding request resolved. The agent removed the normal close call from a completion path. Its example passed, but the hidden refresh and multi-item dispatch checks still failed.
- **Numeric settings.** Neither model passed the example or hidden check in either condition. The example exercised a value above an inclusive maximum. Hidden acceptance also checked the invalid field and the application's save behavior.

## Calibration, correction and cost

We used the three pinned historical source revisions from the previous pilot, the same prompt, editable files, read/replace interface, greedy decoding, six-call limit and 384-token response cap. Both models used Q4_K_M weights and two CPU inference threads. Each arm ran from a clean copy. Development checks and hidden Vitest checks were separate. The original revisions failed both suites and the reference fixes passed both on every task. One rollout per configuration and task permits paired description. These three previously inspected tasks provide no fresh production holdout. [Frozen protocol](https://github.com/mattliu-mygit/Experiment-Ditto/blob/01286aac2f5cef5c9f2d1fb048d376ebc3f5d6fa/prompting_time_factorial.py)

The original grader counted passing assertions even when Vitest exited with an error. An independent replay checked the native exit code on 43 distinct test-suite and file-state combinations across the three tasks. The rule for a clean pass now requires every selected assertion to pass, a zero process exit, and a JSON report that does not declare failure. Two incorrect messages had reached the agent, both in the 7B feedback-on dialog session. We reran that entire session under the corrected rule and retained the eleven sessions whose delivered messages were unaffected. Its first model reply matched the original. The original 1.5B feedback-off dialog patch also lost its final development pass on replay. That result had never been shown to the agent. [Native exit audit](https://github.com/mattliu-mygit/Experiment-Ditto/tree/bbb9e711d362e8371098cbbffa7e8e5be4b1eaa8/results/prompting_time_factorial/run-46525905480-1/native-exit-46531296878-1) · [Corrected session and provenance](https://github.com/mattliu-mygit/Experiment-Ditto/tree/14a4e8df03aa3c375a1c39438006119851b8cbe0/results/prompting_time_factorial/run-46525905480-1/corrected-46532048146-1)

We independently reconstructed the model messages and edits for all twelve reconciled sessions and checked the final source hashes and token totals. The analyzed panel used **65 calls, 42,428 prompt tokens and 4,183 generated tokens**. Including the superseded six-call session, the work consumed **71 model calls, 46,710 prompt tokens and 4,585 generated tokens**. External inference charges were **$0**. [Original receipts](https://github.com/mattliu-mygit/Experiment-Ditto/tree/d38672fb791a15424bb2dd683abf196a1b8d9f1e/results/prompting_time_factorial/run-46525905480-1) · [Correction run](https://github.com/mattliu-mygit/Experiment-Ditto/actions/runs/46532048146)

## Implication for Prompting Time

Start with a single-agent baseline in Prompting Time's normal coding environment. Give the agent a development check for both the change the user wants and the behavior they want preserved. For the tooltip, check that the hover title is gone and the frame still has its accessible name. Keep an independent acceptance test. For the dialog, include normal completion as well as disposal so suppressing all callbacks fails visibly.

Even a chooser with perfect hindsight could select zero successful patches from these four configurations. This panel gives no basis for a production routing rule or reviewer policy. Once a single agent completes representative tasks with its normal editing and testing tools, compare routing or a reviewer on fresh tasks where the fixed baseline still makes mistakes.
