# Can a verification reminder help a coding agent finish Prompting Time tasks?

**The plain request and the request with a verification reminder each passed 0 of 3 tasks.** We ran Qwen2.5-Coder-1.5B-Instruct Q4_K_M on a standard public GitHub Actions CPU, using one greedy rollout per task and prompt. Each unmodified base failed its acceptance checks and each historical fix passed. The reminder used fewer calls and tokens on this panel. We observed no successful completion in either arm.

| Frozen historical task | Original | Historical fix | Plain request | With reminder |
| --- | --- | --- | --- | --- |
| Remove a plugin-frame tooltip and keep its accessible name | Fail | Pass | Fail | Fail |
| Explain invalid numeric plugin settings and prevent saving | Fail | Pass | Fail | Fail |
| Preserve a bulk confirmation through a refresh and stop dispatch after dismissal | Fail | Pass | Fail | Fail |

The model received the same initial source excerpt, list of editable production files, read and exact-text edit tools, and six-call ceiling in both arms. The reminder added one sentence asking the agent to identify the observable outcome, implement it and check the result before submitting. Each session had a clean copy of the same base revision. The application test suite and later commits were available only to the evaluator. The agent could inspect its changes with the read tool. It had no shell or test execution. This was a constrained single-agent editor running against public Prompting Time source. The full desktop application, its production coding providers, reviewer configurations and model switching require separate experiments. [Frozen driver and task definitions](https://github.com/mattliu-mygit/Experiment-Ditto/blob/069622caa815232c308404256923d1a35a1fdb75/prompting_time_paired.py)

| Measured across three tasks per arm | Plain | With reminder |
| --- | ---: | ---: |
| Model calls | 18 | 14 |
| Prompt tokens | 10,623 | 7,683 |
| Generated tokens | 1,611 | 767 |
| Elapsed seconds inside the three editing sessions | 376.39 | 232.48 |
| Rejected exact-text edits | 11 | 5 |
| Read-tool calls | 0 | 0 |

On the frame task, all six plain-prompt edits failed to match the source. With the reminder, the model submitted an edit that retained the tooltip-producing title and added an unrelated iframe attribute. For the settings task, the reminder arm introduced a validation call whose function and input were undefined. On the dialog task, both arms repeatedly changed the failure-message line, leaving dispatch after dismissal in place. Looking at the accepted patches and rejected edits identifies the immediate obstacles. The comparison cannot determine how much is attributable to the small model, the edit interface or the missing test feedback.

Collection took 10 minutes 10 seconds for the job step, including model startup. External inference charges were $0. The grading job used the repository's Vitest tests, overlaying the frozen tests and fixtures on each snapshot. The first attempt could not copy the dependencies into the isolated grader because it tried to preserve file ownership. We corrected the container user and copy operation and replayed the identical receipts with the original assertions. All twelve snapshots then produced grades. A separate local reconstruction reproduced all 32 prompts, the final edited-file hashes and the usage totals. [Generation run](https://github.com/mattliu-mygit/Experiment-Ditto/actions/runs/46518849769) · [Original model calls](https://github.com/mattliu-mygit/Experiment-Ditto/tree/cbc38349cf56a2b06215352700ced6d1ad1a35ec/results/prompting_time/run-46518849769-1) · [Grading replay](https://github.com/mattliu-mygit/Experiment-Ditto/actions/runs/46521269915) · [Verified grades and summary](https://github.com/mattliu-mygit/Experiment-Ditto/tree/6123c6d2e51575381462d758fc2c79d5a6699a0a/results/prompting_time/run-46518849769-1/regrade-46521269915-1)

We also calibrated part of a fourth historical task locally. Applying the project's SQLite migration to a legacy run preserved its original reasoning decision when the conversation preference changed. Testing the full task requires exercising submission, dispatch, fallback and the provider-applied configuration. We excluded it from both model arms and the denominator.

**Next comparison.** Give the agent a visible development check it can run after editing, keeping a separate acceptance test hidden. Cross that change with a stronger coding model on the same tasks and budgets. Use these historical tasks for diagnosis, then evaluate the best fixed setup on fresh requests before testing routing or a separate reviewer.
