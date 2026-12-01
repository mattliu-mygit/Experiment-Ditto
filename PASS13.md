# Prompting Time native coding pilot

The ordinary task brief and the brief with an explicit verification instruction each produced **0 accepted fixes in 6 attempts**. The six attempts per prompt cover two historical UI tasks, each observed three times. The repository's original component tests detected both source-assisted settings patches, including the one that the native agent marked successful.

## Matched coding runs

The tasks were adding an accessible leading control to `ListRow` and preserving a settings `Select` value when its options change. Each instance started at the parent of the historical fix. Acceptance suites were checked to fail on the original behavior and pass on the reference changes. The agent saw the existing repository and its installed tests. It had no Git history, reference patch, acceptance overlay or external network.

All 12 primary attempts used Prompting Time's production Claude adapter at `c64fd8c`, the Claude Code 2.1.205 tool runtime, and local Qwen3 4B Instruct 2507 Q4_K_M on a standard public GitHub CPU runner. Each had its own checkout and session, eight native turns and an 18-minute limit. The plain and verification briefs contained the same user requirements. The wrapper additionally asked the agent to identify what must survive, exercise both behaviors and report its checks. The source-assisted arms also received the path and full contents of the named component at the starting revision. [Adapter](https://github.com/mattliu-mygit/prompting-time/blob/c64fd8c8c1c65ae1902bbc37d9add3b6b9c94644/crates/prompting-time-core/src/providers/claude.rs)

| Panel | Plain brief | Verification brief | Drafts with production changes |
| --- | --- | --- | --- |
| Original | 0/2 accepted | 0/2 accepted | None |
| Repeat of the original brief pair | 0/2 | 0/2 | Plain Select and verification ListRow |
| Component path and source supplied | 0/2 | 0/2 | Both Select drafts |

An accounting-fix commit triggered the second panel. Its inference results are included as an unplanned repeat. The original workflow marked three timeout receipts incomplete because the native runtime omitted final output-token counts. The receipts contain generated messages, executed tools and independent test results. Those three counts are unknown. The corrected collector accepts recorded tool calls as evidence of generation and records missing final output usage explicitly. [Original](https://github.com/mattliu-mygit/Experiment-Ditto/actions/runs/46548693257) · [Repeat](https://github.com/mattliu-mygit/Experiment-Ditto/actions/runs/46552320952) · [Source-assisted run](https://github.com/mattliu-mygit/Experiment-Ditto/actions/runs/46552045245)

The 12 attempts produced four drafts with production changes. Ten reached the wall-time limit, one reached the turn limit, and one returned native success. Across the 46 recorded primary tool calls, no agent invoked the shell to run a test. The successful native completion wrote a Select that called an unimported function and failed every assertion in its grading suite. The verification version preserved the native change-event test, lost the default selection, and still failed the requested redraw behavior. The repeat's ListRow draft added a prop declaration but never rendered the leading control. [Primary patches and receipts](https://github.com/mattliu-mygit/Experiment-Ditto/tree/229eb633898698d135ca88719f73aa0b3603cd2e/results/native-context/46552045245-1) · [Repeated baseline patches](https://github.com/mattliu-mygit/Experiment-Ditto/tree/229eb633898698d135ca88719f73aa0b3603cd2e/results/native-intent/46552320952-1)

## Review and test replay

Each failed source-assisted Select draft was frozen and submitted to two matched read-only reviews. One resumed its author's session and one used a fresh session. Each reviewer had four minutes. An independently copied author session then had six minutes to incorporate each review. All four reviewer attempts timed out with no completed assistant message and no review text. None of the four integration branches passed acceptance. This establishes the throughput limit of this setup. Reviewer quality remains unmeasured.

A separate run reconstructed each exact source-assisted Select patch and ran the **untouched parent revision's** two component tests. Both passed on the original and reference code. The plain patch failed both with an undefined `omit`. The verification patch failed the existing default-selection assertion and passed the native change-event assertion. The pre-existing tests caught introduced regressions. The withheld redraw test separately checked whether the requested fix worked. [Exact replay and component hashes](https://github.com/mattliu-mygit/Experiment-Ditto/blob/46d530d97fb94863eb7901937d4ebf5032f19431/results/native-visible/46557817537-1/visible-results.json)

## Product decision

Connect edits to the affected test suite in the harness. Record the command, exit, and checked revision. Give the agent a failing assertion to repair before displaying a verified result. For new behavior, add a reproduction that fails on the starting revision. The ListRow edit illustrates why the ordinary regression suite and the requested-behavior check serve different purposes.

Time totaled 207.3 minutes across primary sessions and 37.6 minutes across review and integration attempts. Those sums exclude setup and external grading. The jobs ran in parallel and incurred $0 in external inference charges. With two related UI tasks, one small local model, tight CPU budgets, and one primary session per condition within each panel, the observations cannot establish a general prompt, model-routing, or reviewer default.
