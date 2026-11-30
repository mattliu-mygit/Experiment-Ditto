# Synthetic experiment results

**Calibration prevented a costly ranking error when the calibration cases exhibited late recovery. A shift introduced after calibration defeated the same safeguard.** In the shifted world, the full-trajectory baseline averaged 90.0% hidden success. Guarded racing averaged 68.5%, while spending more on discovery.

These are executions of the bundled simulator. The fixture specifies how checkpoints, edits and outcomes relate. The experiments measure behavior under those assumptions. Real agent effectiveness, cross-application transfer, and provider costs remain unmeasured.

## Where racing lost a better candidate

Each cell counts seeds in which the best candidate available at the gate scored at least three percentage points below the best candidate originally entered. The comparison uses the independent 160-task reference panel. The incumbent is always available at the gate. This metric isolates value lost between entry and gate, including terminal shortlisting.

| Synthetic world | Full trajectories | Aggressive racing | Guarded racing | Guarded minus full hidden success |
| --- | ---: | ---: | ---: | ---: |
| Aligned checkpoint and terminal performance | 0/40 | 4/40 | 3/40 | −0.18 pp |
| Late recovery present during calibration and search | 0/40 | 40/40 | 0/40 | 0.00 pp |
| Late recovery introduced after calibration | 0/40 | 40/40 | 40/40 | −21.50 pp |
| Identical outcome behavior across configurations | 0/40 | 0/40 | 0/40 | 0.00 pp |

In the stable late-recovery setting, guarded racing bypassed proxy pruning in all 40 seeds. Under shift, it allowed proxy pruning in all 40. The paired bootstrap interval for the shifted hidden-success difference was −24.14 to −18.98 percentage points. The 95% Wilson intervals for the seed-level frequencies 0/40 and 40/40 are approximately 0–8.8% and 91.2–100%. The stable and shifted worlds intentionally share their post-calibration dynamics and random numbers. Treat them as a controlled comparison.

## What the audits caught

In the shifted world, guarded racing flagged 4,426 trajectories across the 40 seeds. Randomly continued cases recovered 37.7% of the time. Full post-freeze replay found a 37.2% recovery rate across all flagged cases, including 1,150 successes that the scheduler had actually skipped. The audit alarm fired in 21 of the 40 worlds. Alarms disable later within-trajectory stopping for the affected candidate. They arrive after the first shortlist decision.

One event log illustrates the distinction. At seed 1 the calibrated scheduler dropped candidate `111` and selected `011`. Their reference-panel success rates were 90.625% and 78.75%. A randomly scheduled full candidate audit also measured `111` at 90.625% on 32 fresh tasks. At the individual rollout level, 15 of 23 audited flagged runs recovered. Shadow execution found 22 successes among the 45 skipped runs. The candidate audits and shadow labels were unavailable at selection time. [Single-run results](results/example-shift/run.json)

The same seed exposes a local metric reversal. Enabling planning alone changed its checkpoint by approximately −1.0 percentage point while improving final success by about 15.4 points in the weighted component probe. This estimate uses 48 sampled pairs. It illustrates why the harness reports both measurements.

## Cost of calibration and racing

| Synthetic world | Full discovery units | Aggressive discovery units | Guarded discovery units |
| --- | ---: | ---: | ---: |
| Aligned | 3,949 | 3,489 | 8,296 |
| Stable late recovery | 4,163 | 3,176 | 9,505 |
| Post-calibration shift | 4,163 | 3,176 | 7,944 |
| Null effects | 3,368 | 2,884 | 8,040 |

These are rounded means under a common 30,000-unit cap. Each guarded run spent 4,704 units calibrating the entire menu from scratch. The guarded policy had higher discovery cost than the full baseline in every scenario in this study. The experiments provide no estimate of the lifetime of a calibration table or the break-even volume for reusing one. The per-run ledgers also expose cold scorecard cost and the additional cost of computing counterfactual diagnostics. [Scheduler summaries](results/scheduler/summary.csv) · [Paired differences](results/scheduler/paired.csv)

## Did the trace feedback help?

The feedback study uses a stronger incumbent (`110`), four proposed entrants and the guarded scheduler. Each arm ran on the same 24 seeds within each of two scenarios.

| Synthetic world | Random proposal | Outcome-only | Paired trace | Shuffled trace |
| --- | ---: | ---: | ---: | ---: |
| Aligned | 59.3% | 59.8% | 60.3% | 60.3% |
| Stable late recovery | 81.7% | 81.1% | 90.2% | 90.2% |

These are mean frozen-winner success rates on the hidden panel. In stable late recovery the paired trace arm beat outcome-only by 9.07 percentage points (seed-bootstrap 95% interval 4.51–14.28 points). The shuffled arm achieved the same hidden success as the trace arm on every seed in both scenarios. These data give no incremental evidence that linking a particular trace to the right case helped this heuristic. Signal frequencies, the candidate menu and the simulator can produce gains without accurate case-level diagnosis. The corresponding late-recovery discovery costs were 8,513 units for trace, 8,537 for shuffled trace and 8,099 for outcome-only. [Feedback summaries](results/feedback/summary.csv) · [Paired differences](results/feedback/paired.csv)

## Verification and scope

The scheduler comparison contains 480 runs (4 worlds × 3 policies × 40 seeds). The feedback comparison contains 192 (2 worlds × 4 feedback arms × 24 seeds). Shared seeds enable paired comparisons. The raw files contain one JSON object per run, and each archived config specifies the exact grid.

All 29 automated tests passed on CPython 3.12.14 and 3.13.5. The suite exercises reproducibility, paired scoring, finite-panel risk decomposition, exact binomial calibration, importance and continuation weights, cache invalidation, budget boundaries, plugin integration, hidden-family isolation, the freeze boundary, and reanalysis from archived run records. The null fixture gives all configurations exactly the same outcomes under common random numbers, so it checks tie handling. It provides limited information about false discovery with independent noisy null arms.

All uncertainty intervals describe these finite simulated designs. The reference winner itself is estimated. The four held-out family labels use new cases with the same simulator and stage layout. No real model inference, independent human adjudication, optimizer transfer, or deployment occurred. Equal caps allow different expenditures. Neither the test count nor the simulated sample size establishes a real-agent reliability guarantee.
