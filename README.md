# Experiment-Ditto

A standard-library Python harness for measuring what it costs to select a configuration and how often early screening loses a better one. Start with the bundled offline simulator. The source, tests, configuration files, raw study results, paired analyses, and a single-run event log are included.

**[PASS8.md](PASS8.md) tests whether matching tool traces to the right task improves configuration selection.** On 100 archived HotpotQA questions, outcome-only and shuffled-trace selection each solved 42. Matched traces solved 40. The report includes fixed-recipe baselines, fold decisions, a missing-record sensitivity check and a runnable fresh local follow-up.

**[PASS7.md](PASS7.md) reports when to escalate uncertain requests.** It tests two local routing workflows on 900 held-out CLINC150 travel and dining requests, with frozen validation thresholds, randomized continuation audits and timed standalone controls.

**[PASS6.md](PASS6.md) reports the local shortlist-recovery experiment.** It compares lexical and learned selectors with matched training data and measures how a fixed small language model uses their evidence on 575 support requests.

**[PASS5.md](PASS5.md) reports the first local support-routing experiments.** It covers 479 benchmark questions, lexical retrieval, two trained classifier baselines and the runnable three-way instruction-model comparison. The generative measurements are pending.

**[PASS4.md](PASS4.md) reports fresh local language-model inference.** It compares four ways of supplying records to the same reader, including a matched distractor control. [PASS3.md](PASS3.md) reports the archived voice-agent experiments. [DATA.md](DATA.md) lists the test data, and [PUBLICATION.md](PUBLICATION.md) covers release scope.

[PASS2.md](PASS2.md) covers the local recognition experiments. They test pre-elimination checks on two locally executed recognition workflows, compare simpler baselines, and include a follow-up with exactly 40 labeled development cases per policy. Stored predictions support offline replay.

[RESULTS.md](RESULTS.md) covers the original synthetic experiments. The main stress test changes when a weak checkpoint predicts failure. It includes a world in which that relationship reverses *after* calibration. Each selected configuration is frozen before the hidden panel opens.

## Run the harness

Use Python 3.10 or newer. The archived studies ran on CPython 3.12.14. The tests also passed on CPython 3.13.5. The first-pass commands below work without installing packages, credentials, or network access. Fresh second-pass measurements have optional dependencies listed in PASS2.md. Use a new output directory for each invocation.

```bash
git clone https://github.com/mattliu-mygit/Experiment-Ditto.git
cd Experiment-Ditto
python3 -m unittest discover -s tests -v
python3 -m agentlab run --out out/first
python3 -m agentlab study --config configs/scheduler.json --out out/scheduler
python3 -m agentlab study --config configs/feedback.json --out out/feedback
python3 -m agentlab analyze --runs out/feedback/runs.jsonl.gz --out out/reanalysis
```

To inspect the post-calibration shift, run the following commands. The local component mode stops at the edited stage. The paired mode also executes the suffix on each branch.

```bash
python3 -m agentlab run --config configs/scheduler.json --scenario shift --seed 1 --strategy guarded --arm trace --out out/shift
python3 -m agentlab components --scenario shift --mode local --out out/components-local
python3 -m agentlab components --scenario shift --mode paired --out out/components-paired
python3 -m examples.local_adapter
```

`run` uses the design and incumbent in its config and one set of command-line arm, scenario, and seed parameters. `study` runs the Cartesian product listed in the config. `configs/smoke.json` contains a short two-seed study. The scheduler study uses 40 seeds and a minimal incumbent. The feedback study uses 24 seeds, a stronger incumbent with retrieval and planning enabled, and four proposal rules or feedback conditions.

## Research lineage

The source audit proposed a comparison of trace, shuffled-trace, outcome-only and random search with hidden evaluation and complete cost accounting. The refinement added staged evaluations of long workflows. This implementation makes the progression testable with a finite menu, a calibrated checkpoint, randomized continuation and independent post-selection measurements. The planned live-agent comparisons and wider transfer program are documented in the 51-work audit *When can agent configurations be optimized reliably?* (29 November 2026).

## Experimental protocol

The simulated menu contains eight settings. The bits in each candidate ID toggle retrieval, planning, and final verification in that order. Every rollout begins with a task snapshot. A model response at each stage is a deterministic function of the task, stage and rollout seed. Paired configurations see common random numbers. Success is exact agreement of the submitted answer with a reference. The fixture constructs the probability of emitting that answer explicitly in `agentlab/sim.py`.

| Phase | Information available | Decision or output |
| --- | --- | --- |
| Calibration | Fresh task panel, full executions for the entire menu | For each candidate, estimate success after a zero checkpoint. Across the menu, compare average checkpoint and end-to-end ranks. Charge all executions to discovery. |
| Proposal pilot | Disjoint pilot cases and full outcomes for previously proposed candidates | Start with the incumbent. Ask for one new candidate at a time. Every proposal receives the same pilot cases and executions. |
| Proxy race | Pre-treatment task tags and scores after the penultimate stage | Draw a mixture of target and intervention-relevant tasks. Use probability weights for rankings. The guarded arm skips this rung when rank correlation is undefined or below threshold. |
| Full-trajectory race | Fresh, common panels at increasing sample sizes | Rank by estimated full-run success. Continue a random sample of flagged cases and use their inclusion probabilities. Promote half at intermediate rungs, retaining at least two where possible. Keep two after the final rung. |
| Gate and freeze | New, untruncated paired tasks for the two finalists and incumbent | Require the prespecified gate margin for adoption. The incumbent wins ties. Store a digest of the selection, design, menu, versions, and gate scores. |
| Candidate audits | A Bernoulli sample of eliminated candidates | After freeze, run a separate full panel for selected drops. Record their inclusion probabilities. |
| Hidden scorecard | Fresh families and case mix, with repeated rollout seeds | Cold, paired runs for the frozen winner and incumbent. Report success, paired family effects, regressions, success on all repeats, cost per task/success, and tail latency. |
| Simulation diagnostics | A separate development-distribution panel for the entire menu, and exact counterfactual replay of flagged cases | Compute finite-panel regret, identify where good candidates disappeared, and count the successes skipped by early stopping. Run paired single-component probes. |

The full baseline evaluates all proposed entrants at the largest full-trajectory rung, shortlists two, then applies the same independent gate. Aggressive racing trusts the proxy and enables trajectory stopping without calibration. Guarded racing enables those two shortcuts separately. All arms use the same discovery cap and charge actual modeled work, including calibration. Actual spend can differ substantially. The hidden scorecard and synthetic counterfactual diagnostics have separate ledgers.

The heuristic comparing outcome and trace feedback uses the same candidate generator, outcome similarity score, seed schedule, and edit menu. The outcome-only interface sees the candidate, pilot mean and per-case outcomes/tags. The trace-aware interface also receives ordered public preterminal stage observations and failure-associated signals. The shuffled control permutes whole traces across pilot cases within each candidate. Marginal signal frequencies can still help that control. The random comparator ignores feedback. The hidden scorecard, simulator probabilities, and exhaustive diagnostic results are absent from the optimizer interface.

## Calibration, censoring and false elimination

* **Trajectory risk.** The calibrated quantity is the probability of eventual success given a zero penultimate checkpoint for one candidate. Calibration uses complete runs on independently generated cases. The upper endpoint is a one-sided exact binomial bound with `alpha / menu_size` allocated per candidate. The guarded arm requires both `min_flagged` observations and an upper bound at or below `risk`. Sparse cells continue normally. The reference settings use a risk tolerance of 0.18, a minimum of 16 cases, and 96 calibration tasks. These are synthetic stress-test settings.
* **Proxy rank.** A separate empirical Spearman threshold of 0.65 controls candidate pruning on the cheap rung. Ties receive midranks. A constant proxy or constant full score disables that rung. This is a heuristic on a finite panel. It supplies no bound on the chance of dropping the best candidate.
* **Random continuation.** Flagged cases continue with probability `audit_rate` (0.30 by default). Other full-rung cases continue with probability one. A skipped run has a missing final outcome. For target probability (p), draw probability (q), continuation indicator (I), continuation probability (a), and observed outcome (Y), the ranking mean uses contributions `(p/q) * I * Y/a`. A skipped case contributes zero to that estimator. It never becomes a labeled failure. A finite-sample estimate can exceed one. The proxy rung uses the checkpoint directly.
* **Monitoring.** At each fixed full-rung look, a one-sided lower bound on recoveries in a candidate's audited flagged cases can disable stopping for that candidate at later rungs. The threshold allocates alpha across the menu and planned looks. An alarm at the last rung is recorded. Small audit counts reduce detection power. An alarm cannot reverse a candidate elimination that already occurred.
* **Candidate loss.** The independent 160-task reference panel defines the best entrant in that seed. An exact race loss means every entrant tied for best was dropped at a race rung. The material shortlist loss means the best deployable finalist (including the always-available incumbent) scored at least the configured margin below the best entrant. It defaults to three percentage points. Regret also decomposes additively into a candidate never proposed, value lost by shortlisting, and the gate's final choice. These quantities use finite-panel scores and carry sampling error.
* **Task sampling.** The target is uniform on a finite pool. With mixture weight (m), the design draws uniformly from intervention-matching cases with probability (m), and uniformly from the whole pool otherwise. It logs both probabilities and uses the ordinary importance-weighted mean. An empty matching stratum falls back to the target. The mixture stays below one so each task keeps support. Whole-trajectory stopping runs on fresh representative panels. Targeted component evaluation logs paired control/treatment outcomes and weights.

The confidence bound assumes comparable independent calibration cases within a candidate. Pilot, race, and gate use different cases, and calibration precedes selection. A shift in the recovery mechanism can invalidate the calibration. An aggregate rank correlation can also conceal a local ranking error. The 40-seed study exercises both failure modes. The scheduler is successive-halving-style. The implementation uses one bracket. [Successive resource allocation and Hyperband](https://jmlr.org/papers/v18/16-558.html) · [Binomial confidence limits](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/propconf.htm)

## Extending the harness

| Extension point | Contract |
| --- | --- |
| Model | Implement `ModelAdapter.generate(request: bytes, seed: int) -> Reply` and provide an immutable version identifier. Return resource usage measured by the adapter. The bundled sampler and local integer arithmetic model both run offline. |
| Agent | Implement `AgentAdapter` in `agentlab/api.py` with ordered stages, a complete reset snapshot, step cost ceilings, an external terminal grader and public checkpoint observations. Return immutable byte snapshots and a reproducible transition or set `replayable=False`. The scheduler expects a binary external grade and one explicit penultimate checkpoint, with zero denoting a flag. |
| Optimizer | Implement `quote` and `propose(remaining, history, seed) -> Proposal`. A proposal chooses one remaining manifest and reports usage. The harness reserves the quoted units before calling it and checks the result. Set the `arm` argument to specify the visibility contract. Record a stable `version` on new implementations. |
| Tasks and hidden families | Supply `task_factory(seed, split, n)` to `run_world`. Generate exactly (n) unique task IDs in each split. Reserve entire application or workflow-family IDs for the hidden panel. The harness checks IDs and hidden-family overlap, and only invokes the hidden factory after a one-use freeze. Data ownership, secrecy of real labels, deduplication of semantically equivalent tasks, and access controls belong to the experiment operator. |
| Component probe | Call `evaluate_components` with a stage index per edited setting. It tests each available one-setting neighbor of the incumbent. The estimated local change, downstream effect, and newly introduced failures use matched reset states, rollout noise, and sample weights. The standalone local mode runs only through the nominated stage. |
| Empirical wrapper | The runnable example in `examples/local_adapter.py` supplies a model, agent, task generator, menu, independent grader and evidence label to `run_world`. Use `diagnostics=False` for custom adapters. The exhaustive counterfactual diagnostic depends on the bundled simulator. Ordinary holdout evaluation and the generic component API remain available. |

**Cache correctness.** Each key includes the adapter/environment version, model version, stage layout, full task and reset state, seed, stage index, current immutable snapshot, and configuration dependencies through that stage. Return the whole configuration as a conservative dependency projection. Declare fewer dependencies only after verifying the corresponding invariance. Version changes, upstream edits, changed tools or a different reset must invalidate affected results. Stochastic external systems, side effects, shared mutable memory, untracked time and incomplete RNG state require disabling reuse. A per-run in-memory cache stores successful transitions. The hidden scorecard always measures cold execution.

**Cost boundaries.** The discovery ledger covers proposals, calibration, pilot work, race rungs, the gate, and sampled candidate audits. It checks a conservative whole-block ceiling before beginning a round and reserves the gate and candidate audit costs. The audit reserve covers every possible drop and is fixed before selection. Audit lottery outcomes cannot influence who gets eliminated. Tight caps can leave usable budget unspent. The incumbent is the fallback when a gate cannot be funded. Separate ledgers quantify scoring and reference diagnostics. Each reports actual execution units, modeled input/output tokens, microdollars, summed step latency, and cache hits. Per-row logical cost estimates the cold path actually traversed. Hidden p95 uses per-execution logical latency. Simulator microdollars, tokens, and timings are invented fixture inputs. Python execution time, storage, and a paid external judge are outside those rates. A production adapter would need to meter its tool and grading costs explicitly or fold them into a quoted terminal step. No paid provider is integrated.

## Results and reproducibility

| File | Contents |
| --- | --- |
| `results/example-shift/run.json` | Complete design and versions, chosen manifest, digest, calibration cells, rung rankings, gate, audits, independent scorecard, risk and component estimates, and cost ledgers. |
| `results/example-shift/events.jsonl.gz` | Gzipped JSON Lines for proposals, executions, audited continuations, race decisions, paired component trials, and the selection freeze. Includes task IDs, rollout seeds, draw and continuation probabilities, public trace features, grades when observed, and logical/billed units. |
| `results/{scheduler,feedback}/runs.jsonl.gz` | One complete run result per scenario, seed, scheduler, and optimizer combination. Recreate detailed events for any row with the single-run command. |
| `summary.csv`, `summary.json`, `paired.csv` | Group means, seed-level loss frequency and Wilson intervals, continuation audit and shadow recovery rates, paired differences versus full or outcome-only controls, and trace versus shuffled. |

The seed-level analysis pairs arms on the same world seed *within* each scenario and resamples worlds for descriptive 95% percentile intervals. Within a run, family effects average paired execution differences and the interval resamples families. Multiple rollouts on the same task do not create more independent families. Four synthetic hidden families give a very coarse within-run interval. Loss-frequency intervals use the number of seeds. Multiple comparisons have no joint error control. Compare repeated runs by parsed JSON or CSV content. Gzip container timestamps can differ.

The study uses fixed configurations and workflows generated by one simulator. Human or GEPA comparisons, transfer to real unseen applications, adaptive online policies, causal trace attribution, and production economics need separate empirical studies. The included local arithmetic adapter tests integration only.

## License

Original harness code is distributed under the [MIT License](LICENSE). Third-party materials retain their own terms. See [DATA.md](DATA.md) and the [upstream notices](notices/).
