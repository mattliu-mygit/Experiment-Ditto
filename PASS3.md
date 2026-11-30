# Does an eight-task screen work on archived LLM agents?

The screen used 88 historical episodes per configuration search, versus 120 for evaluating all three agents on all 40 development tasks. Its English held-out success depended on the domain. English-only screening also selected weaker agents for multilingual airline tasks. The compact source records do not contain prices, so the measured reduction is **26.7% in episodes**. New paid inference spend for this analysis was $0.

## Primary comparison

Each search ran on 40 distinct English task IDs. Every agent was evaluated on the same initial eight, the top two were retained, and the remaining 32 tasks settled the choice. Full selection ranked all three agents on all 40. Each selected agent was scored on 10 disjoint task IDs. The five folds cover all 50 tasks per domain per repeat. The study used 20 deterministic repeat schedules. Held-out predictions across repeats reuse the original 50 tasks and calls.

| Held-out target | Domain | Full success | Eight then 32 | Paired difference in pp, descriptive 95% interval |
| --- | --- | ---: | ---: | --- |
| English | Airline | 85.1% | 84.5% | −0.6 [−3.2, +1.2] |
| English | Retail | 65.6% | 69.0% | +3.4 [approximately 0.0, +7.7] |
| English | Telecom | 90.7% | 89.6% | −1.1 [−3.4, +1.2] |
| Other five languages, weighted equally | Airline | 82.0% | 78.6% | −3.36 [−6.22, −1.08] |
| Other five languages, weighted equally | Retail | 61.4% | 60.0% | −1.40 [−3.74, +0.78] |
| Other five languages, weighted equally | Telecom | 80.3% | 81.4% | +1.06 [−0.70, +2.92] |

The proposed one-point tolerated-loss rule failed across English domains. On retail a randomly chosen pair of finalists, followed by the same 32-case final comparison, reached **69.8%**, against **69.0%** for the eight-case screen. A reduced menu and sampling variability can account for an apparent win over the 40-case control. The random control uses 64 episodes and only 32 distinct development cases. The full control gives every candidate a chance to win and can still make a noisy selection.

## What changes if the selection cases resemble the deployment traffic?

This follow-up was specified *after* seeing the English-only results. We used 20 new scheduling seeds and the same archive. Both eight-case policies consume 88 episodes. One uses English tasks for selection. The other draws one of five target languages for each training ID, balancing languages separately across the eight initial cases and the 32 final cases. Both score their decisions on all five target languages of the held-out IDs.

| Domain | English selection | Language-balanced selection | Paired gain in pp, descriptive 95% interval |
| --- | ---: | ---: | --- |
| Airline | 77.04% | 82.30% | +5.26 [+2.46, +8.62] |
| Retail | 60.70% | 70.36% | +9.66 [+4.40, +15.04] |
| Telecom | 80.80% | 85.80% | +5.00 [+0.82, +9.68] |

This improvement also appeared with full selection. Within the language-balanced design, eight-case screening was 0.50, 1.26 and 0.74 percentage points below full selection on the three targets, respectively. Choosing representative development tasks is the more promising hypothesis to test prospectively here. The follow-up is an exploratory reanalysis of the same underlying calls. It does not independently confirm a benefit of that magnitude.

## What was executed?

The original investigators ran the voice agents on simulated customer-service tasks. We downloaded their scorecards, verified their identities, reduced them to comparable outcome rows and executed two local policy studies. The primary study made 1,500 selection decisions (3 domains × 20 repeat schedules × 5 folds × 5 policies); the exploratory follow-up made 1,200. Neither count measures the number of independent tasks. New calls to a hosted LLM provider: zero. Fold choices and task IDs are written and hash-checked before scoring. The per-policy outputs and observed repeat-execution timings are included.

Intervals independently resample scheduling repeats and held-out canonical IDs, pairing results between methods. Languages sharing an ID remain clustered. Intervals condition on the archive and fitted selections. Overlapping training folds, single trials, localized versions of the same tasks, and only three agent bundles limit inference. Do not treat the 20 repeats as independent replications of the customer interactions or as proof of noninferiority. Infra-error treatment is visible in `scored_only_delta`; excluding incomplete cells leaves the direction of the primary language-transfer differences unchanged.

The earlier plan in `protocols/tau-replay.json` describes a **different, unexecuted** four-trial text-agent study with agent and caller costs. Complete comparable text logs could not be retrieved for that pass. We set the available voice scorecard protocol before computing its selection results. It uses three agents, one recorded outcome per task-language-agent cell and no monetary cost field. The voice experiment cannot answer the original text study's dollar-cost question.

## Reproduce

From the extracted directory:

```bash
python3 -m unittest discover -s tests -v
python3 -m agentlab.voice_archive replay --out out/voice
python3 -m agentlab.voice_mix --out out/language-mix
```

For an independent source check, the next commands download the pinned public scorecards, verify their Git blob IDs, reconstruct the six-column CSV and rerun the primary study. This option requires internet access to GitHub. It makes no inference requests.

```bash
python3 -m agentlab.voice_archive extract --out out/upstream
python3 -m agentlab.voice_archive replay --source out/upstream --out out/upstream-replay
```

See `results/pass3/voice/analysis/summary.csv` for all five policies and the scored-only sensitivity, and `results/pass3/voice/language-mix/comparisons.csv` for the fixed-effort comparisons. [Data inventory and provenance](DATA.md)

## Execution receipts

Rebuilding the compact input from the six verified originals took 0.12 seconds on the verification host. A second execution of the primary voice selection and bootstrap analysis took 2.26 seconds; the follow-up took 0.85 seconds. We compared the reconstructed inputs, frozen choices and statistical outputs with the first execution. The verification record contains the elapsed times and output digests. An independent live probe then ran Tesseract on 12 previously unused documents (case offset 20,000), making 47 actual local OCR invocations in 5.05 seconds. Its child processes consumed 4.0 user CPU seconds and 0.9 system CPU seconds. It is a timing demonstration outside the primary accuracy estimates.

The first probe label was `lot 8xkku`. Native single-line OCR returned `bxkku`, while the retry returned `lot 8xkku`. The stored per-case predictions and engine/font fingerprints make the difference inspectable. The specific times depend on hardware and load.

```bash
python3 -m agentlab.execution_probe --out out/fresh-ocr
```

[Voice analysis execution record](results/pass3/voice/verification.json) · [Fresh OCR execution record](results/pass3/execution-probe/receipt.json) · [Fresh predictions](results/pass3/execution-probe/predictions.json)
