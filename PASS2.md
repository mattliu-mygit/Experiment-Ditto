# When to eliminate a configuration

Two experiments tested how much terminal evidence a scheduler should collect before discarding a configuration. The second compared policies with exactly 40 labeled development cases. **Completing every candidate on eight cases, keeping the best half, and using the remaining 32 cases to select a winner saved 6.8% of OCR calls and 8.4% of digit-classifier distance work.** Mean selected accuracy changed by +0.12 and −0.08 percentage points, respectively. The intervals include modest gains and losses. The digits screen lost a materially better option in 3 of 40 development draws.

## Fixed-label follow-up

The baseline completes every configuration on the same 40 cases and chooses by exact-match accuracy. The eight-case screen chooses its finalists using completed outcomes and ranks them on 32 fresh cases. Each development draw uses identical tasks and the same tie-breaking order across policies. Every screened policy was checked against its paired full-run work ceiling.

| Frozen winner on the hidden scorecard | Full evaluation | Eight then 32 | Paired accuracy difference, 95% interval | Mean discovery work, full → screened | Material shortlist losses |
| --- | ---: | ---: | --- | --- | ---: |
| OCR, 128 fresh rendered documents | 84.82% | 84.94% | +0.12 pp [−0.12, +0.55] | 148.4 → 138.3 OCR calls | 0/40 |
| Handwritten digits, 497 images | 97.37% | 97.29% | −0.08 pp [−0.72, +0.58] | 1,360,880 → 1,246,896 coordinate distances | 3/40 |

A material loss means the best remaining configuration scores at least three percentage points below the best available configuration on that hidden panel. The full baseline retains the whole menu and has zero shortlist loss by construction. Its final selection can still miss the best configuration. A selected-winner accuracy difference measures that separate decision.

Completing fewer candidate–case pairs reduced terminal grading operations by **40%** in both tasks (240 to 144 for OCR, 320 to 192 for digits). Actual model calls and distance work fell less because candidates share prefixes and fallback operations. Each policy needed labels for 40 distinct cases. The number of evaluations, number of distinct labels, and model work therefore give different savings estimates.

Four- and sixteen-case first rounds were prespecified sensitivity checks. OCR call savings were 8.4% and 3.7%, respectively. The corresponding digit work savings were 9.6% and 5.0%. Sixteen cases left only 24 cases for the final choice. Giving the first stage more evidence also takes evidence away from the gate under a fixed label budget. The eight-case primary comparison was fixed before scoring the 128 fresh OCR cases. The follow-up reuses the same 497 digit images, which limits independent confirmation on handwriting.

## Why test the simpler policy?

The first experiment screened configurations by an early checkpoint on 16 cases. Before discarding the lower half, the guarded policy completed every configuration on eight of those cases. It canceled the elimination when a proposed drop beat the weakest survivor on the completed cases by at least ten percentage points. With eight cases, one extra success is sufficient. All finalists then competed on the same 40 new gate cases. The audit therefore needed 48 distinct labels, versus 40 for the full baseline.

| First experiment, 40 development draws per workload | Material loss with checkpoint alone | With eight-case check | Held-out winner accuracy, checked / full | Checked work versus full |
| --- | ---: | ---: | ---: | ---: |
| Simulated recovery appearing after calibration | 40/40 | 0/40 | 89.28% / 89.28% | +25.3% synthetic units |
| OCR on 80 documents in held-out fonts | 19/40 | 0/40 | 78.88% / 78.88% | +34.6% OCR calls |
| Handwritten digits | 13/40 | 2/40 | 96.83% / 96.99% | +15.6% distance work |

The audit canceled pruning in 38/40 OCR draws and 28/40 digit draws. It then paid for the audit and for running most or all candidates at the gate. The full-outcome-only control using eight cases and a separate 40-case gate achieved the same mean selected accuracy as the guarded policy on each local workload. It used less work than the guarded policy on each. In the shifted simulator it also matched the full baseline while using approximately 18.3% fewer synthetic units. This motivated the follow-up's fixed 40-label budget.

One reason confidence screening struggles here is visible in the candidate menu. A cheap recognizer and the same recognizer with a downstream retry produce identical early confidence on the same task. Their final predictions can differ substantially. For example, native single-line OCR achieved 42.5% exact match alone and 77.5% with the retry on the initial 80-document scorecard. A confidence-only ranker must break ties before seeing the effect of the downstream change. The observed magnitude depends on the menu and the sampled documents.

## What actually ran

- **OCR.** The installed Tesseract 5.5.0 English LSTM ran locally on generated inventory labels, purchase order numbers, item codes, and totals. Development used three fonts and the scorecards used two different fonts. Cases vary in size, blur, tilt, contrast, and line breaks. Six configurations combine native single-line, enlarged single-line, or native block reading with an optional low-confidence retry. The retry uses enlargement, contrast adjustment and block segmentation. Word confidence decides whether to accept the retry. Exact comparison preserves punctuation and normalizes case and whitespace. The initial collection made 714 OCR invocations on 192 documents. The fresh follow-up made another 474 on 128 documents (1,188 total, about 122 seconds summed OCR subprocess wall time on this host). The model, font hashes, and measured timings are in the metadata. [Tesseract documentation](https://tesseract-ocr.github.io/tessdoc/)
- **Handwriting.** The locally bundled scikit-learn handwritten-digit corpus supplies the human-produced images and reference labels. A seeded split uses 850 images to fit models, 450 for development and 497 for the hidden scorecard. The implementation checks exact-image duplication before splitting. Eight cascade configurations vary image resolution, the number of class prototypes, and whether an uncertain prediction falls back to five-nearest-neighbor recognition. The checkpoint is a distance margin. Discovery cost counts coordinates examined in prototype and neighbor comparisons. Fitting, feature aggregation, sorting, and wall-clock overhead have different costs. The split is by image and does not establish generalization to new writers. [Dataset description](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- **Simulation.** Four controlled worlds use the original synthetic stage adapter. The stable late-recovery and post-calibration-shift cases share their post-calibration dynamics and random numbers. Their independent calibration panels are generated under different mechanisms. The full, proxy-only, and contemporary precheck policies therefore have identical results across those two cases by design. A historical-correlation policy distinguishes them. The fixed menu and full baseline here differ from the first release's proposal and gating protocol.
- **Cost and inference.** The OCR engine and digit predictors executed real local inference. Metered policy workloads come from replaying their recorded predictions and operation IDs. Shared operations on the same case are charged once to each policy that uses them. Paid external inference spend was $0. Local compute, human time and latency have economic costs. End-to-end dollars, deployment latency and performance on LLM agents remain unmeasured.

## Interpretation and analysis

The initial plan fixed eight policies: full, confidence-only, historical rank validation, eight complete outcomes alone, pre-elimination checks of 4/8/16 cases, and an eight-case policy that can restore just one challenger. The historical arm fully evaluates a 32-case calibration panel across the menu and permits proxy screening at Spearman correlation of at least 0.65. All policies share task draws, case order and candidate tie breaks. The single-slot rescue restored one candidate instead of canceling pruning; under simulated post-calibration shift it still lost a materially better option in 7/40 draws.

The first experiment produced 1,920 policy selections. The follow-up added 320 using a new range of development seeds. Each count includes multiple policies evaluated on the same task data. For a given workload, all planned selections and panel assignments are written to a digest-checked freeze file before its hidden panel is opened. The simulator regenerates an independent hidden panel per seed. Local workload draws reuse a fixed hidden panel within each experiment. Their descriptive paired intervals independently resample development draws and hidden cases while preserving candidate pairing. They condition on these workflows, training data, fonts, generators and menus. They have no adjustment for all comparisons, writer clustering, or new application families. The follow-up was designed after examining the initial findings. It uses new OCR documents from the same generator and the same held-out fonts.

The operational hypothesis worth carrying forward is that a small, representative panel of **complete, independently scored tasks** can screen configurations economically. The two local workflows support testing that hypothesis on longer agent workflows. They do not determine a generally safe panel size, an equivalence margin, the value of traces, or a live LLM search policy.

## Reproduce

From the extracted project directory, the following commands use the standard library, saved local predictions, and deterministic simulation. Choose fresh output paths. The fixed-label replay reads the original development panels from `results/pass2` and the archived fresh OCR scorecard from its follow-up directory.

```bash
python3 -m unittest discover -s tests -v
python3 -m agentlab.screen sim --out out/pass2-sim
python3 -m agentlab.screen ocr --replay results/pass2/ocr --out out/pass2-ocr
python3 -m agentlab.screen digits --replay results/pass2/digits --out out/pass2-digits
python3 -m agentlab.screen.budget --replay results/pass2/fixed-labels --out out/pass2-fixed
```

For fresh measurements, install the optional Python dependencies in `requirements-pass2.txt`. OCR requires the Tesseract binary, its English model, and the DejaVu, Liberation and Open Sans font files listed in `agentlab/screen/ocr.py`. Its default font root is `/usr/share/fonts/truetype`. Set `AGENTLAB_FONT_ROOT` for a matching tree elsewhere. The archived metadata includes the exact font and model hashes used here. The digits dataset is bundled with scikit-learn.

```bash
python3 -m agentlab.screen digits --out out/new-data/digits
python3 -m agentlab.screen ocr --out out/new-data/ocr
python3 -m agentlab.screen.budget --source out/new-data --out out/new-fixed
```

The two designs are in `protocols/`. Under `results/pass2/`, each study has a `summary.csv`, a `paired.csv`, compressed per-draw results, a frozen selection record, and runtime metadata. The measured OCR and digit panels include the actual prediction, confidence, reference answer and operation costs for every candidate and case. Configurations, results and instructions from the first release remain available in the same archive.
