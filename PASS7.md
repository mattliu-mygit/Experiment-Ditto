# When is asking a second model worth its cost?

On 900 new held-out travel and dining requests, keyword search routed 813 correctly. A rule that sent 95 uncertain requests to a trained classifier raised that to 838. Running the classifier on every request reached 863. The selective policy captured half the 50 additional correct answers available from the classifier, using it on 10.6% of the requests.

A different second opinion produced a different result. Starting with the classifier and sending its most uncertain cases to the small story-trained model raised accuracy from 863 to 864. The gate sent 24 dining requests and zero travel requests. In dining the model fixed four answers and spoiled three.

## Test design

We switched from banking requests to the CLINC150 benchmark. Crowd workers wrote short English requests for assistants. This experiment uses the original training, validation and test splits for all 15 travel intents and all 15 kitchen-and-dining intents. A request's domain is supplied. Each first stage must select among the 15 intents in that domain. Performance on mixed-domain routing, unknown intents and production traffic needs separate measurement. There were 3,000 training, 600 validation and 900 test messages. The canonical-text duplicate filter removed none of the selected messages. [Dataset paper](https://aclanthology.org/D19-1131/) · [Pinned source data](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de)

Each domain has a keyword index and a word/character TF-IDF linear classifier trained from the same 1,500 labeled messages. The first workflow uses keyword search, then lets the classifier choose from all intents if two keyword scores are close. The second uses the classifier first, then lets the fixed stories260K reader choose between its top two intents if their scores are close. This reader scores the request's likelihood under a card with the intent name and two examples. The second stages differ both in capability and permissible answers.

We picked the margin threshold separately for each workflow and domain. It maximizes correct labels on validation data, using at most 25% second-stage calls and favoring fewer calls on a tie. It can choose zero. We locked all four thresholds before loading any test requests. On test, the code committed and hashed all served answers before opening the separate test-label file. A prespecified random 10% of bypassed cases received a diagnostic second opinion invisible to the user-facing answer. We then evaluated every test request with the second stage in a separate diagnostic pass. Predictions from audits and diagnostics never affect the served result. [Protocol](protocols/conditional-escalation.json) · [Frozen thresholds](results/pass7/calibration/frozen.json)

## Accuracy and calls

Each row contains 450 test requests. “Always second” runs the applicable second stage on every request; the tiny reader requires the classifier's top two in all cases. The intervals are paired, stratified by true intent, and conditional on the fitted models and thresholds.

| Domain and workflow | First alone | Frozen gate | Sent for second opinion | Fixes / regressions | Always second | Gate gain, percentage points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Travel, keyword → classifier | 432 | 436 | 10 | 4 / 0 | 445 | +0.89 [+0.22, +1.78] |
| Dining, keyword → classifier | 381 | 402 | 85 | 25 / 4 | 418 | +4.67 [+2.44, +6.89] |
| Travel, classifier → tiny reader | 445 | 445 | 0 | 0 / 0 | 304 | 0.00 [0.00, 0.00] |
| Dining, classifier → tiny reader | 418 | 419 | 24 | 4 / 3 | 262 | +0.22 [−0.89, +1.33] |

One travel request asked about a Delta flight. Keyword search assigned it to lost luggage. The gate passed it to the classifier, which chose flight status. This example was selected after scoring to illustrate a correction.

At the same 10 travel and 85 dining calls, choosing requests uniformly at random would yield an expected 820.28 correct overall for keyword → classifier. The uncertainty rule yielded 838. This random comparator is an analytical expectation over the post-freeze outcomes. The prespecified alternative that used as much as possible of its validation allowance routed 846 correctly with 201 classifier calls. For the tiny reader that same alternative routed only 807 correctly with 215 calls. Choosing how often to call the second model depends on whether it tends to fix the first model's errors. [Per-domain results](results/pass7/evaluation/summary.json) · [Sealed serving decisions](results/pass7/evaluation/served.json)

## What the continuation audits saw

On the 426 dining cases that bypassed the tiny reader, 41 random continuations found one fix and 15 regressions. Full post-freeze diagnosis found three fixes and 160 regressions on those 426 cases. Conversely, among 440 travel cases bypassing the trained classifier, the 38 audits saw zero changes, although full diagnosis found ten fixes and one regression. A small audit can miss an infrequent benefit. The deployment rule received none of these labels. [Post-freeze scored rows](results/pass7/evaluation/scored.json)

The primary experiment made 1,200 first-stage and 1,200 second-stage calibration calls across both workflows, 1,800 first-stage and 119 second-stage serving calls, 158 extra audit calls and 1,800 extra diagnostic calls. Of the tiny model's 3,214 CPU forward passes, 48 were part of serving, 1,200 were calibration, 166 were audits and 1,800 were full diagnostics. The classifier and keyword index have their own measured calls. Counts across workflows reuse the same requests. External inference spend was $0. Local hardware cost in dollars is unknown. [Calibration ledger](results/pass7/calibration/meter.json) · [Evaluation ledger](results/pass7/evaluation/receipt.json)

## Did the selective classifier save time?

We timed the keyword → classifier workflow as a standalone implementation and compared it with a standalone classifier on the same 900 requests. Six paired runs alternated execution order. Every run freshly fit the models, recalibrated the selective rule on 600 validation requests, served one request at a time and verified its answer digest against the main experiment. The selective workflow executed 75 continuation audits separately. The direct classifier needed no gate calibration or continuation audits. Both operated on data already loaded into memory. These timing runs are a follow-up to the accuracy comparison.

| Median wall time, seconds | Direct classifier | Selective classifier |
| --- | ---: | ---: |
| Fit models and index | 0.285 | 0.303 |
| Calibrate gate | 0.000 | 0.612 |
| Serve 900 requests | 0.696 | 0.139 |
| Audit bypassed requests | 0.000 | 0.067 |
| Total per run | 0.974 | 1.133 |

The live serving loop was about five times faster with escalation and lost 25 correct routes. Once model fitting, calibration and audits were included, the selective workflow took longer in five of six paired runs. The median within-pair difference was +0.064 seconds. Per-stage medians and paired differences need not sum to the medians of total time. CPU load and calibration reuse across larger volumes could change the comparison. [All paired timing runs](results/pass7/cost/comparison.json)

The separately specified SmolLM2 instruction-following comparison still has zero observed calls. The model download did not transfer any bytes in this workspace. The conditional-routing results are evidence about these local models and workflows. [Instruction-model runner](PASS5.md)

## Reproduce

From the project root, install NumPy and scikit-learn and obtain the two small pinned files documented in [PASS4.md](PASS4.md). The dataset subset is included. Commands use new output directories and perform inference locally.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m agentlab.routing.escalation calibrate --assets assets --out out/pass7-calibration
python3 -m agentlab.routing.escalation evaluate --assets assets --calibration out/pass7-calibration --out out/pass7-evaluation
python3 -m agentlab.routing.escalation_cost --calibration out/pass7-calibration --evaluation out/pass7-evaluation --out out/pass7-cost
python3 -m unittest discover -s tests -q
```

The package contains the original wording, labels and split assignments for the selected domains, plus new IDs and separate test-label storage. The data are from Stefan Larson and colleagues (2019), *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*. Credit and the Creative Commons Attribution 3.0 Unported license apply to these data. To reconstruct the included subset, place the pinned upstream data_full.json and domains.json in the same directory and run the extraction command below. It checks both SHA-256 digests before writing output. [Data notice](notices/clinc150-CC-BY-3.0.txt) · [Source manifest](results/pass7/source/manifest.json)

```bash
python3 -m agentlab.routing.escalation_data --raw path/to/upstream/data --out out/pass7-source
```
