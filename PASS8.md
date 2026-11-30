# Did matched tool traces improve configuration selection?

**Outcome-only selection solved 42 of 100 held-out questions. Matched traces solved 40, and shuffled traces solved 42.** The extra tool-count features changed one of five decisions. In that fold, plain retry answered 5 questions correctly and reflection answered 7. This is a local replay of archived agent runs. The fresh local instruction-model experiment remains open.

## What ran

We extracted two published ReAct runs on the same 100 HotpotQA questions from Shinn and colleagues' Reflexion repository. One configuration uses plain retries. The other adds verbal reflection. The upstream notebook retries unsolved questions and carries successes forward. The outcome is membership in the archive's correct group by the end of trial two. The original code names GPT-3.5 Turbo. Endpoint revisions, token totals, historical bills and sampling variation across independent reruns are unknown. The two recipes had separately generated first attempts. This comparison cannot isolate the effect of adding reflection to an identical failed history. [Pinned archive](https://github.com/noahshinn/reflexion/tree/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/root/ReAct) · [Paper](https://arxiv.org/abs/2303.11366)

We wrote the split, inputs, ridge penalty, shuffle seed and decision rule before extracting second-trial outcomes. This was a local protocol freeze on already-public logs. For each of five disjoint 20-question test folds, all three selectors had 60 other questions with outcomes for both recipes and 20 separate probe questions with only plain first-attempt information. The selector chose **one recipe for the entire fold**. Each question was scored once. Training folds overlap. [Protocol](protocols/trace_selection.json)

All three selectors saw first-attempt correctness and four question-shape features. Matched traces added seven external counts, including searches, lookups, repeated commands and failed searches. The shuffle moved the seven counts together between questions with the same first-attempt success status, separately in training and probe data. No selector received private thoughts, answer text, test features or test labels to choose a recipe. All used the same case budget. The historical token budget cannot be reconstructed.

| Selection rule | Questions correct / 100 | Folds choosing reflection / 5 |
| --- | ---: | ---: |
| Outcome-only | 42 | 5 |
| Matched tool traces | 40 | 4 |
| Shuffled tool traces | 42 | 5 |
| Best average on calibration | 42 | 5 |
| Always use plain retry | 34 | 0 |
| Always use reflection | 42 | 5 |
| Best possible global choice in each test fold, with hindsight | 43 | 3 |

The matched selector had 0 wins, 2 losses and 98 ties against each control. The descriptive fold-resampling range for the difference was −6 to 0 percentage points. Five overlapping training sets and a single public panel do not support a population-level significance claim. Even a selector given the test labels could improve on always choosing reflection by only one question under the one-choice-per-fold rule. Across recipes, 32 cases succeeded under both, 56 under neither, 10 only under reflection and 2 only under plain retry. The evidence supports using aggregate outcomes as a baseline for this panel.

## Archive checks

Both first-trial files have the same 100 unique questions. The extractor verifies the exact source digests, checks the number of distinct correct questions against each upstream summary, and coalesces identical duplicate failure records across sections. The base log includes three cases in both the incorrect and halted sections. The reflection trial-two log lists 99 unique questions and 42 correct. One first-trial failure has no trial-two entry. The primary score uses recorded correct-group membership, which counts that case as zero. An explicit sensitivity replay gives the missing case credit and refits all selectors. The scores then become 43 outcome-only, 40 matched and 43 shuffled. [Case features and outcomes](results/trace_selection/cases.jsonl) · [Fold decisions and sensitivity](results/trace_selection/analysis.json)

## Reproduce the comparison

From the repository root, with Python 3.10 or newer and no extra dependencies:

```bash
python3 -m agentlab.trace_selection results/trace_selection/cases.jsonl out/trace-selection.json
python3 -m unittest discover -s tests -p test_trace_selection.py
```

To rebuild the case table from the original logs, download the pinned sources. The extractor checks both SHA-256 values before parsing.

```bash
mkdir -p out/reflexion
root=https://raw.githubusercontent.com/noahshinn/reflexion/218cf0ef1df84b05ce379dd4a8e47f17766733a0/hotpotqa_runs/root/ReAct
curl -fL "$root/base/100_questions_5_trials.txt" -o out/reflexion/base.txt
curl -fL "$root/reflexion/100_questions_5_trials.txt" -o out/reflexion/reflect.txt
python3 -m agentlab.trace_archive out/reflexion/base.txt out/reflexion/reflect.txt out/reflexion/cases.jsonl
cmp out/reflexion/cases.jsonl results/trace_selection/cases.jsonl
```

## Fresh local experiment

The collector generates 100 two-hop parcel tasks. A correct submission requires opening the request, opening the returned bin and submitting its delivery code. A single pinned instruction model drives both recipes. They share the identical first attempt. After failure each receives a fresh environment and one retry. Both retries are told the previous attempt failed. Only the guided retry receives its previous external actions and tool responses. This intervention is feedback replay, while the archived agent generated a verbal reflection. This panel tests a different agent and environment.

The collector records every model call, prompt and completion token, CPU and wall time, tool step, and per-case outcome. The shared first attempt is physically charged once and incremental retry records are separate. It resumes after individual model calls. Its local provider charge is $0; the operator still supplies CPU time, electricity and model storage. Historical provider spending is unknown. Scripted success, failure, resumption and grading checks ran here. No fresh GGUF outcomes were collected because the pinned weights and runtime were unavailable. [Checkpoint and installation instructions](PASS5.md)

```bash
python3 -m agentlab.parcel_agent --model assets/smollm2-1.7b-instruct-q4_k_m.gguf --out out/parcel
python3 -m agentlab.trace_selection out/parcel/cases.jsonl out/parcel/analysis.json
```

The fixed task generator is synthetic. It exercises a real agent only when the local model command is run. Three short imperative/question patterns plus a fourth template cover a narrow task distribution. Claims about other agents, freestanding monetary savings and the value of free-text reflections to a configuration optimizer require additional evidence.
