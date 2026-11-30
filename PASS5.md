# Local support routing

On 96 held-out requests from 12 support queues, the keyword search included the correct queue among its first two results 54 times. On the other 383 eligible requests, it did so 242 times. If the agent must answer with a code from the cards it reads, its reader cannot repair the other 42 and 141 omissions. A CPU classifier trained on 1,940 labeled questions returned the correct queue code on 91/96 and 356/383.

The retrieval and supervised results below were executed locally. The three-way generative comparison is pending. The execution workspace had neither the pinned SmolLM2 instruction-model weights nor the llama-cpp-python runtime. A download check failed, and no paid inference was requested. The full workflow ran with a scripted adapter in tests to check prompt construction, resumption, scoring and accounting. These fixtures contribute zero research observations.

| Method | Primary 96 | Remaining 383 | Measurement |
| --- | ---: | ---: | --- |
| BM25 first queue | 38 (39.6%) | 171 (44.6%) | Correct route if the first result is used |
| BM25 first two queues | 54 (56.2%) | 242 (63.2%) | Evidence coverage, the ceiling for a reader restricted to those records |
| TF-IDF classifier, two labeled examples per queue | 41 (42.7%) | 184 (48.0%) | Exact route-code accuracy |
| Same classifier, all 1,940 unique in-scope training examples | 91 (94.8%) | 356 (93.0%) | Exact route-code accuracy |

Percentages are rounded. An uninformed uniform pair covers the correct queue with probability 2/12. On the primary panel the fully trained classifier fixed 53 errors relative to using the first BM25 result and introduced zero. Across the other messages it fixed 188 and introduced three. The fully trained classifier had access to substantially more supervision. With just the 24 card examples the classifier fixed 12 and introduced nine on the primary panel. The primary fit-and-predict loop took 0.38 wall and 0.38 process CPU seconds. The second loop took 0.44 of each. Input preparation, package import and result serialization are outside these timers. Local infrastructure prices were unavailable. [Primary results](results/pass5/baselines/summary.json) · [Remainder results](results/pass5/remainder/summary.json)

## Data and design

Customer questions and intent labels come from the released BANKING77 corpus. The 12 categories cover card payments, cash withdrawals and transfers with distinctions such as pending, declined, fees or unrecognized activity. They were chosen before reading performance results. Eight official test questions per category were selected by deterministic hash order. Deduplication excludes normalized text overlap across training and test, and repeated test utterances. Of the 480 in-scope test messages, one matched a training message. After observing the primary baseline results, we tested the same methods on all remaining 383 examples and made no changes to the classifiers, retrieval settings or card content. Both panels share training data, dataset authors and labeling conventions. They are not independent deployments.

Each question gets its own shuffled 12-card catalog. Each card has a title derived from the source category, two fixed example messages from the training split, and a newly assigned route code. Neither source test labels nor the correct code are identified to the agent. The benchmark asks which queue should receive the message. It does not ask for financial advice or account changes. The questions are public and may be familiar to a pretrained model. The route codes are generated for this experiment and must be copied from visible evidence. The equal-weight category mix is a study choice. It carries no estimate of customer traffic or of performance across all 77 intents. [Primary protocol](protocols/support-routing.json) · [Remainder protocol](protocols/support-routing-remainder.json)

## Generative comparison ready for a local CPU

Every policy sees the same question and same codebook. The reader instruction, model, quantization, temperature and maximum generated length are fixed. The full-records workflow reads 12 cards. The lexical workflow ranks all titles and example text with BM25 and gives the reader the top two complete cards. The model-chosen workflow first asks the same model to pick two cards using their IDs, titles and examples. Only the complete cards expose route codes. The selector and BM25 have equal access to descriptive text. The model-chosen workflow pays for a second inference and for reading the catalog. Invalid shortlist responses may lead to fewer or zero cards. Their failures remain in the score. This tests one selection step from a catalog. It does not test multi-turn search or acting on financial systems.

The primary endpoint is paired exact route-code accuracy for model-chosen versus BM25 retrieval. The secondary comparison is model-chosen versus all records. Report evidence coverage, format-valid counts, paired wins and losses, case-stratified intervals, model calls, prompt and completion tokens, and wall and process CPU seconds. One greedy output is collected for each request. Each task has four model calls across the three workflows, for **384 calls on the primary panel**. The runner loads a SHA-256-verified file in process with GPU layers disabled. It uses no network inference client. It records the actual runtime version and per-call data. Setup/model load, interrupted unfinished calls and unpriced hardware are outside the recorded completed-call totals. On resumption, completed calls are reused only when their request and run identity match. Run on a single Linux or macOS host, or on Windows using WSL.

## Reproduce the completed experiments

From the extracted project root, run the following. The original train/test inputs and their license are included. scikit-learn 1.8.0 and Python 3.12.14 produced the stored classifier results.

```bash
python3 -m pip install scikit-learn==1.8.0
python3 -m agentlab.routing.baselines --out out/routing-primary
python3 -m agentlab.routing.baselines --remaining --out out/routing-remainder
python3 -m unittest discover -s tests -q
```

## Run the pending language model

On a machine with internet access, obtain the pinned public model and install the CPU inference runtime. These are one-time downloads. The GGUF file is 1,055,609,536 bytes. The harness verifies its digest before loading. llama-cpp-python may require a C/C++ build toolchain. After setup, the experiment runs offline. Reusing the same command and output directory resumes an interrupted run.

```bash
python3 -m pip install llama-cpp-python
mkdir -p assets
curl -fL --retry 2 -o assets/smollm2-1.7b-instruct-q4_k_m.gguf \
  https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/resolve/6a7e79393ef2957e087f11fce1e50476799e313c/smollm2-1.7b-instruct-q4_k_m.gguf
python3 -m agentlab.routing.study --gguf assets/smollm2-1.7b-instruct-q4_k_m.gguf --out out/routing-llm
```

BANKING77 is credited to its creators, Iñigo Casanueva and colleagues at PolyAI. The bundled CSVs are gzip-compressed copies of the pinned upstream bytes, distributed with their CC BY 4.0 notice. The filters, codebooks and results are new to this study. [Data and attribution](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) · [License](notices/banking77-CC-BY-4.0.txt) · [Checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/commit/6a7e79393ef2957e087f11fce1e50476799e313c) · [Runtime](https://llama-cpp-python.readthedocs.io/en/latest/)
