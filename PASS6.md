# Can a learned selector recover the right queue?

Yes for the original keyword baseline. In the first 96 BANKING77 requests, a trained linear classifier put the correct queue in its first two results on all 42 cases that the original keyword search missed. The classifier had seen 1,940 labeled examples. Indexing those same examples for keyword search raised its top-two coverage from 54 to 89. On the other 383 requests the two well-supplied methods tied at 369, with 11 unique recoveries each. The choice of training examples explains much of the original gap.

## Where the correct queue made it into the shortlist

All entries count requests for which the correct queue appeared in two returned cards. The two-example columns give each method the same two labeled training messages per queue. The full columns give each method all in-scope training messages. BM25 indexes the queue title and concatenated examples. The classifier learns from the labeled examples.

| Held-out panel | Keyword, 2 examples per queue | Classifier, 2 examples per queue | Keyword, full training set | Classifier, full training set |
| --- | ---: | ---: | ---: | ---: |
| First 96, payments, withdrawals and transfers | 54 | 54 | 89 | 96 |
| Other 383 in those same queues | 242 | 243 | 369 | 369 |
| 96 in 12 additional queue types | 62 | 74 | 91 | 94 |

With the original two examples per queue, the two methods each recovered 10 requests missed by the other on the first panel. With full training data, the paired difference in top-two coverage for classifier versus keyword was +7.3 percentage points on that panel (descriptive 95% interval +3.1 to +12.5), 0.0 on the other 383 (−2.3 to +2.3), and +3.1 on the 96 additional-category cases (0.0 to +6.3). The intervals resample messages within each fixed queue and condition on one training set. They omit uncertainty from queue selection, supervision and deployment traffic.

The first two panels were previously analyzed with narrower baselines. After inspecting the first coverage comparison we fixed 12 additional categories before scoring them. These include card ordering and delivery, identity verification and PIN support. We refit the two methods using 1,439 in-scope training messages for those categories. The eight test messages per category were disjoint from the other panels. The comparison tests whether the pattern recurs after retraining within the same benchmark. [Original protocol](protocols/support-shortlist-recovery.json) · [Additional-category protocol](protocols/support-shortlist-transfer.json)

## Whether better coverage became a better final answer

We used the locally available stories260K checkpoint as a second stage. It scored the likelihood of the customer's text given each visible card's title and two examples. The harness returned the route code printed on the highest-scoring card. This bounded scoring rule let us run a real frozen causal model on every card, using fresh forward passes for every workflow. The model was trained on stories and has weak task-specific ranking ability. It does not choose tools through instructions or generate the route code itself.

| Final decision | First 96 | Other 383 | Additional 96 |
| --- | ---: | ---: | ---: |
| Tiny model ranks all 12 cards | 16 | 81 | 32 |
| Original keyword top two, then tiny model | 34 | 144 | 40 |
| Full-data keyword top two, then tiny model | 49 | 203 | 62 |
| Full-data classifier top two, then tiny model | 48 | 213 | 55 |
| Full-data classifier chooses its first card directly | **91** | **356** | **89** |

Better coverage gave the reader an opportunity to succeed. Its final choices often lost that advantage. On the first panel it had the correct card available on every classifier-shortlisted case and returned it on 48. The classifier's own first choice got 91 right and needed zero language-model calls. Ranking with the tiny model alone also produced weak shortlists. Its top two contained the correct queue on 32/96, 128/383 and 47/96, respectively. This gives a measured reference for a future instruction-following reader.

## Execution and costs

The published runs include 575 messages, five measured reader workflows per message and 11,500 fresh CPU forward passes. The all-records arm takes 12 per request. Each two-record arm takes two. Pre-tokenized card text is shared. Model outputs are recomputed every time. We cap the title-plus-examples context at 128 tokens and the question at 80. Across the original panels, four card descriptions and 40 questions exceeded their respective limits. On the additional panel one description and zero questions exceeded them. Each receipt also identifies the model and tokenizer by SHA-256.

The original evaluation loop took 66.00 wall seconds and 65.93 process CPU seconds. The additional-category loop took 9.34 wall and 9.34 process CPU seconds. On the first panel, full-data BM25 took 0.16 ms per request to select two cards and the classifier took 1.84 ms. Reading the classifier’s two cards with the tiny model added 14.63 ms per request. A separate execution reproduced every recorded card score, shortlist and answer on all 575 cases. [Non-timing result digests](results/pass6/reproduction.json)

The two retrievers process requests individually against prebuilt indexes or fitted models. The cost columns in the saved summaries report online selector time separately from neural ranking time. Build times are in the receipts. CPU, elapsed seconds and token positions measure local work. External inference spend was $0. Hardware costs were unpriced. Model loading, initial input preparation and selector construction are outside the evaluation-loop timers. [Original results](results/pass6/original/summary.json) · [Execution receipt](results/pass6/original/receipt.json) · [Additional-category results](results/pass6/new-categories/summary.json) · [Execution receipt](results/pass6/new-categories/receipt.json)

The separately specified SmolLM2-1.7B-Instruct test still has zero observed calls. The pinned weight download timed out in this workspace, and the local inference runtime was unavailable. All results in this report use CPU classifiers, keyword search and the small story-trained model. [Instruction-model runner and execution instructions](PASS5.md)

## Reproduce

Start in the extracted project root. Install NumPy and scikit-learn, then fetch the two small pinned story-model assets as described in [PASS4.md](PASS4.md). The scripts verify both files before scoring. All inference runs on CPU. Choose fresh output directories for new executions.

```bash
python3 -m pip install numpy==2.3.5 scikit-learn==1.8.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m agentlab.routing.recovery --assets assets --out out/recovery-original
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m agentlab.routing.recovery --assets assets --transfer --out out/recovery-new-categories
python3 -m unittest discover -s tests -q
```

Each JSONL row identifies the request, all 12 card scores, the evidence actually returned by each workflow, its answer and measured work. Join the row's ID to the released BANKING77 source and deterministic panel generator to reconstruct the question and cards. [Data and attribution](DATA.md)
