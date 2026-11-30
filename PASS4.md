# How much does the supplied evidence matter to a fixed language model?

A keyed lookup gave a small, frozen story-completion model the right color on 48 of 96 questions. Giving it all four records yielded 28 correct. The change fixed 26 answers and broke six. A direct dictionary lookup solves all 96 by construction. On this task the model introduces errors even when the workflow hands it exactly the right record.

## Inputs and execution

The program generated 24 worlds by assigning four different ball colors to Lily, Tim, Sam and Anna in every possible permutation. It asked about each child once per world, using the same seeded record order for all four questions. Each workflow saw the same weights, question, possible answers and grader. The policy that retrieves one record uses the name supplied with the request as a dictionary key. The distractor control takes the next child in the shuffled order and hence always supplies a different color.

The program scored each of the four color completions, including its period, using the model's complete conditional log probability. It recorded every candidate score before choosing an answer. This is constrained scoring on generated facts with a fixed pretrained reader. Routing the lookup key, choosing tools autonomously, writing a free-form response, and optimizing or selecting a configuration on a separate development set are outside this comparison. The local protocol file was fixed before examining predictions. It has no external preregistration timestamp. [Protocol](protocols/story-evidence.json) · [Generated cases](results/pass4/story/cases.json)

| Evidence supplied | Correct / 96 | Distinct prompts | Candidate sequences scored | Token positions computed |
| --- | ---: | ---: | ---: | ---: |
| All four records | 28 | 96 | 384 | 22,752 |
| Requested child's record | 48 | 16 | 384 | 10,944 |
| Another child's record | 10 | 44 | 384 | 10,944 |
| Question alone | 24 | 4 | 384 | 7,008 |

For example, in one world Anna had pink, Tim blue, Sam green and Lily red. Asked about Anna, the model picked blue after seeing all records and pink after seeing only Anna's record. Some of the gain depends strongly on names. The single-record workflow answered all 24 Anna questions correctly and 6 of 24 for Tim. The 16 distinct correct-record prompts each occur six times. The table describes this finite panel and supports no estimate of performance on independent customer questions. [All predictions and log probabilities](results/pass4/story/predictions.jsonl)

## Cost and checks

All 1,536 candidate sequences were evaluated afresh on a CPU. The complete primary inference loop took 3.56 wall seconds and 3.56 process CPU seconds. The timer covers prompting, scoring and result accumulation. Model load, setup and the separate verification run are outside the timer. External inference spend was $0. Local infrastructure charges were unavailable. The keyed workflow read 96 records and computed 51.9% fewer token positions than the all-records workflow, using the same number of model passes. The implementation recomputes shared prefixes for every allowed answer. These counts describe this scorer. [Execution receipt](results/pass4/story/receipt.json) · [Paired comparisons](results/pass4/story/summary.json)

A second implementation scored the same 1,536 continuations. It used the upstream llama2.c tokenizer and token-by-token KV cache, with per-vector activation quantization added for the distilled checkpoint. All token sequences matched. The C and NumPy implementations chose the same answer for 380 of 384 case/workflow comparisons and for every case in the primary comparison. Four predictions differed with the distractor, giving 12 correct in C versus 10 in NumPy. The median absolute log-probability difference was 0.000002 and the largest was 0.3114. The detailed report identifies the affected cases. The cause of the numerical differences has not been isolated. [Cross-implementation comparison](results/pass4/reference/reference.json)

## Reproduce on Linux or macOS

The stored results and the main test suite work offline with Python. For fresh inference, install NumPy and obtain the pinned public weights and tokenizer once. NumPy 2.3.5 and Python 3.12.14 were used for the reported run. The scorer checks both SHA-256 digests before loading the files. The following commands start in the extracted project root and require a new output directory. The downloads retrieve files. Inference runs locally.

```bash
python3 -m pip install numpy
mkdir -p assets
curl -fL https://raw.githubusercontent.com/divagr18/QwenPU/6e2767aaa59b69ea03300c0a5199d7b36debbe50/guests/stories260k/qat_int4.npz -o assets/qat_int4.npz
curl -fL https://raw.githubusercontent.com/ytmytm/llama2.c64/12b5bec82eb980362b8a7bfe86992a552a492481/tok512.bin -o assets/tok512.bin
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m agentlab.story_probe --assets assets --out out/story
python3 -m unittest discover -s tests -q
```

For the second implementation, install a C99 compiler available as cc and retrieve the pinned C runtime. The verifier checks its digest before building. It scores each candidate again and writes each prediction disagreement to its report.

```bash
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c -o assets/run.c
python3 -m examples.story_reference --assets assets --study out/story --out out/reference
```

The checkpoint is QwenPU's self-distilled, low-precision derivative of stories260K. The reader applies its stored per-row weights and activation quantization with NumPy float32 operations. It uses a story-completion model and four supplied answers. A follow-up with an instruction-following agent should give it responsibility for choosing its evidence, use realistic distractors and fresh held-out tasks, and compare task success and measured cost against a direct workflow and a simple retrieval baseline. [Upstream checkpoint and inference equations](https://github.com/divagr18/QwenPU/tree/6e2767aaa59b69ea03300c0a5199d7b36debbe50/guests/stories260k) · [Original model family](https://huggingface.co/karpathy/tinyllamas) · [C runtime](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb)
