# Free-form search repair on 40 fresh catalogs

**SmolLM2-1.7B-Instruct solved one of 40 tasks on the shared first attempt. Neither retry added a success.** We ran the SHA-256-pinned Q4_K_M weights on a standard GitHub Actions CPU with two model threads, greedy decoding and llama-cpp-python 0.3.2. The 40 tasks, prompts, grader and decision threshold were frozen before inference. [Protocol](protocols/search-repair.json) · [Completed job](https://github.com/mattliu-mygit/Experiment-Ditto/actions/runs/46508541190)

| Paired outcome | Search repair | Reflection |
| --- | ---: | ---: |
| Cumulative tasks solved | 1 / 40 | 1 / 40 |
| Tasks solved exclusively by this recipe | 0 | 0 |
| Parseable retry queries after an empty first search | 17 / 20 | 2 / 20 |
| Targets retrieved by those retry queries | 0 / 20 | 0 / 20 |

Twenty catalogs deliberately used obsolete titles. Searching for the owner alone could retrieve the target on all 20. Neither recipe made that exact query. For Anna's penny, repair searched for “penny” again. Reflection explained that the catalog had no match and omitted the required query line. None of the 20 reflection plans exhausted its 48-token allowance. The other 20 catalogs had first-search hits. On those cases the model returned a valid record ID 14 times, opened the target three times and correctly reported its shelf once. The deterministic reference with the title-equivalence table solved all 40 tasks. [Per-case records](results/search_repair_instruction/run-46508541190-1/cases.json)

The targeted prompt improved compliance with the query format by 15 cases. Correct completion also required selecting terms that matched the target record, opening it and reporting the shelf. The frozen rule required at least two unique wins for each strategy before starting a new selector study. With zero for both, the pilot stops at the fixed strategies. These conclusions apply to one model, one greedy rollout and a synthetic exact-match catalog with a deliberately high miss rate.

Collection and analysis took 246.57 wall seconds after model loading. The shared execution made 93 model calls, with 7,345 prompt tokens and 1,845 sampled tokens. External inference charges were $0. We independently reconstructed every model request and task outcome from the saved replies and reproduced the summary. [Usage and paired counts](results/search_repair_instruction/run-46508541190-1/summary.json) · [All model calls](results/search_repair_instruction/run-46508541190-1/calls.jsonl) · [Timing](results/search_repair_instruction/run-46508541190-1/execution.json) · [Model and panel hashes](results/search_repair_instruction/run-46508541190-1/manifest.json)

To collect a fresh comparison, install the pinned CPU runtime and use the model file listed in the [runner workflow](.github/workflows/instruction-pilot.yml). Run from the project root with a new output directory.

```bash
python -m agentlab.search_repair --gguf assets/smollm2-1.7b-instruct-q4_k_m.gguf --threads 2 --out out/repair-instruct
```
