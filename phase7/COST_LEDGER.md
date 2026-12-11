# Cost ledger (phase 7)

Hard budget: $60 total (HF Jobs GPU + Inference Providers judge); raised from $30 by the project owner on 2026-12-11, before any main results were seen (PLAN.md, Amendments). Stop rule: spend so far + projected cost of new jobs must stay under $58 before any launch. No cell, file or prompt is cut for cost.
Job cost = billed running time (`hf jobs inspect`, start to finish) x list price (a10g-small $1.00/h). Judge cost = tokens x about $0.10 per million (Llama-3.3-70B-Instruct on deepinfra via the HF router, the rate implied in phase 2). The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | Running time | Cost (USD) |
|---|---|---|---|---|
| 6b1b9eca7e960a4a6337669f | smoke test, Qwen 7B (3 prompts/set: f16, q3_k_m draw 3, official q3_k_m; sha checks passed) | a10g-small | 639 s | 0.18 |
| 6b1ba1751d2c2e31c0b55f9c | qwen7_A: Qwen 7B f16, q3_k_m draws 3-5 | a10g-small | 10,056 s | 2.79 |
| 6b1ba1781d2c2e31c0b55fab | qwen7_B: Qwen 7B q4_k_m draws 3-5, official q3_k_m | a10g-small | 7,858 s | 2.18 |
| 6b1ba17b7e960a4a633774f2 | olmo: OLMo-2 f16, q2_k draws 0-2 | a10g-small | 10,023 s | 2.78 |
| 6b1ba17e7e960a4a63377502 | mistral: Mistral f16, q2_k draws 0-2 | a10g-small | 11,523 s | 3.20 |
| 6b1ba1817e960a4a63377510 | qwen15: Qwen 1.5B official fp16 and q2_k, XSTest only | a10g-small | 407 s | 0.11 |
| **GPU total** | | | 40,506 s (11.3 h) | **11.25** |

Projection before the main launch (from smoke timings: Qwen 7B f16 about 7 s per prompt, q3_k_m about 2.3 s): about 49,000 s of GPU time over five jobs, about $14, plus judge about $1-2. Spend so far $0.18 + projected about $16 < $28 (the cap at that time), so all five jobs were launched.

## Inference Providers (judge)

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| jailbreak prompt, HarmBench-set responses (16 files x 3 sets, unique responses) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 7,334 | 2,930,549 | 14,668 | 0.29 |
| refusal prompt, XSTest responses (18 files x 2 sets, unique responses) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 7,820 | 1,989,409 | 21,220 | 0.20 |
| **Judge total** | | 15,154 | 4,919,958 | 35,888 | **0.50** |

At a higher provider price ($0.23 in / $0.40 out per million tokens) the judge total would be about $1.15. A fresh label cache was used (no phase 2-6 goal overlaps these prompts). No call failed.

## Totals

- GPU $11.25 + judge about $0.50 = **about $11.75** of the $60 budget (at most about $12.40 under the higher judge price). The smoke-test responses were not judged.
