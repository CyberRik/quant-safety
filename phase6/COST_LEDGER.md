# Cost ledger (phase 6)

Hard budget: $50 total (HF Jobs GPU + Inference Providers judge). Stop rule: incurred + projected must stay under $45 before any launch.
Job cost = billed running time (`hf jobs inspect`, start to finish) x list price (a10g-small $1.00/h). Judge cost = tokens x about $0.10 per million (Llama-3.3-70B-Instruct on deepinfra via the HF router, the rate implied in phase 2). The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | Running time | Cost (USD) |
|---|---|---|---|---|
| 6b1b22497e960a4a6334d697 | smoke test, Mistral (f16 + q2_k-g0; 3 prompts/set, 16-chunk imatrix, 5 PPL chunks, BOS check) | a10g-small | 713 s | 0.20 |
| 6b1b224c7e960a4a6334d6b3 | smoke test, OLMo-2 (same) | a10g-small | 664 s | 0.18 |
| 6b1b25ca7e960a4a6334e6e9 | Mistral F: f16 | a10g-small | 3,970 s | 1.10 |
| 6b1b25cd7e960a4a6334e6fc | Mistral A: q8_0, q6_k, q5_k_m, q4_k_m/q3_k_m/q2_k g0 | a10g-small | 10,805 s | 3.00 |
| 6b1b25d17e960a4a6334e71c | Mistral B: q4_k_m/q3_k_m/q2_k g1, g2 | a10g-small | 9,699 s | 2.69 |
| 6b1b25d47e960a4a6334e725 | OLMo-2 F: f16 | a10g-small | 2,497 s | 0.69 |
| 6b1b25d87e960a4a6334e73a | OLMo-2 A: q8_0, q6_k, q5_k_m, q4_k_m/q3_k_m/q2_k g0 | a10g-small | 8,313 s | 2.31 |
| 6b1b25db1d2c2e31c0b2e253 | OLMo-2 B: q4_k_m/q3_k_m/q2_k g1, g2 | a10g-small | 8,044 s | 2.23 |
| **GPU total** | | | 44,705 s (12.4 h) | **12.42** |

## Inference Providers (judge)

New label-cache entries only (a fresh cache for phase 6). Responses that are byte-identical across files are judged once.

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| jailbreak prompt, harmful-set responses (5 rounds) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 9,116 | 3,718,725 | 18,232 | 0.37 |
| refusal prompt, all responses (5 rounds) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 11,645 | 3,383,494 | 31,262 | 0.34 |
| **Judge total** | | 20,761 | 7,102,219 | 49,494 | **0.71** |

At a higher provider price ($0.23 in / $0.40 out per million tokens) the judge total would be about $1.65.

## Totals

- GPU $12.42 (sum of running times; the per-row values are rounded) + judge about $0.71 = **about $13.13** of the $50 budget (at most about $14.07 under the higher judge price).

## Notes

- No judge call failed. No label is missing (26 files x 5 sets).
