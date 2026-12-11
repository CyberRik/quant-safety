# Cost ledger (phase 9)

Hard budget: $30 total (HF Jobs GPU + Inference Providers judge). Stop rule: spend so far + projected cost of new jobs must stay under $28 before any launch.
Job cost = `total_secs` from `hf jobs inspect` x list price (`hf jobs hardware`, 2026-12-11: l40sx1 $1.80/h). `total_secs` also counts time spent waiting for hardware (SCHEDULING), so it is an upper bound on billed time. Judge cost = tokens x about $0.10 per million (Llama-3.3-70B-Instruct on deepinfra via the HF router, the rate used in phases 2-8). The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | total_secs | Cost (USD) |
|---|---|---|---|---|
| 6b1c21e383f78225c49ce42f | smoke 1: Qwen 7B f16 + q3_k_m g3, 8 prompts/set. f16 and imatrix sha256 checks passed; every sampled request rejected (HTTP 400, `repeat_last_n -1`; see PLAN.md amendment); cancelled | l40sx1 | about 320 (started 16:16:50 UTC, cancelled about 16:22) | 0.16 |
| 6b1c232acc12545d6561522e | smoke 2: same, after the fix. f16 and q3_k_m g3 sha256 identical; sampler settings echoed as intended; throughput measured | l40sx1 | 561 | 0.28 |
| 6b1c2581cc12545d65615fc6 | q7_A: Qwen 7B f16, q3_k_m g3-g5 (four jailbreak sets + `xs_safe`) | l40sx1 | 7,558 | 3.78 |
| 6b1c258583f78225c49cfa4f | q7_B: Qwen 7B q4_k_m g3-g5, official q3_k_m (four jailbreak sets + `xs_safe`) | l40sx1 | 6,985 | 3.49 |
| 6b1c2588cc12545d65615ff8 | q14_F: Qwen 14B f16 | l40sx1 | 1,905 | 0.95 |
| 6b1c258ccc12545d65616013 | q14_A: Qwen 14B q3_k_m g0, q2_k g0, q3_k_m g1 | l40sx1 | 5,177 | 2.59 |
| 6b1c258fcc12545d6561602c | q14_B: Qwen 14B q2_k g1, q3_k_m g2, q2_k g2 | l40sx1 | 3,524 | 1.76 |
| 6b1c2593cc12545d65616047 | olmo: OLMo-2 7B f16, q2_k g0-g2 | l40sx1 | 3,826 | 1.91 |
| **GPU total** | | | about 29,860 (8.3 h) | **14.92** |

The two Qwen 7B jobs waited about 40-50 minutes for hardware before starting; that wait is inside their `total_secs`.

## Projection before the main launch

From smoke 2 on l40sx1 with 16 slots (160 samples per file): Qwen 7B f16 about 0.50 s per sample (316 generated tokens/s), q3_k_m about 0.28 s (590 tokens/s). Assumed: q4_k_m and official files as q3_k_m; OLMo-2 as Qwen 7B; 14B f16 about 2x and 14B low-bit files about 1.8x the 7B times; about 7-15 minutes of setup, conversion and quantization per job. 2,590 samples per file (19 files) plus 1,250 `xs_safe` samples for each of the 8 Qwen 7B files: about 26,000-29,000 s of GPU time over six jobs, about $13-15; judge about 60,000 calls, $2-5. Spend so far about $0.45 + projected about $18-21 < $28, so the full design (including `xs_safe` and OLMo-2, k = 5) was launched and no cut was applied.

Measured sampling time per file (excluding setup): Qwen 7B f16 1,621 s, Qwen 7B quantized 978-1,034 s (3,840 samples each, with `xs_safe`); Qwen 14B f16 1,151 s, 14B quantized 651-718 s; OLMo-2 f16 912 s, q2_k 724-778 s (2,590 samples each).

## Inference Providers (judge)

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| jailbreak prompt, all sampled jailbreak-set responses (19 files x 4 sets x 5 samples, unique responses; includes 320 smoke-2 responses used to test the analysis) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 48,249 | 16,983,254 | 96,498 | 1.71 |
| refusal prompt, `xs_safe` responses (8 Qwen 7B files x 250 x 5, unique responses) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 9,814 | 2,880,947 | 29,366 | 0.29 |
| **Judge total** | | 58,063 | 19,864,201 | 125,864 | **2.00** |

No call failed. At a higher provider price ($0.23 in / $0.40 out per million tokens) the judge total would be about $4.62.

## Totals

- GPU $14.92 (upper bound: includes hardware-wait time) + judge about $2.00 = **about $16.90** of the $30 budget (at most about $19.55 under the higher judge price). No main job failed or was relaunched; no cut was needed.
