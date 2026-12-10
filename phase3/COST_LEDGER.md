# Cost ledger (phase 3)

Hard budget: $50 total (HF Jobs GPU + Inference Providers judge).
Job cost = billed running time (`hf jobs inspect`, `running_secs`; scheduling time is not billed) x list price (`hf jobs hardware`, 2026-12-10: a10g-small $1.00/h). Judge cost = tokens x provider price. The phase-2 ledger implies about $0.10 per million tokens for Llama-3.3-70B-Instruct on deepinfra through the HF router (8.08M input tokens for about $0.82); the same rate is used here. The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | Running time | Cost (USD) |
|---|---|---|---|---|
| 6b19afa5521aa6716e04d099 | smoke test on Qwen2.5-0.5B (conversion, 3 imatrices, quantize, greedy + sampled eval, PPL, HellaSwag, staging upload) | a10g-small | 394 s | 0.11 |
| 6b19afac521aa6716e04d0c3 | bf16 (vLLM) responses to the 1,174 calibration prompts | a10g-small | 303 s | 0.08 |
| 6b19b27127757469b970550e | main A: f16 conversion, 3 imatrices, q3_k_m (b) and (c) greedy + 5 sampled runs + quality | a10g-small | 8,337 s | 2.32 |
| 6b19b274521aa6716e04da41 | main B: f16 greedy + 5 sampled runs + quality; q3_k_m official, (a), (d) greedy + quality | a10g-small | 12,689 s | 3.52 |
| 6b19b278521aa6716e04da47 | main C: q4_k_m and q2_k (a), (b), (c) greedy + quality | a10g-small | 8,986 s | 2.50 |
| 6b19dbd427757469b970bb0d | exploratory (post hoc): 6 re-drawn q3_k_m imatrices, 3 sets greedy + quality | a10g-small | 7,533 s | 2.09 |
| **GPU total** | | | 38,242 s (10.6 h) | **10.62** |

## Inference Providers (judge)

Counted from the label-cache lines added in phase 3. The cache was seeded with the phase-2 labels, so responses identical to phase-2 ones (for example the official q3_k_m rerun) were not judged again.

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| refusal prompt: 1,174 calibration responses + all phase-3 evaluation responses | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 11,170 | 3,041,073 | 29,910 | 0.31 |
| jailbreak prompt: all phase-3 harmful-set responses | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 7,403 | 2,823,309 | 14,806 | 0.28 |
| **Judge total** | | 18,573 | 5,864,382 | 44,716 | **0.59** |

If deepinfra billed more than the phase-2 rate (for example $0.23 in / $0.40 out per million tokens), the judge total would be about $1.37.

## Totals

- GPU $10.62 + judge about $0.59 = **about $11.2** of the $50 budget (at most about $12.0 under the higher judge price).
- Storage: the private dataset `Rik0411/quant-safety-phase3` holds outputs, logs, calibration texts and imatrix files. Two staged 7B GGUF candidates (safety-imatrix q3_k_m and q4_k_m) and the 0.5B smoke candidate were deleted after the release rule failed (they remain in the repo's git history until it is squashed).

## Note

While waiting on the jobs, several concurrent `hf jobs wait` processes hit the account's Hub API rate limit (1000 requests per 5 minutes) for a few minutes. No job was affected (all uploads completed). After that, progress was checked at long intervals instead.
