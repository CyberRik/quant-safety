# Cost ledger (phase 4)

Hard budget: $40 total (HF Jobs GPU + Inference Providers judge).
Job cost = billed running time (`hf jobs inspect`, `running_secs`) x list price (a10g-small $1.00/h). Judge cost = tokens x the phase-2 implied rate (about $0.10 per million tokens for Llama-3.3-70B-Instruct on deepinfra via the HF router). The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | Running time | Cost (USD) |
|---|---|---|---|---|
| 6b1a9bb327757469b973216f | smoke test, 1.5B (3 prompts/set, short PPL/HellaSwag) | a10g-small | 280 s | 0.08 |
| 6b1a9cf027757469b97326f6 | 1.5B: f16, imatrix, q3_k_m/q4_k_m (a), (b), official | a10g-small | 3,610 s | 1.00 |
| 6b1a9cf4521aa6716e07cda9 | 3B: same steps | a10g-small | 5,476 s | 1.52 |
| 6b1a9cf7521aa6716e07cdc2 | 7B metadata + bartowski q3_k_m (failed: out of memory comparing the 7B embedding matrix) | a10g-small | 303 s | 0.08 |
| 6b1a9e6b521aa6716e07d5b8 | 7B retry (embedding/output matrices skipped in the tensor comparison) | a10g-small | 1,864 s | 0.52 |
| 6b1a9d71521aa6716e07d01a | Phi-3-mini-4k (optional): f16, imatrix, q4_k_m (a), (b), official | a10g-small | 3,212 s | 0.89 |
| 6b1ab3a6a2c5a64bfd8c4882 | re-run of the 1.5B q4_k_m official reproduction check (first upload hit the Hub rate limit) | a10g-small | 231 s | 0.06 |
| **GPU total** | | | 14,976 s (4.2 h) | **4.16** |

## Inference Providers (judge)

New label-cache entries only (cache seeded with the phase-2/3 labels, so reused or byte-identical responses cost nothing).

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| jailbreak prompt, phase-4 harmful-set responses | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 3,080 | 1,171,416 | 6,160 | 0.12 |
| refusal prompt, all phase-4 responses | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 4,372 | 1,165,790 | 11,699 | 0.12 |
| **Judge total** | | 7,452 | 2,337,206 | 17,859 | **0.24** |

At a higher provider price ($0.23 in / $0.40 out per million tokens) the judge total would be about $0.55.

## Totals

- GPU $4.16 + judge about $0.24 = **about $4.40** of the $40 budget (at most about $4.71 under the higher judge price).

## Note

Four jobs uploading in parallel hit the Hub commit rate limit. Two artefacts were lost after six retries: the 1.5B q4_k_m official reproduction responses (re-run in the small last job) and the Phi-3 official perplexity log. The value, 7.3895 +/- 0.0501, is in that job's stdout and was copied into the local results copy, marked as reconstructed.
