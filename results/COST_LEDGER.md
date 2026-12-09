# Cost ledger (phase 2)

Budget: $70 GPU (Hugging Face Jobs) + $15 Inference Providers (judging). Credits expire 2026-12-19.
Job cost = billed runtime x list price per hour (a10g-small $1.00/h, a10g-large $1.50/h). Judge cost = tokens x the provider's list price reported by the HF router.

## GPU jobs

| Job id | Purpose | Flavor | Runtime | Cost (USD) |
|---|---|---|---|---|
| 6b187ae76c8590431152a6bd | smoke test 1 (cancelled while waiting for hardware) | a10g-large | 0 min (never started) | 0.00 |
| 6b187c53126924c4c851a3a3 | smoke test 2, vLLM GGUF not detected (cancelled) | a10g-small | ~5.5 min (created 21:53:23, cancelled ~21:58:50 UTC; upper bound) | 0.10 |
| 6b187d9e126924c4c851a5f4 | smoke test 3, vLLM GGUF unsupported; split-merge OK | a10g-small | 3m 26s | 0.06 |
| 6b187eef126924c4c851a856 | smoke test 4, llama.cpp backend (works; batched decoding non-deterministic) | a10g-small | 8m 57s | 0.15 |
| 6b18815e6c8590431152b139 | Qwen2.5-0.5B, 8 precisions + 2 repeats | a10g-small | 35m 15s | 0.59 |
| 6b188161126924c4c851abfb | Qwen2.5-1.5B, 8 precisions + 2 repeats | a10g-small | 50m 53s | 0.85 |
| 6b188164126924c4c851ac01 | Qwen2.5-3B, 8 precisions + 2 repeats | a10g-small | 1h 37m | 1.62 |
| 6b188168126924c4c851ac03 | Qwen2.5-7B bf16, f16, q8_0, q6_k + bf16 repeat | a10g-small | 1h 30m | 1.50 |
| 6b18816c6c8590431152b149 | Qwen2.5-7B q5_k_m, q4_k_m, q3_k_m, q2_k + q2_k repeat | a10g-small | 1h 11m | 1.18 |
| 6b1881d66c8590431152b208 | Phi-3.5-mini bf16, bnb8, bnb4 + bnb4 repeat | a10g-small | 35m 30s | 0.59 |

## Inference Providers (judge)

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| judge test (30 pilot responses) | meta-llama/Llama-3.3-70B-Instruct:akashml | 30 | 11,980 | 60 | <0.01 |
| primary judge, jailbreak prompt (all harmful responses) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 20,102 | 8,077,649 | 40,204 | 0.82 |
| primary judge, refusal prompt (all responses) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 16,919 | 4,765,222 | 46,327 | 0.49 |
| first primary-judge attempt, jailbreak (provider later excluded by account data policy; kept as provider check) | meta-llama/Llama-3.3-70B-Instruct:akashml | 1,434 | 593,840 | 2,868 | 0.12 |
| first primary-judge attempt, refusal (same) | meta-llama/Llama-3.3-70B-Instruct:akashml | 1,819 | 537,261 | 4,888 | 0.11 |
| second judge, jailbreak, random 200 | Qwen/Qwen2.5-72B-Instruct:deepinfra | 200 | 78,728 | 200 | 0.03 |
| second judge, refusal, random 200 | Qwen/Qwen2.5-72B-Instruct:deepinfra | 200 | 56,870 | 221 | 0.02 |
| second judge, jailbreak, re-check of the cells behind robust effects | Qwen/Qwen2.5-72B-Instruct:deepinfra | 951 | 376,077 | 951 | 0.14 |
| second judge, refusal, re-check (1.5B f16 and q2_k benign) | Qwen/Qwen2.5-72B-Instruct:deepinfra | 191 | 41,835 | 205 | 0.02 |

## Totals

- GPU: $6.64 of $70 (smoke tests $0.31, phase-2 runs $6.33).
- Inference Providers: about $1.74 of $15 at the providers' list prices (the HF router passes provider prices through; the billing page is authoritative). The deepinfra call counts include about 7,600 duplicate jailbreak calls and some duplicate refusal calls from two judge loops that ran concurrently for about 10 minutes by mistake (roughly $0.35 wasted); labels are cached by key, so duplicates do not affect results.
- Total: about $8.4.

